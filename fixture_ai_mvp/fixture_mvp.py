#!/usr/bin/env python3
"""Fixture AI Designer MVP: synthetic-data MLP prediction of 2-port S-parameters.

This is a proof-of-concept for a simplified uniform microstrip fixture.
It is not an EM solver and must not be treated as measured/HFSS-validated data.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import warnings

import joblib
import matplotlib
if not os.environ.get("DISPLAY") and sys.platform != "win32":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
EVIDENCE_DIR = ROOT / "evidence"
MODEL_PATH = MODEL_DIR / "fixture_mlp.joblib"
DATASET_PATH = MODEL_DIR / "synthetic_fixture_dataset.csv"
METRICS_PATH = EVIDENCE_DIR / "training_metrics.json"
FEATURES = ["width_mm", "length_mm", "height_mm", "er", "copper_um", "tan_delta", "freq_ghz", "z0_ohm", "eeff", "phase_sin", "phase_cos"]
TARGETS = ["s11_re", "s11_im", "s21_re", "s21_im"]
C0 = 299_792_458.0
MU0 = 4.0e-7 * math.pi
SIGMA_CU = 5.8e7
ZREF = 50.0


def microstrip_parameters(width_mm: float, height_mm: float, er: float):
    """Approximate quasi-static microstrip Z0 and effective permittivity.

    Hammerstad-Jensen style closed-form approximation; dispersion is omitted.
    """
    w = max(width_mm, 1e-4) * 1e-3
    h = max(height_mm, 1e-4) * 1e-3
    u = w / h
    ee = (er + 1.0) / 2.0 + (er - 1.0) / (2.0 * math.sqrt(1.0 + 12.0 / u))
    if u <= 1.0:
        z0 = (60.0 / math.sqrt(ee)) * math.log(8.0 / u + 0.25 * u)
    else:
        z0 = (120.0 * math.pi) / (math.sqrt(ee) * (u + 1.393 + 0.667 * math.log(u + 1.444)))
    return z0, ee


def physics_sparams(width_mm, length_mm, height_mm, er, copper_um, tan_delta, freq_hz):
    """Return complex S11/S21 for a lossy uniform line using ABCD parameters."""
    zc, eeff = microstrip_parameters(width_mm, height_mm, er)
    f = np.asarray(freq_hz, dtype=float)
    length = max(length_mm, 1e-4) * 1e-3
    width = max(width_mm, 1e-4) * 1e-3
    copper = max(copper_um, 1.0) * 1e-6
    beta = 2.0 * np.pi * f * np.sqrt(eeff) / C0
    # Low-order conductor and dielectric loss approximations (Np/m).
    rs = np.sqrt(np.pi * f * MU0 / SIGMA_CU)
    alpha_c = rs / (max(zc, 1.0) * max(width + 2.0 * copper, 1e-6))
    alpha_d = 0.5 * beta * max(tan_delta, 0.0) * (er / max(eeff, 1.0))
    gamma = (alpha_c + alpha_d) + 1j * beta
    gl = gamma * length
    A = np.cosh(gl)
    B = zc * np.sinh(gl)
    C = np.sinh(gl) / zc
    D = A
    den = A + B / ZREF + C * ZREF + D
    s11 = (A + B / ZREF - C * ZREF - D) / den
    s21 = 2.0 / den
    return s11, s21


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add transmission-line electrical features to the raw design variables."""
    out = frame.copy()
    u = out["width_mm"].to_numpy(dtype=float) / out["height_mm"].to_numpy(dtype=float)
    er = out["er"].to_numpy(dtype=float)
    ee = (er + 1.0) / 2.0 + (er - 1.0) / (2.0 * np.sqrt(1.0 + 12.0 / u))
    z0_low = (60.0 / np.sqrt(ee)) * np.log(8.0 / u + 0.25 * u)
    z0_high = (120.0 * np.pi) / (np.sqrt(ee) * (u + 1.393 + 0.667 * np.log(u + 1.444)))
    z0 = np.where(u <= 1.0, z0_low, z0_high)
    phase = 2.0 * np.pi * (out["freq_ghz"].to_numpy(dtype=float) * 1e9) * (out["length_mm"].to_numpy(dtype=float) * 1e-3) * np.sqrt(ee) / C0
    out["z0_ohm"] = z0
    out["eeff"] = ee
    out["phase_sin"] = np.sin(phase)
    out["phase_cos"] = np.cos(phase)
    return out[FEATURES]


def generate_synthetic_dataset(n_geometries=1000, n_freq=48, seed=42):
    """Generate labelled rows; groups identify geometries for leakage-safe split."""
    rng = np.random.default_rng(seed)
    rows = []
    f_grid = np.geomspace(10e6, 3e9, n_freq)
    for gid in range(n_geometries):
        # Keep the design domain broad but plausible for a small PCB fixture.
        p = {
            "width_mm": float(rng.uniform(0.20, 2.00)),
            "length_mm": float(rng.uniform(5.0, 60.0)),
            "height_mm": float(rng.uniform(0.10, 1.60)),
            "er": float(rng.uniform(2.2, 4.8)),
            "copper_um": float(rng.choice([18.0, 35.0, 70.0]) + rng.normal(0, 1.0)),
            "tan_delta": float(rng.uniform(0.001, 0.025)),
        }
        s11, s21 = physics_sparams(**p, freq_hz=f_grid)
        for i, f in enumerate(f_grid):
            rows.append({
                "geometry_id": gid,
                **p,
                "freq_ghz": f / 1e9,
                "s11_re": float(s11[i].real),
                "s11_im": float(s11[i].imag),
                "s21_re": float(s21[i].real),
                "s21_im": float(s21[i].imag),
            })
    return pd.DataFrame(rows)


def enforce_passivity(s11: np.ndarray, s21: np.ndarray):
    """Project a predicted passive 2-port response onto |S11|^2+|S21|^2 <= 1."""
    power_sum = np.abs(s11) ** 2 + np.abs(s21) ** 2
    scale = np.minimum(1.0, 1.0 / np.sqrt(np.maximum(power_sum, 1e-12)))
    return s11 * scale, s21 * scale


def train_model(n_geometries=1000, n_freq=48, seed=42, save_dataset=True):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_dataset(n_geometries, n_freq, seed)
    if save_dataset:
        df.to_csv(DATASET_PATH, index=False)
    X = make_features(df).to_numpy()
    y = df[TARGETS].to_numpy()
    groups = df["geometry_id"].to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    model = Pipeline([
        ("x_scaler", StandardScaler()),
        ("mlp", MLPRegressor(
            hidden_layer_sizes=(96, 64), activation="relu", solver="adam",
            alpha=1e-4, learning_rate_init=1e-3, max_iter=360,
            early_stopping=True, validation_fraction=0.12,
            n_iter_no_change=18, batch_size=512, random_state=seed,
        )),
    ])
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X[train_idx], y[train_idx])
    elapsed = time.time() - t0
    pred = model.predict(X[test_idx])
    truth = y[test_idx]
    pred_s11 = pred[:, 0] + 1j * pred[:, 1]
    true_s11 = truth[:, 0] + 1j * truth[:, 1]
    pred_s21 = pred[:, 2] + 1j * pred[:, 3]
    true_s21 = truth[:, 2] + 1j * truth[:, 3]
    pred_s11, pred_s21 = enforce_passivity(pred_s11, pred_s21)
    pred_projected = np.column_stack([pred_s11.real, pred_s11.imag, pred_s21.real, pred_s21.imag])
    s11_mag_mae = float(mean_absolute_error(np.abs(true_s11), np.abs(pred_s11)))
    s21_mag_mae = float(mean_absolute_error(np.abs(true_s21), np.abs(pred_s21)))
    complex_rmse = float(np.sqrt(mean_squared_error(truth, pred_projected)))
    metrics = {
        "model": "StandardScaler + MLPRegressor(96, 64) with electrical-phase features",
        "data_source": "synthetic labels from simplified microstrip transmission-line ABCD model",
        "n_geometries": int(n_geometries),
        "n_frequency_points_per_geometry": int(n_freq),
        "n_rows": int(len(df)),
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "split_method": "GroupShuffleSplit by geometry_id (unseen geometries in test set)",
        "test_s11_magnitude_mae": s11_mag_mae,
        "test_s21_magnitude_mae": s21_mag_mae,
        "test_complex_component_rmse": complex_rmse,
        "training_time_seconds": round(elapsed, 3),
        "iterations": int(model.named_steps["mlp"].n_iter_),
        "convergence_warnings": [str(w.message) for w in caught if "ConvergenceWarning" in str(w.category)],
        "passivity_postprocessing": "predicted S11/S21 jointly scaled only when |S11|^2 + |S21|^2 > 1",
        "scope_note": "Synthetic-data software demonstration only; not validated against HFSS or VNA measurements.",
    }
    joblib.dump({"model": model, "features": FEATURES, "targets": TARGETS, "metrics": metrics}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    return model, metrics, df


def load_model():
    if not MODEL_PATH.exists():
        model, metrics, _ = train_model()
        return model, metrics
    bundle = joblib.load(MODEL_PATH)
    return bundle["model"], bundle.get("metrics", {})


def predict_fixture(model, params, f_start_hz=10e6, f_stop_hz=3e9, n_points=121):
    freqs = np.geomspace(float(f_start_hz), float(f_stop_hz), int(n_points))
    data = []
    for f in freqs:
        row = {**params, "freq_ghz": f / 1e9}
        data.append(row)
    X = make_features(pd.DataFrame(data))
    y = model.predict(X.to_numpy())
    s11 = y[:, 0] + 1j * y[:, 1]
    s21 = y[:, 2] + 1j * y[:, 3]
    s11, s21 = enforce_passivity(s11, s21)
    # Apply a passive 2-port power constraint before converting to dB.
    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-9))
    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-9))
    return pd.DataFrame({
        "frequency_hz": freqs,
        "frequency_mhz": freqs / 1e6,
        "s11_real": s11.real, "s11_imag": s11.imag,
        "s21_real": s21.real, "s21_imag": s21.imag,
        "s11_magnitude": np.abs(s11), "s21_magnitude": np.abs(s21),
        "s11_db": s11_db, "s21_db": s21_db,
    })


def compare_width_candidates(model, base_params, widths=None, f_start_hz=10e6, f_stop_hz=3e9, n_points=101):
    widths = widths or [0.45, 0.60, 0.75, 0.90, 1.05, 1.20, 1.35]
    rows = []
    for width in widths:
        p = dict(base_params)
        p["width_mm"] = float(width)
        pred = predict_fixture(model, p, f_start_hz, f_stop_hz, n_points)
        rows.append({
            "width_mm": width,
            "avg_s11_db": float(np.mean(pred["s11_db"])),
            "worst_s11_db": float(np.max(pred["s11_db"])),
            "avg_s21_db": float(np.mean(pred["s21_db"])),
            "avg_s11_magnitude": float(np.mean(pred["s11_magnitude"])),
        })
    result = pd.DataFrame(rows).sort_values("avg_s11_magnitude").reset_index(drop=True)
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    return result


def save_prediction_plot(df, path, title="MLP-predicted S-parameters"):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    ax.semilogx(df["frequency_mhz"], df["s11_db"], label="S11 (dB)", linewidth=2)
    ax.semilogx(df["frequency_mhz"], df["s21_db"], label="S21 (dB)", linewidth=2)
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def run_demo():
    print("=== Fixture AI Designer MVP: demo ===")
    if MODEL_PATH.exists():
        model, metrics = load_model()
        print(f"Loaded trained model: {MODEL_PATH.name}")
    else:
        print("Training model from synthetic data ...")
        model, metrics, _ = train_model()
    print("Model evaluation (unseen geometry holdout):")
    for k in ["n_geometries", "n_rows", "test_s11_magnitude_mae", "test_s21_magnitude_mae", "test_complex_component_rmse", "training_time_seconds"]:
        if k in metrics:
            print(f"  {k}: {metrics[k]}")
    params = {
        "width_mm": 0.80, "length_mm": 30.0, "height_mm": 0.80,
        "er": 4.2, "copper_um": 35.0, "tan_delta": 0.015,
    }
    pred = predict_fixture(model, params, 10e6, 3e9, 121)
    pred_path = EVIDENCE_DIR / "demo_prediction.csv"
    pred.to_csv(pred_path, index=False)
    plot_path = EVIDENCE_DIR / "demo_sparameters.png"
    save_prediction_plot(pred, plot_path, "Demo: predicted S-parameters (synthetic-trained MLP)")
    candidates = compare_width_candidates(model, params)
    candidate_path = EVIDENCE_DIR / "candidate_comparison.csv"
    candidates.to_csv(candidate_path, index=False)
    print("\nDemo fixture:", params)
    print("Candidate width ranking:")
    print(candidates.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved prediction: {pred_path}")
    print(f"Saved plot: {plot_path}")
    print(f"Saved candidate comparison: {candidate_path}")
    print("NOTE: all model targets are synthetic analytical labels, not measured results.")


def launch_gui():
    import tkinter as tk
    from tkinter import ttk, messagebox
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    model, metrics = load_model()
    root = tk.Tk()
    root.title("Fixture AI Designer | S-parameter Prediction MVP")
    root.geometry("1100x760")
    root.minsize(950, 650)
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    main = ttk.Frame(root, padding=14)
    main.pack(fill="both", expand=True)
    ttk.Label(main, text="Fixture AI Designer", font=("Arial", 20, "bold")).pack(anchor="w")
    ttk.Label(main, text="Synthetic-data MLP proof-of-concept | 2-port uniform microstrip fixture", foreground="#555555").pack(anchor="w", pady=(2, 12))

    body = ttk.Frame(main)
    body.pack(fill="both", expand=True)
    left = ttk.LabelFrame(body, text="Fixture input parameters", padding=12)
    left.pack(side="left", fill="y", padx=(0, 12))
    right = ttk.Frame(body)
    right.pack(side="left", fill="both", expand=True)

    defaults = [
        ("Trace width (mm)", "width_mm", "0.80"),
        ("Line length (mm)", "length_mm", "30.0"),
        ("Substrate height (mm)", "height_mm", "0.80"),
        ("Relative permittivity", "er", "4.2"),
        ("Copper thickness (um)", "copper_um", "35.0"),
        ("Loss tangent", "tan_delta", "0.015"),
        ("Start frequency (MHz)", "f_start_mhz", "10"),
        ("Stop frequency (MHz)", "f_stop_mhz", "3000"),
        ("Frequency points", "n_points", "121"),
    ]
    entries = {}
    for r, (label, key, default) in enumerate(defaults):
        ttk.Label(left, text=label).grid(row=r, column=0, sticky="w", pady=5)
        ent = ttk.Entry(left, width=16)
        ent.insert(0, default)
        ent.grid(row=r, column=1, sticky="ew", pady=5, padx=(10, 0))
        entries[key] = ent

    fig = Figure(figsize=(7.4, 4.5), dpi=100)
    ax = fig.add_subplot(111)
    ax.set_title("Predicted S-parameter response")
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, which="both", alpha=0.25)
    canvas = FigureCanvasTkAgg(fig, master=right)
    canvas.get_tk_widget().pack(fill="both", expand=True)

    status = tk.StringVar(value="Model loaded. Enter fixture parameters and run prediction.")
    ttk.Label(main, textvariable=status, foreground="#1f5f8b", wraplength=1000).pack(anchor="w", pady=(10, 0))
    ttk.Label(main, text="주의: 합성 데이터 기반 PoC이며 HFSS/VNA 실측 검증 결과가 아닙니다.", foreground="#9a4d00").pack(anchor="w", pady=(4, 0))

    def get_params():
        vals = {k: float(entries[k].get()) for k in ["width_mm", "length_mm", "height_mm", "er", "copper_um", "tan_delta"]}
        fs = float(entries["f_start_mhz"].get()) * 1e6
        fe = float(entries["f_stop_mhz"].get()) * 1e6
        npnt = int(float(entries["n_points"].get()))
        if not (0.2 <= vals["width_mm"] <= 2.0): raise ValueError("Trace width must be 0.2–2.0 mm.")
        if not (5 <= vals["length_mm"] <= 60): raise ValueError("Line length must be 5–60 mm.")
        if not (0.1 <= vals["height_mm"] <= 1.6): raise ValueError("Substrate height must be 0.1–1.6 mm.")
        if not (2.2 <= vals["er"] <= 4.8): raise ValueError("Relative permittivity must be 2.2–4.8.")
        if not (18 <= vals["copper_um"] <= 70): raise ValueError("Copper thickness must be 18–70 um.")
        if not (0.001 <= vals["tan_delta"] <= 0.025): raise ValueError("Loss tangent must be 0.001–0.025.")
        if fs <= 0 or fe <= fs or fe > 3000e6: raise ValueError("Frequency range must be positive and stop > start (max 3000 MHz).")
        if not (21 <= npnt <= 501): raise ValueError("Frequency points must be 21–501.")
        return vals, fs, fe, npnt

    def do_predict():
        try:
            params, fs, fe, npnt = get_params()
            result = predict_fixture(model, params, fs, fe, npnt)
            result.to_csv(EVIDENCE_DIR / "gui_prediction_latest.csv", index=False)
            ax.clear()
            ax.semilogx(result["frequency_mhz"], result["s11_db"], label="S11 (dB)", linewidth=2)
            ax.semilogx(result["frequency_mhz"], result["s21_db"], label="S21 (dB)", linewidth=2)
            ax.set_title("MLP-predicted S-parameter response")
            ax.set_xlabel("Frequency (MHz)")
            ax.set_ylabel("Magnitude (dB)")
            ax.grid(True, which="both", alpha=0.25)
            ax.legend()
            fig.tight_layout()
            canvas.draw()
            save_prediction_plot(result, EVIDENCE_DIR / "gui_prediction_latest.png", "GUI prediction: S-parameters")
            status.set(f"Prediction complete. Mean |S11|={result['s11_magnitude'].mean():.4f}, mean |S21|={result['s21_magnitude'].mean():.4f}. CSV/PNG saved in evidence folder.")
        except Exception as exc:
            messagebox.showerror("Input / prediction error", str(exc))

    def do_candidates():
        try:
            params, fs, fe, npnt = get_params()
            comp = compare_width_candidates(model, params, f_start_hz=fs, f_stop_hz=fe, n_points=npnt)
            comp.to_csv(EVIDENCE_DIR / "gui_candidate_comparison.csv", index=False)
            best = comp.iloc[0]
            messagebox.showinfo("Candidate comparison", "Width candidates ranked by average |S11|:\n\n" + comp.to_string(index=False, float_format=lambda x: f"{x:.4f}") + f"\n\nTop candidate width: {best['width_mm']:.2f} mm\n(MLP prediction only; confirm with EM simulation/measurement.)")
            status.set("Candidate comparison saved: evidence/gui_candidate_comparison.csv")
        except Exception as exc:
            messagebox.showerror("Candidate comparison error", str(exc))

    btns = ttk.Frame(left)
    btns.grid(row=len(defaults), column=0, columnspan=2, sticky="ew", pady=(14, 0))
    ttk.Button(btns, text="Predict S-parameters", command=do_predict).pack(fill="x", pady=4)
    ttk.Button(btns, text="Compare width candidates", command=do_candidates).pack(fill="x", pady=4)
    ttk.Button(btns, text="Show model metrics", command=lambda: messagebox.showinfo("Model metrics", json.dumps(metrics, indent=2, ensure_ascii=False))).pack(fill="x", pady=4)
    do_predict()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Fixture AI Designer MVP")
    parser.add_argument("--demo", action="store_true", help="run a reproducible headless demo and save evidence")
    parser.add_argument("--retrain", action="store_true", help="regenerate synthetic data and retrain the MLP before launch")
    parser.add_argument("--train-only", action="store_true", help="train model and exit")
    args = parser.parse_args()
    if args.retrain or args.train_only:
        print("Generating synthetic data and training MLP ...")
        _, metrics, df = train_model()
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        print(f"Dataset saved: {DATASET_PATH} ({len(df)} rows)")
        if args.train_only:
            return
    if args.demo:
        run_demo()
    else:
        launch_gui()

if __name__ == "__main__":
    main()
