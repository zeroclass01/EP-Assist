from __future__ import annotations

import argparse
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter1d, median_filter

from harvard_spep_common import CANONICAL_DIRS, EXT, OUT, RAW, ensure_external_dirs, patient_id, sample_key


def extract_curve(path):
    rgba = np.asarray(Image.open(path).convert("RGBA"))
    rgb = rgba[..., :3].astype(np.int16)
    h, w = rgb.shape[:2]
    # The source densitograms use a salmon fill. Color segmentation removes axes,
    # text, legends and grey hand-drawn delimiters without OCR-dependent heuristics.
    red = (rgb[..., 0] > 180) & (rgb[..., 0] >= rgb[..., 1] + 25) & (rgb[..., 0] >= rgb[..., 2] + 20)
    col_count = red.sum(axis=0)
    valid_cols = np.flatnonzero(col_count >= max(2, int(h * .004)))
    flags = []
    if w < 180 or h < 120:
        flags.append("low_resolution")
    if valid_cols.size < max(80, int(w * .30)):
        return None, {"quality": "failed", "flags": "curve_extraction_failed", "score": 0.0}
    # Keep the longest broad horizontal support and tolerate tiny holes.
    left, right = int(valid_cols[0]), int(valid_cols[-1])
    xs = np.arange(left, right + 1)
    top = np.full(len(xs), np.nan)
    bottom = np.full(len(xs), np.nan)
    for j, x in enumerate(xs):
        ys = np.flatnonzero(red[:, x])
        if ys.size:
            top[j], bottom[j] = ys.min(), ys.max()
    observed = np.isfinite(top)
    coverage = float(observed.mean())
    if coverage < .82:
        flags.append("incomplete_graph_crop")
    if observed.sum() < 30:
        return None, {"quality": "failed", "flags": "curve_extraction_failed", "score": 0.0}
    top = np.interp(np.arange(len(top)), np.flatnonzero(observed), top[observed])
    bottom = np.interp(np.arange(len(bottom)), np.flatnonzero(observed), bottom[observed])
    baseline = float(np.nanpercentile(bottom, 90))
    signal = np.clip(baseline - median_filter(top, size=3), 0, None)
    signal = gaussian_filter1d(signal, sigma=max(.45, len(signal) / 900))
    if signal.max() <= 2 or np.trapz(signal) <= 0:
        return None, {"quality": "failed", "flags": "curve_extraction_failed", "score": 0.0}
    # Residual narrow vertical spikes indicate a delimiter mistakenly retained.
    jumps = np.abs(np.diff(signal, n=2))
    delim_score = float(np.percentile(jumps, 99.5) / max(signal.max(), 1))
    if delim_score > .34:
        flags.append("possible_residual_delimitation")
    edge_signal = float(max(signal[:3].max(), signal[-3:].max()) / signal.max())
    if edge_signal > .35:
        flags.append("possible_incomplete_crop")
    xold = np.linspace(0, 1, len(signal))
    curve = np.interp(np.linspace(0, 1, 300), xold, signal)
    curve = np.clip(curve, 0, None)
    area = float(np.trapz(curve, np.linspace(0, 1, 300)))
    curve /= max(area, 1e-9)
    score = float(np.clip(.55 * coverage + .25 * min(w / 700, 1) + .20 * (1 - min(delim_score / .34, 1)), 0, 1))
    quality = "high" if score >= .78 and not flags else "low"
    return curve.astype(np.float32), {
        "quality": quality, "flags": ";".join(flags), "score": score,
        "width": w, "height": h, "crop_left": left, "crop_right": right,
        "coverage": coverage, "delimitation_score": delim_score,
    }


def save_qc(path, curve, info, output):
    image = np.asarray(Image.open(path).convert("RGB"))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].imshow(image); axes[0].set_title(f"Original: {path.parent.name}/{path.name}", fontsize=8); axes[0].axis("off")
    axes[1].plot(np.linspace(0, 1, 300), curve, color="#244d9b", lw=1.5)
    axes[1].fill_between(np.linspace(0, 1, 300), curve, color="#8eb7e8", alpha=.35)
    axes[1].set(title=f"Extracted · {info['quality']} · score {info['score']:.2f}", xlabel="Normalized migration", ylabel="Area-normalized signal")
    axes[1].grid(alpha=.15); fig.tight_layout(); fig.savefig(output, dpi=140, bbox_inches="tight"); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--qc-count", type=int, default=100); args = parser.parse_args()
    ensure_external_dirs()
    paths = []
    for directory, label in CANONICAL_DIRS.items():
        for path in sorted((RAW / directory).glob("*.png")):
            if path.stem.lower().endswith("_ca"):
                paths.append((path, label))
    curves, rows = [], []
    for path, label in paths:
        curve, info = extract_curve(path)
        ok = curve is not None
        rows.append({"curve_index": len(curves) if ok else -1, "sample_key": sample_key(path), "patient_id": patient_id(path),
                     "label": label, "source_class_dir": path.parent.name, "image_path": str(path.relative_to(EXT)),
                     "extraction_success": ok, **info})
        if ok: curves.append(curve)
    metadata = pd.DataFrame(rows)
    success = metadata.extraction_success.to_numpy()
    np.savez_compressed(EXT / "curves_300pt.npz", curves=np.stack(curves), x=np.linspace(0, 1, 300, dtype=np.float32))
    metadata.to_csv(EXT / "metadata.csv", index=False)
    metadata.to_csv(OUT / "extraction_qc.csv", index=False)

    qc = metadata[metadata.extraction_success].copy()
    n = min(args.qc_count, len(qc))
    sampled = qc.sample(n=n, random_state=20260715)
    for _, row in sampled.iterrows():
        curve = curves[int(row.curve_index)]
        save_qc(EXT / row.image_path, curve, row, OUT / "qc_examples" / f"{row.label}_{row.sample_key}.png")
    print(metadata.groupby(["label", "extraction_success", "quality"]).size().to_string())
    print(f"saved {len(curves)} curves and {n} QC overlays")


if __name__ == "__main__":
    main()
