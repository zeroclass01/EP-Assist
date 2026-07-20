from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS
from isub_generator import CHANNELS, POSITIVE_CHANNELS, gaussian, generate_validated_channels, make_component
from isub_quantification import largest_centered_subtraction_region, quantify_component_subtraction, validate_isub_pattern

SEED = 20260718
N_CASES = 20
OUTPUT = RESULTS / "isub_validation"


def make_elp(x, position, amplitude, rng):
    curve = (
        gaussian(x, .22, .045) * .85
        + gaussian(x, .39, .025) * .12
        + gaussian(x, .50, .035) * .16
        + gaussian(x, .61, .050) * .15
        + gaussian(x, .79, .120) * .12
        + gaussian(x, position, .012) * amplitude
    )
    return np.clip(curve + rng.normal(0, .0015, len(x)), 0, None).astype(np.float32)


def render_representative(x, curves, component, path):
    reference = curves[0].astype(float)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
    for index, (ax, channel) in enumerate(zip(axes.flat, CHANNELS)):
        if index == 0:
            ax.plot(x, reference, color="#172033", lw=1.8, label="ELP reference")
        else:
            treated = curves[index].astype(float)
            mask = largest_centered_subtraction_region(reference, treated, x, component, [component])
            ax.plot(x, treated, color="#d9534f", ls="--", lw=1.2, label=f"{channel} treated")
            ax.plot(x, reference, color="#172033", lw=1.5, label="ELP reference")
            if mask.any():
                ax.fill_between(x, treated, reference, where=mask, color="#f3a19d", alpha=.4, label="Subtracted peak")
        ax.set_title(channel, loc="left", fontweight="bold")
        ax.grid(alpha=.12); ax.legend(fontsize=7, frameon=False)
    fig.suptitle("IgM-Kappa synthetic ISUB specificity validation", fontweight="bold")
    fig.tight_layout(); fig.savefig(path, dpi=180, bbox_inches="tight"); plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED); x = np.linspace(0, 1, 300, dtype=np.float32)
    rows = []; representative = None
    expected = POSITIVE_CHANNELS["IgM-Kappa"]
    for case_index in range(N_CASES):
        position = float(rng.uniform(.72, .88)); amplitude = float(rng.uniform(.28, .55))
        elp = make_elp(x, position, amplitude, rng)
        component = [make_component("IgM-Kappa",position,.012,amplitude)]
        curves, validation = generate_validated_channels(elp, x, component, rng, incomplete_probability=.25)
        if curves is None: raise AssertionError(validation["issues"])
        if representative is None: representative = curves.copy()
        fractions = {}
        visible = set()
        for channel_index, channel in enumerate(CHANNELS[1:], start=1):
            result = quantify_component_subtraction(curves[0], curves[channel_index], x, component[0], component)
            if not result["evaluable"] or not result["valid"]: raise AssertionError(result["reason"])
            fraction = result["fraction"]
            fractions[channel] = fraction
            assert 0 <= result["percent"] <= 100
            if fraction >= .05: visible.add(channel)
        positive_ok = all(.05 <= fractions[channel] <= 1 for channel in expected)
        negative_ok = all(fractions[channel] < .05 for channel in set(CHANNELS[1:]) - expected)
        rows.append({
            "case": case_index + 1, "clone_type": "IgM-Kappa", "peak_position": position,
            "peak_amplitude": amplitude,
            **{f"{channel}_subtraction_fraction": fractions[channel] for channel in CHANNELS[1:]},
            "detected_positive_channels": "+".join(sorted(visible)),
            "positive_channels_ok": positive_ok, "negative_channels_ok": negative_ok,
            "exact_mapping_ok": visible == expected,
        })
    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT / "igm_kappa_20_case_metrics.csv", index=False)
    render_representative(x, representative, make_component("IgM-Kappa", float(results.iloc[0].peak_position), .012, float(results.iloc[0].get("peak_amplitude", .40))), OUTPUT / "igm_kappa_representative.png")
    summary = {
        "seed": SEED, "cases": N_CASES, "clone_type": "IgM-Kappa",
        "expected_positive_channels": sorted(expected),
        "all_positive_channels_pass": bool(results.positive_channels_ok.all()),
        "all_negative_channels_pass": bool(results.negative_channels_ok.all()),
        "all_exact_mapping_pass": bool(results.exact_mapping_ok.all()),
        "max_negative_subtraction_fraction": float(results[[f"{c}_subtraction_fraction" for c in ["IgG", "IgA", "Lambda"]]].max().max()),
        "min_positive_subtraction_fraction": float(results[["IgM_subtraction_fraction", "Kappa_subtraction_fraction"]].min().min()),
        "max_positive_subtraction_fraction": float(results[["IgM_subtraction_fraction", "Kappa_subtraction_fraction"]].max().max()),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if not all([summary["all_positive_channels_pass"], summary["all_negative_channels_pass"], summary["all_exact_mapping_pass"]]):
        raise SystemExit(f"ISUB specificity validation failed: {summary}")
    print(summary)


if __name__ == "__main__":
    main()
