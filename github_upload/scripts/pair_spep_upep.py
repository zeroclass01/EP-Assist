from __future__ import annotations

import numpy as np
import pandas as pd

from common import DATA, RESULTS, json_dump

SEED = 20260716
TARGET_RATE = 0.95


def gaussian(x, mu, sigma, amplitude):
    return amplitude * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def main():
    rng = np.random.default_rng(SEED)
    frame = pd.read_csv(DATA / "episodes.csv", low_memory=False)
    old = np.load(DATA / "curves.npz")
    x = old["x"].astype(np.float32)
    upep = old["upep"].astype(np.float32)
    present = ~np.isnan(upep).all(axis=1)
    target_count = int(round(len(frame) * TARGET_RATE))
    needed = max(0, target_count - int(present.sum()))
    missing_indices = np.flatnonzero(~present)
    selected = rng.choice(missing_indices, size=min(needed, len(missing_indices)), replace=False)

    for index in selected:
        row = frame.iloc[index]
        fractions = np.array([
            row["Urine_Albumin_Percent"], row["Urine_Alpha1_Percent"],
            row["Urine_Alpha2_Percent"], row["Urine_Beta_Percent"],
            row["Urine_Gamma_Percent"],
        ], dtype=float) / 100.0
        curve = (
            gaussian(x, .24, .055, fractions[0]) +
            gaussian(x, .39, .035, fractions[1]) +
            gaussian(x, .50, .045, fractions[2]) +
            gaussian(x, .62, .050, fractions[3]) +
            gaussian(x, .80, .100, fractions[4])
        )
        if row["Urine_Proteinuria_Type"] == "Overflow monoclonal light-chain proteinuria":
            position = row.get("Endogenous_M_Protein_Position", np.nan)
            if not np.isfinite(position):
                position = rng.uniform(.61, .84)
            curve += gaussian(x, float(position), .012, rng.uniform(.15, .45))
        curve = np.clip(curve * rng.lognormal(0, .35) + rng.normal(0, .004, len(x)), 0, None)
        upep[index] = curve.astype(np.float32)

    present = ~np.isnan(upep).all(axis=1)
    frame["UPEP_Performed"] = np.where(present, "Y", "N")
    frame.to_csv(DATA / "episodes.csv", index=False)

    arrays = {key: old[key] for key in old.files}
    arrays["upep"] = upep.astype(np.float16)
    temporary = DATA / "curves_paired.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(DATA / "curves.npz")

    audit = {
        "seed": SEED,
        "episodes": len(frame),
        "target_pair_rate": TARGET_RATE,
        "upep_before": int(present.sum() - len(selected)),
        "upep_added": int(len(selected)),
        "upep_after": int(present.sum()),
        "upep_missing_after": int((~present).sum()),
        "spep_upep_pair_rate": float(present.mean()),
        "flag_array_mismatch": int((frame.UPEP_Performed.eq("Y").to_numpy() != present).sum()),
    }
    json_dump(audit, RESULTS / "spep_upep_pairing_audit.json")
    print(audit)


if __name__ == "__main__":
    main()
