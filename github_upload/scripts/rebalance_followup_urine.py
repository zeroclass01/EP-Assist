from __future__ import annotations

import numpy as np
import pandas as pd

from common import DATA, RESULTS, json_dump

SEED = 20260717
INITIAL_24H_RATE = 0.20
FOLLOWUP_24H_RATE = 0.80


def main():
    rng = np.random.default_rng(SEED)
    frame = pd.read_csv(DATA / "episodes.csv", low_memory=False)
    initial = frame.episode_index.eq(0).to_numpy()
    probabilities = np.where(initial, INITIAL_24H_RATE, FOLLOWUP_24H_RATE)
    use_24h = rng.random(len(frame)) < probabilities
    non24 = ~use_24h

    specimen = np.full(len(frame), "24H", dtype=object)
    specimen[non24] = rng.choice(["SPOT", "RANDOM"], size=int(non24.sum()), p=[.65, .35])
    frame["Urine_Specimen_Type"] = specimen

    volume = pd.to_numeric(frame.Urine_Volume_mL, errors="coerce").to_numpy(float)
    volume[use_24h & ~np.isfinite(volume)] = np.clip(rng.normal(1700, 600, int((use_24h & ~np.isfinite(volume)).sum())), 350, 4200)
    volume[non24] = np.nan
    frame["Urine_Volume_mL"] = volume

    duration = pd.to_numeric(frame.Collection_Duration_hours, errors="coerce").to_numpy(float)
    duration[use_24h & ~np.isfinite(duration)] = np.clip(rng.normal(24, 2.8, int((use_24h & ~np.isfinite(duration)).sum())), 12, 32)
    duration[non24] = np.nan
    frame["Collection_Duration_hours"] = duration
    frame["Urine_Collection_Complete"] = np.where(use_24h, rng.random(len(frame)) > .12, np.nan)

    spot = pd.to_numeric(frame.Spot_Urine_Protein_mg_dL, errors="coerce").to_numpy(float)
    urine24 = pd.to_numeric(frame.Urine_24h_Protein_mg_day, errors="coerce").to_numpy(float)
    fill_24h = use_24h & ~np.isfinite(urine24)
    urine24[fill_24h] = np.clip(spot[fill_24h] * volume[fill_24h] / 100 * rng.lognormal(0, .18, int(fill_24h.sum())), 20, 12000)
    urine24[non24] = np.nan
    spot[use_24h] = np.nan
    frame["Spot_Urine_Protein_mg_dL"] = spot
    frame["Urine_24h_Protein_mg_day"] = urine24
    frame["24_hour_urine_protein"] = urine24
    frame.loc[use_24h, "urine_protein_creatinine_ratio"] = np.nan

    frame["Spot_Urine_Protein_Increased"] = np.where(np.isnan(spot), "NOT_TESTED", np.where(spot >= 30, "Y", "N"))
    frame["Urine_24h_Protein_Increased"] = np.where(np.isnan(urine24), "NOT_TESTED", np.where(urine24 >= 150, "Y", "N"))
    frame["Urine_Protein_Increased"] = np.where(
        frame.Spot_Urine_Protein_Increased.eq("Y") | frame.Urine_24h_Protein_Increased.eq("Y"), "Y", "N"
    )
    frame.to_csv(DATA / "episodes.csv", index=False)

    audit = {
        "seed": SEED,
        "episodes": len(frame),
        "initial_episodes": int(initial.sum()),
        "followup_episodes": int((~initial).sum()),
        "initial_24h_rate": float(use_24h[initial].mean()),
        "followup_24h_rate": float(use_24h[~initial].mean()),
        "initial_single_urine_rate": float(non24[initial].mean()),
        "followup_single_urine_rate": float(non24[~initial].mean()),
        "simultaneous_spot_and_24h_values": int((np.isfinite(spot) & np.isfinite(urine24)).sum()),
    }
    json_dump(audit, RESULTS / "followup_urine_specimen_audit.json")
    print(audit)


if __name__ == "__main__":
    main()
