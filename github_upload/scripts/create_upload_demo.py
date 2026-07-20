from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "examples" / "upload_demo"


def main(patient_count: int, seed: int) -> None:
    episodes = pd.read_csv(ROOT / "data" / "episodes.csv", low_memory=False)
    demo_cases = json.loads((ROOT / "config" / "demo_cases.json").read_text(encoding="utf-8"))
    episode_ids = [case["episode_id"] for case in demo_cases]
    indexed = episodes.set_index("episode_id", drop=False)
    missing = [episode_id for episode_id in episode_ids if episode_id not in indexed.index]
    if missing:
        raise RuntimeError(f"Demo episodes not found: {missing}")

    fixed_patient_ids = set(indexed.loc[episode_ids, "patient_id"].astype(str))
    all_patient_ids = episodes["patient_id"].drop_duplicates().astype(str).to_numpy()
    if patient_count < len(fixed_patient_ids):
        raise ValueError(f"patient_count must be at least {len(fixed_patient_ids)}")
    if patient_count > len(all_patient_ids):
        raise ValueError(f"patient_count exceeds available patients: {len(all_patient_ids)}")

    rng = np.random.default_rng(seed)
    remaining = np.array([pid for pid in all_patient_ids if pid not in fixed_patient_ids], dtype=object)
    sampled = rng.choice(remaining, patient_count - len(fixed_patient_ids), replace=False)
    selected_patient_ids = fixed_patient_ids | set(sampled.astype(str))
    selected_rows = np.flatnonzero(episodes["patient_id"].astype(str).isin(selected_patient_ids).to_numpy())
    selected = episodes.iloc[selected_rows].reset_index(drop=True)
    selected.to_csv(OUTPUT / "virtual_patients_demo.csv", index=False, encoding="utf-8-sig")

    source = np.load(ROOT / "data" / "curves.npz", allow_pickle=False)
    payload = {}
    for key in source.files:
        array = np.asarray(source[key])
        payload[key] = array if key == "x" else array[selected_rows]
    np.savez_compressed(OUTPUT / "virtual_curves_demo.npz", **payload)

    manifest = {
        "data_type": "synthetic upload demonstration data",
        "contains_real_patient_data": False,
        "seed": seed,
        "patients": int(selected["patient_id"].nunique()),
        "episodes": int(len(selected)),
        "includes_fixed_demo_cases": episode_ids,
        "curve_arrays": {key: list(np.asarray(payload[key]).shape) for key in payload},
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Wrote {manifest['patients']} patients and {manifest['episodes']} demo episodes to {OUTPUT}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the upload demonstration dataset.")
    parser.add_argument("--patients", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260720)
    return parser.parse_args()


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    args = parse_args()
    main(args.patients, args.seed)
