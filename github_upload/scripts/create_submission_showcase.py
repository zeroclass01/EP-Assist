from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def ordered_subset(frame: pd.DataFrame, episode_ids: pd.Series) -> pd.DataFrame:
    indexed = frame.set_index("episode_id", drop=False)
    missing = episode_ids[~episode_ids.isin(indexed.index)]
    if len(missing):
        raise RuntimeError(f"Missing episode IDs: {missing.head(5).tolist()}")
    return indexed.loc[episode_ids].reset_index(drop=True)


def build(output_root: Path, patient_count: int, seed: int) -> None:
    episodes = pd.read_csv(ROOT / "data" / "episodes.csv", low_memory=False)
    patient_ids = episodes["patient_id"].drop_duplicates().to_numpy()
    if patient_count > len(patient_ids):
        raise ValueError(f"patient_count={patient_count} exceeds available patients={len(patient_ids)}")

    demo_cases = json.loads((ROOT / "config" / "demo_cases.json").read_text(encoding="utf-8"))
    demo_episode_ids = {case["episode_id"] for case in demo_cases}
    demo_patient_ids = set(
        episodes.loc[episodes["episode_id"].isin(demo_episode_ids), "patient_id"].astype(str)
    )

    rng = np.random.default_rng(seed)
    remaining = np.array([pid for pid in patient_ids if str(pid) not in demo_patient_ids], dtype=object)
    chosen_remaining = rng.choice(
        remaining,
        size=patient_count - len(demo_patient_ids),
        replace=False,
    )
    chosen_patients = demo_patient_ids | {str(pid) for pid in chosen_remaining}

    row_mask = episodes["patient_id"].astype(str).isin(chosen_patients)
    rows = np.flatnonzero(row_mask.to_numpy())
    selected = episodes.iloc[rows].reset_index(drop=True)
    if selected["patient_id"].nunique() != patient_count:
        raise AssertionError("Patient-level subset size mismatch")

    data_dir = output_root / "data"
    results_dir = output_root / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(data_dir / "episodes.csv", index=False, encoding="utf-8-sig")

    source_curves = np.load(ROOT / "data" / "curves.npz", allow_pickle=False)
    curve_payload: dict[str, np.ndarray] = {}
    for key in source_curves.files:
        array = np.asarray(source_curves[key])
        curve_payload[key] = array if key == "x" else array[rows]
    np.savez_compressed(data_dir / "curves.npz", **curve_payload)

    episode_ids = selected["episode_id"]
    for filename in ("rule_engine_results.csv", "baseline_predictions_all.csv"):
        source = pd.read_csv(ROOT / "results" / filename, low_memory=False)
        ordered_subset(source, episode_ids).to_csv(
            results_dir / filename,
            index=False,
            encoding="utf-8-sig",
        )

    manifest = {
        "data_type": "synthetic demonstration data",
        "contains_real_patient_data": False,
        "seed": seed,
        "patients": int(selected["patient_id"].nunique()),
        "episodes": int(len(selected)),
        "columns": int(selected.shape[1]),
        "curve_arrays": {key: list(np.asarray(curve_payload[key]).shape) for key in curve_payload},
        "ep_state_counts": selected["EP_State"].value_counts(dropna=False).to_dict(),
        "split_counts": selected["split"].value_counts(dropna=False).to_dict(),
        "includes_fixed_demo_cases": sorted(demo_episode_ids),
    }
    (data_dir / "showcase_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Wrote {manifest['patients']:,} patients and {manifest['episodes']:,} episodes "
        f"to {output_root}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create the patient-level submission showcase subset.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "submission" / "github_upload",
    )
    parser.add_argument("--patients", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20260720)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build(args.output_root.resolve(), args.patients, args.seed)
