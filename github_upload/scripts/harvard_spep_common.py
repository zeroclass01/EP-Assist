from __future__ import annotations

from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
EXT = ROOT / "external_data" / "harvard_spep"
RAW = EXT / "raw"
OUT = ROOT / "results" / "external_validation"

CANONICAL_DIRS = {
    "SPEP_APR": "ACUTE_INFLAMMATION",
    "SPEP_Hypoprot": "HYPOPROTEINEMIC",
    "SPEP_MG": "MONOCLONAL",
    "SPEP_NS": "NEPHROTIC",
    "SPEP_PG": "POLYCLONAL",
    "SPEP_WNL": "NORMAL",
}

DISPLAY_LABELS = {
    "ACUTE_INFLAMMATION": "acute-phase protein",
    "HYPOPROTEINEMIC": "hypoproteinemia",
    "MONOCLONAL": "monoclonal gammopathy",
    "NEPHROTIC": "nephrotic syndrome",
    "POLYCLONAL": "polyclonal gammopathy",
    "NORMAL": "normal",
}


def is_densitogram(path: Path) -> bool:
    return bool(re.search(r"_ca$", path.stem, flags=re.IGNORECASE))


def sample_key(path: Path) -> str:
    return re.sub(r"_ca$", "", path.stem, flags=re.IGNORECASE)


def patient_id(path: Path) -> str:
    return sample_key(path).split("_")[0]


def ensure_external_dirs() -> None:
    EXT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "qc_examples").mkdir(parents=True, exist_ok=True)
