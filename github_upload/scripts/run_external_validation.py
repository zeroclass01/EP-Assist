from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(name, *args):
    command = [sys.executable, str(ROOT / "scripts" / name), *args]
    print("$", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--download", action="store_true"); parser.add_argument("--qc-count", default="100")
    args = parser.parse_args()
    if args.download: run("download_harvard_spep.py", "--extract")
    run("audit_harvard_spep.py")
    run("extract_harvard_curves.py", "--qc-count", args.qc_count)
    run("evaluate_external_spep.py")
    run("compare_curve_feature_distributions.py")


if __name__ == "__main__":
    main()
