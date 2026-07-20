from __future__ import annotations

import argparse, subprocess, sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def run(script,*args,optional=False):
    cmd=[sys.executable,str(ROOT/"scripts"/script),*map(str,args)]; print("\n$"," ".join(cmd),flush=True)
    result=subprocess.run(cmd,cwd=ROOT)
    if result.returncode and not optional: raise SystemExit(result.returncode)
    return result.returncode==0

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--patients",type=int,default=5000); p.add_argument("--min-episodes",type=int,default=15000); p.add_argument("--strength",choices=["low","medium","high"],default="medium"); p.add_argument("--epochs",type=int,default=4); p.add_argument("--allow-missing-torch",action="store_true"); a=p.parse_args()
    run("generate_data.py","--patients",a.patients,"--min-episodes",a.min_episodes,"--strength",a.strength)
    run("validate_data.py"); run("rebuild_isub_components.py"); run("augment_urine_isub.py"); run("validate_isub_specificity.py"); run("validate_isub_dataset.py"); run("generate_isub_examples.py"); run("rule_engine.py"); run("train_baseline.py"); run("audit_feature_leakage.py")
    cnn_ok=run("train_cnn.py","--epochs",a.epochs,optional=a.allow_missing_torch)
    run("stress_test.py")
    if not cnn_ok: print("CNN skipped because an approved local PyTorch installation was unavailable.")
