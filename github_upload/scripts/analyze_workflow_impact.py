from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
from common import DATA,RESULTS,ROOT

CONFIG=ROOT/"config"/"workflow_assumptions.json"

def decision_count(scope,n,true_required,pred_required):
    if scope=="all_cases": return n
    if scope=="true_required": return int(true_required.sum())
    if scope=="predicted_required": return int(pred_required.sum())
    if scope=="none": return 0
    raise ValueError(f"Unsupported ISUB decision scope: {scope}")

def fmt_hours(minutes): return f"{minutes/60:,.2f} h"
def fmt_count(value): return f"{value:,.2f}" if value%1 else f"{int(value):,}"

def main():
    cfg=json.loads(CONFIG.read_text(encoding="utf-8")); df=pd.read_csv(DATA/"episodes.csv",low_memory=False); test=df[df.split.eq("test")].reset_index(drop=True); n=len(test)
    low=set(cfg["low_risk_priority_classes"]); high=set(cfg["high_risk_priority_classes"]); rows=[]; exact={}
    for model,relative in cfg["models"].items():
        pred=pd.read_csv(ROOT/relative).set_index("episode_id").loc[test.episode_id].reset_index()
        pred_priority=pred["Review_Priority__pred"].astype(str); pred_isub=pred["ISUB_Required__pred"].eq("Y")
        true_priority=test.Review_Priority.astype(str); true_isub=test.ISUB_Required.eq("Y")
        low_count=int(pred_priority.isin(low).sum()); high_count=int(pred_priority.isin(high).sum())
        unknown=n-low_count-high_count
        if unknown: raise ValueError(f"{model}: {unknown} predictions are outside configured priority classes")
        manual_decisions=decision_count(cfg["manual_isub_decision_scope"],n,true_isub,pred_isub)
        auto_decisions=decision_count(cfg["automated_isub_decision_scope"],n,true_isub,pred_isub)
        manual_minutes=n*cfg["manual_spep_review_minutes"]+manual_decisions*cfg["isub_decision_minutes"]
        auto_minutes=low_count*cfg["automated_low_risk_review_minutes"]+high_count*cfg["automated_high_risk_review_minutes"]+auto_decisions*cfg["isub_decision_minutes"]
        saved=manual_minutes-auto_minutes
        tn=int((~true_isub&~pred_isub).sum()); fp=int((~true_isub&pred_isub).sum()); fn=int((true_isub&~pred_isub).sum()); tp=int((true_isub&pred_isub).sum())
        high_missed=int((true_priority.isin(high)&pred_priority.isin(low)).sum())
        metrics={"manual_minutes":manual_minutes,"automated_minutes":auto_minutes,"saved_minutes":saved,"saved_rate":saved/manual_minutes,
                 "predicted_low_risk":low_count,"predicted_high_risk":high_count,"unnecessary_isub_avoided":tn,
                 "unnecessary_isub_ordered":fp,"required_isub_missed":fn,"required_isub_detected":tp,"high_priority_missed":high_missed}
        exact[model]=metrics
        for horizon,cases in [("test_set",n)]+[(f"daily_{v}",v) for v in cfg["daily_volumes"]]:
            scale=cases/n
            rows.append({"model":model,"horizon":horizon,"cases":cases,
                "manual_review_minutes":manual_minutes*scale,"automated_review_minutes":auto_minutes*scale,
                "saved_minutes":saved*scale,"saved_hours":saved*scale/60,"saved_rate":saved/manual_minutes,
                "predicted_low_risk_cases":low_count*scale,"predicted_high_risk_cases":high_count*scale,
                "unnecessary_isub_avoided":tn*scale,"unnecessary_isub_ordered":fp*scale,
                "required_isub_missed":fn*scale,"high_priority_missed":high_missed*scale})
    out=pd.DataFrame(rows); out.to_csv(RESULTS/"workflow_impact.csv",index=False)
    primary=cfg["primary_model"]; m=exact[primary]
    lines=["# Laboratory workflow impact", "", "## Scope and assumptions", "",
      f"동일 patient-level test split의 {n:,} synthetic episodes를 사용했다. Primary operational candidate는 `{primary}`이며 CNN은 비교 시나리오로 함께 계산했다. 실제 환자 자료 또는 실제 검사실 처리시간 자료는 사용하지 않았다.", "",
      "| Config item | Value |", "|---|---:|",
      f"| Manual SPEP review | {cfg['manual_spep_review_minutes']:.2f} min/case |",
      f"| Automated low-risk review | {cfg['automated_low_risk_review_minutes']:.2f} min/case |",
      f"| Automated high-risk review | {cfg['automated_high_risk_review_minutes']:.2f} min/case |",
      f"| ISUB decision | {cfg['isub_decision_minutes']:.2f} min/case |",
      f"| Manual ISUB decision scope | `{cfg['manual_isub_decision_scope']}` |",
      f"| Automated ISUB decision scope | `{cfg['automated_isub_decision_scope']}` |", "",
      "Manual workflow는 모든 case에 SPEP 2분과 ISUB 의사결정 1분을 적용한다. 자동화 workflow는 예측 ROUTINE에 30초, 예측 HIGH/STAT에 3분을 적용하고 ISUB-required 예측에만 1분을 추가한다. 이 정의는 `config/workflow_assumptions.json`에서 변경할 수 있다.", "",
      "## Test-set total impact", "",
      "| Model | Manual total | Automated total | Time saved | Reduction | Low/high predicted |", "|---|---:|---:|---:|---:|---:|"]
    for model,x in exact.items():
        lines.append(f"| {model} | {fmt_hours(x['manual_minutes'])} | {fmt_hours(x['automated_minutes'])} | {fmt_hours(x['saved_minutes'])} | {x['saved_rate']:.2%} | {x['predicted_low_risk']:,} / {x['predicted_high_risk']:,} |")
    lines += ["", f"Primary baseline은 test set에서 {fmt_hours(m['manual_minutes'])}의 예상 수기 workflow를 {fmt_hours(m['automated_minutes'])}로 줄여 {fmt_hours(m['saved_minutes'])}, {m['saved_rate']:.2%}를 절감한다.", "",
      "## Daily volume projections", "", "| Model | Cases/day | Manual time | Automated time | Saved time/day | Reduction |", "|---|---:|---:|---:|---:|---:|"]
    for _,r in out[out.horizon.str.startswith("daily_")].iterrows():
        lines.append(f"| {r.model} | {int(r.cases)} | {r.manual_review_minutes/60:.2f} h | {r.automated_review_minutes/60:.2f} h | {r.saved_hours:.2f} h | {r.saved_rate:.2%} |")
    lines += ["", "## ISUB utilization and priority safety", "",
      "`Unnecessary ISUB avoided`는 reflex-all ISUB comparator에서 true ISUB=N이며 model도 N으로 예측한 true negative다. 필요한 ISUB를 놓친 false negative는 시간 절감으로 인정하지 않고 별도 위해 지표로 표시한다.", "",
      "| Model | Avoidable unnecessary ISUB | Unnecessary ISUB still ordered | Required ISUB missed | Required ISUB detected | High-priority missed |", "|---|---:|---:|---:|---:|---:|"]
    for model,x in exact.items():
        lines.append(f"| {model} | {x['unnecessary_isub_avoided']:,} | {x['unnecessary_isub_ordered']:,} | {x['required_isub_missed']:,} | {x['required_isub_detected']:,} | {x['high_priority_missed']:,} |")
    lines += ["", "### Primary baseline projections", "", "| Cases/day | Unnecessary ISUB avoided | Required ISUB missed | High-priority missed |", "|---:|---:|---:|---:|"]
    for _,r in out[(out.model==primary)&out.horizon.str.startswith("daily_")].iterrows():
        lines.append(f"| {int(r.cases)} | {r.unnecessary_isub_avoided:.2f} | {r.required_isub_missed:.2f} | {r.high_priority_missed:.2f} |")
    lines += ["", "## Interpretation", "",
      "- Baseline의 시간 절감은 moderate하지만 high-priority miss와 required-ISUB miss가 남아 있다. 특히 필요한 ISUB를 놓쳐 줄어든 의사결정 시간은 안전한 효율 향상으로 해석하면 안 된다.",
      "- CNN은 ROUTINE/N 예측이 많아 계산상 절감률이 더 높지만, high-priority와 required ISUB 누락이 크게 증가한다. 이는 생산성 향상이 아니라 under-triage에 의한 위험한 시간 단축이다.",
      "- 운영 적용 전에는 review/ISUB threshold를 sensitivity 우선으로 재설정하고, high-risk false negative에 hard safety rule을 적용한 뒤 workflow impact를 다시 계산해야 한다.",
      "- `Unnecessary ISUB avoided`는 실제 현행 주문률 자료가 없는 상태에서 reflex-all comparator를 사용한 최대 잠재치다. 실제 감소 건수로 주장할 수 없다.", "",
      "## Conclusion", "",
      f"기본 가정에서 primary baseline은 {n:,}건당 {fmt_hours(m['saved_minutes'])} ({m['saved_rate']:.2%})를 절감할 잠재력이 있다. 그러나 high-priority {m['high_priority_missed']:,}건과 required ISUB {m['required_isub_missed']:,}건을 놓치므로 현재 threshold 그대로는 안전한 자동화 workflow로 간주할 수 없다. 시간 절감과 안전성 지표를 반드시 함께 최적화해야 한다."]
    (RESULTS/"workflow_impact.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(out.to_string(index=False))

if __name__=="__main__": main()
