from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix,roc_auc_score,average_precision_score,f1_score
from common import DATA, RESULTS, json_dump

def binary_metrics(y,score):
    y=np.asarray(y,dtype=bool); score=np.asarray(score,dtype=float); pred=score>=.5
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[False,True]).ravel()
    out={"n":int(len(y)),"positives":int(y.sum()),"sensitivity":tp/max(tp+fn,1),"specificity":tn/max(tn+fp,1),"macro_f1":f1_score(y,pred,average="macro",zero_division=0)}
    if len(np.unique(y))==2: out.update(auroc=roc_auc_score(y,score),average_precision=average_precision_score(y,score))
    return out

def evaluated_subset(case_mask,control_mask):
    return np.asarray(case_mask|control_mask),np.asarray(case_mask)

def main():
    df=pd.read_csv(DATA/"episodes.csv",low_memory=False); test=df[df.split.eq("test")].reset_index(drop=True)
    pr=pd.read_csv(RESULTS/"baseline_predictions.csv"); rules=pd.read_csv(RESULTS/"rule_engine_results.csv"); rules=rules[rules.split.eq("test")].reset_index(drop=True)
    p=lambda col: pr[col].to_numpy() if col in pr else np.zeros(len(pr))
    dprob=p("Daratumumab_Interference_Probability"); endogenous=p("Endogenous_MProtein_Only")
    indeterminate=p("Daratumumab_Interference_Class__p__Indeterminate_Overlap")
    overflow=p("Urine_Proteinuria_Type__p__Overflow monoclonal light-chain proteinuria")
    exposed=test.Daratumumab_Exposure.eq("Y"); clones=test.Clone_Type.fillna("None")
    definitions={
      "daratumumab_only":(test.Daratumumab_Interference_Class.eq("Daratumumab_Only"),exposed&test.Daratumumab_Interference_Class.ne("Daratumumab_Only"),p("Daratumumab_Only")),
      "endogenous_IgG_kappa_only":(clones.eq("IgG-Kappa")&~exposed,clones.eq("None")&~exposed,endogenous),
      "daratumumab_IgG_kappa_overlap":(exposed&test.Daratumumab_MProtein_Overlap.isin(["PARTIAL","COMPLETE"]),exposed&test.Daratumumab_MProtein_Overlap.eq("NONE"),indeterminate),
      "daratumumab_non_IgG_kappa":(exposed&~clones.eq("IgG-Kappa"),exposed&clones.eq("IgG-Kappa"),dprob),
      "daratumumab_peak_lt_0_1":(exposed&test.Daratumumab_Peak_g_dL.between(.0001,.0999),exposed&~test.Daratumumab_Peak_g_dL.between(.0001,.0999),dprob),
      "daratumumab_peak_0_1_to_0_25":(exposed&test.Daratumumab_Peak_g_dL.between(.1,.25),exposed&~test.Daratumumab_Peak_g_dL.between(.1,.25),dprob),
      "overflow_light_chain":(test.Urine_Proteinuria_Type.eq("Overflow monoclonal light-chain proteinuria"),test.Urine_Proteinuria_Type.ne("Overflow monoclonal light-chain proteinuria"),overflow),
    }
    ai={}
    for name,(cases,controls,score) in definitions.items():
        use,y=evaluated_subset(cases,controls); ai[name]=binary_metrics(y[use],np.asarray(score)[use])
    rule_audit={}
    for col in ["Hypogammaglobulinemia_Flag","Spot_Urine_Protein_Increased","Urine_24h_Protein_Increased","Selective_Proteinuria_Flag"]:
        reference=test[col].fillna("NOT_TESTED").astype(str); valid=reference.ne("NOT_TESTED")
        rule_audit[col]={"n":int(valid.sum()),"agreement":float((rules.loc[valid,col].astype(str)==reference[valid]).mean()),"method":"deterministic_rule_engine"}
    report={"architecture":"leakage_safe_submission","ai_subgroups":ai,"rule_engine":rule_audit}
    json_dump(report,RESULTS/"stress_test_metrics.json"); print(pd.DataFrame(ai).T); print(pd.DataFrame(rule_audit).T)

if __name__=="__main__": main()
