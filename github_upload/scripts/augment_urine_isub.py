from __future__ import annotations

import numpy as np
import pandas as pd
from common import DATA,RESULTS,json_dump
from isub_generator import generate_validated_channels_from_row

SEED=20260715

def visible_subtraction_scores(array,x,valid,channel_index):
    scores=np.zeros(len(array),dtype=np.float32)
    if not valid.any(): return scores
    reference=array[valid,0].astype(np.float32); treated=array[valid,channel_index].astype(np.float32)
    difference=np.maximum(reference-treated,0)
    absolute=np.max(reference,axis=1,keepdims=True)*.005
    mask=difference>np.maximum(absolute,.02*np.maximum(reference,0))
    denominator=np.maximum(np.trapezoid(np.maximum(reference,0),x,axis=1),1e-8)
    scores[valid]=np.trapezoid(np.where(mask,difference,0),x,axis=1)/denominator
    return scores

def main():
    rng=np.random.default_rng(SEED); df=pd.read_csv(DATA/"episodes.csv",low_memory=False); old=np.load(DATA/"curves.npz")
    x=old["x"].astype(np.float32); spep=old["spep"]; upep=old["upep"]
    n=len(df); urine=np.full((n,6,300),np.nan,np.float16); urine24=np.full((n,6,300),np.nan,np.float16)
    serum=np.full((n,6,300),np.nan,np.float16)
    upep_done=df.UPEP_Performed.eq("Y").to_numpy(); specimen=df.Urine_Specimen_Type.astype(str)
    indication=df.ISUB_Required.eq("Y")|df.Urine_Proteinuria_Type.eq("Overflow monoclonal light-chain proteinuria")|df.Serum_Urine_Discordance.eq("Y")
    spot_candidate=upep_done&specimen.isin(["SPOT","RANDOM"]).to_numpy(); h24_candidate=upep_done&specimen.eq("24H").to_numpy()
    spot_prob=np.where(indication,.32,.08); h24_prob=np.where(indication,.36,.10)
    spot_mask=spot_candidate&(rng.random(n)<spot_prob); h24_mask=h24_candidate&(rng.random(n)<h24_prob)
    serum_mask=df.ISUB_Performed.eq("Y").to_numpy(); invalid_records=[]
    def regenerate(target,source_curve,indices,test_type):
        valid=np.zeros(n,dtype=bool); issues=np.full(n,"",dtype=object)
        for i in np.flatnonzero(indices):
            generated,validation=generate_validated_channels_from_row(source_curve[i],df.iloc[i],x,rng)
            if generated is None:
                issue_text=";".join(validation["issues"] if validation else ["generation_failed"]); issues[i]=issue_text
                invalid_records.append({"episode_id":df.iloc[i].episode_id,"test_type":test_type,"classification":validation["classification"] if validation else "Invalid synthetic ISUB pattern","issues":issue_text})
            else: target[i]=generated; valid[i]=True
        return valid,issues
    serum_valid,serum_issues=regenerate(serum,spep,serum_mask,"Serum ISUB")
    spot_valid,spot_issues=regenerate(urine,upep,spot_mask,"Spot Urine ISUB")
    h24_valid,h24_issues=regenerate(urine24,upep,h24_mask,"24-Hour Urine ISUB")
    df["Serum_ISUB_Performed"]=df.ISUB_Performed
    df["Urine_ISUB_Performed"]=np.where(spot_mask,"Y","N")
    df["Urine_24h_ISUB_Performed"]=np.where(h24_mask,"Y","N")
    for prefix,performed,valid,issues in [("Serum",serum_mask,serum_valid,serum_issues),("Urine",spot_mask,spot_valid,spot_issues),("Urine_24h",h24_mask,h24_valid,h24_issues)]:
        df[f"{prefix}_ISUB_Pattern_Valid"]=np.where(~performed,"NOT_TESTED",np.where(valid,"Y","N"))
        df[f"{prefix}_ISUB_Invalid_Reason"]=issues
    df.to_csv(DATA/"episodes.csv",index=False)
    temp=DATA/"curves_augmented.npz"
    arrays={key:old[key] for key in old.files}
    arrays.update(spep=spep,upep=upep,isub=serum,serum_isub=serum,urine_isub=urine,urine_24h_isub=urine24,x=x)
    np.savez_compressed(temp,**arrays)
    temp.replace(DATA/"curves.npz")
    audit={"seed":SEED,"episodes":n,"upep_present":int(upep_done.sum()),"upep_absent":int((~upep_done).sum()),
      "serum_isub_present":int(df.Serum_ISUB_Performed.eq("Y").sum()),"urine_isub_present":int(spot_mask.sum()),"urine_24h_isub_present":int(h24_mask.sum()),
      "serum_isub_valid":int(serum_valid.sum()),"urine_isub_valid":int(spot_valid.sum()),"urine_24h_isub_valid":int(h24_valid.sum()),"invalid_patterns":len(invalid_records),
      "upep_flag_array_mismatch":int(((~np.isnan(upep).all(axis=1))!=upep_done).sum()),
      "serum_isub_valid_array_mismatch":int(((~np.isnan(serum).all(axis=(1,2)))!=serum_valid).sum()),
      "urine_isub_valid_array_mismatch":int(((~np.isnan(urine).all(axis=(1,2)))!=spot_valid).sum()),
      "urine_24h_isub_valid_array_mismatch":int(((~np.isnan(urine24).all(axis=(1,2)))!=h24_valid).sum())}
    igm_kappa=(df.Clone_Type.eq("IgM-Kappa")&df.Endogenous_M_Protein_Present.eq("Y")&df.Serum_ISUB_Performed.eq("Y")).to_numpy()
    if igm_kappa.any():
        igm_scores=visible_subtraction_scores(serum,x,igm_kappa,3); kappa_scores=visible_subtraction_scores(serum,x,igm_kappa,4); lambda_scores=visible_subtraction_scores(serum,x,igm_kappa,5)
        audit["igm_kappa_cases"]=int(igm_kappa.sum())
        audit["igm_kappa_lambda_offtarget_cases"]=int((igm_kappa&(lambda_scores>.004)).sum())
        audit["igm_kappa_correct_igm_and_kappa_subtraction_cases"]=int((igm_kappa&(igm_scores>.004)&(kappa_scores>.004)).sum())
    clone_text=df.Clone_Type.fillna("").astype(str)
    for name,array,flag in [("serum",serum,"Serum_ISUB_Performed"),("spot_urine",urine,"Urine_ISUB_Performed"),("urine_24h",urine24,"Urine_24h_ISUB_Performed")]:
        valid=df[flag].eq("Y").to_numpy(); reference=array[:,0].astype(np.float32)
        kappa_scores=visible_subtraction_scores(array,x,valid,4); lambda_scores=visible_subtraction_scores(array,x,valid,5)
        kappa_drop=kappa_scores>.004; lambda_drop=lambda_scores>.004
        expected_kappa=clone_text.str.contains("Kappa").to_numpy()|df.Daratumumab_Peak_Present.eq("Y").to_numpy()
        expected_lambda=clone_text.str.contains("Lambda").to_numpy()
        audit[f"{name}_unexpected_kappa_subtraction_cases"]=int((valid&kappa_drop&~expected_kappa).sum())
        audit[f"{name}_unexpected_lambda_subtraction_cases"]=int((valid&lambda_drop&~expected_lambda).sum())
        both=valid&kappa_drop&lambda_drop&clone_text.str.contains("Kappa").to_numpy()&clone_text.str.contains("Lambda").to_numpy()&~df.Daratumumab_Peak_Present.eq("Y").to_numpy()
        if both.any():
            kappa_position=np.argmax(reference[both]-array[both,4].astype(np.float32),axis=1)
            lambda_position=np.argmax(reference[both]-array[both,5].astype(np.float32),axis=1)
            audit[f"{name}_biclonal_kappa_lambda_same_position_cases"]=int((np.abs(kappa_position-lambda_position)<3).sum())
        else: audit[f"{name}_biclonal_kappa_lambda_same_position_cases"]=0
    pd.DataFrame(invalid_records,columns=["episode_id","test_type","classification","issues"]).to_csv(RESULTS/"isub_invalid_patterns.csv",index=False)
    json_dump(audit,RESULTS/"upep_isub_data_audit.json"); print(audit)

if __name__=="__main__": main()
