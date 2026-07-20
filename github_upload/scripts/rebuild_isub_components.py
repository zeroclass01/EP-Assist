from __future__ import annotations

import json
import numpy as np
import pandas as pd

from common import DATA, RESULTS, json_dump
from isub_generator import POSITIVE_CHANNELS, biclonal_components, component_profile, make_component

SEED=20260719
MORPHOLOGIES=["separated_double_peaks","peak_plus_shoulder","partially_overlapping_asymmetric_doublet"]
COMPONENT_FIELDS=["clone_type","heavy_chain","light_chain","center","width","height","source"]


def estimate_peak(curve,x,center):
    center_index=int(np.argmin(np.abs(x-center)))
    flank=(np.abs(x-center)>=.045)&(np.abs(x-center)<=.085)
    baseline=float(np.median(curve[flank])) if flank.any() else float(np.percentile(curve,55))
    height=max(float(curve[center_index])-baseline,float(np.max(curve))*.035)
    return height,baseline


def main():
    rng=np.random.default_rng(SEED); frame=pd.read_csv(DATA/"episodes.csv",low_memory=False); old=np.load(DATA/"curves.npz")
    x=old["x"].astype(np.float32); original_spep=old["spep"].astype(np.float32)
    biclonal_base=old["spep_biclonal_base"].astype(np.float32) if "spep_biclonal_base" in old.files else np.full_like(original_spep,np.nan)
    spep=original_spep.copy(); serialized=[]; morphology_values=[]; interpretation_values=[]
    component_columns={f"Component_{number}_{field}":[] for number in range(1,4) for field in COMPONENT_FIELDS}
    biclonal_count=0
    for index,row in frame.iterrows():
        curve=original_spep[index].astype(np.float32); center=row.get("Endogenous_M_Protein_Position",np.nan)
        if not np.isfinite(center): center=float(x[np.argmax(curve[150:])+150])
        clone_parts=[part.strip() for part in str(row.get("Clone_Type","")).split(" + ") if part.strip() in POSITIVE_CHANNELS]
        is_biclonal=row.get("EP_State")=="BICLONAL" or len(clone_parts)>1
        components=[]; morphology="none"; interpretation="not_biclonal"
        if is_biclonal and len(clone_parts)>=2 and row.get("Endogenous_M_Protein_Present")=="Y":
            biclonal_count+=1; morphology=MORPHOLOGIES[(biclonal_count-1)%len(MORPHOLOGIES)]
            height,_=estimate_peak(curve,x,float(center)); components=biclonal_components(clone_parts[:2],float(center),height*1.35,morphology,rng)
            if np.isnan(biclonal_base[index]).all():
                removal=component_profile(x,make_component(clone_parts[0],float(center),.018,height))
                biclonal_base[index]=np.clip(curve-removal,0,None)
            spep[index]=biclonal_base[index].astype(np.float32)
            for component in components: spep[index]+=component_profile(x,component)
            spep[index]=np.clip(spep[index],0,None)
            interpretation="biclonal_supported_by_two_component_morphology"
        elif row.get("Endogenous_M_Protein_Present")=="Y" and len(clone_parts)==1:
            height,_=estimate_peak(curve,x,float(center)); components=[make_component(clone_parts[0],float(center),.012,height)]
        if row.get("Daratumumab_Peak_Present")=="Y":
            dcenter=float(row.get("Daratumumab_Peak_Position",.805)); dheight,_=estimate_peak(spep[index],x,dcenter)
            components.append(make_component("IgG-Kappa",dcenter,.010,max(dheight*.55,float(np.max(spep[index]))*.025),source="daratumumab"))
        serialized.append(json.dumps(components,separators=(",",":")))
        morphology_values.append(morphology); interpretation_values.append(interpretation)
        for number in range(1,4):
            component=components[number-1] if number<=len(components) else {}
            for field in COMPONENT_FIELDS: component_columns[f"Component_{number}_{field}"].append(component.get(field,np.nan))
    frame["ISUB_Components_JSON"]=serialized; frame["Biclonal_Morphology"]=morphology_values; frame["Biclonal_Interpretation_Truth"]=interpretation_values
    for column,values in component_columns.items(): frame[column]=values
    frame.to_csv(DATA/"episodes.csv",index=False)
    arrays={key:old[key] for key in old.files if key not in {"spep","spep_biclonal_base"}}
    arrays["spep"]=spep.astype(np.float16); arrays["spep_biclonal_base"]=biclonal_base.astype(np.float16)
    temporary=DATA/"curves_components.npz"; np.savez_compressed(temporary,**arrays); temporary.replace(DATA/"curves.npz")
    audit={"seed":SEED,"episodes":len(frame),"biclonal_episodes":biclonal_count,"morphology_counts":frame.loc[frame.Biclonal_Morphology.ne("none"),"Biclonal_Morphology"].value_counts().to_dict(),"biclonal_single_sharp_peak_labels":int(((frame.EP_State=="BICLONAL")&frame.Biclonal_Morphology.eq("none")).sum()),"component_json_missing":int(frame.ISUB_Components_JSON.eq("[]").sum())}
    json_dump(audit,RESULTS/"isub_component_rebuild_audit.json"); print(audit)


if __name__=="__main__": main()
