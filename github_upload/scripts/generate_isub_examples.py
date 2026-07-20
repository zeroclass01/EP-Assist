from __future__ import annotations

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS
from isub_generator import CHANNELS, biclonal_components, compose_components, generate_validated_channels, gaussian, make_component
from isub_quantification import largest_centered_subtraction_region, quantify_component_subtraction

SEED=20260720
OUTPUT=RESULTS/"isub_examples"


def base_curve(x):
    return (gaussian(x,.22,.045)*.85+gaussian(x,.39,.025)*.12+gaussian(x,.50,.035)*.16+gaussian(x,.61,.05)*.15+gaussian(x,.79,.12)*.12).astype(np.float32)


def render(name,x,curves,components,title):
    reference=curves[0].astype(float); fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,sharey=True)
    for index,(ax,channel) in enumerate(zip(axes.flat,CHANNELS)):
        if index==0: ax.plot(x,reference,color="#172033",lw=1.8,label="ELP reference")
        else:
            treated=curves[index].astype(float); ax.plot(x,treated,color="#d9534f",ls="--",lw=1.1,label=f"{channel} treated"); ax.plot(x,reference,color="#172033",lw=1.5,label="ELP reference")
            combined=np.zeros(len(x),dtype=bool)
            for component in components:
                result=quantify_component_subtraction(reference,treated,x,component,components)
                if result["evaluable"] and result["valid"] and result["fraction"]>=.05:
                    combined|=largest_centered_subtraction_region(reference,treated,x,component,components)
            if combined.any(): ax.fill_between(x,treated,reference,where=combined,color="#f3a19d",alpha=.4,label="Target-window subtraction")
        ax.set_title(channel,loc="left",fontweight="bold"); ax.grid(alpha=.12); ax.legend(fontsize=7,frameon=False)
    fig.suptitle(title,fontweight="bold"); fig.tight_layout(); fig.savefig(OUTPUT/f"{name}.png",dpi=180,bbox_inches="tight"); plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for existing in OUTPUT.glob("*.png"): existing.unlink()
    rng=np.random.default_rng(SEED); x=np.linspace(0,1,300,dtype=np.float32); base=base_curve(x)
    separated=biclonal_components(["IgM-Kappa","IgG-Lambda"],.79,.55,"separated_double_peaks",rng)
    overlapping=biclonal_components(["IgA-Kappa","IgM-Lambda"],.80,.55,"partially_overlapping_asymmetric_doublet",rng)
    examples=[
        ("true_igm_kappa",[make_component("IgM-Kappa",.84,.012,.42)],"True IgM-Kappa"),
        ("true_igg_lambda",[make_component("IgG-Lambda",.82,.013,.40)],"True IgG-Lambda"),
        ("biclonal_separated_peaks",separated,"Biclonal separated peaks: IgM-Kappa + IgG-Lambda"),
        ("biclonal_overlapping_peaks",overlapping,"Biclonal partially overlapping asymmetric doublet"),
        ("daratumumab_endogenous_overlap",[make_component("IgG-Lambda",.804,.014,.34),make_component("IgG-Kappa",.810,.010,.20,source="daratumumab")],"Daratumumab + endogenous overlap"),
        ("negative_no_subtraction",[],"Negative channels with no subtraction"),
    ]
    records=[]
    for name,components,title in examples:
        elp=compose_components(base,x,components); morphology=("separated_double_peaks" if name=="biclonal_separated_peaks" else "partially_overlapping_asymmetric_doublet" if name=="biclonal_overlapping_peaks" else "none")
        curves,validation=generate_validated_channels(elp,x,components,rng,morphology=morphology,incomplete_probability=.20)
        if curves is None:
            records.append({"example":name,"title":title,"component_count":len(components),"components_json":json.dumps(components,separators=(",",":")),"valid":False,"issues":";".join(validation["issues"])})
            continue
        render(name,x,curves,components,title)
        records.append({"example":name,"title":title,"component_count":len(components),"components_json":json.dumps(components,separators=(",",":")),"valid":True,"issues":""})
    pd.DataFrame(records).to_csv(OUTPUT/"examples_metadata.csv",index=False)
    print(pd.DataFrame(records)[["example","component_count"]].to_string(index=False))


if __name__=="__main__": main()
