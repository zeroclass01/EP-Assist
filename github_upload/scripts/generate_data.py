from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

from common import DATA, ensure_dirs, json_dump
from isub_generator import biclonal_components, component_profile, generate_channels, make_component

STATES = ["NORMAL", "NEW_MONOCLONAL", "STABLE_MONOCLONAL", "PROGRESSIVE_MONOCLONAL",
          "TREATMENT_RESPONSE", "RELAPSE", "BICLONAL", "POLYCLONAL",
          "HYPOGAMMAGLOBULINEMIA", "ACUTE_INFLAMMATION", "CHRONIC_INFLAMMATION",
          "NEPHROTIC", "LIVER_BETA_GAMMA_BRIDGING"]
CLONES = ["IgG-Kappa", "IgG-Lambda", "IgA-Kappa", "IgA-Lambda", "IgM-Kappa",
          "IgM-Lambda", "Kappa light-chain only", "Lambda light-chain only"]
DEPTS = ["Hematology", "Nephrology", "Internal Medicine", "Oncology", "Rheumatology", "Neurology"]
URINE_TYPES = ["Normal or minimal proteinuria", "Selective glomerular proteinuria",
               "Nonselective glomerular proteinuria", "Tubular proteinuria",
               "Mixed glomerular-tubular proteinuria", "Overflow monoclonal light-chain proteinuria",
               "Albumin-predominant nephrotic pattern", "Indeterminate low-concentration pattern"]
X = np.linspace(0, 1, 300, dtype=np.float32)

def gauss(x, mu, sigma, amp, skew=0.0):
    z = (x - mu) / np.maximum(sigma * (1 + skew * np.sign(x - mu)), 1e-3)
    return amp * np.exp(-0.5 * z * z)

def patient_splits(n, rng):
    ids = np.arange(n); rng.shuffle(ids)
    split = np.empty(n, dtype=object)
    split[ids[:int(.70*n)]] = "train"
    split[ids[int(.70*n):int(.85*n)]] = "validation"
    split[ids[int(.85*n):]] = "test"
    return split

def choose_urine_pattern(state, clone, rng):
    if state == "NEPHROTIC": return rng.choice(URINE_TYPES[1:3] + [URINE_TYPES[6]], p=[.35,.2,.45])
    if "light-chain" in clone: return rng.choice([URINE_TYPES[5], URINE_TYPES[3], URINE_TYPES[0]], p=[.65,.2,.15])
    return rng.choice(URINE_TYPES, p=[.43,.09,.09,.10,.08,.06,.05,.10])

def fractions_for(pattern, rng):
    bases = {
        URINE_TYPES[0]: [48,7,9,17,19], URINE_TYPES[1]: [72,8,5,8,7],
        URINE_TYPES[2]: [43,7,18,16,16], URINE_TYPES[3]: [25,28,18,17,12],
        URINE_TYPES[4]: [39,20,15,14,12], URINE_TYPES[5]: [18,16,10,31,25],
        URINE_TYPES[6]: [78,5,5,7,5], URINE_TYPES[7]: [42,13,12,17,16],
    }
    v = rng.dirichlet(np.asarray(bases[pattern]) * .35) * 100
    if pattern in (URINE_TYPES[1], URINE_TYPES[6]) and v[[0,1,3]].sum() <= 80:
        v = np.array([74,8,4,7,7], dtype=float) + rng.normal(0,1,5); v = np.clip(v,1,None); v *= 100/v.sum()
    if pattern not in (URINE_TYPES[1], URINE_TYPES[6]) and v[[0,1,3]].sum() > 80:
        v[2] += 8; v[4] += 8; v *= 100/v.sum()
    return v

def make_curve(base, state, clone, m_level, m_pos, dara_level, dara_pos, strength, rng, components=None):
    y = base.copy()
    strength_factor={"low":.75,"medium":1.0,"high":1.3}[strength]
    if state == "POLYCLONAL": y += gauss(X,.79,.12,.20)
    if state in ("ACUTE_INFLAMMATION","CHRONIC_INFLAMMATION"): y += gauss(X,.38,.05,.12*strength_factor)+gauss(X,.52,.07,.10)
    if state == "NEPHROTIC": y = y*.82 + gauss(X,.50,.06,.13)
    if state == "LIVER_BETA_GAMMA_BRIDGING": y += gauss(X,.68,.15,.18)
    if components is not None:
        for component in components: y += component_profile(X,component)
    else:
        if m_level > 0: y += gauss(X,m_pos,.008+rng.uniform(0,.025),m_level*.25,rng.uniform(-.25,.25))
        if dara_level > 0: y += gauss(X,dara_pos,.007+rng.uniform(0,.007),dara_level*.30)
    shift = int(np.rint(rng.normal(0, {"low":.5,"medium":1.2,"high":2.5}[strength])))
    y = np.roll(y, shift)
    amp = rng.lognormal(0,{"low":.025,"medium":.06,"high":.12}[strength])
    drift = rng.normal(0,.006) + rng.normal(0,.006)*(X-.5) + rng.uniform(0,.006)*np.sin(X*rng.uniform(7,18))
    noise = rng.normal(0, .003 + .008*np.sqrt(np.maximum(y,0)), 300)
    y = np.clip(amp*y + drift + noise, 0, np.quantile(y, .999)*rng.uniform(1.0,1.2))
    return y.astype(np.float32)

def main(n_patients=5000, min_episodes=15000, seed=20260714, strength="medium"):
    ensure_dirs(); rng = np.random.default_rng(seed)
    splits = patient_splits(n_patients, rng)
    episode_counts = rng.integers(3,6,n_patients)
    while episode_counts.sum() < min_episodes: episode_counts[rng.integers(0,n_patients)] += 1
    n = int(episode_counts.sum())
    spep = np.empty((n,300), np.float16); upep = np.full((n,300),np.nan,np.float16)
    isub = np.full((n,6,300),np.nan,np.float16); rows=[]; k=0
    start=datetime(2024,1,1); end=datetime(2026,6,30); span=(end-start).days
    for p in range(n_patients):
        patient_id=f"SYN-{p+1:06d}"; ne=int(episode_counts[p])
        dates=sorted(start+timedelta(days=int(x)) for x in rng.integers(0,span+1,ne))
        age0=int(rng.integers(18,91)); sex=rng.choice(["F","M"]); dept=rng.choice(DEPTS)
        phenotype=rng.choice(STATES, p=[.21,.10,.09,.07,.06,.055,.035,.09,.065,.06,.06,.05,.055])
        clone=rng.choice(CLONES) if phenotype in STATES[1:7] else "None"
        if phenotype=="BICLONAL": clone=f"{rng.choice(CLONES[:6])} + {rng.choice(CLONES)}"
        exposed=bool((clone!="None") and rng.random()<.18)
        dara_start=dates[max(1,ne//3)] if exposed else None
        alb_mu=rng.normal(.235,.012); gamma_mu=rng.normal(.79,.025)
        base=gauss(X,alb_mu,.045,rng.uniform(.75,1.05))+gauss(X,.39,.025,.12)+gauss(X,.49,.035,.17)+gauss(X,.61,.045,.16)+gauss(X,gamma_mu,.12,rng.uniform(.08,.18))
        m0=rng.uniform(.15,2.7) if clone!="None" else 0.; mpos=rng.choice([rng.uniform(.58,.68),rng.uniform(.72,.88)],p=[.22,.78])
        prior_m=0.; prior_pos=np.nan; last_isub=-999
        for j,date in enumerate(dates):
            if phenotype=="BICLONAL": state="BICLONAL"
            elif clone=="None": state=phenotype
            elif j==0: state="NEW_MONOCLONAL"
            else: state=rng.choice(["STABLE_MONOCLONAL","PROGRESSIVE_MONOCLONAL","TREATMENT_RESPONSE","RELAPSE"],p=[.38,.22,.27,.13])
            factor={"NEW_MONOCLONAL":1,"STABLE_MONOCLONAL":rng.uniform(.88,1.12),"PROGRESSIVE_MONOCLONAL":rng.uniform(1.15,1.65),"TREATMENT_RESPONSE":rng.uniform(.05,.65),"RELAPSE":rng.uniform(1.2,2.0),"BICLONAL":1}.get(state,0)
            m=float(np.clip((prior_m if j else m0)*factor if j else m0,0,5.5)); m = 0 if clone=="None" else m
            pos=float(np.clip((prior_pos if j and np.isfinite(prior_pos) else mpos)+rng.normal(0,.003),.55,.9))
            on_dara=bool(exposed and date>=dara_start)
            # Deep response can remove the endogenous component while the therapeutic IgG-kappa peak remains.
            if on_dara and state=="TREATMENT_RESPONSE" and rng.random()<.32: m=0.0
            days_last=int(rng.integers(0,29)) if on_dara else np.nan
            dara=float(np.clip(rng.lognormal(-2.5,.65)*np.exp(-float(days_last or 0)/28),.01,.30)) if on_dara else 0.
            dpos=float(np.clip(.805+rng.normal(0,.012),.76,.85)) if on_dara else np.nan
            overlap="NONE"
            if on_dara and m>0:
                delta=abs(pos-dpos); overlap="COMPLETE" if delta<.006 else ("PARTIAL" if delta<.025 else "SEPARATE")
            gamma=float(np.clip(rng.normal(.8,.13),.25,1.5))
            if state=="HYPOGAMMAGLOBULINEMIA" or (clone!="None" and rng.random()<.18): gamma=float(rng.uniform(.32,.60))
            hyp="Y" if gamma<.5 else "N"
            total=float(np.clip(rng.normal(7.0,.55)+.32*m,4.0,11)); albumin=float(np.clip(rng.normal(4.1,.35),1.5,5.5))
            if state=="NEPHROTIC": albumin=float(rng.uniform(1.7,3.2)); total-=.5
            glob=max(total-albumin,.8); renal=max(0,rng.normal(0,.35)+(0.8 if state in ["PROGRESSIVE_MONOCLONAL","RELAPSE"] else 0))
            creat=float(np.clip(.85+renal, .45,5.5)); egfr=float(np.clip(105/(creat**1.18)+rng.normal(0,8),8,125))
            igg=float(np.clip(rng.normal(1100,260),120,5000)); iga=float(np.clip(rng.normal(210,80),20,2600)); igm=float(np.clip(rng.normal(110,55),10,2200))
            if "IgG" in clone: igg += m*800
            if "IgA" in clone: iga += m*600
            if "IgM" in clone: igm += m*600
            if state=="POLYCLONAL": igg*=rng.uniform(1.3,2); iga*=rng.uniform(1.1,1.7)
            fk=float(rng.lognormal(3.0,.45)*(1+renal)); fl=float(rng.lognormal(2.8,.45)*(1+renal))
            if "Kappa" in clone: fk*=rng.uniform(2,8)
            if "Lambda" in clone: fl*=rng.uniform(2,8)
            ratio=fk/max(fl,.1)
            upat=choose_urine_pattern(state,clone,rng); uf=fractions_for(upat,rng); selective="Y" if uf[[0,1,3]].sum()>80 else "N"
            # Initial workups favor spot/random urine; follow-up monitoring favors 24-hour urine instead.
            use_24h=rng.random()<(.20 if j==0 else .80)
            specimen="24H" if use_24h else rng.choice(["SPOT","RANDOM"],p=[.65,.35]); complete=bool(rng.random()>.12) if specimen=="24H" else np.nan
            vol=float(np.clip(rng.normal(1700,600),350,4200)) if specimen=="24H" else np.nan
            duration=float(np.clip(rng.normal(24,2.8),12,32)) if specimen=="24H" else np.nan
            urine24=float(np.clip(rng.lognormal(5.1,.8),20,12000)); spot=float(np.clip(urine24/max(vol if np.isfinite(vol) else 1500,200)*100*rng.lognormal(0,.5),1,1800))
            if upat in (URINE_TYPES[1],URINE_TYPES[2],URINE_TYPES[5],URINE_TYPES[6]): urine24*=rng.uniform(2,10)
            if specimen!="24H": urine24=np.nan
            spot_inc="Y" if spot>=30 else "N"; u24_inc="Y" if np.isfinite(urine24) and urine24>=150 else ("N" if np.isfinite(urine24) else "NOT_TESTED")
            u_inc="Y" if spot_inc=="Y" or u24_inc=="Y" else "N"
            discord=bool((m<.08 and upat==URINE_TYPES[5]) or (m>.4 and upat==URINE_TYPES[0]) or rng.random()<.05)
            artifact=bool(rng.random()<.09); components=[]; biclonal_morphology="none"
            clone_parts=[part.strip() for part in str(clone).split(" + ") if part.strip()]
            if m>0 and len(clone_parts)>1:
                biclonal_morphology=str(rng.choice(["separated_double_peaks","peak_plus_shoulder","partially_overlapping_asymmetric_doublet"]))
                components.extend(biclonal_components(clone_parts[:2],pos,m*.25,biclonal_morphology,rng))
            elif m>0 and clone_parts:
                components.append(make_component(clone_parts[0],pos,float(rng.uniform(.009,.020)),m*.25))
            if dara>0: components.append(make_component("IgG-Kappa",dpos,float(rng.uniform(.007,.012)),dara*.30,source="daratumumab"))
            curve=make_curve(base,state,clone,m,pos,dara,dpos,strength,rng,components=components); spep[k]=curve
            # SPEP and UPEP are usually ordered as a paired workup; retain 5% realistic non-performance.
            upep_done=rng.random()<.95
            if upep_done:
                ub=gauss(X,.24,.055,uf[0]/100)+gauss(X,.39,.035,uf[1]/100)+gauss(X,.50,.045,uf[2]/100)+gauss(X,.62,.05,uf[3]/100)+gauss(X,.80,.10,uf[4]/100)
                if upat==URINE_TYPES[5]: ub+=gauss(X,rng.uniform(.61,.84),.012,rng.uniform(.15,.45))
                upep[k]=np.clip(ub*rng.lognormal(0,.35)+rng.normal(0,.004,300),0,None)
            new_changed=bool(j==0 or abs(m-prior_m)>.2 or (np.isfinite(prior_pos) and abs(pos-prior_pos)>.015))
            isub_prob=.08+.55*(j==0 and m>0)+.35*new_changed+.25*(ratio<.35 or ratio>2.2)+.22*discord+.18*artifact-.28*(j-last_isub<2)
            isub_req="Y" if rng.random()<np.clip(isub_prob,.02,.95) else "N"; isub_done=isub_req=="Y" and rng.random()<.87
            if isub_done:
                isub[k]=generate_channels(curve,X,components,rng); last_isub=j
            if on_dara and m==0: dclass="Daratumumab_Only"
            elif not on_dara and m>0: dclass="Endogenous_MProtein_Only"
            elif on_dara and m>0 and overlap=="COMPLETE": dclass="Indeterminate_Overlap"
            elif on_dara and m>0: dclass="Both_Daratumumab_and_MProtein"
            else: dclass="Neither"
            review="STAT" if state in ["PROGRESSIVE_MONOCLONAL","RELAPSE"] else ("HIGH" if new_changed or dclass=="Indeterminate_Overlap" else "ROUTINE")
            row={"patient_id":patient_id,"episode_id":f"EP-{k+1:07d}","episode_index":j,"split":splits[p],"collection_datetime":date.isoformat(),"days_since_previous":0 if j==0 else (date-dates[j-1]).days,
                 "age":age0+(date-start).days//365,"sex":sex,"department":dept,"setting":rng.choice(["OUTPATIENT","INPATIENT"],p=[.78,.22]),"domain_randomization":strength,
                 "total_protein":total,"albumin":albumin,"globulin":glob,"A_G_ratio":albumin/glob,"IgG":igg,"IgA":iga,"IgM":igm,"free_kappa":fk,"free_lambda":fl,"FLC_ratio":ratio,
                 "creatinine":creat,"eGFR":egfr,"BUN":float(np.clip(12+creat*6+rng.normal(0,5),4,90)),"calcium":float(np.clip(rng.normal(9.2+.25*(state in ["PROGRESSIVE_MONOCLONAL","RELAPSE"]),.45),7,13)),
                 "hemoglobin":float(np.clip(rng.normal(13.2-1.5*(state in ["PROGRESSIVE_MONOCLONAL","RELAPSE"]),1.4),6,18)),"WBC":float(np.clip(rng.normal(6.5,1.8),1,20)),"platelet":float(np.clip(rng.normal(240,65),35,650)),"MCV":float(np.clip(rng.normal(91,6),68,115)),
                 "beta_2_microglobulin":float(np.clip(rng.normal(2.1+renal+0.4*m,.7),.7,15)),"LD":float(np.clip(rng.normal(190+25*renal,45),80,700)),"CRP":float(np.clip(rng.lognormal(.2,.9)*(2 if "INFLAMMATION" in state else 1),.05,40)),"ESR":float(np.clip(rng.normal(18+8*m,14),1,120)),
                 "AST":float(np.clip(rng.normal(27,10),7,180)),"ALT":float(np.clip(rng.normal(29,14),5,220)),"ALP":float(np.clip(rng.normal(85,28),20,360)),"GGT":float(np.clip(rng.normal(35,22),5,300)),"total_bilirubin":float(np.clip(rng.normal(.7,.25),.15,3.5)),
                 "Urine_24h_Protein_mg_day":urine24,"24_hour_urine_protein":urine24,"urine_creatinine":float(np.clip(rng.normal(95,40),10,280)),"urine_protein_creatinine_ratio":float(spot/max(rng.normal(100,25),10)),
                 "Spot_Urine_Protein_mg_dL":spot,"Spot_Urine_Protein_Increased":spot_inc,"Urine_24h_Protein_Increased":u24_inc,"Urine_Specimen_Type":specimen,"Urine_Collection_Complete":complete,"Urine_Volume_mL":vol,"Collection_Duration_hours":duration,
                 "Urine_Albumin_Percent":uf[0],"Urine_Alpha1_Percent":uf[1],"Urine_Alpha2_Percent":uf[2],"Urine_Beta_Percent":uf[3],"Urine_Gamma_Percent":uf[4],"Alb_A1_Beta_Sum_Percent":uf[[0,1,3]].sum(),"Selective_Proteinuria_Flag":selective,
                 "Peak_Present":"Y" if m+dara>.03 else "N","EP_State":state,"Clone_Type":clone,"M_Protein_Level":m,"ISUB_Required":isub_req,"Review_Priority":review,"New_or_Changed_Component":"Y" if new_changed else "N","Serum_Urine_Discordance":"Y" if discord else "N","Artifact_Present":"Y" if artifact else "N",
                 "Gamma_Fraction_g_dL":gamma,"Hypogammaglobulinemia_Flag":hyp,"Urine_Protein_Increased":u_inc,"Urine_Proteinuria_Type":upat,
                 "Daratumumab_Exposure":"Y" if on_dara else "N","Daratumumab_Start_Date":dara_start.date().isoformat() if dara_start else "","Days_Since_Last_Dose":days_last,"Daratumumab_Peak_Present":"Y" if dara>0 else "N","Daratumumab_Peak_Position":dpos,"Daratumumab_Peak_g_dL":dara,
                 "Endogenous_M_Protein_Present":"Y" if m>0 else "N","Endogenous_M_Protein_Position":pos if m>0 else np.nan,"Endogenous_M_Protein_g_dL":m,"Daratumumab_MProtein_Overlap":overlap,"Suspected_Therapeutic_mAb_Interference":"Y" if on_dara and dara>0 else "N","Daratumumab_Interference_Class":dclass,
                 "prior_peak_position":prior_pos,"prior_m_protein":prior_m,"ISUB_Performed":"Y" if isub_done else "N","UPEP_Performed":"Y" if upep_done else "N"}
            row["ISUB_Components_JSON"]=json.dumps(components,separators=(",",":")); row["Biclonal_Morphology"]=biclonal_morphology
            row["Biclonal_Interpretation_Truth"]="biclonal_supported_by_two_component_morphology" if biclonal_morphology!="none" else "not_biclonal"
            for number in range(1,4):
                component=components[number-1] if number<=len(components) else {}
                for field in ["clone_type","heavy_chain","light_chain","center","width","height","source"]: row[f"Component_{number}_{field}"]=component.get(field,np.nan)
            # realistic missingness; zero is never used to represent not tested
            for col,rate in [("beta_2_microglobulin",.35),("ESR",.18),("IgG",.08),("IgA",.08),("IgM",.08),("free_kappa",.12),("free_lambda",.12),("LD",.08)]:
                if rng.random()<rate: row[col]=np.nan
            # 5% subjective label disagreement, never alter deterministic threshold labels
            if rng.random()<.05:
                noisy=rng.choice(["ISUB_Required","Review_Priority","Serum_Urine_Discordance"])
                row[noisy]=rng.choice(["ROUTINE","HIGH","STAT"]) if noisy=="Review_Priority" else rng.choice(["Y","N"])
            rows.append(row); prior_m=m; prior_pos=pos; k+=1
    df=pd.DataFrame(rows)
    df.to_csv(DATA/"episodes.csv",index=False)
    np.savez_compressed(DATA/"curves.npz",spep=spep,upep=upep,isub=isub,x=X)
    json_dump({"seed":seed,"patients":n_patients,"episodes":n,"coordinates":300,"isub_channels":["ELP","IgG","IgA","IgM","Kappa","Lambda"],"synthetic_only":True,"clinical_validation":False},DATA/"manifest.json")
    print(f"Generated {n_patients} synthetic patients and {n} episodes")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--patients",type=int,default=5000); ap.add_argument("--min-episodes",type=int,default=15000); ap.add_argument("--seed",type=int,default=20260714); ap.add_argument("--strength",choices=["low","medium","high"],default="medium")
    a=ap.parse_args(); main(a.patients,a.min_episodes,a.seed,a.strength)
