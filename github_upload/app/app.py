from __future__ import annotations

import hashlib
import io
import json
import math
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
APP_VERSION="2026.07.20-UNIFIED-WORKSPACE1"
sys.path.insert(0,str(ROOT/"scripts"))
from common import feature_matrix
from isub_generator import POSITIVE_CHANNELS, components_from_row
from isub_quantification import (CHANNELS, largest_centered_subtraction_region,
                                 quantify_component_subtraction, validate_isub_pattern)
SERUM_FRACTIONS=[("Albumin",0,.32),("Alpha 1",.32,.44),("Alpha 2",.44,.55),("Beta 1",.55,.63),("Beta 2",.63,.70),("Gamma",.70,1.01)]
URINE_FRACTIONS=[("Albumin",0,.32),("Alpha 1",.32,.44),("Alpha 2",.44,.56),("Beta",.56,.70),("Gamma",.70,1.01)]
SERUM_REFERENCES={"Albumin":("55.8–66.1","4.0–4.8"),"Alpha 1":("2.9–4.9","0.2–0.4"),"Alpha 2":("7.1–11.8","0.5–0.9"),"Beta 1":("4.7–7.2","0.3–0.6"),"Beta 2":("3.2–6.5","0.2–0.5"),"Gamma":("11.1–18.8","0.8–1.4")}
SURNAMES=["김","이","박","최","정","강","조","윤","장","임","한","오","서","신","권","황","안","송","전","홍"]
DEPARTMENT_MAP={"Hematology":"혈액종양내과","Nephrology":"신장내과","Internal Medicine":"내과","Oncology":"종양내과","Rheumatology":"류마티스내과","Neurology":"신경과"}
EP_MAP={"NORMAL":"정상","NEW_MONOCLONAL":"신규 단클론성","STABLE_MONOCLONAL":"안정 단클론성","PROGRESSIVE_MONOCLONAL":"진행 단클론성","TREATMENT_RESPONSE":"치료 반응","RELAPSE":"재발","BICLONAL":"이중클론성","POLYCLONAL":"다클론성","HYPOGAMMAGLOBULINEMIA":"저감마글로불린혈증","ACUTE_INFLAMMATION":"급성 염증","CHRONIC_INFLAMMATION":"만성 염증","NEPHROTIC":"신증후군형","LIVER_BETA_GAMMA_BRIDGING":"간질환 베타-감마 연결"}
DARA_MAP={"Neither":"관련 소견 없음","Daratumumab_Only":"Daratumumab 단독","Endogenous_MProtein_Only":"환자 고유 M-단백 단독","Both_Daratumumab_and_MProtein":"Daratumumab 및 M-단백 동시","Indeterminate_Overlap":"중첩 불확실"}
URINE_MAP={"Normal or minimal proteinuria":"정상 또는 미미한 단백뇨","Selective glomerular proteinuria":"선택적 사구체성 단백뇨","Nonselective glomerular proteinuria":"비선택적 사구체성 단백뇨","Tubular proteinuria":"세뇨관성 단백뇨","Mixed glomerular-tubular proteinuria":"혼합형 단백뇨","Overflow monoclonal light-chain proteinuria":"단클론성 경쇄 과다 단백뇨","Albumin-predominant nephrotic pattern":"알부민 우세 신증후군형","Indeterminate low-concentration pattern":"저농도 불확실형"}
PRIORITY_MAP={"STAT":"높음","HIGH":"중간","ROUTINE":"낮음"}
YESNO={"Y":"예","N":"아니오","NOT_TESTED":"미시행"}

st.set_page_config(page_title="전기영동 통합 판독 지원 시스템",page_icon="🧪",layout="wide",initial_sidebar_state="expanded")
plt.rcParams["font.family"]="AppleGothic"; plt.rcParams["axes.unicode_minus"]=False; plt.rcParams["svg.fonttype"]="none"
st.markdown("""
<style>
.stApp{background:#f6f8fb;color:#172033}.block-container{padding-top:1.25rem;max-width:1600px}
[data-testid="stSidebar"]{background:#ffffff;border-right:1px solid #e3e8ef}
.app-title{font-size:1.75rem;font-weight:800;color:#153a5b;margin:0}.app-sub{color:#69788a;margin:.15rem 0 1rem}
.info-card{background:#fff;border:1px solid #e1e7ef;border-radius:12px;padding:12px 14px;min-height:84px;box-shadow:0 3px 12px rgba(24,45,72,.045)}
.info-card .label{font-size:.78rem;color:#718096;margin-bottom:7px}.info-card .value{font-size:1.02rem;font-weight:750;color:#172b4d;line-height:1.25}
.tone-red{border-top:4px solid #d9534f}.tone-orange{border-top:4px solid #e89b2d}.tone-green{border-top:4px solid #2e9b69}.tone-purple{border-top:4px solid #8064a2}.tone-blue{border-top:4px solid #2878a5}.tone-gray{border-top:4px solid #8b96a5}
.summary-box{background:#fff;border:1px solid #e1e7ef;border-radius:12px;padding:16px 18px;margin-bottom:10px}
.summary-label{font-size:.82rem;color:#718096}.summary-value{font-size:1.05rem;font-weight:700;color:#1c3553;margin-top:5px}
.rule-box{background:#f8fafc;border-left:4px solid #2878a5;border-radius:8px;padding:11px 14px;margin:7px 0}
.recommend{background:#eaf7f2;border:1px solid #9dd8c2;border-radius:12px;padding:16px 18px;color:#155b43;font-weight:700}
.warning-box{background:#fff4e8;border:1px solid #f0ba75;border-radius:12px;padding:15px 18px;color:#75420b;font-weight:700}
.patient-strip{background:#153a5b;color:white;border-radius:12px;padding:13px 17px;margin:4px 0 12px;display:flex;gap:24px;align-items:center;flex-wrap:wrap}
.patient-strip .name{font-size:1.15rem;font-weight:800}.patient-strip .meta{font-size:.86rem;color:#dce9f4}
.decision-state{border-radius:9px;padding:10px 12px;background:#edf6ff;border:1px solid #b9d8ef;color:#164d72;font-weight:700;margin:8px 0}
.lis-toolbar{background:#ffffff;border:1px solid #cbd6e2;border-left:5px solid #176b87;border-radius:10px;padding:9px 13px;margin:0 0 12px;box-shadow:0 3px 12px rgba(24,45,72,.07)}
.lis-label{font-size:.72rem;letter-spacing:.04em;text-transform:uppercase;color:#718096}.lis-value{font-size:.98rem;font-weight:800;color:#173b5c;margin-top:2px}
.report-panel{background:#fff;border:1px solid #dce4ed;border-radius:10px;padding:12px 14px}
.lab-table{width:100%;border-collapse:collapse;background:white}.lab-table th{font-size:.78rem;color:#6c7a89;text-align:left;border-bottom:1px solid #e5e9ef;padding:8px}.lab-table td{padding:9px 8px;border-bottom:1px solid #eef1f5;font-size:.9rem}.abnormal{font-weight:800;color:#b5483f}.normal{color:#526273}
div[role="radiogroup"] label{border:1px solid #e1e7ef;border-radius:9px;padding:8px 10px;margin:3px 0;background:#fbfcfe}
.stMarkdown svg{width:100%;height:auto;display:block}
</style>
""",unsafe_allow_html=True)

def synthetic_name(patient_id):
    patient_id=str(patient_id); digest=int(hashlib.blake2b(patient_id.encode(),digest_size=4).hexdigest(),16)
    try: number=int(patient_id.split("-")[-1])
    except ValueError: number=digest%10000
    return f"{SURNAMES[digest%len(SURNAMES)]}가상{number:04d}"

def test_type(row):
    tests=["SPEP"]
    if row.UPEP_Performed=="Y": tests.append("24-Hour Urine UPEP" if row.Urine_Specimen_Type=="24H" else "Spot Urine UPEP")
    if row.get("Serum_ISUB_Performed",row.get("ISUB_Performed","N"))=="Y": tests.append("Serum ISUB")
    if row.get("Urine_ISUB_Performed","N")=="Y": tests.append("Spot Urine ISUB")
    if row.get("Urine_24h_ISUB_Performed","N")=="Y": tests.append("24-Hour Urine ISUB")
    return " + ".join(tests)

def translate(value):
    value=str(value)
    return EP_MAP.get(value,DARA_MAP.get(value,URINE_MAP.get(value,YESNO.get(value,value))))

@st.cache_data
def load_data():
    df=pd.read_csv(ROOT/"data"/"episodes.csv",low_memory=False); curves=np.load(ROOT/"data"/"curves.npz")
    rules=pd.read_csv(ROOT/"results"/"rule_engine_results.csv").rename(columns={
      "Hypogammaglobulinemia_Flag":"Rule_Hypogamma","Spot_Urine_Protein_Increased":"Rule_Spot_Increased",
      "Urine_24h_Protein_Increased":"Rule_24h_Increased","Selective_Proteinuria_Flag":"Rule_Selective"})
    df=df.merge(rules[["episode_id","Rule_Hypogamma","Rule_Spot_Increased","Rule_24h_Increased","Rule_Selective","Selective_Rule_Sum_Percent"]],on="episode_id",how="left")
    df["Patient_Display_Name"]=df.patient_id.map(synthetic_name); df["Department_Display"]=df.department.map(DEPARTMENT_MAP).fillna(df.department)
    df["Test_Type_Display"]=df.apply(test_type,axis=1); df["Exam_Date"]=pd.to_datetime(df.collection_datetime); df["Exam_Date_Display"]=df.Exam_Date.dt.strftime("%Y-%m-%d")
    df["Priority_Display"]=df.Review_Priority.map(PRIORITY_MAP).fillna("불확실")
    pred=pd.read_csv(ROOT/"results"/"baseline_predictions_all.csv")
    serum=curves["serum_isub"] if "serum_isub" in curves.files else curves["isub"]
    urine=curves["urine_isub"] if "urine_isub" in curves.files else np.full_like(serum,np.nan)
    urine24=curves["urine_24h_isub"] if "urine_24h_isub" in curves.files else np.full_like(serum,np.nan)
    return df,curves["x"],curves["spep"],curves["upep"],serum,urine,urine24,pred

# The upload-first path must remain runnable without the full internal synthetic
# dataset. Built-in demo assets are loaded only after that mode is selected.
df=x=spep=upep=serum_isub=urine_isub=urine24_isub=pred=pred_index=None

def card(label,value,tone="blue"):
    st.markdown(f'<div class="info-card tone-{tone}"><div class="label">{label}</div><div class="value">{value}</div></div>',unsafe_allow_html=True)

def render_figure(fig):
    """Render inline SVG so Streamlit reruns cannot invalidate temporary PNG URLs."""
    buffer=io.StringIO(); fig.savefig(buffer,format="svg",bbox_inches="tight",facecolor="white")
    svg=buffer.getvalue(); svg=svg[svg.find("<svg"):]
    st.markdown(f'<div style="width:100%;overflow-x:auto">{svg}</div>',unsafe_allow_html=True); plt.close(fig)

def add_fraction_guides(ax,fractions,preview=False):
    ymax=max(float(ax.get_ylim()[1]),1e-6)
    for name,start,end in fractions:
        ax.axvline(start,color="#9aa7b4",lw=.8,alpha=.75)
        ax.text((start+end)/2,ymax*.96,name,ha="center",va="top",fontsize=8,color="#425466")
    ax.axvline(1,color="#9aa7b4",lw=.8,alpha=.75)
    if preview:
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel(""); ax.grid(False)
        ax.spines["left"].set_visible(False); ax.spines["right"].set_visible(False); ax.spines["top"].set_visible(False)
    else:
        ax.set_xlabel(""); ax.set_ylabel("상대 신호"); ax.set_xticks([]); ax.grid(axis="y",alpha=.12)

def serum_fraction_table(curve,row):
    areas=[]
    for name,start,end in SERUM_FRACTIONS:
        mask=(x>=start)&(x<end); areas.append(max(float(np.trapezoid(np.maximum(curve[mask],0),x[mask])),0))
    total_area=sum(areas) or 1; percents=np.asarray(areas)/total_area*100; total_protein=float(row.total_protein)
    records=[]
    for (name,_,_),pct in zip(SERUM_FRACTIONS,percents):
        ref_pct,ref_abs=SERUM_REFERENCES[name]
        records.append({"Fractions":name,"%":f"{pct:.1f}","g/dL":f"{total_protein*pct/100:.2f}","Ref. %":ref_pct,"Ref. g/dL":ref_abs})
    records.append({"Fractions":"Total","%":"100.0","g/dL":f"{total_protein:.2f}","Ref. %":"100.0","Ref. g/dL":"6.4–8.3"})
    return pd.DataFrame(records)

def urine_fraction_table(row,total,total_label,reference):
    values=[row.Urine_Albumin_Percent,row.Urine_Alpha1_Percent,row.Urine_Alpha2_Percent,row.Urine_Beta_Percent,row.Urine_Gamma_Percent]
    records=[]
    for (name,_,_),pct in zip(URINE_FRACTIONS,values):
        absolute="미시행" if pd.isna(total) else f"{float(total)*float(pct)/100:.1f}"
        records.append({"Fractions":name,"%":f"{float(pct):.1f}",total_label:absolute,"Ref. %":"—",f"Ref. {total_label}":"—"})
    records.append({"Fractions":"Total","%":"100.0",total_label:"미시행" if pd.isna(total) else f"{float(total):.1f}","Ref. %":"100.0",f"Ref. {total_label}":reference})
    return pd.DataFrame(records)

def curve_components(row,coordinates,reference):
    if row is None: return []
    try: return components_from_row(row,coordinates,reference)
    except Exception: return []

def component_interpretation(curves,coordinates,components,morphology="none"):
    validation=validate_isub_pattern(curves,coordinates,components,morphology)
    if not validation["valid"]:
        return f"{validation['classification']} · {', '.join(validation['issues'])}"
    interpretations=[]
    for measurement in validation["measurements"]:
        positive=set(measurement["positive"])
        interpretations.append(next((clone for clone,channels in POSITIVE_CHANNELS.items() if channels==positive),None))
    endogenous=[(component,inferred) for component,inferred in zip(components,interpretations) if component.get("source","endogenous")=="endogenous"]
    therapeutic=[(component,inferred) for component,inferred in zip(components,interpretations) if component.get("source")=="daratumumab"]
    valid_morphologies={"separated_double_peaks","peak_plus_shoulder","partially_overlapping_asymmetric_doublet"}
    if len(endogenous)>=2:
        centers=[float(item[0]["center"]) for item in endogenous[:2]]; independent=abs(centers[0]-centers[1])>=.015
        if morphology in valid_morphologies and independent and all(item[1] for item in endogenous[:2]):
            return f"Biclonal pattern: {endogenous[0][1]} @ {centers[0]:.3f} + {endogenous[1][1]} @ {centers[1]:.3f} · {morphology}"
        return "Indeterminate complex/overlap pattern · Two independent components not sufficiently supported · Review required"
    if endogenous and therapeutic:
        distance=abs(float(endogenous[0][0]["center"])-float(therapeutic[0][0]["center"])); overlap_limit=max(float(endogenous[0][0].get("width",.012)),float(therapeutic[0][0].get("width",.010)))*2
        if distance<=overlap_limit: return f"Daratumumab + endogenous overlap pattern · {endogenous[0][1] or 'endogenous component indeterminate'} · Review required"
        return f"Two component pattern: {endogenous[0][1] or 'endogenous indeterminate'} + Daratumumab IgG-Kappa"
    if len(interpretations)==1 and interpretations[0]: return f"Curve-based candidate: {interpretations[0]}"
    if not components: return "No component metadata · Review required"
    return "Indeterminate complex pattern · Review required"

def isub_panel(title,array,index,row_data=None,coordinates=None,figsize=(11,5.8)):
    st.markdown(f"#### {title}")
    validity_columns={"Serum ISUB":("Serum_ISUB_Pattern_Valid","Serum_ISUB_Invalid_Reason"),"Spot Urine ISUB":("Urine_ISUB_Pattern_Valid","Urine_ISUB_Invalid_Reason"),"24-Hour Urine ISUB":("Urine_24h_ISUB_Pattern_Valid","Urine_24h_ISUB_Invalid_Reason")}
    valid_column,reason_column=validity_columns.get(title,(None,None))
    if row_data is not None and valid_column in row_data and str(row_data.get(valid_column))=="N":
        st.error(f"잘못된 합성 ISUB 패턴: {row_data.get(reason_column,'검증 실패')}. 안전을 위해 그래프를 표시하지 않습니다.")
        return
    if np.isnan(array[index]).all():
        st.info(f"{title} 미시행")
        return
    coordinates=x if coordinates is None else coordinates
    curves=array[index].astype(float); reference=curves[0]; components=curve_components(row_data,coordinates,reference)
    morphology=str(row_data.get("Biclonal_Morphology","none")) if row_data is not None else "none"
    validation=validate_isub_pattern(curves,coordinates,components,morphology)
    if not validation["valid"]:
        label="비특이적 감산 인공산물" if validation["classification"]=="Nonspecific subtraction artifact" else "잘못된 합성 ISUB 패턴"
        st.error(f"{label}: {', '.join(validation['issues'])}. 안전을 위해 그래프를 표시하지 않습니다.")
        return
    fig,axes=plt.subplots(2,3,figsize=figsize,sharex=True,sharey=True)
    ymax=max(float(np.nanmax(curves)),float(np.nanmax(reference)))*1.08; ymin=min(0,float(np.nanmin(curves)))*1.02
    for n,(ax,ch) in enumerate(zip(axes.flat,CHANNELS)):
        if n==0:
            ax.plot(coordinates,reference,color="#172033",lw=1.8,label="ELP reference")
            panel_title="ELP reference"
        else:
            treated=curves[n]; subtraction_mask=np.zeros(len(coordinates),dtype=bool); component_results=[]
            for component in components:
                result=quantify_component_subtraction(reference,treated,coordinates,component,components); component_results.append(result)
                if result["evaluable"] and result["valid"] and result["fraction"]>=.05:
                    subtraction_mask|=largest_centered_subtraction_region(reference,treated,coordinates,component,components)
            ax.plot(coordinates,treated,color="#d9534f",lw=1.1,ls="--",alpha=.58,label=f"{ch} treated",zorder=3)
            ax.plot(coordinates,reference,color="#172033",lw=1.5,label="ELP reference",zorder=4)
            evaluable=[result["fraction"] for result in component_results if result["evaluable"] and result["valid"]]
            score=max(evaluable,default=0)
            if not evaluable and components:
                panel_title=f"{ch} · 평가 불가"
                ax.text(.98,.08,"평가 불가",transform=ax.transAxes,ha="right",va="bottom",fontsize=8,color="#8a6424",fontweight="bold")
            elif subtraction_mask.any() and score>=.05:
                ax.fill_between(coordinates,treated,reference,where=subtraction_mask,color="#f3a19d",alpha=.38,label="Subtracted peak",zorder=2)
                if score < .80:
                    panel_title=f"{ch} · Partial reduction {100*score:.1f}%"
                    ax.text(.98,.08,"Incomplete pattern · Review",transform=ax.transAxes,ha="right",va="bottom",fontsize=8,color="#b36b00",fontweight="bold")
                else:
                    panel_title=f"{ch} · Subtraction {100*score:.1f}%"
            else:
                panel_title=f"{ch} · No subtraction"
                ax.text(.98,.08,"No subtraction",transform=ax.transAxes,ha="right",va="bottom",fontsize=8,color="#2e7d5b",fontweight="bold")
        ax.set_title(panel_title,loc="left",fontsize=10,fontweight="bold"); ax.grid(alpha=.12)
        ax.set_xlim(float(coordinates[0]),float(coordinates[-1])); ax.set_ylim(ymin,ymax)
        if n%3==0: ax.set_ylabel("상대 신호")
        if n>=3: ax.set_xlabel("정규화 이동거리")
        ax.legend(loc="upper right",fontsize=7,frameon=False)
    fig.suptitle(f"{title} · 6-Channel Immunosubtraction",fontsize=12,fontweight="bold",x=.01,ha="left"); fig.tight_layout()
    render_figure(fig)
    st.caption("Black solid line: identical ELP reference · Red dashed line: antiserum-treated trace · Shaded area: ELP peak shape delimited by a tangent-skimming baseline")
    st.markdown(f'<div class="rule-box"><b>{component_interpretation(curves,coordinates,components,morphology)}</b></div>',unsafe_allow_html=True)

def prob(pred_row,column):
    value=pred_row.get(column,np.nan); return float(value) if pd.notna(value) else np.nan

def previous_idx(idx):
    row=df.loc[idx]; hist=df[(df.patient_id==row.patient_id)&(df.Exam_Date<row.Exam_Date)].sort_values("Exam_Date")
    return None if hist.empty else int(hist.index[-1])

def priority_tone(value): return {"높음":"red","중간":"orange","낮음":"green"}.get(value,"gray")

def rationale(row,pred_row):
    items=[]; peak=prob(pred_row,"Peak_Present__p__Y")
    if peak>=.5: items.append(f"제한성 M-단백 성분 가능성이 {peak:.1%}로 추정됩니다.")
    prev=previous_idx(row.name)
    if prev is not None:
        delta=row.M_Protein_Level-df.loc[prev,"M_Protein_Level"]
        if delta>.2: items.append(f"이전 검사보다 M-단백 농도가 {delta:.2f} g/dL 증가했습니다.")
        elif delta<-.2: items.append(f"이전 검사보다 M-단백 농도가 {abs(delta):.2f} g/dL 감소했습니다.")
    if row.Daratumumab_Exposure=="Y": items.append("최근 Daratumumab 투여 이력이 있습니다.")
    if row.Daratumumab_MProtein_Overlap in ["PARTIAL","COMPLETE"]: items.append("치료 단클론항체와 환자 고유 M-단백의 중첩 가능성이 있습니다.")
    if row.Rule_Hypogamma=="Y": items.append("감마 분획이 0.5 g/dL 미만으로 저감마글로불린혈증 기준을 충족합니다.")
    if row.Rule_Selective=="Y": items.append("요 알부민, 알파-1, 베타 분획 합이 80%를 초과합니다.")
    if row.Serum_Urine_Discordance=="Y": items.append("혈청과 소변 전기영동 결과가 불일치합니다.")
    if not items: items.append("현재 검사에서 뚜렷한 고위험 변화가 확인되지 않습니다.")
    return items

def recommendation(row,pred_row):
    if row.Daratumumab_MProtein_Overlap=="COMPLETE": return "Daratumumab에 의한 치료 단클론항체 간섭 가능성이 있으며 환자 고유 M-단백과 완전히 겹칩니다. 자동 확정 판정을 보류하고 추가 검토 및 특이 확인검사를 권고합니다."
    if prob(pred_row,"Daratumumab_Interference_Probability")>=.5: return "Daratumumab 간섭 가능성이 있습니다. 투여 시점과 이전 검사 위치를 함께 확인하고 치료 단클론항체 간섭 여부를 우선 검토하십시오."
    if prob(pred_row,"ISUB_Required__p__Y")>=.5: return "신규 또는 변화된 제한성 성분이 의심됩니다. 저장 혈청을 이용한 ISUB 추가 검사와 우선 판독을 권고합니다."
    if row.Rule_Selective=="Y": return "선택적 단백뇨 기준을 충족합니다. 채뇨 완전성과 신장기능을 확인하고 임상 소견과 함께 판독하십시오."
    return "현재 결과는 정규 판독 대상으로 분류됩니다. 이전 검사 추세와 관련 검사결과를 함께 확인하십시오."

def status_for(key,value,row):
    if pd.isna(value): return "미시행"
    v=float(value); sex=row.sex
    ranges={"total_protein":(6.4,8.3),"albumin":(3.5,5.2),"globulin":(2.0,3.5),"A_G_ratio":(1.0,2.5),"IgG":(700,1600),"IgA":(70,400),"IgM":(40,230),"FLC_ratio":(.26,1.65),"creatinine":(.5,1.3),"eGFR":(60,999),"BUN":(7,20),"calcium":(8.5,10.5),"beta_2_microglobulin":(.5,3.0),"LD":(100,250),"CRP":(0,.5),"AST":(0,40),"ALT":(0,40),"ALP":(35,130),"GGT":(0,60),"total_bilirubin":(0,1.2)}
    if key=="hemoglobin": ranges[key]=(12 if sex=="F" else 13,17.5)
    if key=="ESR": ranges[key]=(0,30 if sex=="F" else 20)
    if key=="Spot_Urine_Protein_mg_dL": return "증가" if v>=30 else "기준 내"
    if key=="Urine_24h_Protein_mg_day": return "증가" if v>=150 else "기준 내"
    if key=="urine_protein_creatinine_ratio": return "증가" if v>=.2 else "기준 내"
    if key in ["free_kappa","free_lambda"]: return "참고치 확인"
    if key not in ranges: return "참고"
    lo,hi=ranges[key]
    return "감소" if v<lo else ("증가" if v>hi else "기준 내")

def lab_group(title,specs,row):
    html=[f"<h4>{title}</h4><table class='lab-table'><tr><th>Test Item</th><th>Result</th><th>Unit</th><th>Status</th></tr>"]
    for label,key,unit in specs:
        value=row.get(key,np.nan); state=status_for(key,value,row); shown="미시행" if pd.isna(value) else f"{float(value):,.2f}"
        cls="abnormal" if state not in ["기준 내","참고","참고치 확인","미시행"] else "normal"
        html.append(f"<tr><td>{label}</td><td class='{cls}'>{shown}</td><td>{unit}</td><td class='{cls}'>{state}</td></tr>")
    html.append("</table>"); st.markdown("".join(html),unsafe_allow_html=True)

@st.cache_resource
def baseline_bundle(): return joblib.load(ROOT/"models"/"baseline.joblib")

def uploaded_rule_result(frame,column,operator,threshold):
    if column not in frame: return pd.Series(["미입력"]*len(frame),index=frame.index)
    values=pd.to_numeric(frame[column],errors="coerce")
    positive=operator(values,threshold)
    return pd.Series(np.where(values.isna(),"미입력",np.where(positive,"예","아니오")),index=frame.index)

def workspace_rule_result(frame,column,operator,threshold):
    if column not in frame: return pd.Series(["NOT_TESTED"]*len(frame),index=frame.index)
    values=pd.to_numeric(frame[column],errors="coerce"); positive=operator(values,threshold)
    return pd.Series(np.where(values.isna(),"NOT_TESTED",np.where(positive,"Y","N")),index=frame.index)

def workspace_predictions(metadata,up_spep,up_upep):
    curve_dict={"spep":up_spep,"upep":up_upep}
    matrix,names=feature_matrix(metadata,curve_dict,return_names=True); bundle=baseline_bundle()
    aligned=pd.DataFrame(matrix,columns=names).reindex(columns=bundle["feature_names"],fill_value=0).to_numpy(np.float32)
    transformed=bundle["scaler"].transform(aligned)
    out=metadata[["patient_id","episode_id","split"]].copy()
    for target in bundle["targets"]:
        model=bundle["models"][target]; encoder=bundle["encoders"][target]
        probabilities=model.predict_proba(transformed); encoded=model.predict(transformed)
        out[target+"__pred"]=encoder.inverse_transform(encoded)
        for i,name in enumerate(encoder.classes_): out[f"{target}__p__{name}"]=probabilities[:,i]
    p=lambda column: out[column] if column in out else pd.Series(np.zeros(len(out)),index=out.index)
    out["Daratumumab_Only"]=p("Daratumumab_Interference_Class__p__Daratumumab_Only")
    out["Endogenous_MProtein_Only"]=p("Daratumumab_Interference_Class__p__Endogenous_MProtein_Only")
    out["Both_Daratumumab_and_MProtein"]=p("Daratumumab_Interference_Class__p__Both_Daratumumab_and_MProtein")
    out["Indeterminate_Overlap"]=p("Daratumumab_Interference_Class__p__Indeterminate_Overlap")
    out["Daratumumab_Interference_Probability"]=(out["Daratumumab_Only"]+out["Both_Daratumumab_and_MProtein"]+out["Indeterminate_Overlap"]).clip(0,1)
    out["Endogenous_M_Protein_Probability"]=(out["Endogenous_MProtein_Only"]+out["Both_Daratumumab_and_MProtein"]+out["Indeterminate_Overlap"]).clip(0,1)
    return out

def uploaded_workspace_data(metadata_file,curve_file):
    archive=None
    if curve_file is not None:
        curve_file.seek(0); archive=np.load(curve_file,allow_pickle=False)
    if metadata_file is not None:
        metadata_file.seek(0); uploaded=pd.read_csv(metadata_file,low_memory=False)
    elif archive is not None:
        curve_key="spep" if "spep" in archive.files else ("curves" if "curves" in archive.files else None)
        if curve_key is None: raise ValueError("CSV 없이 분석하려면 NPZ에 spep 또는 curves 배열이 필요합니다.")
        count=int(np.asarray(archive[curve_key]).shape[0])
        uploaded=pd.DataFrame({"patient_id":[f"업로드환자-{i+1:06d}" for i in range(count)],"episode_id":[f"업로드-{i+1:06d}" for i in range(count)]})
    else: raise ValueError("CSV 또는 NPZ 파일을 업로드해 주십시오.")
    if uploaded.empty: raise ValueError("업로드한 CSV에 검사 행이 없습니다.")
    if len(uploaded)>50000: raise ValueError("한 번에 분석할 수 있는 최대 행 수는 50,000건입니다.")

    public_mode=archive is not None and "curves" in archive.files and "spep" not in archive.files
    if public_mode and {"curve_index","label"}.issubset(uploaded.columns):
        success=uploaded.get("extraction_success",pd.Series(True,index=uploaded.index)).astype(str).str.lower().isin(["true","1","y"])
        uploaded=uploaded[success&pd.to_numeric(uploaded.curve_index,errors="coerce").ge(0)].copy().reset_index(drop=True)
        curve_indices=pd.to_numeric(uploaded.curve_index,errors="raise").astype(int).to_numpy()
        up_spep=np.asarray(archive["curves"],dtype=np.float32)[curve_indices]
    elif archive is not None:
        if "spep" not in archive.files: raise ValueError("NPZ에 spep 배열이 없습니다.")
        up_spep=np.asarray(archive["spep"],dtype=np.float32)
    else: up_spep=np.full((len(uploaded),300),np.nan,np.float32)

    n=len(uploaded)
    if up_spep.shape!=(n,300): raise ValueError(f"spep shape은 ({n}, 300)이어야 하며 현재 {up_spep.shape}입니다.")
    def array_or_nan(key,shape,fallback=None):
        if archive is None: return np.full(shape,np.nan,np.float32)
        source_key=key if key in archive.files else fallback
        if source_key is None or source_key not in archive.files: return np.full(shape,np.nan,np.float32)
        value=np.asarray(archive[source_key],dtype=np.float32)
        if value.shape!=shape: raise ValueError(f"{key} shape은 {shape}이어야 하며 현재 {value.shape}입니다.")
        return value
    up_upep=array_or_nan("upep",(n,300))
    up_serum=array_or_nan("serum_isub",(n,6,300),"isub")
    up_urine=array_or_nan("urine_isub",(n,6,300))
    up_urine24=array_or_nan("urine_24h_isub",(n,6,300))
    plot_x=np.asarray(archive["x"],dtype=np.float32) if archive is not None and "x" in archive.files else np.linspace(0,1,300,dtype=np.float32)
    if plot_x.shape!=(300,): raise ValueError(f"x shape은 (300,)이어야 하며 현재 {plot_x.shape}입니다.")

    uploaded=uploaded.reset_index(drop=True)
    if "patient_id" not in uploaded: uploaded["patient_id"]=[f"업로드환자-{i+1:06d}" for i in range(n)]
    if "episode_id" not in uploaded:
        source=uploaded["sample_key"] if "sample_key" in uploaded else pd.Series([f"업로드-{i+1:06d}" for i in range(n)])
        uploaded["episode_id"]=source.astype(str)
    uploaded["patient_id"]=uploaded["patient_id"].astype(str); uploaded["episode_id"]=uploaded["episode_id"].astype(str)
    if uploaded["episode_id"].duplicated().any(): uploaded["episode_id"]=[f"{eid}-ROW{i+1:06d}" for i,eid in enumerate(uploaded["episode_id"])]

    defaults={
        "split":"uploaded","episode_index":0,"days_since_previous":np.nan,"collection_datetime":pd.Timestamp.today().normalize().isoformat(),
        "age":0,"sex":"U","department":"미입력","setting":"UNKNOWN","domain_randomization":"UPLOADED",
        "total_protein":np.nan,"albumin":np.nan,"globulin":np.nan,"A_G_ratio":np.nan,"IgG":np.nan,"IgA":np.nan,"IgM":np.nan,
        "free_kappa":np.nan,"free_lambda":np.nan,"FLC_ratio":np.nan,"creatinine":np.nan,"eGFR":np.nan,"BUN":np.nan,"calcium":np.nan,
        "hemoglobin":np.nan,"WBC":np.nan,"platelet":np.nan,"MCV":np.nan,"beta_2_microglobulin":np.nan,"LD":np.nan,"CRP":np.nan,"ESR":np.nan,
        "AST":np.nan,"ALT":np.nan,"ALP":np.nan,"GGT":np.nan,"total_bilirubin":np.nan,"urine_creatinine":np.nan,"urine_protein_creatinine_ratio":np.nan,
        "Spot_Urine_Protein_mg_dL":np.nan,"Urine_24h_Protein_mg_day":np.nan,"Urine_Albumin_Percent":np.nan,"Urine_Alpha1_Percent":np.nan,
        "Urine_Alpha2_Percent":np.nan,"Urine_Beta_Percent":np.nan,"Urine_Gamma_Percent":np.nan,"Gamma_Fraction_g_dL":np.nan,
        "Urine_Specimen_Type":"SPOT","Urine_Collection_Complete":"NOT_TESTED","Urine_Volume_mL":np.nan,"Collection_Duration_hours":np.nan,
        "Peak_Present":"N","EP_State":"NOT_AVAILABLE","Clone_Type":"None","M_Protein_Level":0.0,"ISUB_Required":"N","Review_Priority":"ROUTINE",
        "Serum_Urine_Discordance":"N","Artifact_Present":"N","Daratumumab_Exposure":"N","Days_Since_Last_Dose":np.nan,
        "Daratumumab_Interference_Class":"Neither","Daratumumab_MProtein_Overlap":"NONE","Suspected_Therapeutic_mAb_Interference":"N",
        "Endogenous_M_Protein_Present":"N","prior_peak_position":np.nan,"prior_m_protein":np.nan,"Biclonal_Morphology":"none",
        "Serum_ISUB_Pattern_Valid":"Y","Serum_ISUB_Invalid_Reason":"","Urine_ISUB_Pattern_Valid":"Y","Urine_ISUB_Invalid_Reason":"",
        "Urine_24h_ISUB_Pattern_Valid":"Y","Urine_24h_ISUB_Invalid_Reason":"",
    }
    for column,value in defaults.items():
        if column not in uploaded: uploaded[column]=value
    inferred={
        "UPEP_Performed":~np.isnan(up_upep).all(axis=1),"Serum_ISUB_Performed":~np.isnan(up_serum).all(axis=(1,2)),
        "Urine_ISUB_Performed":~np.isnan(up_urine).all(axis=(1,2)),"Urine_24h_ISUB_Performed":~np.isnan(up_urine24).all(axis=(1,2)),
    }
    for column,performed in inferred.items():
        if column not in uploaded: uploaded[column]=np.where(performed,"Y","N")
    if "ISUB_Performed" not in uploaded: uploaded["ISUB_Performed"]=uploaded["Serum_ISUB_Performed"]

    uploaded["Rule_Hypogamma"]=workspace_rule_result(uploaded,"Gamma_Fraction_g_dL",lambda v,t:v<t,.5)
    uploaded["Rule_Spot_Increased"]=workspace_rule_result(uploaded,"Spot_Urine_Protein_mg_dL",lambda v,t:v>=t,30)
    uploaded["Rule_24h_Increased"]=workspace_rule_result(uploaded,"Urine_24h_Protein_mg_day",lambda v,t:v>=t,150)
    needed=["Urine_Albumin_Percent","Urine_Alpha1_Percent","Urine_Beta_Percent"]
    selective_sum=uploaded[needed].apply(pd.to_numeric,errors="coerce").sum(axis=1,min_count=3)
    uploaded["Selective_Rule_Sum_Percent"]=selective_sum
    uploaded["Rule_Selective"]=np.where(selective_sum.isna(),"NOT_TESTED",np.where(selective_sum>80,"Y","N"))
    uploaded["Patient_Display_Name"]=uploaded.get("Patient_Display_Name",uploaded.patient_id.map(synthetic_name))
    uploaded["Department_Display"]=uploaded.department.map(DEPARTMENT_MAP).fillna(uploaded.department)
    uploaded["Test_Type_Display"]=uploaded.apply(test_type,axis=1)
    uploaded["Exam_Date"]=pd.to_datetime(uploaded.collection_datetime,errors="coerce").fillna(pd.Timestamp.today().normalize())
    uploaded["Exam_Date_Display"]=uploaded.Exam_Date.dt.strftime("%Y-%m-%d")
    uploaded["Priority_Display"]=uploaded.Review_Priority.map(PRIORITY_MAP).fillna("불확실")
    predictions=workspace_predictions(uploaded,up_spep,up_upep)
    return uploaded,plot_x,up_spep,up_upep,up_serum,up_urine,up_urine24,predictions

def render_uploaded_analysis(metadata_file,curve_file):
    st.markdown('<div class="app-title">업로드 데이터 분석</div><div class="app-sub">업로드 파일은 현재 세션 메모리에서만 처리되며 프로젝트 데이터에 저장하지 않습니다.</div>',unsafe_allow_html=True)
    uploaded_archive=None; public_harvard_mode=False; public_spep=None; public_curve_indices=None
    if curve_file is not None:
        try:
            curve_file.seek(0)
            uploaded_archive=np.load(curve_file,allow_pickle=False)
        except Exception as exc: st.error(f"NPZ 파일을 읽을 수 없습니다: {exc}"); return
    if metadata_file is not None:
        try:
            metadata_file.seek(0)
            uploaded=pd.read_csv(metadata_file,low_memory=False)
        except Exception as exc: st.error(f"CSV 파일을 읽을 수 없습니다: {exc}"); return
    elif uploaded_archive is not None:
        curve_key="spep" if "spep" in uploaded_archive.files else ("curves" if "curves" in uploaded_archive.files else None)
        if curve_key is None:
            st.error("CSV 없이 분석하려면 NPZ에 spep 또는 curves 배열이 필요합니다."); return
        curve_count=int(np.asarray(uploaded_archive[curve_key]).shape[0])
        uploaded=pd.DataFrame({"patient_id":[f"업로드환자-{i+1:06d}" for i in range(curve_count)],"episode_id":[f"업로드-{i+1:06d}" for i in range(curve_count)]})
        st.warning("CSV가 없어 환자정보와 연관검사는 미입력으로 처리합니다. 곡선 기반 결과만 참고하십시오.")
    else:
        st.error("CSV 또는 NPZ 파일을 업로드해 주십시오."); return
    if uploaded_archive is not None:
        public_harvard_mode="curves" in uploaded_archive.files and "spep" not in uploaded_archive.files and {"curve_index","label"}.issubset(uploaded.columns)
        if public_harvard_mode:
            success=uploaded.get("extraction_success",pd.Series(True,index=uploaded.index)).astype(str).str.lower().isin(["true","1","y"])
            uploaded=uploaded[success&pd.to_numeric(uploaded.curve_index,errors="coerce").ge(0)].copy().reset_index(drop=True)
            public_curve_indices=pd.to_numeric(uploaded.curve_index,errors="raise").astype(int).to_numpy()
            public_spep=np.asarray(uploaded_archive["curves"],dtype=np.float32)[public_curve_indices]
    if len(uploaded)==0: st.error("업로드한 CSV에 검사 행이 없습니다."); return
    if len(uploaded)>50000: st.error("한 번에 분석할 수 있는 최대 행 수는 50,000건입니다."); return
    if "episode_id" not in uploaded: uploaded["episode_id"]=[f"업로드-{i+1:06d}" for i in range(len(uploaded))]
    if "patient_id" not in uploaded: uploaded["patient_id"]=[f"가상환자-{i+1:06d}" for i in range(len(uploaded))]
    def uploaded_label(i):
        r=uploaded.iloc[int(i)]; sample=str(r.get("sample_key",r["episode_id"])); diagnosis=str(r.get("label","분류 미입력"))
        return f"{r['patient_id']} · {sample} · {diagnosis}"
    identity_text=f"{len(uploaded)}|{uploaded.iloc[0].get('sample_key',uploaded.iloc[0]['episode_id'])}|{uploaded.iloc[-1].get('sample_key',uploaded.iloc[-1]['episode_id'])}"
    upload_identity=hashlib.blake2b(identity_text.encode(),digest_size=6).hexdigest()
    selected=int(st.selectbox("분석할 업로드 검사 선택",options=list(range(len(uploaded))),format_func=uploaded_label,key=f"업로드검사행_{upload_identity}"))
    chosen=uploaded.iloc[selected]
    st.caption(f"선택 행 {selected+1:,}/{len(uploaded):,} · Patient {chosen['patient_id']} · Sample {chosen.get('sample_key',chosen['episode_id'])}")
    gamma=uploaded_rule_result(uploaded,"Gamma_Fraction_g_dL",lambda v,t:v<t,.5)
    spot=uploaded_rule_result(uploaded,"Spot_Urine_Protein_mg_dL",lambda v,t:v>=t,30)
    urine24_rule=uploaded_rule_result(uploaded,"Urine_24h_Protein_mg_day",lambda v,t:v>=t,150)
    needed=["Urine_Albumin_Percent","Urine_Alpha1_Percent","Urine_Beta_Percent"]
    if all(c in uploaded for c in needed):
        selective_sum=uploaded[needed].apply(pd.to_numeric,errors="coerce").sum(axis=1,min_count=3)
        selective=pd.Series(np.where(selective_sum.isna(),"미입력",np.where(selective_sum>80,"예","아니오")),index=uploaded.index)
    else: selective_sum=pd.Series(np.nan,index=uploaded.index); selective=pd.Series("미입력",index=uploaded.index)
    st.markdown("### 기준 기반 판정")
    st.dataframe(pd.DataFrame({"판정 항목":["저감마글로불린혈증","단일뇨 단백 증가","24시간뇨 단백 증가","선택적 단백뇨"],"결과":[gamma.iloc[selected],spot.iloc[selected],urine24_rule.iloc[selected],selective.iloc[selected]],"기준":["감마 분획 < 0.5 g/dL","단일뇨 단백 ≥ 30 mg/dL","24시간뇨 단백 ≥ 150 mg/일","알부민 + α1 + β > 80%"]}),width="stretch",hide_index=True)
    if uploaded_archive is None:
        st.info("곡선 NPZ 파일을 함께 업로드하면 SPEP/UPEP/ISUB 표시와 AI 판독 지원을 수행할 수 있습니다."); return
    try:
        curves=uploaded_archive; n=len(uploaded)
        if public_harvard_mode:
            bundle=joblib.load(ROOT/"models"/"external_curve_only.joblib"); model=bundle["model"]
            probabilities=model.predict_proba(public_spep); predicted=model.predict(public_spep)
            confidence=float(np.max(probabilities[selected])); truth=str(uploaded.iloc[selected].label)
            st.markdown("### 공개 임상 SPEP 외부모델 판독")
            st.dataframe(pd.DataFrame([{"항목":"공개 데이터 원분류","결과":truth,"확률":"—"},{"항목":"Synthetic 학습 curve-only 모델","결과":str(predicted[selected]),"확률":f"{confidence:.1%}"},{"항목":"곡선 추출 품질","결과":str(uploaded.iloc[selected].get('quality','미입력')),"확률":"—"}]),width="stretch",hide_index=True)
            st.warning("이 화면은 독립 외부검증 재현용입니다. Synthetic ontology에 HYPOPROTEINEMIC class가 없어 해당 분류는 최초 모델이 직접 예측할 수 없습니다.")
            plot_x=np.linspace(0,1,300); selected_curve=np.asarray(public_spep[selected],dtype=np.float32)
            curve_index=int(public_curve_indices[selected]); sample_key=str(uploaded.iloc[selected].get("sample_key",uploaded.iloc[selected].episode_id))
            curve_fingerprint=hashlib.blake2b(selected_curve.tobytes(),digest_size=6).hexdigest()
            st.markdown(f"#### Harvard densitogram-derived SPEP curve · {sample_key}")
            st.caption(f"NPZ curve_index {curve_index} · curve fingerprint {curve_fingerprint}")
            fig,ax=plt.subplots(figsize=(8,3.2)); ax.plot(plot_x,selected_curve,color="#176b87"); ax.set(xlabel="정규화 이동거리",ylabel="면적 정규화 신호"); render_figure(fig)
            st.info("이 공개 데이터에는 UPEP, ISUB, Daratumumab, longitudinal history가 없어 해당 패널은 평가할 수 없습니다.")
            return
        if "spep" not in curves.files: raise ValueError("NPZ에 spep 배열이 없습니다.")
        up_spep=np.asarray(curves["spep"],dtype=np.float32)
        if up_spep.shape!=(n,300): raise ValueError(f"spep shape은 ({n}, 300)이어야 하며 현재 {up_spep.shape}입니다.")
        up_upep=np.asarray(curves["upep"],dtype=np.float32) if "upep" in curves.files else np.full((n,300),np.nan,np.float32)
        if up_upep.shape!=(n,300): raise ValueError(f"upep shape은 ({n}, 300)이어야 합니다.")
        curve_dict={"spep":up_spep,"upep":up_upep}
        matrix,names=feature_matrix(uploaded,curve_dict,return_names=True); bundle=baseline_bundle()
        aligned=pd.DataFrame(matrix,columns=names).reindex(columns=bundle["feature_names"],fill_value=0).to_numpy(np.float32)
        transformed=bundle["scaler"].transform(aligned); ai_rows=[]
        task_kr={"Peak_Present":"M-Protein Present","EP_State":"Electrophoresis Pattern","ISUB_Required":"ISUB Recommendation","Review_Priority":"Review Priority","Daratumumab_Interference_Class":"Daratumumab Classification","Urine_Proteinuria_Type":"Urine Proteinuria Pattern","Serum_Urine_Discordance":"Serum–Urine Discordance"}
        for target in bundle["targets"]:
            model=bundle["models"][target]; encoder=bundle["encoders"][target]; probabilities=model.predict_proba(transformed); pred_class=model.predict(transformed)
            predicted=encoder.inverse_transform(pred_class)[selected]; confidence=float(probabilities[selected,pred_class[selected]])
            ai_rows.append({"판독 항목":task_kr[target],"AI 결과":translate(predicted),"확률":f"{confidence:.1%}"})
        st.markdown("### AI 기반 판독 지원"); st.dataframe(pd.DataFrame(ai_rows),width="stretch",hide_index=True)
        plot_x=np.linspace(0,1,300); left,right=st.columns(2)
        with left:
            st.markdown("#### 업로드 SPEP 곡선"); fig,ax=plt.subplots(figsize=(6,3)); ax.plot(plot_x,up_spep[selected],color="#176b87"); ax.set(xlabel="정규화 이동거리",ylabel="상대 신호"); render_figure(fig)
        with right:
            st.markdown("#### 업로드 UPEP 곡선")
            if np.isnan(up_upep[selected]).all(): st.info("UPEP 미입력")
            else:
                fig,ax=plt.subplots(figsize=(6,3)); ax.plot(plot_x,up_upep[selected],color="#7357a5"); ax.set(xlabel="정규화 이동거리",ylabel="상대 신호"); render_figure(fig)
        isub_keys=[("Serum ISUB","serum_isub" if "serum_isub" in curves.files else "isub"),("Spot Urine ISUB","urine_isub"),("24-Hour Urine ISUB","urine_24h_isub")]
        upload_isub_tabs=st.tabs([title for title,_ in isub_keys])
        for tab,(title,key) in zip(upload_isub_tabs,isub_keys):
            with tab:
                if key not in curves.files: st.info(f"{title} 미입력")
                else: isub_panel(title,np.asarray(curves[key],dtype=float),selected,row_data=uploaded.iloc[selected],coordinates=plot_x)
    except Exception as exc: st.error(f"곡선 또는 AI 분석 중 오류가 발생했습니다: {exc}")


def render_upload_landing():
    st.markdown('<div class="app-title">전기영동 데이터 분석</div><div class="app-sub">가상 또는 적절히 비식별화된 검사 파일을 업로드하여 곡선과 판독지원 결과를 확인합니다.</div>',unsafe_allow_html=True)
    st.markdown("### 분석 절차")
    steps=st.columns(3,gap="large")
    for column,(number,title,body) in zip(steps,[
        ("1","파일 준비","검사정보 CSV와 300좌표 곡선 NPZ를 준비합니다."),
        ("2","형식 검사","행 수와 배열 크기, 필수 곡선의 존재 여부를 확인합니다."),
        ("3","결과 확인","환자별 SPEP·UPEP·ISUB와 AI·기준값 기반 결과를 확인합니다."),
    ]):
        with column:
            st.markdown(f'<div class="info-card tone-blue"><div class="label">STEP {number}</div><div class="value">{title}</div><div style="font-size:.84rem;color:#617083;margin-top:7px">{body}</div></div>',unsafe_allow_html=True)
    st.markdown("### 업로드 파일 구성")
    st.dataframe(pd.DataFrame([
        {"파일":"검사정보 CSV","필수 여부":"권장","내용":"환자·검사 ID, 기본정보, 연관검사와 과거력. CSV만 업로드하면 기준값 기반 판정을 수행합니다."},
        {"파일":"곡선 NPZ","필수 여부":"AI 분석 시 필수","내용":"spep(N×300) 필수, upep(N×300) 및 serum/urine ISUB(N×6×300) 선택"},
    ]),width="stretch",hide_index=True)
    st.info("CSV와 NPZ의 행 순서는 서로 같아야 합니다. NPZ만 업로드할 수도 있지만 이 경우 환자정보와 연관검사는 미입력으로 처리됩니다.")
    st.markdown("### 지원하는 NPZ 배열 이름")
    st.code("spep, upep, serum_isub, urine_isub, urine_24h_isub, x",language="text")
    st.caption("NPZ는 NumPy 압축 배열 형식입니다. 확장자는 .npz이며 .ntz가 아닙니다.")


def render_practical_workspace(idx,row,pred_row,prev):
    """Task-oriented review screen; research controls stay out of the main flow."""
    ai_priority=PRIORITY_MAP.get(str(pred_row["Review_Priority__pred"]),"불확실")
    ai_isub=translate(pred_row["ISUB_Required__pred"])
    peak_p=prob(pred_row,"Peak_Present__p__Y"); isub_p=prob(pred_row,"ISUB_Required__p__Y")
    dara_p=prob(pred_row,"Daratumumab_Interference_Probability"); disc_p=prob(pred_row,"Serum_Urine_Discordance__p__Y")
    sex_label="여성" if row.sex=="F" else "남성"
    st.markdown('<div class="app-title">전기영동 판독 워크스테이션</div>',unsafe_allow_html=True)
    st.markdown(
        f'<div class="patient-strip"><span class="name">{row.Patient_Display_Name}</span>'
        f'<span class="meta">Patient ID · {row.patient_id}</span><span class="meta">Accession · {row.episode_id}</span><span class="meta">{int(row.age)}세 · {sex_label}</span>'
        f'<span class="meta">{row.Department_Display} · {"입원" if row.setting=="INPATIENT" else "외래"}</span>'
        f'<span class="meta">{row.Exam_Date_Display}</span><span class="meta">{row.Test_Type_Display}</span></div>',
        unsafe_allow_html=True,
    )

    decision_key=f"lis_status_{row.episode_id}"; audit_key=f"lis_audit_{row.episode_id}"
    report_state=st.session_state.get(decision_key,"미판독")
    def record_lis_action(action,status):
        st.session_state[decision_key]=status
        audit=list(st.session_state.get(audit_key,[]))
        audit.append({"시각":pd.Timestamp.now().strftime("%H:%M:%S"),"사용자":"DEMO-TECH","작업":action,"상태":status})
        st.session_state[audit_key]=audit[-20:]
        st.rerun()
    with st.container(border=True):
        toolbar=st.columns([1.15,1,1,1,1.15,1.3],gap="small",vertical_alignment="center")
        toolbar[0].markdown(f'<div class="lis-label">LIS Result Status</div><div class="lis-value">{report_state}</div>',unsafe_allow_html=True)
        if toolbar[1].button("임시저장",width="stretch",key=f"draft_{row.episode_id}"): record_lis_action("결과 임시저장","작성 중")
        if toolbar[2].button("판독 보류",width="stretch",key=f"hold_{row.episode_id}"): record_lis_action("판독 보류","보류")
        if toolbar[3].button("추가검사",width="stretch",key=f"addtest_{row.episode_id}"): record_lis_action("ISUB 추가 요청","추가검사 대기")
        if toolbar[4].button("전문의 검토",width="stretch",key=f"consult_{row.episode_id}"): record_lis_action("전문의 검토 요청","전문의 검토 대기")
        if toolbar[5].button("최종 승인·보고",type="primary",width="stretch",key=f"verify_{row.episode_id}"): record_lis_action("최종 승인 및 LIS 보고","최종 승인")

    status_cols=st.columns(5,gap="small")
    status_values=[
        ("Review Priority",ai_priority,priority_tone(ai_priority)),
        ("M-Protein",f"{peak_p:.1%}","orange" if peak_p>=.5 else "green"),
        ("ISUB Recommendation",f"{ai_isub} · {isub_p:.1%}","orange" if ai_isub=="예" else "green"),
        ("Daratumumab",f"{dara_p:.1%}","purple" if dara_p>=.5 else "gray"),
        ("Serum–Urine",f"{'예' if disc_p>=.5 else '아니오'} · {disc_p:.1%}","orange" if disc_p>=.5 else "green"),
    ]
    for column,(label,value,tone) in zip(status_cols,status_values):
        with column: card(label,value,tone)
    st.write("")

    rec=recommendation(row,pred_row)
    with st.container(border=True):
        st.markdown("### Interpretive Comment / Final Report")
        report_code,report_comment=st.columns([1.15,4],gap="large",vertical_alignment="top")
        with report_code:
            st.selectbox("Result code",["검토 필요","단클론성 성분 의심","다클론성 변화","추가검사 권고","특이소견 없음"],key=f"result_code_{row.episode_id}")
            st.caption(f"Accession {row.episode_id}\n\nSpecimen SERUM")
        with report_comment:
            st.text_area("Interpretive comment",value=rec,height=125,key=f"report_comment_{row.episode_id}",label_visibility="collapsed")

    review,decision=st.columns([3.55,1],gap="large",vertical_alignment="top")
    with review:
        with st.container(border=True):
            st.markdown("#### Current / Previous SPEP")
            fig,ax=plt.subplots(figsize=(10.5,3.25))
            ax.plot(x,spep[idx].astype(float),label=f"Current · {row.Exam_Date_Display}",color="#176b87",lw=2.2)
            if prev is not None:
                prior=df.loc[prev]
                ax.plot(x,spep[prev].astype(float),label=f"Previous · {prior.Exam_Date_Display}",color="#9aa7b4",lw=1.5)
            add_fraction_guides(ax,SERUM_FRACTIONS); ax.legend(frameon=False,loc="upper right"); render_figure(fig)

        detail_tabs=st.tabs(["ISUB","UPEP","검사결과","판독 근거","과거 검사"])
        with detail_tabs[0]:
            available=[]
            if row.Serum_ISUB_Performed=="Y": available.append(("Serum ISUB",serum_isub))
            if row.Urine_ISUB_Performed=="Y": available.append(("Spot Urine ISUB",urine_isub))
            if row.Urine_24h_ISUB_Performed=="Y": available.append(("24-Hour Urine ISUB",urine24_isub))
            if not available: st.info("이 검사 회차에서는 ISUB를 시행하지 않았습니다.")
            else:
                test_tabs=st.tabs([name for name,_ in available])
                for tab,(name,array) in zip(test_tabs,available):
                    with tab: isub_panel(name,array,idx,row_data=row,figsize=(10.5,5.4))
        with detail_tabs[1]:
            urine_name="24-Hour Urine Protein Electrophoresis (UPEP)" if row.Urine_Specimen_Type=="24H" else "Spot Urine Protein Electrophoresis (UPEP)"
            st.markdown(f"#### {urine_name}")
            if np.isnan(upep[idx]).all(): st.info("이 검사 회차에서는 UPEP를 시행하지 않았습니다.")
            else:
                fig,ax=plt.subplots(figsize=(10.5,3)); ax.plot(x,upep[idx].astype(float),color="#7357a5",lw=1.9); add_fraction_guides(ax,URINE_FRACTIONS); render_figure(fig)
                if row.Urine_Specimen_Type=="24H":
                    st.dataframe(urine_fraction_table(row,row.Urine_24h_Protein_mg_day,"mg/24h","< 150"),width="stretch",hide_index=True)
                else:
                    st.dataframe(urine_fraction_table(row,row.Spot_Urine_Protein_mg_dL,"mg/dL","< 30"),width="stretch",hide_index=True)
        with detail_tabs[2]:
            quick=pd.DataFrame([
                ("Total Protein",f"{row.total_protein:.2f} g/dL",status_for("total_protein",row.total_protein,row)),
                ("Albumin",f"{row.albumin:.2f} g/dL",status_for("albumin",row.albumin,row)),
                ("Gamma Fraction",f"{row.Gamma_Fraction_g_dL:.2f} g/dL","Low" if row.Rule_Hypogamma=="Y" else "Within criterion"),
                ("IgG / IgA / IgM",f"{row.IgG:.0f} / {row.IgA:.0f} / {row.IgM:.0f} mg/dL","Review"),
                ("Free Kappa / Lambda",f"{row.free_kappa:.1f} / {row.free_lambda:.1f} mg/L","Ratio "+f"{row.FLC_ratio:.2f}"),
                ("Creatinine / eGFR",f"{row.creatinine:.2f} mg/dL / {row.eGFR:.0f}",status_for("creatinine",row.creatinine,row)),
                ("Hemoglobin / Calcium",f"{row.hemoglobin:.1f} g/dL / {row.calcium:.1f} mg/dL","Review"),
                ("Urine Protein",("미시행" if pd.isna(row.Urine_24h_Protein_mg_day) else f"{row.Urine_24h_Protein_mg_day:.0f} mg/24h"),translate(row.Rule_24h_Increased)),
            ],columns=["Test Item","Result","Status"])
            st.dataframe(quick,width="stretch",hide_index=True)
            with st.expander("전체 검사결과 보기"):
                groups=[("Proteins and Immunoglobulins",[("Total Protein","total_protein","g/dL"),("Albumin","albumin","g/dL"),("Globulin","globulin","g/dL"),("Immunoglobulin G","IgG","mg/dL"),("Immunoglobulin A","IgA","mg/dL"),("Immunoglobulin M","IgM","mg/dL")]),
                        ("Renal / Urine",[("Creatinine","creatinine","mg/dL"),("eGFR","eGFR","mL/min/1.73m²"),("Spot Urine Protein","Spot_Urine_Protein_mg_dL","mg/dL"),("24-Hour Urine Protein","Urine_24h_Protein_mg_day","mg/24h")])]
                for title,specs in groups: lab_group(title,specs,row)
        with detail_tabs[3]:
            evidence_left,evidence_right=st.columns(2,gap="large")
            with evidence_left:
                st.markdown("#### Rule engine")
                rules=pd.DataFrame([
                    ("Hypogammaglobulinemia",translate(row.Rule_Hypogamma)),
                    ("Spot urine increased",translate(row.Rule_Spot_Increased)),
                    ("24-hour urine increased",translate(row.Rule_24h_Increased)),
                    ("Selective proteinuria",translate(row.Rule_Selective)),
                ],columns=["Rule","Result"])
                st.dataframe(rules,width="stretch",hide_index=True)
            with evidence_right:
                st.markdown("#### AI evidence")
                for label,score in [("M-Protein",peak_p),("ISUB",isub_p),("Daratumumab",dara_p),("Serum–urine discordance",disc_p)]:
                    st.progress(float(np.clip(score,0,1)),text=f"{label} · {score:.1%}")
            st.markdown("#### 판단 근거")
            for item in rationale(row,pred_row): st.markdown(f"- {item}")
        with detail_tabs[4]:
            hist=df[df.patient_id.eq(row.patient_id)].sort_values("Exam_Date")
            history=pd.DataFrame({"Exam Date":hist.Exam_Date_Display,"Test Items":hist.Test_Type_Display,"EP Pattern":hist.EP_State.map(EP_MAP),"M-Protein (g/dL)":hist.M_Protein_Level.round(2),"ISUB":hist.Serum_ISUB_Performed.map(YESNO),"Daratumumab":hist.Daratumumab_Interference_Class.map(DARA_MAP),"Priority":hist.Priority_Display})
            st.dataframe(history,width="stretch",hide_index=True)

    with decision:
        with st.container(border=True):
            st.markdown("#### LIS Case Status")
            current_status=st.session_state.get(decision_key,"미판독")
            st.markdown(f'<div class="decision-state">결과 상태 · {current_status}</div>',unsafe_allow_html=True)
            st.markdown(f"**Accession**  \n{row.episode_id}")
            st.markdown("**Specimen**  \nSERUM")
        with st.container(border=True):
            st.markdown("#### Audit trail")
            audit=st.session_state.get(audit_key,[])
            if audit: st.dataframe(pd.DataFrame(audit[-4:]),width="stretch",hide_index=True)
            else: st.caption("아직 기록된 LIS 작업이 없습니다.")

uploaded_metadata=None; uploaded_curves=None
sample_csv=ROOT/"examples"/"upload_demo"/"virtual_patients_demo.csv"
sample_npz=ROOT/"examples"/"upload_demo"/"virtual_curves_demo.npz"
with st.sidebar:
    st.markdown("## 데이터 입력")
    st.caption(f"Build {APP_VERSION}")
    data_mode=st.radio("데이터 소스",["파일 업로드","내장 시연 데이터"],index=0)
    if data_mode=="파일 업로드":
        uploaded_metadata=st.file_uploader("검사정보 CSV",type=["csv"],help="환자·검사정보와 연관검사를 행 단위로 입력합니다.")
        uploaded_curves=st.file_uploader("곡선 데이터 NPZ",type=["npz"],help="spep(N×300) 배열은 필수이며 UPEP와 ISUB 배열은 선택입니다.")
        template_source=sample_csv if sample_csv.exists() else ROOT/"data"/"episodes.csv"
        if template_source.exists():
            template_bytes=pd.read_csv(template_source,nrows=0).to_csv(index=False).encode("utf-8-sig")
            st.download_button("CSV 입력 양식 내려받기",template_bytes,"EP_Assist_입력양식.csv","text/csv",width="stretch")
        if sample_csv.exists(): st.download_button("예제 CSV 내려받기",sample_csv.read_bytes(),sample_csv.name,"text/csv",width="stretch")
        if sample_npz.exists(): st.download_button("예제 NPZ 내려받기",sample_npz.read_bytes(),sample_npz.name,"application/octet-stream",width="stretch")
        st.caption("CSV만 업로드하면 기준값 기반 결과를, CSV+NPZ 또는 NPZ만 업로드하면 곡선과 AI 결과를 확인할 수 있습니다.")

if data_mode=="파일 업로드" and uploaded_metadata is None and uploaded_curves is None:
    render_upload_landing(); st.stop()

try:
    if data_mode=="파일 업로드":
        df,x,spep,upep,serum_isub,urine_isub,urine24_isub,pred=uploaded_workspace_data(uploaded_metadata,uploaded_curves)
        dataset_scope="업로드 데이터"
    else:
        df,x,spep,upep,serum_isub,urine_isub,urine24_isub,pred=load_data()
        dataset_scope="내장 시연 데이터"
    pred_index=pred.set_index("episode_id")
except FileNotFoundError:
    st.error("내장 시연 데이터가 이 배포본에 포함되어 있지 않습니다. 왼쪽에서 ‘파일 업로드’를 선택하고 제공된 예제 CSV·NPZ를 사용해 주십시오.")
    st.stop()
except Exception as exc:
    st.error(f"데이터를 공통 판독 워크스테이션으로 불러오지 못했습니다: {exc}")
    st.stop()

with st.sidebar:
    st.markdown("## 환자 및 검사 목록")
    st.caption(f"{dataset_scope} · {df.patient_id.nunique():,}명 · {len(df):,}건")
    search=st.text_input("환자 검색",placeholder="환자명 또는 환자번호")
    departments=["전체"]+sorted(df.Department_Display.unique().tolist())
    selected_depts=st.multiselect("진료과 선택",departments,default=["전체"])
    test_options=["전체","SPEP","UPEP","Serum ISUB","Spot Urine ISUB","24-Hour Urine ISUB"]
    selected_test=st.selectbox("Test Items",test_options)
    date_value=st.date_input("날짜 범위 선택",value=(df.Exam_Date.min().date(),df.Exam_Date.max().date()),min_value=df.Exam_Date.min().date(),max_value=df.Exam_Date.max().date())
    selected_priority=st.selectbox("우선순위 선택",["전체","높음","중간","낮음"])
    dara_filter=st.selectbox("Daratumumab 관련 필터",["전체","Daratumumab 의심","M-단백 의심","중첩 불확실"])
    special=st.multiselect("특이 패턴 필터",["저감마글로불린혈증","선택적 단백뇨","혈청–소변 불일치","인공산물 의심"])
    filtered=df.copy()
    if search:
        q=search.strip().lower(); filtered=filtered[filtered.Patient_Display_Name.str.lower().str.contains(q,regex=False)|filtered.patient_id.str.lower().str.contains(q,regex=False)]
    if "전체" not in selected_depts and selected_depts: filtered=filtered[filtered.Department_Display.isin(selected_depts)]
    if selected_test=="UPEP": filtered=filtered[filtered.UPEP_Performed.eq("Y")]
    elif selected_test=="Serum ISUB": filtered=filtered[filtered.Serum_ISUB_Performed.eq("Y")]
    elif selected_test=="Spot Urine ISUB": filtered=filtered[filtered.Urine_ISUB_Performed.eq("Y")]
    elif selected_test=="24-Hour Urine ISUB": filtered=filtered[filtered.Urine_24h_ISUB_Performed.eq("Y")]
    if len(date_value)==2: filtered=filtered[filtered.Exam_Date.dt.date.between(date_value[0],date_value[1])]
    if selected_priority!="전체": filtered=filtered[filtered.Priority_Display.eq(selected_priority)]
    if dara_filter=="Daratumumab 의심": filtered=filtered[filtered.Suspected_Therapeutic_mAb_Interference.eq("Y")]
    elif dara_filter=="M-단백 의심": filtered=filtered[filtered.Endogenous_M_Protein_Present.eq("Y")]
    elif dara_filter=="중첩 불확실": filtered=filtered[filtered.Daratumumab_MProtein_Overlap.isin(["PARTIAL","COMPLETE"])]
    if special:
        mask=pd.Series(False,index=filtered.index)
        if "저감마글로불린혈증" in special: mask|=filtered.Rule_Hypogamma.eq("Y")
        if "선택적 단백뇨" in special: mask|=filtered.Rule_Selective.eq("Y")
        if "혈청–소변 불일치" in special: mask|=filtered.Serum_Urine_Discordance.eq("Y")
        if "인공산물 의심" in special: mask|=filtered.Artifact_Present.eq("Y")
        filtered=filtered[mask]
    filtered=filtered.sort_values("Exam_Date",ascending=False)
    st.caption(f"검색 결과 {len(filtered):,}건")
    page_size=30; pages=max(1,math.ceil(len(filtered)/page_size))
    filter_signature=hash((dataset_scope,str(df.iloc[0].episode_id),str(df.iloc[-1].episode_id),search,tuple(selected_depts),selected_test,tuple(date_value),selected_priority,dara_filter,tuple(special),len(filtered)))
    if st.session_state.get("목록필터서명")!=filter_signature:
        st.session_state["목록필터서명"]=filter_signature; st.session_state["목록페이지"]=1
    st.session_state["목록페이지"]=min(max(int(st.session_state.get("목록페이지",1)),1),pages)
    nav=st.columns([1,1.2,1])
    if nav[0].button("◀ 이전",disabled=st.session_state["목록페이지"]<=1,width="stretch"): st.session_state["목록페이지"]-=1
    nav[1].markdown(f"<div style='text-align:center;padding-top:8px'><b>{st.session_state['목록페이지']} / {pages}</b></div>",unsafe_allow_html=True)
    if nav[2].button("다음 ▶",disabled=st.session_state["목록페이지"]>=pages,width="stretch"): st.session_state["목록페이지"]+=1
    page=st.session_state["목록페이지"]
    page_df=filtered.iloc[(page-1)*page_size:page*page_size]
    if page_df.empty:
        st.info("조건에 맞는 검사가 없습니다."); st.stop()
    episode_ids=page_df.episode_id.tolist(); display_options=[]; label_to_episode={}
    for order,eid in enumerate(episode_ids):
        r=page_df[page_df.episode_id.eq(eid)].iloc[0]
        label=f"{r.Patient_Display_Name}\n{r.Department_Display} · {r.Test_Type_Display}\n{r.Exam_Date_Display}"+("\u200b"*order)
        display_options.append(label); label_to_episode[label]=eid
    selected_label=st.radio("검사 목록",display_options,key=f"검사목록_{page}_{episode_ids[0]}_{episode_ids[-1]}")
    selected_episode=label_to_episode[selected_label]
    st.caption(f"{page}/{pages}쪽 · 한 쪽 최대 30건")

idx=int(df.index[df.episode_id.eq(selected_episode)][0]); row=df.loc[idx]; pred_row=pred_index.loc[row.episode_id]; prev=previous_idx(idx)
render_practical_workspace(idx,row,pred_row,prev)
st.stop()
st.markdown('<div class="app-title">전기영동 통합 판독 지원 시스템</div><div class="app-sub">선택한 검사 회차의 통합 정보와 판독 지원 결과</div>',unsafe_allow_html=True)

top1=st.columns(6)
values=[("환자명",row.Patient_Display_Name,"blue"),("환자번호",row.patient_id,"gray"),("나이 / 성별",f"{int(row.age)}세 / {'여성' if row.sex=='F' else '남성'}","blue"),("진료과",row.Department_Display,"blue"),("입원 / 외래","입원" if row.setting=="INPATIENT" else "외래","blue"),("검사일",row.Exam_Date_Display,"gray")]
for col,(label,value,tone) in zip(top1,values):
    with col: card(label,value,tone)
st.write("")
ai_priority=PRIORITY_MAP.get(str(pred_row["Review_Priority__pred"]),"불확실"); ai_isub=translate(pred_row["ISUB_Required__pred"]); dara_p=prob(pred_row,"Daratumumab_Interference_Probability"); disc_p=prob(pred_row,"Serum_Urine_Discordance__p__Y")
top2=st.columns(5)
values2=[("Test Items",row.Test_Type_Display,"blue"),("Review Priority",ai_priority,priority_tone(ai_priority)),("ISUB Recommendation",ai_isub,"orange" if ai_isub=="예" else "green"),("Daratumumab Interference",f"{dara_p:.1%}","purple" if dara_p>=.5 else "gray"),("Serum–Urine Discordance",f"{'예' if disc_p>=.5 else '아니오'} · {disc_p:.1%}","orange" if disc_p>=.5 else "green")]
for col,(label,value,tone) in zip(top2,values2):
    with col: card(label,value,tone)
st.write("")

st.markdown("### 빠른 곡선 보기")
quick_left,quick_right=st.columns(2)
with quick_left:
    with st.container(border=True):
        st.markdown("#### Serum Protein Electrophoresis (SPEP)")
        fig,ax=plt.subplots(figsize=(6,2.7)); ax.plot(x,spep[idx].astype(float),color="#176b87",lw=2); add_fraction_guides(ax,SERUM_FRACTIONS,preview=True); render_figure(fig)
with quick_right:
    with st.container(border=True):
        urine_exam_name="24-Hour Urine Protein Electrophoresis (UPEP)" if row.Urine_Specimen_Type=="24H" else "Spot Urine Protein Electrophoresis (UPEP)"
        st.markdown(f"#### Current {urine_exam_name}")
        if np.isnan(upep[idx]).all(): st.info("이 검사 회차에서는 UPEP를 시행하지 않았습니다.")
        else:
            fig,ax=plt.subplots(figsize=(6,2.7)); ax.plot(x,upep[idx].astype(float),color="#7357a5",lw=1.8); add_fraction_guides(ax,URINE_FRACTIONS,preview=True); render_figure(fig)

st.markdown("### ISUB Test Types")
isub_status_cols=st.columns(3)
isub_status=[("Serum ISUB",row.Serum_ISUB_Performed),("Spot Urine ISUB",row.Urine_ISUB_Performed),("24-Hour Urine ISUB",row.Urine_24h_ISUB_Performed)]
for col,(label,status) in zip(isub_status_cols,isub_status):
    with col: card(label,"시행" if status=="Y" else "미시행","purple" if status=="Y" else "gray")

tabs=st.tabs(["검사 요약","전기영동 곡선","관련 검사결과","판독 지원","과거 검사","정답 확인"])

with tabs[0]:
    peak_p=prob(pred_row,"Peak_Present__p__Y"); isub_p=prob(pred_row,"ISUB_Required__p__Y")
    summary=[("현재 전기영동 유형",translate(pred_row["EP_State__pred"])),("M-단백 존재 확률",f"{peak_p:.1%}"),("ISUB 권고",f"{ai_isub} · {isub_p:.1%}"),("판독 우선순위",ai_priority),
      ("Daratumumab 관련 분류",translate(pred_row["Daratumumab_Interference_Class__pred"])),("저감마글로불린혈증 여부",translate(row.Rule_Hypogamma)),("단백뇨 증가 여부","예" if row.Rule_Spot_Increased=="Y" or row.Rule_24h_Increased=="Y" else "아니오"),
      ("선택적 단백뇨 여부",translate(row.Rule_Selective)),("혈청–소변 불일치 여부",f"{'예' if disc_p>=.5 else '아니오'} · {disc_p:.1%}"),("인공산물 의심 여부","현재 AI 모델에서 산출하지 않음")]
    cols=st.columns(5)
    for n,(label,value) in enumerate(summary):
        with cols[n%5]: st.markdown(f'<div class="summary-box"><div class="summary-label">{label}</div><div class="summary-value">{value}</div></div>',unsafe_allow_html=True)
    st.markdown("#### 판단 근거")
    for item in rationale(row,pred_row): st.markdown(f"- {item}")
    rec=recommendation(row,pred_row)
    st.markdown(f'<div class="{"warning-box" if row.Daratumumab_MProtein_Overlap=="COMPLETE" else "recommend"}">{rec}</div>',unsafe_allow_html=True)

with tabs[1]:
    with st.container(border=True):
        st.markdown("#### Serum Protein Electrophoresis (SPEP)")
        fig,ax=plt.subplots(figsize=(12,3)); ax.plot(x,spep[idx].astype(float),color="#176b87",lw=2); add_fraction_guides(ax,SERUM_FRACTIONS); render_figure(fig)
        st.markdown("##### Serum Protein Fractions")
        st.dataframe(serum_fraction_table(spep[idx].astype(float),row),width="stretch",hide_index=True)
    with st.container(border=True):
        st.markdown("#### 이전 검사와 현재 검사 비교")
        fig,ax=plt.subplots(figsize=(12,3)); ax.plot(x,spep[idx].astype(float),label=f"현재 검사 · {row.Exam_Date_Display}",color="#176b87",lw=2)
        if prev is not None:
            pr=df.loc[prev]; ax.plot(x,spep[prev].astype(float),label=f"이전 검사 · {pr.Exam_Date_Display}",color="#9aa7b4",lw=1.5)
        add_fraction_guides(ax,SERUM_FRACTIONS); ax.legend(frameon=False); render_figure(fig)
    with st.container(border=True):
        st.markdown(f"#### {urine_exam_name}")
        if np.isnan(upep[idx]).all(): st.info("이 검사 회차에서는 UPEP를 시행하지 않았습니다.")
        else:
            fig,ax=plt.subplots(figsize=(12,3)); ax.plot(x,upep[idx].astype(float),color="#7357a5",lw=1.8); add_fraction_guides(ax,URINE_FRACTIONS); render_figure(fig)
        if row.Urine_Specimen_Type=="24H":
            st.markdown("##### 24-Hour Urine Protein Fractions")
            st.dataframe(urine_fraction_table(row,row.Urine_24h_Protein_mg_day,"mg/24h","< 150"),width="stretch",hide_index=True)
        else:
            st.markdown("##### Spot Urine Protein Fractions")
            st.dataframe(urine_fraction_table(row,row.Spot_Urine_Protein_mg_dL,"mg/dL","< 30"),width="stretch",hide_index=True)
    isub_tabs=st.tabs(["Serum ISUB","Spot Urine ISUB","24-Hour Urine ISUB"])
    for tab,title,array in zip(isub_tabs,["Serum ISUB","Spot Urine ISUB","24-Hour Urine ISUB"],[serum_isub,urine_isub,urine24_isub]):
        with tab:
            with st.container(border=True): isub_panel(title,array,idx,row_data=row)

with tabs[2]:
    st.markdown("#### 기준 판정 요약")
    c=st.columns(3)
    with c[0]: card("Gamma Fraction",f"{row.Gamma_Fraction_g_dL:.2f} g/dL · {'Low' if row.Rule_Hypogamma=='Y' else 'Within criterion'}","orange" if row.Rule_Hypogamma=="Y" else "green")
    with c[1]: card("24-Hour Urine Protein","Not performed" if pd.isna(row.Urine_24h_Protein_mg_day) else f"{row.Urine_24h_Protein_mg_day:.0f} mg/24h · {'High' if row.Rule_24h_Increased=='Y' else 'Within range'}","orange" if row.Rule_24h_Increased=="Y" else "green")
    with c[2]: card("Albumin + Alpha 1 + Beta",f"{row.Selective_Rule_Sum_Percent:.1f}% · {'Selective criterion met' if row.Rule_Selective=='Y' else 'Below criterion'}","orange" if row.Rule_Selective=="Y" else "green")
    groups=[("Proteins and Immunoglobulins",[("Total Protein","total_protein","g/dL"),("Albumin","albumin","g/dL"),("Globulin","globulin","g/dL"),("A/G Ratio","A_G_ratio",""),("Immunoglobulin G","IgG","mg/dL"),("Immunoglobulin A","IgA","mg/dL"),("Immunoglobulin M","IgM","mg/dL")]),
      ("Free Light Chains",[("Free Kappa Light Chain","free_kappa","mg/L"),("Free Lambda Light Chain","free_lambda","mg/L"),("Free Light Chain Ratio","FLC_ratio","")]),
      ("Renal Function and Urine Protein",[("Creatinine","creatinine","mg/dL"),("eGFR","eGFR","mL/min/1.73m²"),("Blood Urea Nitrogen","BUN","mg/dL"),("Spot Urine Protein","Spot_Urine_Protein_mg_dL","mg/dL"),("24-Hour Urine Protein","Urine_24h_Protein_mg_day","mg/24h"),("Urine Protein/Creatinine Ratio","urine_protein_creatinine_ratio","")]),
      ("Hematology and Myeloma Markers",[("Hemoglobin","hemoglobin","g/dL"),("Calcium","calcium","mg/dL"),("Beta-2 Microglobulin","beta_2_microglobulin","mg/L"),("Lactate Dehydrogenase","LD","U/L")]),
      ("Inflammation and Liver Function",[("C-Reactive Protein","CRP","mg/dL"),("Erythrocyte Sedimentation Rate","ESR","mm/h"),("AST","AST","U/L"),("ALT","ALT","U/L"),("Alkaline Phosphatase","ALP","U/L"),("Gamma-Glutamyl Transferase","GGT","U/L"),("Total Bilirubin","total_bilirubin","mg/dL")])]
    left,right=st.columns(2)
    for n,(title,specs) in enumerate(groups):
        with (left if n%2==0 else right):
            with st.container(border=True): lab_group(title,specs,row)

with tabs[3]:
    st.markdown("### 기준 기반 판정")
    rule_items=[("Hypogammaglobulinemia",translate(row.Rule_Hypogamma),f"Gamma fraction {row.Gamma_Fraction_g_dL:.2f} g/dL · criterion < 0.50"),("Spot Urine Protein Increased",translate(row.Rule_Spot_Increased),f"{row.Spot_Urine_Protein_mg_dL:.1f} mg/dL · criterion ≥ 30"),("24-Hour Urine Protein Increased",translate(row.Rule_24h_Increased),"Not performed" if pd.isna(row.Urine_24h_Protein_mg_day) else f"{row.Urine_24h_Protein_mg_day:.0f} mg/24h · criterion ≥ 150"),("Selective Proteinuria",translate(row.Rule_Selective),f"Albumin + Alpha 1 + Beta {row.Selective_Rule_Sum_Percent:.1f}% · criterion > 80")]
    for label,result,basis in rule_items: st.markdown(f'<div class="rule-box"><b>{label}: {result}</b><br><span style="color:#667789">{basis}</span></div>',unsafe_allow_html=True)
    st.markdown("### AI 기반 판독 지원")
    ai_scores=[("M-단백 존재 확률",prob(pred_row,"Peak_Present__p__Y")),("ISUB 권고 확률",prob(pred_row,"ISUB_Required__p__Y")),("Daratumumab 간섭 확률",dara_p),("환자 고유 M-단백 확률",prob(pred_row,"Endogenous_M_Protein_Probability")),("혈청–소변 불일치 확률",disc_p)]
    for label,score in ai_scores: st.progress(float(np.clip(score,0,1)),text=f"{label} · {score:.1%}")
    st.markdown("**인공산물 확률**  ")
    st.caption("현재 AI 모델에서 별도 확률을 산출하지 않습니다.")
    st.markdown(f"**판독 우선순위:** {ai_priority}")
    st.markdown("### 최종 권고")
    rec=recommendation(row,pred_row); st.markdown(f'<div class="{"warning-box" if row.Daratumumab_MProtein_Overlap=="COMPLETE" else "recommend"}">{rec}</div>',unsafe_allow_html=True)

with tabs[4]:
    hist=df[df.patient_id.eq(row.patient_id)].sort_values("Exam_Date")
    history_display=pd.DataFrame({"Exam Date":hist.Exam_Date_Display,"Test Items":hist.Test_Type_Display,"EP Pattern":hist.EP_State.map(EP_MAP),"M-Protein (g/dL)":hist.M_Protein_Level.round(2),"Serum ISUB":hist.Serum_ISUB_Performed.map(YESNO),"Spot Urine ISUB":hist.Urine_ISUB_Performed.map(YESNO),"24-Hour Urine ISUB":hist.Urine_24h_ISUB_Performed.map(YESNO),"Daratumumab Status":hist.Daratumumab_Interference_Class.map(DARA_MAP),"Priority":hist.Priority_Display})
    st.dataframe(history_display,width="stretch",hide_index=True)
    prior_options=hist[hist.episode_id.ne(row.episode_id)].episode_id.tolist()
    if prior_options:
        prior_labels=[]; prior_map={}
        for order,eid in enumerate(prior_options):
            hrow=hist[hist.episode_id.eq(eid)].iloc[0]
            label=f"{hrow.Exam_Date_Display} · {hrow.Test_Type_Display}"+("\u200b"*order)
            prior_labels.append(label); prior_map[label]=eid
        selected_prior_label=st.selectbox("비교할 과거 검사 선택",prior_labels)
        selected_prior=prior_map[selected_prior_label]
        pidx=int(df.index[df.episode_id.eq(selected_prior)][0]); prow=df.loc[pidx]
        fig,ax=plt.subplots(figsize=(12,3.2)); ax.plot(x,spep[idx].astype(float),label=f"현재 · {row.Exam_Date_Display}",lw=2,color="#176b87"); ax.plot(x,spep[pidx].astype(float),label=f"과거 · {prow.Exam_Date_Display}",lw=1.5,color="#9b6f9e"); ax.set(xlabel="정규화 이동거리",ylabel="상대 신호"); ax.legend(frameon=False); ax.grid(alpha=.15); render_figure(fig)
    else: st.info("비교 가능한 과거 검사가 없습니다.")

with tabs[5]:
    st.info("가상 정답은 합성 데이터 검증 목적으로만 표시됩니다.")
    if st.checkbox("가상 정답 보기"):
        truth=[("M-단백 존재",translate(row.Peak_Present)),("전기영동 유형",translate(row.EP_State)),("클론 유형",str(row.Clone_Type) if pd.notna(row.Clone_Type) else "없음"),("M-단백 농도",f"{row.M_Protein_Level:.2f} g/dL"),("ISUB 권고",translate(row.ISUB_Required)),("판독 우선순위",row.Priority_Display),("Daratumumab 분류",translate(row.Daratumumab_Interference_Class)),("저감마글로불린혈증",translate(row.Hypogammaglobulinemia_Flag)),("요단백 유형",translate(row.Urine_Proteinuria_Type)),("선택적 단백뇨",translate(row.Selective_Proteinuria_Flag)),("혈청–소변 불일치",translate(row.Serum_Urine_Discordance)),("인공산물",translate(row.Artifact_Present))]
        st.dataframe(pd.DataFrame(truth,columns=["정답 항목","가상 정답"]),width="stretch",hide_index=True)

st.caption("모든 환자명과 검사자료는 시스템에서 생성한 합성 정보입니다.")
