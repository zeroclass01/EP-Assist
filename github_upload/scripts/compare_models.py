from __future__ import annotations

import hashlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score,average_precision_score,balanced_accuracy_score,
                             confusion_matrix,f1_score,roc_auc_score)
from sklearn.preprocessing import label_binarize
from common import AI_TARGETS,DATA,MODELS,RESULTS
from train_cnn import MultiTaskCNN

def evaluate(y,pred,prob,classes):
    y=np.asarray(y); pred=np.asarray(pred); classes=list(classes); recalls=[]; specs=[]
    for c in classes:
        tn,fp,fn,tp=confusion_matrix(y==c,pred==c,labels=[False,True]).ravel()
        recalls.append(tp/max(tp+fn,1)); specs.append(tn/max(tn+fp,1))
    if len(classes)==2:
        pos="Y" if "Y" in classes else classes[1]; i=classes.index(pos); binary=(y==pos).astype(int)
        prevalence=float(binary.mean()); auroc=roc_auc_score(binary,prob[:,i]); ap=average_precision_score(binary,prob[:,i]); sensitivity=recalls[i]; specificity=specs[i]
        detail=f"{pos}={prevalence:.6f}"
    else:
        binary=label_binarize(y,classes=classes); prevalence=max(float((y==c).mean()) for c in classes)
        auroc=roc_auc_score(binary,prob,average="macro",multi_class="ovr"); ap=average_precision_score(binary,prob,average="macro")
        sensitivity=float(np.mean(recalls)); specificity=float(np.mean(specs)); detail=";".join(f"{c}={(y==c).mean():.6f}" for c in classes)
    return {"n":len(y),"prevalence":prevalence,"prevalence_detail":detail,"sensitivity":sensitivity,"specificity":specificity,"auroc":auroc,"average_precision":ap,
            "balanced_accuracy":balanced_accuracy_score(y,pred),"macro_f1":f1_score(y,pred,average="macro",zero_division=0),"accuracy":accuracy_score(y,pred)}

def main():
    df=pd.read_csv(DATA/"episodes.csv",low_memory=False); test=df[df.split.eq("test")].reset_index(drop=True)
    baseline=pd.read_csv(RESULTS/"baseline_predictions.csv").set_index("episode_id").loc[test.episode_id].reset_index()
    checkpoint=torch.load(MODELS/"multitask_1dcnn.pt",map_location="cpu",weights_only=False)
    model=MultiTaskCNN(checkpoint["classes"]); model.load_state_dict(checkpoint["state_dict"]); model.eval()
    curves=np.load(DATA/"curves.npz"); te=df.split.eq("test").to_numpy()
    x=np.stack([curves["spep"].astype(np.float32),np.nan_to_num(curves["upep"].astype(np.float32))],1)
    x=(x-x.mean(axis=2,keepdims=True))/(x.std(axis=2,keepdims=True)+1e-5)
    with torch.no_grad(): cnn_prob=[torch.softmax(z,1).numpy() for z in model(torch.from_numpy(x[te]))]
    rows=[]; signature=hashlib.sha256("|".join(test.episode_id).encode()).hexdigest()[:16]
    for i,target in enumerate(AI_TARGETS):
        classes=checkpoint["labels"][target]; y=test[target].astype(str).to_numpy()
        bprob=np.column_stack([baseline[f"{target}__p__{c}"].to_numpy() for c in classes]); bpred=baseline[f"{target}__pred"].astype(str).to_numpy()
        cp=cnn_prob[i]; cpred=np.asarray(classes)[cp.argmax(1)]
        for name,pred,prob in [("baseline",bpred,bprob),("cnn_1d_epoch4",cpred,cp)]:
            row={"model":name,"task":target,"test_split_signature":signature}; row.update(evaluate(y,pred,prob,classes)); rows.append(row)
    out=pd.DataFrame(rows); out.to_csv(RESULTS/"baseline_vs_cnn.csv",index=False); print(out.to_string(index=False))

if __name__=="__main__": main()

