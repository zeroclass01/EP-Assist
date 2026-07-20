from __future__ import annotations

import argparse, sys
import numpy as np
import pandas as pd
from common import DATA, MODELS, RESULTS, TARGETS, ensure_dirs, json_dump

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as e:
    ensure_dirs()
    json_dump({"status":"blocked","reason":"PyTorch is not installed locally and external package downloads are prohibited by the project requirements."},RESULTS/"cnn_status.json")
    raise SystemExit("PyTorch is not installed locally. External downloads are intentionally disabled; install torch from an approved local source, then rerun this script.") from e

class MultiTaskCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.body=nn.Sequential(nn.Conv1d(2,24,9,padding=4),nn.BatchNorm1d(24),nn.ReLU(),nn.MaxPool1d(3),nn.Conv1d(24,48,7,padding=3),nn.ReLU(),nn.MaxPool1d(3),nn.Conv1d(48,64,5,padding=2),nn.ReLU(),nn.AdaptiveAvgPool1d(1))
        self.heads=nn.ModuleList([nn.Linear(64,n) for n in classes])
    def forward(self,x):
        z=self.body(x).squeeze(-1); return [h(z) for h in self.heads]

def device():
    if torch.cuda.is_available(): return torch.device("cuda")
    if getattr(torch.backends,"mps",None) and torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")

def main(epochs=4,batch_size=128):
    ensure_dirs(); df=pd.read_csv(DATA/"episodes.csv",low_memory=False); c=np.load(DATA/"curves.npz")
    x=np.stack([c["spep"].astype(np.float32),np.nan_to_num(c["upep"].astype(np.float32))],1)
    x=(x-x.mean(axis=2,keepdims=True))/(x.std(axis=2,keepdims=True)+1e-5)
    classes=[]; ys=[]; labels={}
    for t in TARGETS:
        names=sorted(df[t].astype(str).unique()); labels[t]=names; classes.append(len(names)); ys.append(pd.Categorical(df[t].astype(str),categories=names).codes)
    y=np.stack(ys,1).astype(np.int64); tr=df.split.eq("train").to_numpy(); va=df.split.eq("validation").to_numpy(); te=df.split.eq("test").to_numpy()
    dl=DataLoader(TensorDataset(torch.from_numpy(x[tr]),torch.from_numpy(y[tr])),batch_size=batch_size,shuffle=True)
    dev=device(); model=MultiTaskCNN(classes).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
    history=[]
    for ep in range(epochs):
        model.train(); total=0
        for xb,yb in dl:
            xb=xb.to(dev); yb=yb.to(dev); logits=model(xb); loss=sum(nn.functional.cross_entropy(logits[i],yb[:,i]) for i in range(len(TARGETS)))
            opt.zero_grad(); loss.backward(); opt.step(); total+=loss.item()*len(xb)
        history.append({"epoch":ep+1,"train_loss":total/tr.sum()}); print(history[-1])
    model.eval(); pred={"patient_id":df.loc[te,"patient_id"].to_numpy(),"episode_id":df.loc[te,"episode_id"].to_numpy()}; metrics={}
    with torch.no_grad(): logits=model(torch.from_numpy(x[te]).to(dev))
    for i,t in enumerate(TARGETS):
        p=logits[i].argmax(1).cpu().numpy(); true=y[te,i]; pred[t+"__true"]=[labels[t][j] for j in true]; pred[t+"__pred"]=[labels[t][j] for j in p]
        from sklearn.metrics import accuracy_score,f1_score
        metrics[t]={"accuracy":accuracy_score(true,p),"macro_f1":f1_score(true,p,average="macro",zero_division=0)}
    torch.save({"state_dict":model.state_dict(),"classes":classes,"labels":labels,"targets":TARGETS},MODELS/"multitask_1dcnn.pt")
    pd.DataFrame(pred).to_csv(RESULTS/"cnn_predictions.csv",index=False); json_dump({"device":str(dev),"history":history,"metrics":metrics},RESULTS/"cnn_metrics.json")
    json_dump({"status":"complete","device":str(dev),"epochs":epochs,"torch_version":torch.__version__},RESULTS/"cnn_status.json")

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--epochs",type=int,default=4); p.add_argument("--batch-size",type=int,default=128); a=p.parse_args(); main(a.epochs,a.batch_size)
