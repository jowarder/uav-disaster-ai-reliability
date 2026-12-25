"""Recompute the letter's paired contrasts from per-frame confusion matrices."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("results/segmentation")
out = Path("results/reliability")
out.mkdir(exist_ok=True)
f = pd.read_csv(root/"support.csv")
q = pd.read_csv(root/"test_quality.csv")
models = ["SegFormer-B2","U-Net","DeepLabV3+"]
common = f.id.isin(q.query("rule=='psnr' and ok").id).values
assert common.sum()==442
for j in range(4):
    assert f.id.isin(q.query("rule=='ssim' and ok and rep==@j").id).all()
names = ["mIoU","U","M","Rev"] + [k+"_"+s for k in ["major","destroyed","severe"]
    for s in ["precision","recall","F1","IoU"]] + ["IoU_"+str(j) for j in range(11)]
def divide(a,b):
    return 100*a/np.maximum(b,1)

def metrics(c):
    diag = np.diagonal(c,axis1=-2,axis2=-1)
    iou = divide(diag,c.sum(1)+c.sum(2)-diag)
    h = c[:,4:6].sum((1,2))
    assert h.min()>0
    values = [iou.mean(1),divide(c[:,4:6,2:4].sum((1,2)),h),
        divide(h-c[:,4:6,2:6].sum((1,2)),h),
        divide(c[:,2:4,4:6].sum((1,2)),c[:,2:4].sum((1,2)))]
    for g in [slice(4,5),slice(5,6),slice(4,6)]:
        tp = c[:,g,g].sum((1,2))
        pred,ref = c[:,:,g].sum((1,2)),c[:,g,:].sum((1,2))
        values.extend([divide(tp,pred),divide(tp,ref),divide(2*tp,pred+ref),divide(tp,pred+ref-tp)])
    return np.column_stack(values+[iou])

rows = []
def analyse(model,mode,scope,mask,keys,block=200):
    cells = np.unique(f.loc[mask,"g"+str(block)],return_inverse=True)[1].ravel()
    n = cells.max()+1
    # One set of paired draws, shared by every fit, architecture and endpoint.
    w = np.random.default_rng(2026).multinomial(n,np.ones(n)/n,size=12000)
    w = np.vstack([np.ones(n),w])
    total = np.zeros((2,len(w),len(names)))
    for seed in range(2026,2029):
        with np.load(root/"counts"/f"{mode}{seed}_{model}.npz") as data:
            for key in keys:
                for i,arm in enumerate(["blur","noise"]):
                    a = data[arm+key][mask]
                    assert np.all(a.sum(-1)==data["clean"][mask].sum(-1))
                    b = np.zeros((n,11,11))
                    np.add.at(b,cells,a)
                    total[i] += metrics((w@b.reshape(n,-1)).reshape(-1,11,11))
    total /= 3*len(keys)
    delta = total[0]-total[1]
    low,high,adjlow,adjhigh = np.quantile(delta[1:],[.025,.975,.025/6,1-.025/6],axis=0)
    for j,name in enumerate(names):
        family = scope=="four" and name in ("mIoU","severe_recall")
        rows.append([model,mode,scope,block,mask.sum(),name,*total[:,0,j],delta[0,j],low[j],high[j],
                     adjlow[j] if family else None,adjhigh[j] if family else None])

for model in models:
    allframes = np.ones(len(f),bool)
    for block in [200,500]:
        analyse(model,"full","four",allframes,["0","ssim1","ssim2","ssim3"],block)
    analyse(model,"full","first",allframes,["0"])
    analyse(model,"full","matched_ssim",common,["0"])
    analyse(model,"full","matched_psnr",common,["psnr0"])
for mode in ["full","random","east"]:
    analyse(models[0],mode,"west",f.west.values,["0"])
df = pd.DataFrame(rows,columns="model training sample block n metric blur noise delta low high adj_low adj_high".split())
df.to_csv(out/"contrasts.csv",index=False)
print(df.query('block==200 and metric in ["mIoU","severe_recall"]')[["model","sample","delta","low","high","adj_low","adj_high"]].round(3).to_string(index=False))

b = pd.read_csv("results/external_validation/building.csv").query("scale==1")
assert len(b)==687*3
votes = b[b.label.isin(["major damage","destroyed"])].copy()
assert votes.id.nunique()==28
sweep = []
for pct in range(5,100,5):
    v = (votes.building*100 < pct*votes.H).groupby(votes.id).sum()
    sweep.append([pct,int((v>=2).sum())])
pd.DataFrame(sweep,columns=["threshold","omitted"]).to_csv(out/"coverage.csv",index=False)
