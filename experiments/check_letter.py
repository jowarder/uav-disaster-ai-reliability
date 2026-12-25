"""Independent checks of letter tables, figures and key numerical claims."""
from pathlib import Path
import numpy as np
import pandas as pd

p=Path("results")
a=pd.read_csv(p/"reliability/contrasts.csv")
r=pd.read_csv(p/"segmentation/rates.csv")
def check(x,y):
    np.testing.assert_allclose(x,y,rtol=0,atol=1e-7)
models=["SegFormer-B2","U-Net","DeepLabV3+"]
for model in models:
    # Independently derive per-class scores from the summed label matrices.
    for sample,keys in [("four",["0","ssim1","ssim2","ssim3"]),("first",["0"]),("matched_ssim",["0"]),("matched_psnr",["psnr0"])]:
        sub=a[(a.model==model)&(a["sample"]==sample)&(a.block==200)].set_index("metric")
        q=pd.read_csv(p/"segmentation/test_quality.csv")
        mask=pd.read_csv(p/"segmentation/support.csv").id.isin(q.loc[(q.rule=="psnr")&q.ok,"id"]).to_numpy() if sample.startswith("matched") else np.ones(450,bool)
        for arm in ["blur","noise"]:
            vals=[]
            for seed in range(2026,2029):
                with np.load(p/"segmentation/counts"/f"full{seed}_{model}.npz") as data:
                    for key in keys:
                        c=data[arm+key][mask].sum(0)
                        h=c.sum(1)
                        if mask.all():check(h[4:6],[1191447,1285074])
                        v={}
                        for g,label in [([4],"major"),([5],"destroyed"),([4,5],"severe")]:
                            t=c[np.ix_(g,g)].sum()
                            pr=t/c[:,g].sum()
                            rec=t/h[g].sum()
                            v[label+"_precision"]=pr
                            v[label+"_recall"]=rec
                            v[label+"_F1"]=2*pr*rec/(pr+rec)
                            v[label+"_IoU"]=1/(1/pr+1/rec-1)
                        v["mIoU"]=np.mean([c[j,j]/(h[j]+c[:,j].sum()-c[j,j]) for j in range(11)])
                        vals.append(v)
            means=pd.DataFrame(vals).mean()*100
            check(sub.loc[means.index,arm],means)
            if sample=="first":
                ref=r[(r.model==model)&(r.input==arm+"0")].set_index("metric")
                check(sub.loc[["U","M","severe_recall","Rev","mIoU"],arm],ref.loc[["U","M","S","reverse","iou"],"mean"])
for arm in ["blur","noise"]:
    w=a.pivot(index=["model","training","sample","block"],columns="metric",values=arm)
    check(w.U+w.M+w.severe_recall,100)
    check(w.filter(regex="^IoU_").mean(axis=1),w.mIoU)
check(a.blur-a.noise,a.delta)
assert (a.low<a.high).all()
assert (a.adj_low.notna()).sum()==12
t=a.query("block==200 and sample=='four' and metric=='severe_recall'").set_index("model")
assert list(t.index[t.adj_high<0])==models[1:]
e=p/"external_validation"
c=pd.read_csv(p/"reliability/coverage.csv").set_index("threshold")
check(c.loc[[25,50,75],"omitted"],[3,8,20])
v=pd.read_csv(e/"votes.csv").set_index("id")
z=v.label.isin(["major damage","destroyed"])
check([len(v),z.sum(),sum(z&(v.result=="miss")),sum(z&(v.result=="severe")),sum(v.result=="severe")],[687,28,8,4,9])
b=pd.read_csv(e/"building.csv").query("scale==1")
for row in pd.read_csv(e/"ranking.csv").query('scale==1 and method in ["score","sd"]').itertuples():
    score=b.groupby("id").score.agg("mean" if row.method=="score" else "std")
    ix=score.sort_values(ascending=False,kind="stable").head(row.count).index
    check(z.loc[ix].sum(),row.found)
    check(row.random,row.count/687)
    if row.method=="score" and row.count==138:check((z&(v.result=="miss")).loc[ix].sum(),4)
m=pd.read_csv(p/"reliability/polygon_counts.csv")
native=m.query("mask=='native'").merge(b,on=["id","seed"])
assert len(native)==84
for k in ["building","severe","H"]:check(native[k+"_x"],native[k+"_y"])
x=m.groupby(["id","mask"]).omitted.sum().unstack()>=2
assert x.ne(x.native,axis=0).sum().max()==1
check(x.sum(),pd.read_csv(p/"reliability/polygons.csv").omissions)
print("Verified first-draw rates, paired metrics, adjusted interval pattern, class scores, coverage, polygons and review yields.")
