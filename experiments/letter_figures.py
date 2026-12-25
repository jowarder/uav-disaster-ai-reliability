"""Generate the three data figures. Run from repository root."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
mpl.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#809098","text.color":"#152f43","axes.labelcolor":"#152f43",
    "xtick.color":"#344957","ytick.color":"#344957","axes.titleweight":"bold"})
root = Path("results/reliability")
a = pd.read_csv(root/"contrasts.csv").query("block==200")
models = ["SegFormer-B2","U-Net","DeepLabV3+"]
blue,red,ink = "#006e83","#bb4826","#263b54"
def save(fig,name):
    fig.savefig("figures/"+name+".png",dpi=400,bbox_inches="tight",pad_inches=.06)
    plt.close(fig)
def plot(ax,items,limits,labels,adj=False):
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#e0e6ea",lw=.7)
    ax.axvline(0,color=ink,lw=.9)
    y=np.arange(3)[::-1]
    for i,(sample,metric,label,color,marker) in enumerate(items):
        v=a[(a["sample"]==sample)&(a.metric==metric)].set_index("model").loc[models]
        lo,hi=("adj_low","adj_high") if adj else ("low","high")
        ax.errorbar(v.delta,y+.14-i*.28,xerr=[v.delta-v[lo],v[hi]-v.delta],
            fmt=marker,color=color,capsize=3,lw=1.5,ms=5,label=label)
    ax.set(yticks=y,yticklabels=models if labels else [""]*3,xlim=limits,ylim=(-.49,2.49))
    ax.tick_params(axis="y",length=0)
    ax.spines["left"].set_visible(False)
fig,ax=plt.subplots(figsize=(6.5,2.1))
plot(ax,[("four","mIoU","Mean IoU",blue,"o"),("four","severe_recall","Severe recall",red,"s")],(-21,12),True,True)
ax.legend(ncol=2,frameon=False,loc="lower center",bbox_to_anchor=(.5,.98))
ax.set_xlabel("Blur minus noise (percentage points)")
save(fig,"recall_contrast")
fig,axes=plt.subplots(1,2,figsize=(6.8,2.05))
for i,(metric,title,limits) in enumerate([("mIoU","a   Mean IoU",(-1,11)),("severe_recall","b   Severe recall",(-21,3))]):
    plot(axes[i],[("matched_ssim",metric,"SSIM 0.85",blue,"o"),("matched_psnr",metric,"PSNR 26 dB",red,"D")],limits,i==0)
    axes[i].set_title(title,fontsize=10,loc="left")
axes[0].set_xticks([0,3,6,9])
fig.supxlabel("Blur minus noise (percentage points)",fontsize=10,y=-.13)
fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.55,-.14),ncol=2,frameon=False)
save(fig,"matching_check")
fig,axes=plt.subplots(1,2,figsize=(7,2.4))
c=pd.read_csv(root/"coverage.csv")
x=axes[0]
x.plot(c.threshold,c.omitted,"o-",ms=3,color=blue)
for t in [25,50,75]:
    v=int(c.loc[c.threshold==t,"omitted"].iloc[0])
    x.scatter(t,v,color=red,zorder=3)
    x.annotate(str(v),(t,v),xytext=(-6,7),textcoords="offset points",weight="bold",color=red)
x.set(xlim=(0,100),xticks=[0,25,50,75,100],xlabel="Required building coverage (%)",ylabel="Severe footprints omitted")
r=pd.read_csv("results/external_validation/ranking.csv").query("scale==1")
x=axes[1]
for method,label,color,marker in [("score","Mean",blue,"o"),("sd","Disagreement",red,"s")]:
    d=r[r.method==method].sort_values("count")
    x.plot(d["count"],d.found,marker=marker,ms=4,label=label,color=color)
x.plot(d["count"],28*d.random,"--",color=ink,label="Random")
x.set(xticks=d["count"],xlabel="Footprints reviewed",ylabel="Severe footprints found")
x.legend(frameon=False,fontsize=8,loc="upper left")
for ax,title in zip(axes,["a   Coverage threshold","b   Review budget"]):
    ax.set_title(title,loc="left",fontsize=10)
    ax.set(ylim=(0,28),yticks=[0,7,14,21,28])
    ax.grid(axis="y",color="#e0e6ea")
    ax.set_axisbelow(True)
fig.subplots_adjust(wspace=.43)
save(fig,"footprints")
