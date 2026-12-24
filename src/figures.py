from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import ListedColormap
import json
mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#526472','axes.labelcolor':'#153044','text.color':'#153044','xtick.color':'#153044','ytick.color':'#153044','savefig.dpi':360,'axes.titleweight':'bold'})
dst=Path('cache/plots')
dst.mkdir(exist_ok=True)
root=Path('cache/test')
out=Path('runs')
models=['SegFormer-B2','U-Net','DeepLabV3+']
col=['#09577a','#c45712','#00826c']
def save(fig,name):
    fig.savefig(dst/(name+'.png'),bbox_inches='tight',pad_inches=.04,facecolor='white')
    plt.close(fig)
def matching():
    q=pd.DataFrame(json.loads((root/'quality.json').read_text()))
    q=q[q.ok].dropna().reset_index(drop=True)
    fig,axs=plt.subplots(1,2,figsize=(7,3.1))
    for ax,suffix,title in zip(axs,['','_local'],['a  Full image','b  Severe building interiors']):
        b,n=q['blur'+suffix],q['noise'+suffix]
        ax.scatter(n,b,s=10,color=col[0],alpha=.46,linewidth=0)
        ax.set(xlim=(.57,1.0),ylim=(.57,1.0),xlabel='SSIM under noise',ylabel='SSIM under blur')
        ax.plot([.57,1],[.57,1],ls='--',lw=1,color='#ab6b34',zorder=0)
        ax.set_aspect('equal');ax.set_title(title,loc='left',fontsize=10)
        ax.text(.59,.962,'n = '+str(len(q)),fontsize=9)
        if not suffix:
            sub=ax.inset_axes([.15,.49,.38,.36])
            sub.scatter(n,b,s=6,color=col[0],alpha=.35,linewidth=0)
            sub.set_xlim(.8494,.8506);sub.set_ylim(.847,.854)
            sub.set_xticks([.8495,.8505]);sub.set_yticks([.847,.854])
            sub.tick_params(labelsize=6,pad=1)
            sub.plot([.8494,.8506],[.8494,.8506],color='#ab6b34',lw=.75)
            sub.spines[['top','right']].set_visible(True)
    fig.tight_layout()
    save(fig,'matching')
def effect():
    df=pd.read_csv(out/'contrast.csv')
    f,ax=plt.subplots(figsize=(7,3.15))
    ax.axvline(0,color='#73797c',lw=1,ls='--')
    for k,name in enumerate(models):
        d=df[df.name==name].set_index('level').loc[[95,85,75]]
        x=d.estimate.to_numpy()
        ax.errorbar(x,np.arange(3)+(k-1)*.19,xerr=[x-d.lo,d.hi-x],fmt=['o','s','D'][k],capsize=3,ms=5,color=col[k],label=name,lw=1.6)
    ax.set(yticks=[0,1,2],yticklabels=['0.95','0.85','0.75'],ylabel='Target SSIM',xlabel='Blur minus noise in severe pixels labelled no/minor damage (pp)',ylim=(2.5,-.55))
    ax.axhspan(.53,1.47,color='#ebf3f6',zorder=-2)
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1),ncol=3)
    ax.grid(axis='x',color='#d5dee1',lw=.45)
    save(f,'contrast')
if __name__=='__main__':
    matching()
    if (out/'per_image.csv').exists():effect()
