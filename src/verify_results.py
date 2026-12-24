"""Independent reconstruction of rates from pixel transitions, no original pixels exported."""
import numpy as np, pandas as pd, json
from pathlib import Path
from analysis import interval,blocks,xy,index,OUT,NAMES
import matplotlib.pyplot as plt
import matplotlib as mpl
def run():
    meta=index('test')
    y=np.stack([np.load('cache/test/'+x['id']+'.npy')[:,:,3] for x in meta])
    h=(y==4)|(y==5)
    total=h.sum((1,2))
    g=blocks(xy(meta),200)
    df=pd.read_csv(OUT/'summary.csv')
    primary=pd.read_csv(OUT/'contrast.csv')
    checks=[];switches=[];distributions=[]
    for name in NAMES:
        states={}
        for key,suffix in [('clean','clean'),('blur','blur85'),('noise','noise85')]:
            pred=np.load(OUT/(name+'_'+suffix+'.npy'),mmap_mode='r')
            v=pred[h]
            state=np.where((v==4)|(v==5),0,np.where((v==2)|(v==3),1,2))
            states[key]=state
            ref=df[(df.name==name)&(df.kind==key)&(df.level==85)].iloc[0]
            assert np.allclose(100*np.bincount(state)/len(state),[ref.S,ref.U,ref.M])
            assert np.isclose(100*np.mean([np.sum((pred==c)&(y==c))/np.sum((pred==c)|(y==c)) for c in range(11)]),ref.miou)
        cuts=np.r_[0,np.cumsum(total)]
        def by_image(v):
            return np.diff(np.r_[0,np.cumsum(v,dtype='int64')][cuts])
        for orig,to in [('clean','blur'),('clean','noise'),('noise','blur')]:
            a,b=states[orig],states[to]
            tab=np.bincount(a*3+b,minlength=9).reshape(3,3)
            for i,source in enumerate(['severe','low','miss']):
                for j,target in enumerate(['severe','low','miss']):
                    switches.append(dict(model=name,source=orig,dest=to,from_state=source,to_state=target,count=tab[i,j],pct_H=100*tab[i,j]/len(a)))
            for j,metric in [(1,'low'),(2,'miss'),(0,'severe')]:
                d=by_image((b==j).astype(int)-(a==j))
                point,lo,hi=interval(d,total,g)
                if j==1 and orig=='noise':
                    ref=primary.loc[(primary.name==name)&(primary.level==85)].iloc[0]
                    assert np.allclose([point,lo,hi],[ref.estimate,ref.lo,ref.hi])
                checks.append(dict(model=name,source=orig,dest=to,metric=metric,delta=point,lo=lo,hi=hi))
                if orig=='noise':
                    changes=100*d[total>0]/total[total>0]
                    distributions.append([name,metric,*np.percentile(changes,[10,50,90])])
    pd.DataFrame(switches).to_csv(OUT/'transitions.csv',index=False)
    pd.DataFrame(checks).to_csv(OUT/'verification.csv',index=False)
    pd.DataFrame(distributions,columns=['model','outcome','p10','median','p90']).to_csv(OUT/'quantiles.csv',index=False)
    print('Direct pixel, transition and paired interval checks passed.')
def plot():
    df=pd.read_csv(OUT/'verification.csv')
    df=df[df.source=='clean']
    mpl.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#153044'})
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.7),sharey=True)
    for j,ax in enumerate(axs):
        sub=df[df.metric==['low','miss'][j]]
        ax.axvline(0,ls='--',lw=1,color='gray')
        for k,kind in enumerate(['blur','noise']):
            r=sub[sub.dest==kind].set_index('model').loc[NAMES]
            ax.errorbar(r.delta,np.arange(3)+.2*(k-.5),xerr=[r.delta-r.lo,r.hi-r.delta],fmt=['o','D'][k],color=['#085d72','#c0571e'][k],capsize=2,label=kind.title(),ms=4)
        ax.set_title(['a  Called no/minor','b  Missed as non-building'][j],loc='left',fontsize=10,weight='bold')
        ax.set_yticks(np.arange(3),NAMES);ax.set_ylim(2.48,-.48)
        ax.grid(axis='x',alpha=.23)
        ax.set_xlabel('Change from clean (pp)')
    axs[1].legend(loc='lower center',ncol=2,bbox_to_anchor=(.53,1.14),frameon=False)
    fig.tight_layout()
    fig.savefig('cache/plots/outcomes.png',dpi=360,bbox_inches='tight',pad_inches=.05)
if __name__=='__main__':run();plot()
