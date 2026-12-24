import numpy as np
import cv2 as cv
import pandas as pd
import json
from pathlib import Path
from evaluate import NAMES,index,xy,OUT,dest
cv.setNumThreads(1)
S=[95,85,75]
def blocks(z,size):
    return np.unique(np.floor(z/size),axis=0,return_inverse=True)[1].ravel()
def hcm(y,p):
    return np.bincount((11*y+p).ravel(),minlength=121).reshape(11,11)
def interval(n,d,g):
    g=np.unique(g,return_inverse=True)[1].ravel()
    x=np.bincount(g,n);y=np.bincount(g,d)
    ix=np.random.default_rng(2026).integers(0,len(x),(2000,len(x)))
    a=x[ix].sum(1);b=y[ix].sum(1)
    if not y.sum():return [None]*3
    return [100*x.sum()/y.sum(),*np.percentile(100*a[b>0]/b[b>0],[2.5,97.5])]
def stats(cm):
    total=cm[4:6,:].sum()
    u=cm[4:6,2:4].sum()
    s=cm[4:6,4:6].sum()
    m=total-u-s
    iou=cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1)-cm.diagonal())
    return dict(U=100*u/total,M=100*m/total,S=100*s/total,
        false_severe=100*cm[2:4,4:6].sum()/cm[2:4].sum(),miou=100*iou.mean(),
        majorIoU=100*iou[4],destroyedIoU=100*iou[5])
def run():
    rows=index('test');p=Path('cache/test')
    z=xy(rows);g=blocks(z,200);far=np.load(OUT/'dist.npy')
    output=[];sensitivity=[];conds=[];quality=[];pairs=[]
    masks=np.stack([np.load(p/(r['id']+'.npy'))[:,:,3] for r in rows])
    h=((masks==4)|(masks==5))
    inner=np.stack([cv.erode(v.astype('uint8'),np.ones((7,7),'uint8'),borderType=cv.BORDER_CONSTANT,borderValue=0)>0 for v in h])
    total=h.sum((1,2))
    for level in S:
        q=pd.DataFrame(json.loads((dest(p,level/100)/'quality.json').read_text()))
        assert list(q.id)==[r['id'] for r in rows]
        ok=q.ok.values
        m=q.loc[ok]
        local=m.dropna(subset=['blur_local','noise_local'])
        v=dict(level=level,n=len(m),h_images=int(((total>0)&ok).sum()),H=int(total[ok].sum()),inner_images=len(local),
          support200=len(np.unique(g[ok&(total>0)])),support500=len(np.unique(blocks(z,500)[ok&(total>0)])),
          residual=(m.blur-m.noise).abs().mean(),maxgap=(m.blur-m.noise).abs().max(),
          local_delta=(local.blur_local-local.noise_local).mean())
        for c in ['blur','noise','blur_local','noise_local','blur_psnr','noise_psnr','blur_parameter','noise_parameter']:
            v[c]=m[c].median()
        quality.append(v)
        q.to_csv(OUT/('quality'+str(level)+'.csv'),index=False)
        for name in NAMES:
            pred={}
            for kind in ['clean','blur','noise']:
                key=kind if kind=='clean' else kind+str(level)
                a=np.load(OUT/(name+'_'+key+'.npy'),mmap_mode='r')
                pred[kind]=a
                cm=np.stack([hcm(y,t) for y,t in zip(masks,a)])
                assert (cm[:,4:6,:].sum((1,2))==total).all()
                np.save(OUT/(name+'_confusion_'+key+'.npy'),cm)
                conds.append(dict(name=name,level=level,kind=kind,**stats(cm[ok].sum(0))))
            def counts(k,mask,cls):
                a=pred[k]
                flag=((a==2)|(a==3)) if cls=='U' else ((a<2)|(a>5))
                return (flag&mask).sum((1,2))
            u,b,n=[counts(k,h,'U') for k in pred]
            mc,mb,mn=[counts(k,h,'M') for k in pred]
            d=b-n
            est,lo,hi=interval(d[ok],total[ok],g[ok])
            output.append(dict(name=name,level=level,estimate=est,lo=lo,hi=hi))
            pair=pd.DataFrame(dict(name=name,level=level,id=q.id,ok=ok,block=g,h=total,clean=u,blur=b,noise=n,miss_clean=mc,miss_blur=mb,miss_noise=mn))
            pairs.append(pair)
            if level!=85:continue
            for key,a,t,groups,sel in [
                ('block500',d,total,blocks(z,500),ok),
                ('equal_image',d/np.maximum(1,total),np.ones(len(d)),g,ok&(total>0)),
                ('miss',mb-mn,total,g,ok),
                ('miss_or_lower',mb+b-mn-n,total,g,ok),
                ('blur_clean',b-u,total,g,ok),
                ('noise_clean',n-u,total,g,ok),
                ('far50m',d,total,g,ok&(far>=50))]:
                if sel.any():
                    est,lo,hi=interval(a[sel],t[sel],groups[sel])
                    sensitivity.append(dict(name=name,metric=key,n=sel.sum(),support=int(t[sel].sum()),estimate=est,lo=lo,hi=hi))
            for key,mask in [('interior',inner),('major',masks==4),('destroyed',masks==5)]:
                v=counts('blur',mask,'U')-counts('noise',mask,'U')
                denom=mask.sum((1,2))
                est,lo,hi=interval(v[ok],denom[ok],g[ok])
                sensitivity.append(dict(name=name,metric=key,n=int((ok&(denom>0)).sum()),support=int(denom[ok].sum()),estimate=est,lo=lo,hi=hi))
            print('analysed',name,level,flush=True)
    for file,rec in [('contrast',output),('sensitivity',sensitivity),('summary',conds),('matching',quality)]:
        df=pd.DataFrame(rec)
        df.to_csv(OUT/(file+'.csv'),index=False)
        print(df.round(3).to_string(index=False))
    pd.concat(pairs).to_csv(OUT/'per_image.csv',index=False)
if __name__=='__main__':run()
