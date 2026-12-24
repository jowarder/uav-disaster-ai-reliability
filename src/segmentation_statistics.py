import numpy as np,pandas as pd,json
from pathlib import Path
V=Path('results/segmentation')
def interval(n,d,g):
    g=np.unique(g,return_inverse=True)[1].ravel()
    x=np.bincount(g,n);y=np.bincount(g,d)
    ix=np.random.default_rng(2026).integers(0,len(x),(2000,len(x)))
    a=x[ix].sum(1);b=y[ix].sum(1)
    return np.percentile(100*a[b>0]/b[b>0],[2.5,97.5])
def scores(c):
    a=c.sum(1);h=a[:,4:6].sum((1,2))
    u=a[:,4:6,2:4].sum((1,2));s=a[:,4:6,4:6].sum((1,2))
    diag=a.diagonal(axis1=1,axis2=2)
    return dict(U=100*u/h,M=100*(h-u-s)/h,S=100*s/h,reverse=100*a[:,2:4,4:6].sum((1,2))/a[:,2:4].sum((1,2)),iou=100*(diag/np.maximum(1,a.sum(1)+a.sum(2)-diag)).mean(1))
def run():
    f=pd.read_csv(V/'support.csv',dtype={'id':str})
    q=pd.read_csv(V/'test_quality.csv',dtype={'id':str})
    def ok(rule,i=0):return q[(q.rule==rule)&(q.rep==i)&q.ok].id
    rot=np.logical_and.reduce([f.id.isin(ok('ssim',i)) for i in range(4)])
    common=(f.id.isin(ok('psnr'))&f.id.isin(ok('regionDB'))).values
    west=f.west.values
    out=[];summ=[];audit=[]
    for model in ['SegFormer-B2','U-Net','DeepLabV3+']:
        def get(mode):
            files=[np.load(V/'counts'/f'{mode}{i}_{model}.npz') for i in range(2026,2029)]
            return {k:np.stack([a[k] for a in files]) for k in files[0].files}
        c=get('full')
        truth=c['clean'][0].sum(-1)
        h=truth[:,4:6].sum(1)
        assert h.sum()==2476521 and (h>0).sum()==169
        for k,a in c.items():
            assert np.all(a.sum(-1)==truth*np.where(h[:,None]>0,1,int('region' not in k)))
            old=Path('runs')/(model+'_confusion_'+k.replace('0','85')+'.npy')
            if old.exists():
                b=np.load(old)
                diff=abs((a[0] if b.ndim==3 else a[0].sum(0))-b).sum()
                audit.append([model,k,diff])
        def row(label,a,mask):
            for metric,v in scores(a[:,mask]).items():
                summ.append([model,label,metric,*v,v.mean(),v.std(ddof=1)])
        allrows=np.ones(len(f),bool)
        for k in ['clean','blur0','noise0']:row(k,c[k],allrows)
        def parts(a):
            u=a[:,:,4:6,2:4].sum((2,3));s=a[:,:,4:6,4:6].sum((2,3))
            return np.stack([u,-u-s,s])
        def effect(label,x,mask):
            for key,d in zip('UMS',x):
                nums=d[:,mask];den=h[mask]
                v=100*nums.sum(1)/den.sum()
                ci=[interval(nums.mean(0),den,f['g'+str(r)].values[mask]) for r in (200,500)]
                out.append([model,label,key,len(den),(den>0).sum(),den.sum(),*v,v.mean(),v.std(ddof=1),*ci[0],*ci[1]])
        def gap(k):return parts(c['blur'+k])-parts(c['noise'+k])
        for k in ['0','75','95']:effect(k,gap(k),f.ok75.values if k=='75' else allrows)
        effect('rot',np.mean([gap(k) for k in ['0','ssim1','ssim2','ssim3']],0),rot)
        effect('rot_base',gap('0'),rot)
        for tag,k,j in [('SSIM','0','region'),('PSNR','psnr0','regionDB0')]:
            effect(tag+'G',gap(k),common);effect(tag+'R',gap(j),common);effect(tag+'Shift',gap(j)-gap(k),common)
        effect('interaction',gap('regionDB0')-gap('psnr0')-gap('region')+gap('0'),common)
        if model=='SegFormer-B2':
            for mode in ['full','random','east']:
                a=c if mode=='full' else get(mode)
                for k in ['clean','blur0','noise0']:
                    assert np.all(a[k][:,west].sum(-1)==truth[west])
                    row(mode+k,a[k],west)
                if mode=='random':control=a
                if mode=='east':effect('east_random',parts(a['clean'])-parts(control['clean']),west)
    if audit: pd.DataFrame(audit,columns=['model','input','absolute_count_difference']).to_csv(V/'audit.csv',index=False)
    pd.DataFrame(summ,columns='model input metric seed26 seed27 seed28 mean sd'.split()).to_csv(V/'rates.csv',index=False)
    pd.DataFrame(out,columns='model condition metric n nh pixels seed26 seed27 seed28 mean sd lo hi lo500 hi500'.split()).to_csv(V/'effects.csv',index=False)
if __name__=='__main__':run()
