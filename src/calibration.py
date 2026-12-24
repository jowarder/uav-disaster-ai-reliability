"""Repeat calibration at SSIM 0.85 and PSNR 26 dB. Inputs in model grid, not camera units."""
from perturbations import *
import pandas as pd
save=Path('results/segmentation')
def build(args):
    split,r=args
    orig=Path('cache')/split
    key=r['id']
    a=np.load(orig/(key+'.npy'))
    x=a[:,:,:3].copy()
    inner=cv.erode(np.isin(a[:,:,3],[4,5]).astype(np.uint8),np.ones((11,11),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
    u=make_ssim(x)
    rows=[]
    for rep in range(4):
        axis=(r['axis']+rep)%4
        z=np.random.default_rng(r['seed']+rep).standard_normal(x.shape,dtype=np.float32)
        for rule in (['ssim','psnr','regionDB'] if rep==0 and inner.any() else ['ssim','psnr'] if rep==0 else ['ssim']):
            target,tol=(.85,.01) if rule=='ssim' else (26.,.15)
            root=save/'inputs'/split/(rule+str(rep))
            row=dict(id=key,rule=rule,rep=rep,axis=axis,seed=r['seed']+rep,target=target,tolerance=tol)
            for kind,lo,hi,func in [('blur',1.,31.,lambda t:blur(x,t,axis)),('noise',0.,96.,lambda t:noise(x,z,t))]:
                best=float('inf')
                for _ in range(12 if rule=='ssim' else 15):
                    t=(lo+hi)/2
                    y=func(t)
                    if rule=='ssim':q=float(u(y)[5:-5,5:-5].mean())
                    elif rule=='psnr':q=cv.PSNR(x,y)
                    else:q=cv.PSNR(x[inner],y[inner])
                    if abs(q-target)<best:best=abs(q-target);keep=(t,q,y)
                    if best<(.0005 if rule=='ssim' else .005):break
                    if q>target:lo=t
                    else:hi=t
                t,q,y=keep
                s=u(y)
                row[kind]=q;row[kind+'_parameter']=t
                row[kind+'_ssim']=float(s[5:-5,5:-5].mean())
                row[kind+'_db']=cv.PSNR(x,y)
                row[kind+'_local']=float(s[inner].mean()) if inner.any() else None
                if rule=='ssim' and rep==0:
                    assert np.array_equal(y,np.load(orig/kind/(key+'.npy')))
                elif split=='test':
                    (root/kind).mkdir(exist_ok=True,parents=True)
                    np.save(root/kind/(key+'.npy'),y)
            row['ok']=max(abs(row['blur']-target),abs(row['noise']-target),abs(row['blur']-row['noise']))<=tol
            rows.append(row)
    return rows
if __name__=='__main__':
    for split in ('validation','test'):
        prev=json.loads((Path('cache')/split/'quality.json').read_text())
        with ThreadPoolExecutor(max_workers=4) as pool:
            d=pd.DataFrame([r for rs in pool.map(build,[(split,r) for r in prev]) for r in rs])
        print(split,d.groupby(['rule','rep']).ok.agg(['sum','size']),flush=True)
        d.to_csv(save/(split+'_quality.csv'),index=False)
