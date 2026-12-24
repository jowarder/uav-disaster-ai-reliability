"""SSIM 11x11 Gaussian (sigma=1.5), population moments, valid-window mean.
Calibrate without labels, then measure local quality using mask only for diagnostics.
"""
from pathlib import Path
import sys,hashlib,json
import numpy as np
import cv2 as cv
from concurrent.futures import ThreadPoolExecutor
cv.setNumThreads(1)
TARGET=0.85
def dest(p,target):
    return p if target==TARGET else p/str(int(round(target*100)))
def gray(im):
    return cv.cvtColor(im,cv.COLOR_RGB2GRAY).astype(np.float32)
def smooth(v):
    return cv.GaussianBlur(v,(11,11),1.5)
def make_ssim(x):
    a=gray(x)
    u=smooth(a)
    var=smooth(a*a)-u*u
    def ssim(y):
        b=gray(y)
        v=smooth(b)
        return ((2*u*v+6.5025)*(2*(smooth(a*b)-u*v)+58.5225)/
            ((u*u+v*v+6.5025)*(var+smooth(b*b)-v*v+58.5225)))
    return ssim
def kernel(k,axis):
    v=np.zeros((k,k),np.float32)
    if axis==0:v[k//2,:]=1
    elif axis==1:np.fill_diagonal(v,1)
    elif axis==2:v[:,k//2]=1
    else:np.fill_diagonal(v[::-1],1)
    return v/k
def blur(x,width,axis):
    k=min(29,int((width-1)//2)*2+1)
    w=(width-k)/2
    h=kernel(k+2,axis)*w
    h[1:-1,1:-1]+=(1-w)*kernel(k,axis)
    return cv.filter2D(x,-1,h,borderType=cv.BORDER_REFLECT_101)
def noise(x,z,sd):
    return np.clip(np.rint(x+z*sd),0,255).astype('uint8')
def process(arg):
    split,k,axis,target,local=arg
    path=Path('cache')/split
    a=np.load(path/(k+'.npy'))
    x=a[:,:,:3].copy()
    seed=int(hashlib.sha256(k.encode()).hexdigest()[:8],16)
    z=np.random.default_rng(seed).standard_normal(x.shape,dtype=np.float32)
    metric=make_ssim(x)
    row=dict(id=k,axis=axis,seed=seed,target=target)
    h=np.isin(a[:,:,3],[4,5]).astype(np.uint8)
    inner=cv.erode(h,np.ones((11,11),np.uint8),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
    if local and not inner.any():
        row.update(ok=False,inner_n=0)
        return row
    for kind,lo,hi,func in [('blur',1.,31.,lambda t:blur(x,t,axis)),('noise',0.,96.,lambda t:noise(x,z,t))]:
        best=2
        for _ in range(12):
            t=(lo+hi)/2
            y=func(t)
            s=metric(y)
            q=float(s[inner].mean() if local else s[5:-5,5:-5].mean())
            if abs(q-target)<best:
                best=abs(q-target);keep=(t,q,y,s)
            if best<0.0005:break
            if q>target:lo=t
            else:hi=t
        t,q,y,s=keep
        row[kind]=q;row[kind+'_parameter']=t
        row[kind+'_psnr']=cv.PSNR(x,y)
        row[kind+'_global']=float(s[5:-5,5:-5].mean())
        row[kind+'_local']=float(s[inner].mean()) if inner.any() else None
        row['inner_n']=int(inner.sum())
        np.save((path/'region' if local else dest(path,target))/kind/(k+'.npy'),y)
    row['ok']=max(abs(row['blur']-target),abs(row['noise']-target),abs(row['blur']-row['noise']))<=.01
    return row
def run(split,target=TARGET,local=False):
    p=Path('cache')/split
    ids=[a['id'] for a in json.loads((p/'index.json').read_text())]
    p=p/'region' if local else dest(p,target)
    for f in ('blur','noise'):(p/f).mkdir(exist_ok=True,parents=True)
    axes=np.random.default_rng(2026).permutation(np.arange(len(ids))%4)
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows=list(pool.map(process,[(split,k,int(a),target,local) for k,a in zip(ids,axes)]))
    (p/'quality.json').write_text(json.dumps(rows))
    print(split,len(rows),'matched',sum(r['ok'] for r in rows))
    for kind in ('blur','noise','blur_parameter','noise_parameter','blur_local','noise_local'):
        print(kind,np.percentile([r[kind] for r in rows if r.get(kind)!=None],[0,25,50,75,100]))
if __name__=='__main__':
    for t in sys.argv[2:] or [TARGET]:
        if t=='region':run(sys.argv[1],TARGET,True)
        else:run(sys.argv[1],float(t))
