from evaluate_replicates import *
from train import norm,infer
from perturbations import make_ssim,blur,noise
import cv2 as cv,zipfile,io
from PIL import Image
W=Path('results/contextual');cv.setNumThreads(1);torch.set_num_threads(4)
def loadnet(n,s):
 net=model(n)
 net.load_state_dict(torch.load(location('full',s)/(n+'.pt'),map_location='cpu',weights_only=True))
 return net.eval()
def calibrate(x,h,axis,seed):
 inner=cv.erode(h.astype('uint8'),np.ones((11,11),'uint8'),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
 if not inner.any():return
 sim=make_ssim(x);z=np.random.default_rng(seed).standard_normal(x.shape,dtype=np.float32)
 out={}
 for key in ['G','R']:
    qs=[]
    for k in ['b','n']:
        l,u=(1,31) if k=='b' else (0,96)
        best=9
        for _ in range(12):
            t=(l+u)/2;y=blur(x,t,axis) if k=='b' else noise(x,z,t)
            f=sim(y);q=float(f[inner].mean() if key=='R' else f[5:-5,5:-5].mean())
            if abs(q-.85)<best:best=abs(q-.85);val=q;out[k+key]=y
            if best<.0005:break
            if q>.85:l=t
            else:u=t
        qs.append(val)
    if max(qs+[.85])-min(qs+[.85])>.01:return
 return out
def generate(h,pairs,extra):
 d=cv.distanceTransform((~h).astype('uint8'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
 place=np.roll(h,h.shape[1]//2,axis=1)&~h
 for k in 'bn':
    g,r=pairs[k+'G'],pairs[k+'R']
    assert np.array_equal(np.where(h[:,:,None],g,g),g)
    sets={'GG':g,'RG':np.where(h[:,:,None],r,g),'GR':np.where(h[:,:,None],g,r),'RR':r}
    if extra:
        for t in [4,16,32]:sets[str(t)]=np.where((d>t)[:,:,None],r,g)
        sets['place']=np.where(place[:,:,None],r,g)
        sets['fade']=np.rint(g+(r.astype('f')-g)*np.clip((d-4)/8,0,1)[:,:,None]).astype('uint8')
    for a,y in sets.items():
        if a not in ['RG','RR']:assert np.array_equal(y[h],g[h])
        yield k+a,y
def inputs(high):
 z=zipfile.ZipFile('data/RescueNet/segmentation-testset.zip') if high else None
 if z:files={(Path(x).stem.split('_')[0],Path(x).suffix.lower()):x for x in z.namelist() if '__MACOSX' not in x}
 for a in json.loads((root/'quality.json').read_text()):
    i=a['id'];f=i+'.npy'
    ar=np.load(root/f);h=np.isin(ar[:,:,3],[4,5])
    if not h.any():continue
    if high:
        x=cv.imdecode(np.frombuffer(z.read(files[i,'.jpg']),np.uint8),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
        x=cv.resize(x,(1024,768),interpolation=cv.INTER_AREA)[:,:,::-1].copy()
        h=np.isin(cv.resize(np.asarray(Image.open(io.BytesIO(z.read(files[i,'.png'])))),(1024,768),interpolation=cv.INTER_NEAREST_EXACT),[4,5])
        pairs=calibrate(x,h,a['axis'],a['seed'])
        if pairs is None:continue
    else:pairs={k[0]+l:np.load(path/k/f) for k in ['blur','noise'] for l,path in [('G',root),('R',root/'region')]}
    yield i,h,pairs
@torch.inference_mode()
def experiment(net,items,extra=False,visual=False):
 rows=[]
 for i,h,pairs in items:
    ims=dict(generate(h,pairs,extra))
    pred={}
    for j in range(0,len(ims),4):
        ks=list(ims)[j:j+4]
        y=predict(net,torch.from_numpy(np.stack([ims[k] for k in ks])).cuda()).cpu().numpy()
        for k,v in zip(ks,y):pred[k]=v
    for k,v in pred.items():
        a=v[h];b=pred[k[0]+'GG'][h];m=(a<2)|(a>5);old=(b<2)|(b>5)
        rows.append([i,k,h.sum(),m.sum(),np.isin(a,[2,3]).sum(),(m&~old).sum(),(~m&old).sum(),(a!=b).sum()])
    if visual:np.savez_compressed(W/'examples'/(i+'.npz'),**{k:v for k,v in pred.items() if k[1:] in ('GG','GR')})
 return pd.DataFrame(rows,columns='id arm H M U loss gain changed'.split())
if __name__=='__main__':
 (W/'examples').mkdir(exist_ok=True)
 for mode,s,n in cases():
    if mode!='full':continue
    net=loadnet(n,s)
    for high in ([False,True] if s==2026 and n==NAMES[0] else [False]):
        p=W/('high.csv' if high else n+str(s)+'.csv')
        if p.exists() and '--refresh' not in sys.argv:continue
        print(p,time.ctime(),flush=True)
        r=experiment(net,inputs(high),not high,not high and n==NAMES[0] and s==2026)
        r.to_csv(p,index=False)
    del net
