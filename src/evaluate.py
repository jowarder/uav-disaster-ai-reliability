"""Run each frozen checkpoint once. Caches retain paired masks for sensitivity analyses."""
from train import *
from perturbations import dest
import cv2 as cv
from scipy.spatial import cKDTree

def xy(rows):
    s=np.array([[r['lon'],r['lat']] for r in rows],float)
    assert np.isfinite(s).all()
    return (s-[-85.5,30])*[111195*np.cos(np.pi/6),111195]
def audit():
    summary={}
    indices={k:index(k) for k in ('train','validation','test')}
    for k,rows in indices.items():
        counts=np.array([r['counts'] for r in rows])
        z=xy(rows)
        summary[k]=dict(images=len(rows),counts=counts.sum(0).tolist(),present=(counts>0).sum(0).tolist(),
         h_images=int((counts[:,4:6].sum(1)>0).sum()),unique=len({r['pixels'] for r in rows}),
         blocks=[len(np.unique(z//b,axis=0)) for b in [200,500]])
    for s1,s2 in [('validation','train'),('test','train'),('test','validation')]:
        a,b=indices[s1],indices[s2]
        dist=cKDTree(xy(b)).query(xy(a))[0]
        summary[s1+'-'+s2]=dict(exact=len({r['pixels'] for r in a}&{r['pixels'] for r in b}),
         raw=len({r['sha256'] for r in a}&{r['sha256'] for r in b}),within50=int((dist<50).sum()),
         dist=np.percentile(dist,[0,25,50,75,100]).tolist())
        if s1=='test' and s2=='train': np.save(OUT/'dist.npy',dist)
    (OUT/'audit.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
    assert not any(r.get('exact') for r in summary.values())
    return indices['test']
def test(name,rows):
    net=model(name)
    net.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True,map_location='cpu'))
    net.eval()
    root=Path('cache/test')
    for key in ('clean','blur85','noise85','blur95','noise95','blur75','noise75'):
        out=OUT/(name+'_'+key+'.npy')
        p=root if key=='clean' else dest(root,int(key[-2:])/100)/key[:-2]
        pred=[]
        for j in range(0,len(rows),6):
            a=np.stack([np.load(p/(r['id']+'.npy'))[:,:,:3] for r in rows[j:j+6]])
            pred.append(predict(net,torch.from_numpy(a).cuda()).cpu().numpy())
        np.save(out,np.concatenate(pred))
        print('saved',out,flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    rows=audit()
    for name in NAMES:
        h=json.loads((OUT/(name+'.json')).read_text())
        assert len(h)==10 and max(r['miou'] for r in h)>.1
        print(name,max(h,key=lambda r:r['miou'])['iou'])
        test(name,rows)
