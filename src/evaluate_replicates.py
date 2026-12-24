"""Run completed checkpoints in deterministic order, saving per-frame confusion counts only."""
from train_replicates import location,SEEDS,V,NAMES,index,data,torch
from train import model,predict
import numpy as np,pandas as pd,json,time,sys
from pathlib import Path
root=Path('cache/test')
C=V/'counts'
def cases():
    for mode in ['full','random','east']:
        for seed in SEEDS:
            for name in (NAMES if mode=='full' else NAMES[:1]):yield mode,seed,name
def evalkey(mode,seed,name):return C/(mode+str(seed)+'_'+name+'.npz')
def verify():
    truth=pd.read_csv(V/'test_quality.csv',dtype={'id':str})
    ids=[r['id'] for r in index('test')]
    assert list(truth[(truth.rule=='ssim')&(truth.rep==0)].id)==ids
    sub=[r['id'] for r in index('test') if sum(r['counts'][4:6])>0]
    assert list(truth[truth.rule=='regionDB'].id)==sub
    assert set(sub)=={r['id'] for r in json.loads((root/'region'/'quality.json').read_text()) if r['ok']}
    return ids
def keys(mode):
    yield 'clean',root
    for k in ('blur','noise'):
        yield k+'0',root/k
        if mode!='full':continue
        for level in ['75','95','region']:
            yield k+level,root/level/k
        for level in ['ssim1','ssim2','ssim3','psnr0','regionDB0']:
            yield k+level,V/'inputs/test'/level/k
def run():
    C.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    ids=verify()
    full=data('test',index('test')).numpy()
    western=json.loads(Path('runs/spatial/split.json').read_text())['test']
    for mode,seed,name in cases():
        where=location(mode,seed)
        output=evalkey(mode,seed,name)
        if output.exists() and '--refresh' not in sys.argv:continue
        log=json.loads((where/(name+'.json')).read_text())
        assert len(log)==10
        print(mode,seed,name,'start',time.ctime(),flush=True)
        net=model(name)
        net.load_state_dict(torch.load(where/(name+'.pt'),map_location='cpu',weights_only=True))
        net.eval()
        buf={}
        for key,folder in keys(mode):
            cm=np.zeros((len(ids),11,11),np.int64)
            subset=[j for j,id in enumerate(ids) if (mode=='full' or id in western) and ('region' not in key or np.isin(full[j,:,:,3],[4,5]).any())]
            for start in range(0,len(subset),6):
                ix=subset[start:start+6]
                x=full[ix,:,:,:3].copy() if key=='clean' else np.stack([np.load(folder/(ids[j]+'.npy')) for j in ix])
                y=predict(net,torch.from_numpy(x).cuda()).cpu().numpy()
                for idx,v in zip(ix,y):
                    cm[idx]=np.bincount((full[idx,:,:,3]*11+v).ravel(),minlength=121).reshape(11,11)
            assert np.all(cm[subset].sum((1,2))==512*384)
            buf[key]=cm
        with output.with_suffix('.tmp').open('wb') as f: np.savez_compressed(f,**buf)
        output.with_suffix('.tmp').replace(output)
        del net
        torch.cuda.empty_cache()
        print(output,time.ctime(),flush=True)
if __name__=='__main__':run()
