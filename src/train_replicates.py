"""Extra seeds and size-controlled buffer check. Run from project root."""
from train import data,index,fit,NAMES,torch
import train,json,numpy as np
from pathlib import Path
V=Path('results/segmentation'); R=Path('runs/replicates'); SEEDS=[2026,2027,2028]
def location(mode,seed):
    if seed==2026 and mode in ['full','east']:
        return Path('runs/spatial' if mode=='east' else 'runs')
    return R/(mode+str(seed))
def jobs():
    for seed in SEEDS[1:]:
        for m in NAMES:yield 'full',seed,m
    for seed in SEEDS:
        yield 'random',seed,NAMES[0]
        if seed!=2026:yield 'east',seed,NAMES[0]
def main():
    torch.set_num_threads(4)
    tr=index('train');va=index('validation')
    b=json.loads(Path('runs/spatial/split.json').read_text())
    east=[i for i,r in enumerate(tr) if r['id'] in set(b['train'])]
    vb=[r for r in va if r['id'] in set(b['validation'])]
    assert len(east)==2213 and len(vb)==281
    full=data('train',tr);vv=data('validation',va);bb=data('validation',vb)
    for mode,seed,name in jobs():
        path=location(mode,seed);path.mkdir(parents=True,exist_ok=True)
        log=path/(name+'.json')
        if log.exists() and len(json.loads(log.read_text()))==10 and (path/(name+'.pt')).exists():continue
        ids=range(len(tr)) if mode=='full' else east if mode=='east' else sorted(np.random.default_rng(seed+4000).choice(len(tr),2213,replace=False))
        (path/'training_ids.txt').write_text('\n'.join(tr[i]['id'] for i in ids))
        train.OUT=path
        print('RUN',mode,seed,name,flush=True)
        fit(name,full if mode=='full' else full[ids],vv if mode=='full' else bb,np.sum([tr[i]['counts'] for i in ids],0),10,seed,6)
        torch.cuda.empty_cache()
if __name__=='__main__':main()
