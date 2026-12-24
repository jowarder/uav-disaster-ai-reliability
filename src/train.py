"""Train one checkpoint per model on the original RescueNet split."""
import argparse,time,random,os,json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from models import model,infer,NAMES
OUT=Path('runs')
OUT.mkdir(exist_ok=True)
def index(split):
    return json.loads((Path('cache')/split/'index.json').read_text())
def data(split,rows):
    a=np.empty((len(rows),384,512,4),np.uint8)
    for j,row in enumerate(rows): a[j]=np.load(Path('cache')/split/(row['id']+'.npy'))
    return torch.from_numpy(a)
def norm(x):
    x=x.permute(0,3,1,2).float()/255.
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
def scores(cm):
    inter=cm.diagonal()
    iou=inter/np.maximum(1,cm.sum(0)+cm.sum(1)-inter)
    return iou
@torch.inference_mode()
def predict(net,a):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        return infer(net,norm(a)).argmax(1).byte()
def valid(net,va):
    net.eval()
    cm=np.zeros((11,11),np.int64)
    for a in va.split(6):
        pred=predict(net,a[:,:,:,:3].cuda())
        cm+=np.bincount((a[:,:,:,3]*11+pred.cpu()).numpy().ravel(),minlength=121).reshape(11,11)
    return cm
def fit(name,tr,va,counts,epochs,seed,batch):
    random.seed(seed);torch.manual_seed(seed);np.random.seed(seed)
    rng=np.random.default_rng(seed)
    torch.backends.cudnn.allow_tf32=True
    net=model(name)
    enc=net.segformer if name==NAMES[0] else net.encoder
    ids=set(map(id,enc.parameters()))
    head=[p for p in net.parameters() if id(p) not in ids]
    opt=torch.optim.AdamW([{'params':enc.parameters(),'lr':6e-5},{'params':head,'lr':6e-4}],weight_decay=.01,fused=True)
    wt=torch.tensor((counts.max()/counts)**.35,dtype=torch.float32,device='cuda').clamp(max=8.)
    log=OUT/(name+'.json')
    best=-1;history=[]
    start=time.monotonic()
    print('Start',name,'epochs',epochs,'batch',batch,'weights',wt,flush=True)
    for e in range(epochs):
        net.train()
        perm=rng.permutation(len(tr))
        loss_sum=torch.zeros((),device='cuda')
        for i in range(len(tr)//batch):
            t=(e+i/(len(tr)//batch))/epochs
            for group,lr in zip(opt.param_groups,[6e-5,6e-4]):
                group['lr']=float(lr*min(1.,.1+30*t)*(.1+.9*(1-t)**.9))
            a=tr[perm[i*batch:(i+1)*batch]].cuda()
            if rng.random()<.5:a=a.flip(1)
            if rng.random()<.5:a=a.flip(2)
            y=a[:,:,:,3].long()
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits=infer(net,norm(a[:,:,:,:3]))
            loss=F.cross_entropy(logits,y,weight=wt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            loss_sum+=loss.detach()
            if i in (29,299):print(name,e+1,i+1,round(time.monotonic()-start,2),float(loss_sum)/(i+1),flush=True)
        cm=valid(net,va)
        ious=scores(cm)
        lossval=float(loss_sum)/(i+1)
        if not np.isfinite(lossval): raise RuntimeError('Training diverged')
        hist=dict(epoch=e+1,loss=lossval,miou=ious.mean(),iou=ious.tolist(),cm=cm.tolist(),seconds=time.monotonic()-start)
        if hist['miou']>best:
            best=hist['miou']
            torch.save(net.state_dict(),OUT/(name+'.tmp'))
            os.replace(OUT/(name+'.tmp'),OUT/(name+'.pt'))
        history.append(hist)
        log.write_text(json.dumps(history,indent=1))
        print(name,e+1,round(hist['seconds']),round(lossval,4),round(ious.mean(),4),ious.round(3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch',type=int,default=6)
    p.add_argument('--models',type=int,nargs='+',default=[0,1,2])
    args=p.parse_args()
    torch.set_num_threads(4)
    while not Path('cache/train/index.json').is_file():time.sleep(15)
    rows=index('train')
    assert len(rows)==3595
    va_rows=index('validation')
    assert not set(r['pixels'] for r in rows).intersection(r['pixels'] for r in va_rows)
    tr=data('train',rows);va=data('validation',va_rows)
    print('train and validation loaded',tr.shape,va.shape,flush=True)
    counts=np.sum([r['counts'] for r in rows],axis=0)
    for idx in args.models:
        fit(NAMES[idx],tr,va,counts,args.epochs,2026,args.batch)
        torch.cuda.empty_cache()
