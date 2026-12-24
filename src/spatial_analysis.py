"""Supplementary geographic replication, locked before primary test prediction."""
from analysis import *
from train import data,fit,model,predict,torch
import train,sys
def main(do_train):
    path=OUT/'spatial'
    path.mkdir(exist_ok=True)
    train.OUT=path
    rows=index('test')
    z=xy(rows)
    cut=np.quantile(z[:,0],1/3)
    sel=z[:,0]<=cut
    ids=np.flatnonzero(sel)
    tr,va=[[r for r,x in zip(index(s),xy(index(s))[:,0]) if x>cut+150] for s in ('train','validation')]
    assert min(xy(tr)[:,0].min(),xy(va)[:,0].min())-z[sel,0].max()>150
    print(len(tr),len(va),len(ids),flush=True)
    (path/'split.json').write_text(json.dumps(dict(train=[r['id'] for r in tr],validation=[r['id'] for r in va],test=[rows[i]['id'] for i in ids])))
    name=NAMES[0]
    if do_train:
        fit(name,data('train',tr),data('validation',va),np.sum([r['counts'] for r in tr],0),10,2026,6)
    root=Path('cache/test')
    testrows=[rows[i] for i in ids]
    clean=data('test',testrows).numpy()
    ys=clean[:,:,:,3]
    g=blocks(z[sel],200)
    h=((ys==4)|(ys==5)).sum((1,2))
    report=[]
    net=model(name)
    net.load_state_dict(torch.load(path/(name+'.pt'),map_location='cpu',weights_only=True))
    net.eval()
    for mode in ('buffer','official'):
        counts=[]
        for key in ('clean','blur','noise'):
            if mode=='buffer':
                a=clean[:,:,:,:3].copy() if key=='clean' else np.stack([np.load(root/key/(r['id']+'.npy')) for r in testrows])
                p=torch.cat([predict(net,t.cuda()).cpu() for t in torch.from_numpy(a).split(6)]).numpy()
                np.save(path/(key+'.npy'),p)
            else:
                p=np.load(OUT/(name+'_'+key+('' if key=='clean' else '85')+'.npy'),mmap_mode='r')[sel]
            cm=np.stack([hcm(y,t) for y,t in zip(ys,p)])
            counts.append(cm[:,4:6,2:4].sum((1,2)))
            report.append(dict(mode=mode,kind=key,**stats(cm.sum(0))))
        est,lo,hi=interval(counts[1]-counts[2],h,g)
        report.append(dict(mode=mode,kind='contrast',estimate=est,lo=lo,hi=hi,n=len(ids),nH=int((h>0).sum()),groups=len(set(g[h>0]))))
    df=pd.DataFrame(report)
    df.to_csv(OUT/'spatial.csv',index=False)
    print(df.round(3).to_string(index=False))
if __name__=='__main__':
    torch.set_num_threads(4)
    main('--report-only' not in sys.argv)
