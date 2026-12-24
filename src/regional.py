"""Reference-mask diagnostic for the pre-defined subset with valid regional SSIM."""
from analysis import *
from train import model,predict,torch
def region(run_net=True):
    root=Path('cache/test')
    q=pd.DataFrame(json.loads((root/'region'/'quality.json').read_text()))
    gq=pd.DataFrame(json.loads((root/'quality.json').read_text()))
    assert (q.id==gq.id).all()
    rows=index('test')
    ok=np.flatnonzero(q.ok & gq.ok)
    gps=xy(rows)[ok]
    q.to_csv(OUT/'quality_region.csv',index=False)
    ids=q.id.iloc[ok].tolist()
    y=np.stack([np.load(root/(k+'.npy'))[:,:,3] for k in ids])
    h=(y==4)|(y==5)
    total=h.sum((1,2))
    records=[]
    counts=[]
    for name in NAMES:
        if run_net:
            net=model(name)
            net.load_state_dict(torch.load(OUT/(name+'.pt'),weights_only=True,map_location='cpu'))
            net.eval()
        maps={}
        for kind in ('blur','noise'):
            path=OUT/(name+'_'+kind+'_region.npy')
            if run_net:
                batch=[]
                for i in range(0,len(ids),6):
                    x=np.stack([np.load(root/'region'/kind/(k+'.npy')) for k in ids[i:i+6]])
                    batch.append(predict(net,torch.from_numpy(x).cuda()).cpu().numpy())
                np.save(path,np.concatenate(batch))
            for lab,pred in [('regional',np.load(path)),('global',np.load(OUT/(name+'_'+kind+'85.npy'),mmap_mode='r')[ok])]:
                maps[lab,kind,'under']=((pred>=2)&(pred<=3)&h).sum((1,2))
                maps[lab,kind,'miss']=(((pred<2)|(pred>5))&h).sum((1,2))
                maps[lab,kind,'either']=maps[lab,kind,'under']+maps[lab,kind,'miss']
        if run_net: del net
        for what in ['under','miss','either']:
            for size in (200,500):
                group=blocks(gps,size)
                values={}
                for lab in ['global','regional']:
                    v=maps[lab,'blur',what]-maps[lab,'noise',what]
                    values[lab]=v
                    for kind in ('blur','noise'):values[lab+'_'+kind]=maps[lab,kind,what]
                values['change']=values['regional']-values['global']
                for lab,v in values.items():
                    c,l,r=interval(v,total,group)
                    records.append(dict(name=name,outcome=what,n=len(ok),H=total.sum(),size=size,groups=len(np.unique(group)),metric=lab,estimate=c,lo=l,hi=r))
                if size==200:counts.append(pd.DataFrame(dict(name=name,id=ids,outcome=what,H=total,**values)))
    d=pd.DataFrame(records)
    d.to_csv(OUT/'region.csv',index=False)
    pd.concat(counts).to_csv(OUT/'region_counts.csv',index=False)
    print(d[(d['size']==200)&(d.outcome=='under')].round(3).to_string(index=False))
if __name__=='__main__':
    torch.set_num_threads(4)
    region()
