from segmentation_statistics import interval,np,pd,Path
V=Path('results/contextual')
names=['SegFormer-B2','U-Net','DeepLabV3+']
def context():
 sup=pd.read_csv('results/segmentation/support.csv',dtype={'id':str}).set_index('id')
 out=[]
 for n in names+['high','external']:
    frames=[]
    for s in ([2026] if n=='high' else range(2026,2029)):
        f=pd.read_csv((Path('results/external_validation') if n=='external' else V)/('high.csv' if n=='high' else n+str(s)+'.csv'),dtype={'id':str})
        assert (f.M+f.U<=f.H).all()
        if n in names:
            old=np.load(f'results/segmentation/counts/full{s}_{n}.npz')
            for arm in ['bGG','nGG','bRR','nRR']:
                cm=old[('blur' if arm[0]=='b' else 'noise')+('0' if arm[1]=='G' else 'region')]
                delta=f[f.arm==arm].set_index('id').M.reindex(sup.index,fill_value=0).values-(cm[:,4:6,:].sum((1,2))-cm[:,4:6,2:6].sum((1,2)))
                print(n,s,arm,abs(delta).sum(),delta.sum())
        frames.append(f.set_index(['id','arm']).unstack())
    c=sum(frames)/len(frames)
    h=c.H.bGG
    def put(k,v,raw=None):
        den=h.sum()
        vals=[100*x.sum()/den for x in raw] if raw is not None else [np.nan]*3
        ci=interval(v.values,h.values,sup.loc[h.index,'g200'].values) if n!='external' else [np.nan]*2
        vals=vals+[np.nan]*(3-len(vals))
        out.append([n,k,len(h),den,100*v.sum()/den,100*(v/h).mean(),*ci,*vals])
    def diff(a,k):return a.M['b'+k]-a.M['n'+k]
    base=diff(c,'GG')
    for k in ['GG','GR','RG','RR']+(['4','16','32','fade','place'] if n in names else []):
        for t in 'bn':
            m=c.M[t+k]
            put(t+k,m)
            assert (np.abs(m-c.M[t+'GG']-c.loss[t+k]+c.gain[t+k])<1e-5).all()
            if k=='GR':
                for j in ['loss','gain','changed']:put(t+j,c[j][t+k])
        put(k,diff(c,k)-base,[diff(a,k)-diff(a,'GG') for a in frames])
    put('interaction',diff(c,'RR')-diff(c,'GR')-diff(c,'RG')+base)
    if n=='external':
        m=sum((a.M>=a.H*.5+1e-6).astype(int) for a in frames)>=2
        m.to_csv(Path('results/external_validation/paired_buildings.csv'))
        print(m.sum())
 a=pd.DataFrame(out,columns='model arm n H pp equal lo hi s26 s27 s28'.split())
 a.to_csv(V/'context.csv',index=False)
 print(a[a.arm.isin(['GR','RR','interaction'])].round(2).to_string(index=False))
def buildings():
 f=pd.read_csv(Path('results/external_validation/building.csv'))
 f['positive']=f.label.isin(['major damage','destroyed'])
 f['cov']=f.building/f.H
 out=[];rank=[]
 for scale in [1,2,3,4]:
    common=set(f[f.scale==1].id)&set(f[f.scale==2].id)
    a=f[f.scale==(1 if scale in [1,3] else 2)].copy()
    if scale>=3:a=a[a.id.isin(common)]
    g=a.groupby('id')
    assert g.size().eq(3).all()
    v=g[['score','entropy']].mean()
    v['max']=g.score.max();v['sd']=g.score.std()
    truth=g.positive.first()
    for cut in [.25,.5,.75]:
        a['miss']=a['cov']<cut
        a['hit']=(~a.miss)&(a.severe*2>=a.building)
        miss=g.miss.sum()>=2;hit=g.hit.sum()>=2
        out.append([scale,cut,len(v),truth.sum(),miss[truth].sum(),hit[truth].sum(),hit[~truth].sum(),(g.hit.sum()==1).sum()])
    if scale>2:continue
    for k in [5,10,20,30,50]:
        count=int(np.ceil(len(v)*k/100))
        for method in v:
            ids=v[method].sort_values(ascending=False,kind='stable').index[:count]
            rank.append([scale,k,count,method,truth[ids].sum(),truth.sum(),count/len(v)])
 b=pd.DataFrame(out,columns='scale cut n severe omitted retained false onevote'.split())
 b.to_csv(Path('results/external_validation/decisions.csv'),index=False)
 print(b.to_string(index=False))
 r=pd.DataFrame(rank,columns='scale budget count method found total random'.split())
 r.to_csv(Path('results/external_validation/ranking.csv'),index=False)
 print(r.pivot(index=['scale','budget'],columns='method',values='found'))
if __name__=='__main__':buildings();context()
