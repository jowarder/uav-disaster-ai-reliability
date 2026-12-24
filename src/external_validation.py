from contextual_analysis import *
import rasterio
W=Path('results/external_validation')
def chips():
 from rasterio.windows import Window
 records=[]
 dest=W/'chips';dest.mkdir(exist_ok=True)
 for path in sorted(W.glob('2023*.tif')):
    with rasterio.open(path) as src:
        arr=src.read().transpose(1,2,0)
        for b in json.load(open(str(path)+'.json')):
            i=b['building_id'];label=b['label']
            pts=np.array([[p['x'],p['y']] for p in b['pixels']],np.int32)
            for scale in [1,2]:
                shape=np.array([512,384])*scale
                start=(pts.min(0)+pts.max(0)-shape)//2
                off=pts-start
                status='ok'
                valid=inside=0
                if label in ('obscured','un-classified'):status='label'
                elif off.min()<0 or (off>=shape).any():status='clipped'
                else:
                    sub=np.zeros((*shape[::-1],4),'uint8')
                    x,y=np.maximum(0,start);u,v=np.minimum([src.width,src.height],start+shape)
                    if u>x and v>y:sub[y-start[1]:v-start[1],x-start[0]:u-start[0]]=arr[y:v,x:u]
                    mask=cv.fillPoly(np.zeros(sub.shape[:2],'uint8'),[off],1)>0
                    alpha=sub[:,:,3]>0;valid=alpha.mean();inside=alpha[mask].mean()
                    if valid<.80 or inside<.90:status='coverage'
                    else:
                        h=cv.resize((mask&alpha).astype('uint8'),(512,384),interpolation=cv.INTER_NEAREST_EXACT)
                        if h.sum()==0:status='empty'
                        else:
                            rgb=cv.resize(sub[:,:,:3],(512,384),interpolation=cv.INTER_AREA)
                            np.save(dest/(i+str(scale)+'.npy'),np.dstack([rgb,h]))
                records.append([i,path.name[:8],label,scale,valid,inside,status])
        del arr
 a=pd.DataFrame(records,columns='id site label scale valid inside status'.split())
 print(a.groupby(['scale','status','label']).size(),flush=True)
 a.to_csv(W/'eligibility.csv',index=False)
def readchip(i,l):
 ar=np.load(W/'chips'/(i+str(l)+'.npy'))
 return ar[:,:,:3].copy(),ar[:,:,3]>0
def severe(df):
 for j,i in enumerate(df[df.label.isin(['major damage','destroyed'])].id):
    x,h=readchip(i,1)
    pairs=calibrate(x,h,j%4,32000+j)
    if pairs:yield i,h,pairs
@torch.inference_mode()
def run():
 a=pd.read_csv(W/'eligibility.csv').query("status=='ok'").sort_values('id')
 items=list(severe(a[a.scale==1]))
 print(len(items),'matched severe',flush=True)
 allrows=[]
 for seed in SEEDS:
    net=loadnet(NAMES[0],seed)
    for j in range(0,len(a),6):
        b=a.iloc[j:j+6];xx,hh=zip(*(readchip(r.id,r.scale) for r in b.itertuples()))
        with torch.autocast('cuda',dtype=torch.bfloat16):
            p=infer(net,norm(torch.from_numpy(np.stack(xx)).cuda())).softmax(1)
        y=p.argmax(1).cpu().numpy()
        score=p[:,4:6].sum(1).cpu().numpy()
        ent=(-(p*p.clamp(min=1e-10).log()).sum(1)).cpu().numpy()
        for r,v,h,s,e in zip(b.itertuples(),y,hh,score,ent):
            z=v[h];nb=((z>=2)&(z<=5)).sum()
            allrows.append([r.id,r.scale,r.site,r.label,seed,len(z),nb,np.isin(z,[4,5]).sum(),s[h].mean(),e[h].mean()])
    experiment(net,items).to_csv(W/f'external{seed}.csv',index=False)
    del net
    print(seed,time.ctime(),flush=True)
 pd.DataFrame(allrows,columns='id scale site label seed H building severe score entropy'.split()).to_csv(W/'building.csv',index=False)
if __name__=='__main__':
 chips()
 run()
