from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()/'src'))
from external_validation import *
out=Path('results/reliability')
a=pd.read_csv(W/'eligibility.csv').query("status=='ok'").sort_values('id')
ids=set(a.query('scale==1 and label in ["major damage","destroyed"]').id)
assert len(ids)==28
masks={}
from rasterio.windows import Window
for path in W.glob('2023*.tif'):
 with rasterio.open(path) as src:
  for b in json.load(open(str(path)+'.json')):
   i=b['building_id']
   if i not in ids:continue
   pts=np.array([[p['x'],p['y']] for p in b['pixels']],np.int32)
   off=(pts.min(0)+pts.max(0)-[512,384])//2
   valid=src.read(4,window=Window(*off,512,384),boundless=True,fill_value=0)>0
   h=cv.fillPoly(np.zeros((384,512),'uint8'),[(pts-off).astype('int32')],1)
   masks[i]={'native':h.astype(bool)&valid}
   assert np.array_equal(masks[i]['native'],readchip(i,1)[1])
   for r in (2,5):
    kernel=np.ones((2*r+1,2*r+1),'uint8')
    for name,fn in [('erode',cv.erode),('dilate',cv.dilate)]:
     masks[i][name+str(r)]=valid&(fn(h,kernel,borderType=cv.BORDER_CONSTANT,borderValue=0)>0)
   for x,y in [(5,0),(-5,0),(0,5),(0,-5)]:
    masks[i][f'shift{x}_{y}']=valid&(cv.warpAffine(h,np.float32([[1,0,x],[0,1,y]]),(512,384))>0)
rows=[]
with torch.inference_mode():
 for seed in SEEDS:
  net=loadnet(NAMES[0],seed)
  for j in range(0,len(a),6):
   batch=list(a.iloc[j:j+6].itertuples())
   if not any(r.id in ids and r.scale==1 for r in batch):continue
   xx=[readchip(r.id,r.scale)[0] for r in batch]
   with torch.autocast('cuda',dtype=torch.bfloat16):
    p=infer(net,norm(torch.from_numpy(np.stack(xx)).cuda())).softmax(1)
   for r,v in zip(batch,p.argmax(1).cpu().numpy()):
    if r.scale!=1 or r.id not in ids:continue
    for label,h in masks[r.id].items():
     z=v[h];assert z.size
     nb=np.isin(z,[2,3,4,5]).sum()
     rows.append([r.id,seed,label,len(z),nb,np.isin(z,[4,5]).sum(),int(2*nb<len(z))])
  del net
df=pd.DataFrame(rows,columns='id seed mask H building severe omitted'.split())
df.to_csv(out/'polygon_counts.csv',index=False)
orig=pd.read_csv(W/'building.csv').query('scale==1 and id in @ids')
chk=df.query("mask=='native'").merge(orig,on=['id','seed'])
print(len(chk),[(k,(chk[k+'_x']-chk[k+'_y']).abs().sum()) for k in ('H','building','severe')])
z=df.groupby(['id','mask']).omitted.sum().unstack()>=2
t=pd.DataFrame({'omissions':z.sum(),'changed':z.ne(z.native,axis=0).sum()})
print(t);t.to_csv(out/'polygons.csv')
