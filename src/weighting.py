from segmentation_statistics import *
q=pd.read_csv(V/'test_quality.csv',dtype={'id':str})
f=pd.read_csv(V/'support.csv',dtype={'id':str})
m=np.logical_and.reduce([f.id.isin(q[q.ok&(q.rule==r)].id) for r in ['psnr','regionDB']])
out=[]
for model in ['SegFormer-B2','U-Net','DeepLabV3+']:
 for metric,g,r in [('SSIM','0','region'),('PSNR','psnr0','regionDB0')]:
    ds=[]
    for i in (2026,2027,2028):
        a=np.load(V/'counts'/f'full{i}_{model}.npz')
        h=a['clean'][m,4:6].sum((1,2))
        def omission(k):return h-a[k][m,4:6,2:6].sum((1,2))
        def gap(t):return omission('blur'+t)-omission('noise'+t)
        ds.append(gap(r)-gap(g))
    d=np.mean(ds,0)
    x=np.array(ds)/h
    lo,hi=interval(d/h,np.ones(len(h)),f.g200.values[m])
    out.append([model,metric,len(h),100*d.sum()/h.sum(),100*np.mean(x),lo,hi,(x.mean(1)<0).sum(),(d<0).sum(),(d>0).sum(),(d==0).sum()])
b=pd.DataFrame(out,columns='model metric n pixel_pp frame_pp low high negative_fits negative_frames positive_frames ties'.split())
b.to_csv('results/segmentation/weighting_review.csv',index=False)
print(b.round(2).to_string(index=False))
