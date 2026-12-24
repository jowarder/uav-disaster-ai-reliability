from contextual_analysis import *
net=loadnet(NAMES[0],2026)
rows=[]
for i,h,z in inputs(False):
 d=cv.distanceTransform((~h).astype('uint8'),cv.DIST_L2,cv.DIST_MASK_PRECISE)
 for k in 'bn':
    g=z[k+'G'];r=z[k+'R']
    w=((g.astype('i')-r)**2).sum(2)
    rng=np.random.default_rng(int(i))
    ys=[g,np.where(h[:,:,None],g,g)]
    energy=[];count=[]
    for lo,hi in [(0,8),(32,64)]:
        a=(d>lo)&(d<=hi)&(w>0)
        b=(d>32)&(d<=64)&(w>0) if not lo else (d>0)&(d<=8)&(w>0)
        change=np.zeros_like(h)
        for power in range(18):
            level=(w>=2**power)&(w<2**(power+1))
            ix=np.flatnonzero(a&level)
            change.flat[rng.choice(ix,min(len(ix),int((b&level).sum())),replace=False)]=True
        energy.append(w[change].sum());count.append(change.sum())
        ys.append(np.where(change[:,:,None],r,g))
    assert count[0]==count[1]
    p=predict(net,torch.from_numpy(np.stack(ys)).cuda()).cpu().numpy()
    assert np.array_equal(p[0],p[1])
    m=[((y[h]<2)|(y[h]>5)).sum() for y in p]
    rows.append([i,k,h.sum(),count[0],*energy,m[0],m[2],m[3],(p[0][h]!=p[2][h]).sum(),(p[0][h]!=p[3][h]).sum()])
pd.DataFrame(rows,columns='id kind H count nearEnergy farEnergy base near far nearChange farChange'.split()).to_csv(W/'control.csv',index=False)
