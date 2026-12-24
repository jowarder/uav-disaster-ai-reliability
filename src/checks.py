"""Quick audits independent of trained weights."""
from analysis import *
from perturbations import make_ssim,gray,kernel
from skimage.metrics import structural_similarity
def checks():
    y=np.array([[4,4,4,5,5,5,3,3]],np.uint8)
    pred=np.array([[2,3,4,0,6,5,4,2]],np.uint8)
    s=stats(hcm(y,pred))
    assert all(np.isclose(s[k],100./3) for k in ('S','U','M')) and s['false_severe']==50
    assert np.allclose(interval(np.array([2,1]),np.array([4,2]),np.array([0,1])),[50]*3)
    for a in range(4):
        assert np.isclose(kernel(3,a).sum(),1)
    for split in ('validation','test'):
        base=Path('cache')/split
        r0=index(split)
        for target in [95,85,75,'region']:
            folder=dest(base,target/100) if target!='region' else base/'region'
            q=json.loads((folder/'quality.json').read_text())
            assert [r['id'] for r in r0]==[r['id'] for r in q]
            for row in q:
                if row['ok']:
                    b,n,t=row['blur'],row['noise'],row['target']
                    assert max(abs(b-n),abs(b-t),abs(n-t))<=.01000001
            for row in [r for r in q if r['ok']][::70]:
                a=np.load(base/(row['id']+'.npy'))
                for cond in ['noise','blur']:
                    v=np.load(folder/cond/(row['id']+'.npy'))
                    sc,ss=structural_similarity(gray(a[:,:,:3]),gray(v),data_range=255,gaussian_weights=True,use_sample_covariance=False,full=True)
                    if target=='region':
                        mask=cv.erode(np.isin(a[:,:,3],[4,5]).astype('uint8'),np.ones((11,11),'uint8'),borderType=cv.BORDER_CONSTANT,borderValue=0)>0
                        sc=ss[mask].mean()
                    assert abs(sc-row[cond])<.0001,(sc,row[cond])
    print('SSIM, indexing, synthetic error counts, and ratio bootstrap checks passed.')
if __name__=='__main__':checks()
