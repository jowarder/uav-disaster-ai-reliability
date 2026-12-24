"""Validate each archive and unpack images directly into compact training arrays."""
from pathlib import Path
import io,zipfile,hashlib,time,json,sys,os
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import cv2 as cv
import numpy as np
cv.setNumThreads(1)
MD5={'train':'7ab79503e940de6301098a01a035a62f','validation':'51360be8ea3f73233605a767801c9d1c','test':'6dbd095cf14d9ddfdf1312d5f1949aeb'}
def coord(d,idx):
    if idx not in d: return None
    a,b,c=map(float,d[idx]);return (a+b/60+c/3600)*(-1 if d[idx-1] in ('S','W') else 1)

def prepare(split):
    path=Path('data/RescueNet/segmentation-'+split+'set.zip')
    out=Path('cache')/split
    out.mkdir(exist_ok=True,parents=True)
    while not (path.exists() and zipfile.is_zipfile(path)):time.sleep(15)
    with path.open('rb') as fh: assert hashlib.file_digest(fh,'md5').hexdigest()==MD5[split]
    print(split,'verified',flush=True)
    with zipfile.ZipFile(path) as z:
        jpg={};mask={}
        for f in z.namelist():
            if '__MACOSX' in f or Path(f).name.startswith('.'):continue
            key=Path(f).stem.split('_')[0]
            if f.lower().endswith(('.jpg','.jpeg')):
                assert key not in jpg and key.isdigit(), f
                jpg[key]=f
            if f.lower().endswith('.png'):
                assert key not in mask and key.isdigit(), f
                mask[key]=f
        print(len(jpg),len(mask),list(jpg.items())[:1],list(mask.items())[:1])
        assert jpg.keys()==mask.keys() and jpg
        def process(k):
            raw=z.read(jpg[k]); label=z.read(mask[k])
            img=Image.open(io.BytesIO(raw)); gps=img.getexif().get_ifd(34853)
            arr=cv.imdecode(np.frombuffer(raw,np.uint8),cv.IMREAD_COLOR|cv.IMREAD_IGNORE_ORIENTATION)
            y=np.asarray(Image.open(io.BytesIO(label)))
            assert arr.shape[:2]==y.shape and arr.shape[1]==img.width and y.max()<=10,(k,arr.shape,y.shape,y.max())
            x=cv.resize(arr,(512,384),interpolation=cv.INTER_AREA)[:,:,::-1]
            y=cv.resize(y,(512,384),interpolation=cv.INTER_NEAREST_EXACT)
            np.save(out/(k+'.npy'),np.dstack((x,y)))
            return dict(id=k,source=jpg[k],shape=img.size,sha256=hashlib.sha256(raw).hexdigest(),pixels=hashlib.sha256(x.tobytes()).hexdigest(),lat=coord(gps,2),lon=coord(gps,4),counts=np.bincount(y.ravel(),minlength=11).tolist())
        result=[]
        with ThreadPoolExecutor(max_workers=5) as pool:
            for i,item in enumerate(pool.map(process,sorted(jpg))):
                result.append(item)
                if i%200==0: print(split,i,flush=True)
        print(split,len(result),set(tuple(r['shape']) for r in result),sum(r['lat'] is not None for r in result),np.sum([r['counts'] for r in result],0))
        (out/'index.tmp').write_text(json.dumps(result))
        os.replace(out/'index.tmp',out/'index.json')
if __name__=='__main__':
    for split in sys.argv[1:]:prepare(split)
