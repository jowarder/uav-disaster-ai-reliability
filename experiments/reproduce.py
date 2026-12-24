from pathlib import Path
import sys, subprocess, pandas as pd
root=Path(__file__).resolve().parents[1]
files=[root/'results'/group/(key+'.csv') for group,keys in {'segmentation':['rates','effects','weighting_review'],'contextual':['context'],'external_validation':['decisions','votes','ranking','paired_buildings']}.items() for key in keys]
expected={} if '--refresh' in sys.argv else {p:pd.read_csv(p) for p in files}
for name in ['segmentation_statistics','weighting','context_statistics','audit']:
    subprocess.run([sys.executable,'src/'+name+'.py'],cwd=root,check=True)
for p,d in expected.items():
    pd.testing.assert_frame_equal(d,pd.read_csv(p),check_exact=True)
rates=pd.read_csv(files[0])
rates[rates.input.str.startswith(('random','east','full'))].to_csv(root/'results/geographic/western_scores.csv',index=False)
print('Verified tables:',len(expected))
