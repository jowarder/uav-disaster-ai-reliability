import json,subprocess
from pathlib import Path
d=json.load(open('data/idalia_manifest.json'))
Path('results/external_validation').mkdir(parents=True,exist_ok=True)
for i in sorted(d['siblings'],key=lambda i:i['rfilename']):
 p=i['rfilename']
 if '/UAS/202308' not in p and 'UAS/building_damage_assessment/202308' not in p:continue
 out=Path('results/external_validation')/Path(p).name
 if out.exists():continue
 print(out,flush=True)
 subprocess.run(['curl.exe','--retry','3','-fsSL','https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs/resolve/'+d['sha']+'/'+p,'-o',str(out)+'.part'],check=True)
 Path(str(out)+'.part').replace(out)
