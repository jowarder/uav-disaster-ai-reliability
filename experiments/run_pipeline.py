from pathlib import Path
import subprocess,sys,shutil
root=Path(__file__).resolve().parents[1]
for step in ['preprocessing validation test train','perturbations validation .85 .95 .75 region','perturbations test .85 .95 .75 region','checks','train','evaluate','analysis','regional','spatial_analysis','figures','verify_results','calibration','train_replicates','evaluate_replicates --refresh','contextual_analysis --refresh','distance_control','external_validation']:
    script,*args=step.split()
    subprocess.run([sys.executable,'src/'+script+'.py',*args],cwd=root,check=True)
for table in ['contrast.csv','sensitivity.csv']:
    shutil.copy2(root/'runs'/table,root/'results/segmentation'/table)
subprocess.run([sys.executable,'experiments/reproduce.py','--refresh'],cwd=root,check=True)
