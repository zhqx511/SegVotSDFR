"""Re-run engineering validation into a fresh directory.
Optional actual AMOS inputs must be a prediction-only folder ct/ge1/ge2/ge3.nii.gz.
No reference is read until inference subprocesses finish.
"""
import argparse,sys,subprocess,json,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from image_io import load,write
from make_liver_phantom import make

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--amos-input-dir');p.add_argument('--amos-reference');a=p.parse_args();out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
 if any(out.iterdir()):raise ValueError('Use a fresh output directory')
 fixtures=ROOT/'validation/fixtures';lp=out/'liver_fixture';make(lp)
 cases=[('synthetic_3d',fixtures/'synthetic_image.nii.gz',[fixtures/f'synthetic_ge{i}.nii.gz' for i in (1,2,3)],'mmwhs_mri',[],fixtures/'synthetic_reference.nii.gz',[]),('lits_phantom',lp/'ct.nii.gz',[lp/f'ge{i}.nii.gz' for i in (1,2,3)],'lits_liver_ct',[1,2],lp/'reference.nii.gz',[1,2]),('liver_mri_phantom',lp/'mr.nii.gz',[lp/f'ge{i}.nii.gz' for i in (1,2,3)],'liver_mri',[1,2],lp/'reference.nii.gz',[1,2])]
 if a.amos_input_dir:
  d=Path(a.amos_input_dir).resolve();ct=d/'ct.nii.gz';ms=[d/f'ge{i}.nii.gz' for i in (1,2,3)];ref=load(ct,backend='native');gt=Path(a.amos_reference).resolve() if a.amos_reference else None
  cases.extend([('amos_legacy',ct,ms,'amos_0013_legacy',[],gt,[1]),('amos_general_ct',ct,ms,'amos_ct',[],gt,[1])]);temp=out/'encoded';temp.mkdir()
  for name,s,b in [('ct_slope_half_intercept',.5,-1024.),('ct_slope_two_intercept',2.,-1024.)]:
   f=temp/(name+'.nii.gz');write(f,(ref.array.astype('f4')-b)/s,ref,dtype='f4',slope=s,intercept=b);assert np.array_equal(load(f,backend='native').array,ref.array);cases.append((name,f,ms,'amos_0013_legacy',[],gt,[1]))
  x=np.linspace(.8,1.2,ref.array.shape[0],dtype='f4')[:,None,None];f=temp/'mri_style_ct.nii.gz';write(f,(600-np.clip(ref.array.astype('f4'),-200,300))*x,ref,dtype='f4');cases.append(('mri_style_ct',f,ms,'amos_mri',[],gt,[1]))
 for name,img,ms,conf,labs,gt,gl in cases:
  cmd=[sys.executable,str(ROOT/'refine.py'),'--image',str(img),'--ge1',str(ms[0]),'--ge2',str(ms[1]),'--ge3',str(ms[2]),'--config',str(ROOT/'configs'/f'{conf}.json'),'--out',str(out/name),'--backend','native'];cmd+=['--labels',*map(str,labs)] if labs else [];subprocess.run(cmd,check=True)
 # Evaluation happens only after every inference has frozen its outputs.
 rows=[]
 for name,img,ms,conf,labs,gt,gl in cases:
  if gt is None:continue
  f=out/f'{name}_metrics.csv';cmd=[sys.executable,str(ROOT/'evaluate.py'),'--predictions',str(out/name),'--gt',str(gt),'--csv',str(f),'--backend','native'];cmd+=['--gt-labels',*map(str,gl)] if gl else [];subprocess.run(cmd,check=True)
  with f.open() as h:rows.extend(dict(experiment=name,**r) for r in csv.DictReader(h))
 if a.amos_input_dir:
  for name in ('ct_slope_half_intercept','ct_slope_two_intercept'):
   for m in ('main_A','aux_B','refined'):
    assert np.array_equal(load(out/name/f'{m}.nii.gz',backend='native').array,load(out/'amos_legacy'/f'{m}.nii.gz',backend='native').array)
 if rows:
  with (out/'summary.csv').open('w',newline='') as h:w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
