"""One row per case/organ, no GT columns consumed. Sequential execution, resumable by explicit output paths."""
import argparse,csv,json,subprocess,sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.out);root.mkdir(parents=True,exist_ok=True);rows=[]
    with open(a.manifest,newline='') as f:
        for r in csv.DictReader(f):
            cid=r['case_id'];organ=r['organ'];name=cid+'__'+organ
            if any(x in name for x in ('/','\\','..')):raise ValueError('Invalid case/organ name')
            dest=root/name;cmd=[sys.executable,str(Path(__file__).with_name('refine.py'))]
            for key in ('image','ge1','ge2','ge3','config'):cmd+=['--'+key,r[key]]
            cmd+=['--out',str(dest)]
            if r.get('labels','').strip():cmd+=['--labels']+r['labels'].replace(';',' ').split()
            if r.get('assume_mm','').lower() in ('1','true','yes'):cmd+=['--assume-mm']
            if (dest/'freeze.json').exists():status='exists_not_overwritten'
            else:
                with (root/(name+'.log')).open('w') as log:rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
                status='ok' if rc==0 else 'failed_see_log'
            rows.append({'case_id':cid,'organ':organ,'status':status,'out':str(dest)})
            (root/'batch_status.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
