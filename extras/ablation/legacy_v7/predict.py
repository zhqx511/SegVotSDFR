"""Prediction only: CT and 3 masks, no GT input."""
import argparse,json,time
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from threadpoolctl import threadpool_limits
from legacy_support import read_nii,check_geometry,write_nii,surf,digest,sm,graphcut,sdf

def main(data,out):
 out.mkdir(parents=True,exist_ok=True);(out/'masks').mkdir(exist_ok=True);assert not (out/'freeze.json').exists()
 t0=time.time();ct,h,sp=read_nii((data/'ct.nii.gz').read_bytes());shape=ct.shape;masks=[]
 for i in (1,2,3):
  a,hh,ss=read_nii((data/f'ge{i}.nii.gz').read_bytes());check_geometry(hh,h);assert np.all((a==0)|(a==1));masks.append(a>0)
 union=np.logical_or.reduce(masks);pts=np.argwhere(union);lo=np.maximum(0,pts.min(0)-np.ceil(24/sp).astype(int));hi=np.minimum(shape,pts.max(0)+1+np.ceil(24/sp).astype(int));crop=tuple(slice(a,b) for a,b in zip(lo,hi));I=np.clip(ct[crop].astype('f4'),-200,300);m1,m2,m3=[m[crop].copy() for m in masks];del masks,ct,union,pts,a
 ms=np.stack([m1,m2,m3]);votes=ms.sum(0);core=votes==3;outside=votes==0;dis=(votes>0)&(votes<3);un=~dis;A=surf(m1)&surf(m2)&surf(m3);P=np.stack([sdf(m,sp) for m in ms]);p1,p2,p3=P;mean=P.mean(0);depth=np.min(abs(P),axis=0);dA=nd.distance_transform_edt(~A,sampling=sp).astype('f4');band=abs(p2)<=20;protect=1-np.exp(-dA*dA/(2*1.5**2));taper=np.clip((20-abs(p2))/3,0,1)
 assert np.all(m3<=m2) and np.all(m2<=m1), 'nested design requires ge3 <= ge2 <= ge1'
 plan={'seed':1701,'main':'exact v6 alt_shellblend_0_n5','auxiliary':'oriented CT face classification + strict graph','edge_strength':[0,0.5,1,2],'aux_appearance':['physical30','blend','shellblend'],'aux_image_weight':3,'fusion_weights':[0.25,0.5,0.75],'arbitration_penalty':[0.25,0.75,1.5],'selection':'min fixed proxy energy + .15 edits vs A, including A fallback','note':'known case, retrospective selection not blind'};(out/'design.json').write_text(json.dumps(plan,indent=2));manifest=[];diag={};saved={};proxies=[]
 def save(name,m,kind,params=None):
  m=np.asarray(m,bool);saved[name]=m.copy();full=np.zeros(shape,np.uint16);full[crop]=m;path=out/'masks'/f'{name}.nii.gz';write_nii(path,h,full);manifest.append(dict(name=name,kind=kind,parameters=params or {},voxels=int(m.sum()),changes_vs_ge2=int((m!=m2).sum()),consensus_label_changes=int(((m!=m2)&un).sum()),anchor_voxels_retained=int((m&A).sum()),anchor_voxels_still_surface=int((surf(m)&A).sum()),sha256=digest(path)));print(name,int(m.sum()),'unanimous changes',manifest[-1]['consensus_label_changes'],flush=True)
 for name,m in zip(['ge1','ge2','ge3'],ms):save(name,m,'input')
 fs=[I]
 for s in (1.,2.,4.):
  g=sm(I,(s,s,0),sp);fs.extend([g,np.sqrt(np.maximum(sm(I*I,(s,s,0),sp)-g*g,0)),np.hypot(np.gradient(g,sp[0],axis=0),np.gradient(g,sp[1],axis=1))])
 fs.extend([sm(I,(2.,2.,3.),sp),I-fs[4]])
 for s in (1.5,3.,6.):fs.append(I-sm(I,(s,s,0),sp))
 X=np.stack(fs,axis=-1).astype('f4');del fs
 din=np.stack([nd.distance_transform_edt(core[:,:,k],sampling=sp[:2]) for k in range(I.shape[2])],axis=2);dout=np.stack([nd.distance_transform_edt(outside[:,:,k],sampling=sp[:2]) if not outside[:,:,k].all() else np.full(I.shape[:2],100.) for k in range(I.shape[2])],axis=2)
 pos=core&(din>=2)&(abs(p2)<=12);neg=outside&(dout>=2)&(abs(p2)<=12)
 rng=np.random.default_rng(plan['seed']);tr=[];ys=[]
 for z in range(I.shape[2]):
  pp=np.argwhere(pos[:,:,z]);nn=np.argwhere(neg[:,:,z]);n=min(1000,len(pp),len(nn))
  if n<20:continue
  for a,y in [(pp,1),(nn,0)]:
   a=a[rng.choice(len(a),n,replace=False)];tr.append(np.c_[a,np.full(n,z)]);ys.append(np.full(n,y))
 tr=np.concatenate(tr);y=np.concatenate(ys);xt=X[tuple(tr.T)];zs=tr[:,2];unique=np.unique(zs);print('crop',I.shape,'anchors',int(A.sum()),'training',len(y),'features',X.shape[-1],flush=True)
 def fit(x,y):
  sc=StandardScaler().fit(x);lr=LogisticRegression(C=.3,max_iter=250).fit(sc.transform(x),y);gb=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=3,random_state=1701).fit(x,y);return sc,lr,gb
 def pred(model,x):
  sc,lr,gb=model;return np.stack([np.clip(lr.decision_function(sc.transform(x)),-6,6),np.clip(gb.decision_function(x),-6,6)])
 def scores(a,b):return {'balanced_accuracy':float(balanced_accuracy_score(b,a>0)),'auc':float(roc_auc_score(b,a))}
 # Near-shell training, identical sampling RNG to v5 0--2 mm ablation.
 rr=[];yy=[];rgen=np.random.default_rng(1701)
 for z in range(I.shape[2]):
  pp=np.argwhere(core[:,:,z]&(din[:,:,z]<=2)&band[:,:,z]);nn=np.argwhere(outside[:,:,z]&(dout[:,:,z]<=2)&band[:,:,z]);n=min(700,len(pp),len(nn))
  if n<20:continue
  for a,v in [(pp,1),(nn,0)]:
   a=a[rgen.choice(len(a),n,replace=False)];rr.append(np.c_[a,np.full(n,z)]);yy.append(np.full(n,v))
 nr=np.concatenate(rr);ny=np.concatenate(yy);trall=np.concatenate([tr,nr]);yall=np.r_[y,ny];xall=X[tuple(trall.T)];zall=trall[:,2];zz_all=np.arange(I.shape[2]);xyz=np.argwhere(dis);xx=X[dis];inner=m2&~m3;outer=m1&~m2
 def evidence(f):return f.mean(0)*np.exp(-abs(f[0]-f[1])/3)
 def axial(weights=None):
  f=np.zeros((2,*I.shape),'f4');ws=np.zeros(I.shape[2],'f4')
  for center in np.unique(np.r_[unique[::4],unique[-1]]):
   sel=abs(zall-center)<=5
   if len(np.unique(yall[sel]))<2:continue
   if weights is None:g=fit(xall[sel],yall[sel])
   else:
    sw=weights[sel].copy();ys=yall[sel];sw/=np.where(ys==1,sw[ys==1].sum(),sw[ys==0].sum());sw*=len(sw)/2;sc=StandardScaler().fit(xall[sel],sample_weight=sw);lr=LogisticRegression(C=.3,max_iter=250).fit(sc.transform(xall[sel]),ys,sample_weight=sw);gb=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=3,random_state=1701).fit(xall[sel],ys,sample_weight=sw);g=(sc,lr,gb)
   w=np.exp(-((zz_all-center)/3.)**2/2).astype('f4');w[abs(zz_all-center)>7]=0;b=dis&(w[None,None,:]>0);f[:,b]+=pred(g,X[b])*np.broadcast_to(w[None,None,:],I.shape)[b];ws+=w
  f/=np.maximum(ws,1e-6)[None,None,None,:];b=dis&(ws[None,None,:]==0)
  if b.any():f[:,b]=pred(fit(xall,yall),X[b])
  return f
 ax=axial();ea=evidence(ax);print('axial trained',flush=True)
 from sklearn.cluster import KMeans
 from scipy.spatial.distance import cdist
 physical=xyz*sp;trainphysical=trall*sp;centers=KMeans(n_clusters=12,n_init=3,random_state=1701).fit(physical).cluster_centers_;td=cdist(trainphysical,centers);qd=cdist(physical,centers)
 fsum=np.zeros((2,len(xyz)));ws=np.zeros(len(xyz));counts=[]
 for j in range(len(centers)):
  ix=td[:,j]<=30;nn=[int((ix&(yall==k)).sum()) for k in (0,1)];counts.append(nn)
  if min(nn)<100:continue
  rg=np.random.default_rng(1701+j);n=min(*nn,3500);sel=np.r_[rg.choice(np.flatnonzero(ix&(yall==0)),n,replace=False),rg.choice(np.flatnonzero(ix&(yall==1)),n,replace=False)];model=fit(xall[sel],yall[sel]);b=qd[:,j]<=30;w=np.exp(-qd[b,j]**2/(2*15**2));fsum[:,b]+=pred(model,xx[b])*w;ws[b]+=w
 f=ax[:,dis].copy();ok=ws>1e-6;f[:,ok]=fsum[:,ok]/ws[ok];ep=np.zeros_like(p2);ep[dis]=evidence(f);eb=.5*(ep+ea);diag['physical']={'coverage':float(ok.mean()),'counts':counts};print('physical trained',flush=True)
 # Distinct shell models, using only unanimous labels; weights depend on sample-to-shell distance, not unknown labels.
 shell_e=[]
 for sh in (inner,outer):
  d=nd.distance_transform_edt(~sh,sampling=sp)[tuple(trall.T)];w=.2+.8*np.exp(-d*d/(2*8**2));shell_e.append(evidence(axial(w)))
 es=np.where(inner,shell_e[0],shell_e[1]);ems={'axial':ea,'physical30':ep,'blend':eb,'shell':es,'shellblend':.5*(es+eb)};pair=(p2+p3)/2
 phi=p2.copy()
 for it in range(5):
  m=graphcut(-(.5*pair+.5*phi)/2+2*ems['shellblend'],dis,m2,I,sp);delta=sm(np.clip(sdf(m,sp)-phi,-4,4),(.8,.8,0),sp);phi=np.clip(p2+np.clip(phi+protect*delta-p2,-12,12),p1,p3)
 phiA=phi;mainmask=np.where(dis,phiA<=0,m2);save('main_A',mainmask,'main',{'rounds':5,'exact_v6':True})
 from dual import edge_model,cut,energy
 E,diag['edge_training']=edge_model(I,sp,core,outside,dis,A);print('edge trained',diag['edge_training'],flush=True)
 L0=-pair/2+2*ems['shellblend'];proxy=[]
 def reg(name,m,kind,params):
  save(name,m,kind,params);proxy.append({'name':name,'energy':energy(m,L0,dis,I,sp,E,1.),'edits_vs_A':int((m!=mainmask).sum())})
 proxy.append({'name':'main_A','energy':energy(mainmask,L0,dis,I,sp,E,1.),'edits_vs_A':0})
 def project(p):return np.clip(p2+np.clip(p-p2,-12,12),p1,p3)
 def asmask(p):return np.where(dis,p<=0,m2)
 for en in ('physical30','blend','shellblend'):
  L=-pair/2+3*ems[en]
  for k in (0.,.5,1.,2.):
   B=cut(L,dis,m2,I,sp,E,k);tag=f'{en}_k{k:g}';reg('aux_'+tag,B,'aux',{'appearance':en,'k':k});pb=sdf(B,sp);res=np.clip(pb-phiA,-4,4);free=dis&(B!=mainmask)
   for w in (.25,.5,.75):
    p=project(phiA+w*protect*res);reg(f'blend_{tag}_w{w:g}',asmask(p),'dual_sdf',{'appearance':en,'k':k,'weight':w,'cap':4})
   for penalty in (.25,.75,1.5):
    target=cut(L0+penalty*np.where(mainmask,1.,-1.),free,mainmask,I,sp,E,k);gate=free&(target!=mainmask);q=project(phiA+gate*res);m=asmask(q);reg(f'gate_{tag}_p{penalty:g}',m,'dual_gated_sdf',{'appearance':en,'k':k,'penalty':penalty,'conflicts':int(free.sum()),'accepted':int(gate.sum()),'cap':4})
 valid=[z for z in proxy if z['name']=='main_A' or z['name'].startswith(('blend_','gate_'))];chosen=min(valid,key=lambda z:z['energy']+.15*z['edits_vs_A'])['name'];diag['predefined_selection']={'chosen':chosen,'rule':plan['selection']};diag['proxy_ranking']=proxy
 for z in manifest:
  if z['kind']!='input':assert z['consensus_label_changes']==0 and z['anchor_voxels_still_surface']==int(A.sum())
 diag.update(geometry={'crop_lo':lo.tolist(),'crop_hi':hi.tolist(),'shape':list(shape),'spacing':sp.tolist(),'anchor_count':int(A.sum()),'disagreement_voxels':int(dis.sum())},elapsed_seconds=time.time()-t0)
 full=np.zeros(shape,np.uint16);full[crop]=A;write_nii(out/'anchors.nii.gz',h,full)
 (out/'diagnostics.json').write_text(json.dumps(diag,indent=2));(out/'manifest.json').write_text(json.dumps(manifest,indent=2));(out/'freeze.json').write_text(json.dumps({'all_candidates_frozen':True,'truth_read':False,'code_sha256':{str(p.relative_to(Path(__file__).parent)):digest(p) for p in [Path(__file__),Path(__file__).with_name('dual.py'),Path(__file__).with_name('legacy_support.py'),*Path(__file__).with_name('guarded_sdf').glob('*.py')]},'metadata_sha256':{n:digest(out/n) for n in ['design.json','manifest.json','diagnostics.json','anchors.nii.gz']},'input_sha256':{p.name:digest(p) for p in data.glob('*.nii.gz')}},indent=2));print('FROZEN',len(manifest),'chosen',chosen,time.time()-t0,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 with threadpool_limits(limits=2):main(a.data,a.out)
