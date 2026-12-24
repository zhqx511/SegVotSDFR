"""Blind candidate generation. Only reads CT and three supplied masks. No GT."""
import argparse,gzip,zipfile,struct,hashlib,json,time
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from threadpoolctl import threadpool_limits
from guarded_sdf import Config,refine
from guarded_sdf.core import sdf
ROOT=Path(__file__).resolve().parent

def read_nii(blob):
 b=gzip.decompress(blob);h=b[:352];shape=tuple(struct.unpack_from('<8h',h,40)[1:4]);code=struct.unpack_from('<h',h,70)[0];off=int(struct.unpack_from('<f',h,108)[0]);sp=np.array(struct.unpack_from('<8f',h,76)[1:4]);dt={2:'u1',4:'<i2',512:'<u2',16:'<f4',64:'<f8'}[code];a=np.frombuffer(b,dtype=dt,count=np.prod(shape),offset=off).reshape(shape,order='F');sl,inter=struct.unpack_from('<2f',h,112);assert sl in (0.,1.) and inter==0.;return a,h,sp

def check_geometry(h,r):
 assert h[40:56]==r[40:56] and np.allclose(struct.unpack_from('<8f',h,76)[:4],struct.unpack_from('<8f',r,76)[:4]);assert h[252:254]==r[252:254] and np.allclose(struct.unpack_from('<6f',h,256),struct.unpack_from('<6f',r,256))
 if struct.unpack_from('<h',h,254)[0] and struct.unpack_from('<h',r,254)[0]:assert np.allclose(struct.unpack_from('<12f',h,280),struct.unpack_from('<12f',r,280))
def write_nii(p,h,m):
 hdr=bytearray(h);struct.pack_into('<2h',hdr,70,512,16);struct.pack_into('<3f',hdr,108,352.,1.,0.)
 with gzip.open(p,'wb',compresslevel=5) as f:f.write(hdr);f.write(np.asarray(m,dtype='<u2').tobytes(order='F'))
def surf(m):return m&~nd.binary_erosion(m,structure=nd.generate_binary_structure(3,1),border_value=0)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sm(a,s,sp):return nd.gaussian_filter(a,np.array(s)/sp,mode='nearest')

def graphcut(L,free,base,img,sp,lam=1.):
 ids=np.full(free.shape,-1,np.int32);ids[free]=np.arange(free.sum());N=int(free.sum());src=N;sink=N+1
 fg=np.logaddexp(0,-L[free]);bg=np.logaddexp(0,L[free]);rs=[];cs=[];vs=[]
 for ax in range(3):
  a=[slice(None)]*3;b=a.copy();a[ax]=slice(None,-1);b[ax]=slice(1,None);a=tuple(a);b=tuple(b);i,j=ids[a],ids[b];w=lam*(min(sp)/sp[ax])*np.exp(-((img[a]-img[b])/30.)**2/2)
  both=(i>=0)&(j>=0);rs.extend([i[both],j[both]]);cs.extend([j[both],i[both]]);vs.extend([w[both],w[both]])
  for ii,jj,fixed in [(i,j,base[b]),(j,i,base[a])]:
   ok=(ii>=0)&(jj<0);kk=ii[ok];ww=w[ok];val=fixed[ok];np.add.at(bg,kk[val],ww[val]);np.add.at(fg,kk[~val],ww[~val])
 allid=np.arange(N);rs.extend([np.full(N,src),allid]);cs.extend([allid,np.full(N,sink)]);vs.extend([bg,fg]);cap=coo_matrix((np.maximum(0,np.rint(np.concatenate(vs)*1000)).astype(np.int32),(np.concatenate(rs),np.concatenate(cs))),shape=(N+2,N+2)).tocsr();cap.eliminate_zeros();res=(cap-maximum_flow(cap,src,sink,method='dinic').flow).tocsr();res.data=np.maximum(res.data,0);res.eliminate_zeros();reach=breadth_first_order(res,src,directed=True,return_predecessors=False);f=np.zeros(N+2,bool);f[reach]=True;out=base.copy();out[free]=f[:N];return out

def main(data,out):
 out.mkdir(parents=True,exist_ok=True);(out/'masks').mkdir(exist_ok=True)
 with zipfile.ZipFile(data/'amos.zip') as z:ct,cth,sp=read_nii(z.read('rawdata/amos_0013.nii.gz'))
 masks=[]
 for i in (1,2,3):
  a,h,s=read_nii((data/f'amos_0013_spleen_ge{i}.nii(1).gz').read_bytes());check_geometry(h,cth);assert a.shape==ct.shape and np.all((a==0)|(a==1));masks.append(a>0)
 shape=ct.shape;h2=h;union=np.logical_or.reduce(masks);coords=np.argwhere(union);lo=np.maximum(0,coords.min(0)-np.ceil(24/sp).astype(int));hi=np.minimum(shape,coords.max(0)+1+np.ceil(24/sp).astype(int));crop=tuple(slice(a,b) for a,b in zip(lo,hi));I=np.clip(ct[crop].astype(np.float32),-200,300);m1,m2,m3=[m[crop].copy() for m in masks];del masks,ct,union,coords
 ms=np.stack([m1,m2,m3]);votes=ms.sum(0);A=surf(m1)&surf(m2)&surf(m3);anchors=np.argwhere(A)*sp;dA=nd.distance_transform_edt(~A,sampling=sp).astype('f4');P=np.stack([sdf(m,sp) for m in ms]);p1,p2,p3=P;median=np.median(P,axis=0);mean=P.mean(0);unanimous=(votes==0)|(votes==3);core=votes==3;outside=votes==0
 print('crop',I.shape,'anchors',len(anchors),'volumes',[int(m.sum()) for m in ms],flush=True)
 manifest=[];diag={};start=time.time()
 def save(name,m,kind,params=None):
  m=np.asarray(m,bool);full=np.zeros(shape,np.uint16);full[crop]=m;path=out/'masks'/f'{name}.nii.gz';write_nii(path,h2,full);manifest.append(dict(name=name,kind=kind,parameters=params or {},voxels=int(m.sum()),changes_vs_ge2=int(np.count_nonzero(m!=m2)),consensus_label_changes=int(np.count_nonzero((m!=m2)&unanimous)),anchor_voxels_retained=int(np.count_nonzero(m&A)),sha256=digest(path)));print(name,int(m.sum()),'changes',manifest[-1]['changes_vs_ge2'],flush=True)
 for name,m in zip(['ge1','ge2','ge3'],ms):save(name,m,'input')
 for name,m in [('vote_majority',votes>=2),('intersection',core),('union',votes>=1),('sdf_mean',mean<=0)]:save(name,m,'ensemble_baseline')
 for name,mode in [('guarded_default','guarded'),('anchor_conservative','anchor')]:
  cfg=Config.load(str(ROOT/'ct_amos.json'));cfg.mode=mode;cfg.normal_mode='initial';cfg.plane_axis=2;cfg.max_anchors=8000;cfg.return_fields=False;cfg.topology='largest_fill';cfg.auto_expand_band=False;cfg.band_mm=20;cfg.max_band_mm=20;cfg.max_train_samples=40000
  if mode=='anchor':
   cfg.anchor_weight=.25;cfg.fixed_iteration_cap_mm=2.;cfg.anchor_tolerance_mm=1.2;cfg.anchor_center_weight=.5;cfg.near_sigma_mm=8.;cfg.anchor_update_floor=.05;cfg.freeze_unanchored_planes=True;cfg.min_anchors_per_plane=150
   for s in cfg.stages:s.geometry_weight*=2
  rr=refine(I,m2,anchors,spacing=sp,config=cfg);save(name,rr.mask,'legacy_guarded',cfg.to_dict());diag[name]=rr.diagnostics
 for key,target in [('mean',mean),('median',median),('pair12',(p1+p2)/2),('pair23',(p2+p3)/2)]:
  for w in (.5,1.):save(f'bounded_{key}_{w:g}',p2+w*np.clip(target-p2,-8,8)<=0,'bounded_sdf',{'target':key,'weight':w,'cap_mm':8})
 # In-plane distance exclusion; 5 mm slice interval not treated as isotropic.
 din=np.stack([nd.distance_transform_edt(core[:,:,k],sampling=sp[:2]) for k in range(I.shape[2])],axis=2);dout=np.stack([nd.distance_transform_edt(outside[:,:,k],sampling=sp[:2]) if not outside[:,:,k].all() else np.full(I.shape[:2],100.) for k in range(I.shape[2])],axis=2)
 trainpos=core&(din>=2)&(abs(p2)<=12);trainneg=outside&(dout>=2)&(abs(p2)<=12)
 fs=[I]
 for s in (1.,2.,4.):
  g=sm(I,(s,s,0),sp);fs.extend([g,np.sqrt(np.maximum(sm(I*I,(s,s,0),sp)-g*g,0)),np.hypot(np.gradient(g,sp[0],axis=0),np.gradient(g,sp[1],axis=1))])
 fs.append(sm(I,(2.,2.,3.),sp));fs.append(I-fs[4]);X=np.stack(fs,axis=-1).astype('f4');del fs
 rng=np.random.default_rng(701);train=[];ys=[]
 for z in range(I.shape[2]):
  for y,seed in [(1,trainpos),(0,trainneg)]:
   ij=np.argwhere(seed[:,:,z]);n=min(1200,len(ij));ij=ij[rng.choice(len(ij),n,replace=False)] if n else ij;train.append(np.c_[ij,np.full(n,z)]);ys.append(np.full(n,y))
 tr=np.concatenate(train);y=np.concatenate(ys);xt=X[tuple(tr.T)];weights=np.where(y==1,.5/max(1,(y==1).sum()),.5/max(1,(y==0).sum()))*len(y)
 print('training samples',len(y),'features',X.shape[-1],flush=True)
 def fit(x,y,w):
  sc=StandardScaler().fit(x);lr=LogisticRegression(C=.3,max_iter=200).fit(sc.transform(x),y,sample_weight=w);gb=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=3,random_state=701).fit(x,y,sample_weight=w);return sc,lr,gb
 def pred(model,x):
  sc,lr,gb=model;return lr.decision_function(sc.transform(x)),gb.decision_function(x)
 cv=[]
 for fold,zz in enumerate(np.array_split(np.unique(tr[:,2]),3)):
  te=np.isin(tr[:,2],zz);tt=~te
  if np.unique(y[te]).size<2 or np.unique(y[tt]).size<2:continue
  a,b=pred(fit(xt[tt],y[tt],weights[tt]),xt[te]);cv.append({'fold':fold,'n':int(te.sum()),'lr_balanced_accuracy':float(balanced_accuracy_score(y[te],a>0)),'gb_balanced_accuracy':float(balanced_accuracy_score(y[te],b>0)),'lr_auc':float(roc_auc_score(y[te],a)),'gb_auc':float(roc_auc_score(y[te],b))})
 model=fit(xt,y,weights);band=abs(p2)<=18;xx=X[band];l1=np.zeros(I.shape,'f4');l2=l1.copy();a,b=pred(model,xx);l1[band]=np.clip(a,-6,6);l2[band]=np.clip(b,-6,6);del X,xx
 l=(l1+l2)/2;agree=np.exp(-abs(l1-l2)/3);cva=float(np.mean([min(v['lr_balanced_accuracy'],v['gb_balanced_accuracy']) for v in cv])) if cv else .5;gate=float(np.clip((cva-.5)/.25,0,1));diag['pseudo_region_cv']={'folds':cv,'gate':gate,'sample_count':len(y),'features':12,'note':'pseudo-label validation, not GT accuracy'}
 print('CV',cv,'gate',gate,flush=True)
 protect=1-np.exp(-dA*dA/(2*1.5**2));taper=np.clip((18-abs(p2))/3,0,1);disagree=(votes>0)&(votes<3);allowed_soft=((~unanimous)|((votes==3)&(abs(P.max(0))<=2))|((votes==0)&(abs(P.min(0))<=2)))&band&(~A)
 def relax(target,cap):
  phi=p2.copy();R=cap*taper
  for s,n,step in [(1.5,10,.7),(.7,8,.35)]:
   for _ in range(n):
    r=phi-p2;F=.45*np.clip(target-phi,-4,4)+.18*(sm(r,(s,s,min(s,1.)),sp)-r);u=np.clip(sm(F,(s,s,0),sp),-step,step)*protect*taper;phi=p2+np.clip(phi+u-p2,-R,R)
  return phi
 pm=relax(mean,10);save('consensus_relax',pm<=0,'guarded_sdf_consensus',{'target':'mean','cap_mm':10,'steps':18})
 for strength in (1.,2.,4.):
  pd=relax(mean-strength*np.clip(l,-4,4)*agree*gate,10)
  for w in (.5,1.):
   phi=p2+np.clip(pm+w*agree*np.clip(pd-pm,-6,6)-p2,-10,10)
   for policy,allowed in [('strict',disagree),('soft',allowed_soft)]:save(f'guarded_consensus_s{strength:g}_w{w:g}_{policy}',np.where(allowed,phi<=0,m2),'guarded_sdf_region',{'strength_mm_per_logit':strength,'fusion_weight':w,'policy':policy,'clip_mm':6,'cap_mm':10,'cv_gate':gate})
 for strength in (.75,1.5,3.):
  L=-mean/2+strength*l*agree*gate
  for policy,free in [('strict',disagree),('soft',allowed_soft)]:save(f'consensus_graph_{strength:g}_{policy}',graphcut(L,free,m2,I,sp),'region_graph_comparator',{'image_weight':strength,'smoothness':1.,'policy':policy})
 for strength in (1.,2.):
  L=-mean/2+strength*l*agree*gate;pg=sdf(graphcut(L,allowed_soft,m2,I,sp),sp);phi=p2+np.clip(pm+.8*agree*np.clip(pg-pm,-8,8)*protect-p2,-12,12);save(f'guarded_graph_sdf_{strength:g}',np.where(allowed_soft,phi<=0,m2),'guarded_sdf_graph',{'image_weight':strength,'fusion':.8,'cap_mm':12,'clip_mm':8})
 chosen='guarded_consensus_s2_w0.5_soft' if cva>=.65 else 'bounded_mean_0.5';diag['predefined_selection']={'rule':'moderate guarded region if mean worst-model pseudo-label balanced accuracy >= .65; otherwise bounded mean .5','chosen':chosen,'pseudo_balanced_accuracy':cva};diag['geometry']={'crop_lo':lo.tolist(),'crop_hi':hi.tolist(),'shape':list(shape),'spacing':sp.tolist(),'anchor_count':int(A.sum()),'anchor_fraction_ge2_surface':float(A.sum()/surf(m2).sum()),'vote_counts':{str(i):int((votes==i).sum()) for i in range(4)}};diag['elapsed_seconds']=time.time()-start
 full=np.zeros(shape,np.uint16);full[crop]=A;write_nii(out/'anchors.nii.gz',h2,full);(out/'diagnostics.json').write_text(json.dumps(diag,indent=2));(out/'manifest.json').write_text(json.dumps(manifest,indent=2));(out/'freeze.json').write_text(json.dumps({'predict_code_sha256':digest(__file__),'manifest_sha256':digest(out/'manifest.json'),'diagnostics_sha256':digest(out/'diagnostics.json'),'all_candidates_frozen':True,'truth_read':False},indent=2));print('FROZEN',len(manifest),'candidates',flush=True)
if __name__=='__main__':
 pa=argparse.ArgumentParser();pa.add_argument('--data',type=Path,required=True);pa.add_argument('--out',type=Path,required=True);a=pa.parse_args()
 with threadpool_limits(limits=2):main(a.data,a.out)
