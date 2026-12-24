"""Adapted v7 single-organ inference. No ground truth argument."""
# Paper mapping: Stage II - Sec. 3.4 guarded dual-branch refinement (3.4.1 nested geometry and SDFs, 3.4.2 shared region learning, 3.4.3 Main A / Auxiliary B, 3.4.4 conflict-domain arbitration and guarded output). Upstream file: code/stage2/refine.py.
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy import ndimage as nd
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits
from config import Config
from image_io import load,write,check_grid
from preprocessing import preprocess,graph_scales,n4_correct
from legacy_support import surf,sdf,sm,graphcut
from dual import edge_model,cut,energy

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def labels(a,ids):
    if not np.isfinite(a).all() or np.any(a!=np.rint(a)):raise ValueError('Masks must be integer labels, not probabilities')
    if ids is None:
        if not np.all((a==0)|(a==1)):raise ValueError('Specify --labels for non-binary input masks')
        return a>0
    return np.isin(a,ids)

def features(I,sp,tr,dis,mode):
    # Exact legacy 15-feature ordering. Gather only training/query features.
    n=len(tr);p=int(dis.sum());xt=np.empty((n,15),'f4');xx=np.empty((p,15),'f4');idx=tuple(tr.T);j=0
    def put(a):
        nonlocal j
        xt[:,j]=a[idx];xx[:,j]=a[dis];j+=1
    put(I);sq=I*I;g2=None
    for s in (1.,2.,4.):
        sig=(s,s,s if mode=='3d' else 0);g=sm(I,sig,sp);put(g);put(np.sqrt(np.maximum(sm(sq,sig,sp)-g*g,0)))
        grad=np.hypot(np.gradient(g,sp[0],axis=0),np.gradient(g,sp[1],axis=1))
        if mode=='3d':grad=np.hypot(grad,np.gradient(g,sp[2],axis=2))
        put(grad)
        if s==2.:g2=g
    put(sm(I,(2.,2.,3.),sp));put(I-g2)
    for s in (1.5,3.,6.):put(I-sm(I,(s,s,s if mode=='3d' else 0),sp))
    return xt,xx

def run_arrays(image,masks,sp,c):
    """Return cropped predictions, fields, diagnostics in original array order."""
    c.validate();sp=np.asarray(sp,float);shape=image.shape
    if image.ndim!=3 or any(n<2 for n in shape) or not np.isfinite(sp).all() or np.any(sp<=0):raise ValueError('Invalid 3D grid')
    if len(masks)!=3 or any(m.shape!=shape for m in masks):raise ValueError('Need three same-grid masks')
    m1,m2,m3=[np.asarray(m,bool) for m in masks]
    if not all(m.any() for m in (m1,m2,m3)):raise ValueError('Empty target mask; verify label selection')
    if m1.all():raise ValueError('Outer mask covers full FOV')
    if np.any(m3&~m2) or np.any(m2&~m1):raise ValueError('Nested constraint violated: require ge3 subset ge2 subset ge1; do not silently repair')
    lo=[];hi=[]
    for ax in range(3):
        coords=np.flatnonzero(np.any(m1,axis=tuple(j for j in range(3) if j!=ax)));margin=int(np.ceil(c.roi_mm/sp[ax]));lo.append(max(0,int(coords[0])-margin));hi.append(min(shape[ax],int(coords[-1])+1+margin))
    crop=tuple(slice(a,b) for a,b in zip(lo,hi));crop_shape=tuple(b-a for a,b in zip(lo,hi))
    if np.prod(crop_shape)>c.max_crop_voxels:raise MemoryError(f'Crop {crop_shape} exceeds max_crop_voxels={c.max_crop_voxels}; raise with sufficient RAM or prepare a smaller registered ROI. No silent downsampling.')
    axis=2 if c.spatial_mode=='legacy' else (int(np.argmax(sp)) if c.plane_axis is None else c.plane_axis)
    perm=tuple(j for j in range(3) if j!=axis)+(axis,);inv=np.argsort(perm);ws=sp[list(perm)]
    mode=c.spatial_mode
    if mode=='auto':mode='3d' if max(sp)/min(sp)<1.5 else '2.5d'
    I=np.asarray(image[crop].transpose(perm),'f4');m1,m2,m3=[m[crop].transpose(perm).copy() for m in (m1,m2,m3)]
    core=m3;outside=~m1;dis=m1&~m3;A=surf(m1)&surf(m2)&surf(m3)
    p1,p2,p3=[sdf(m,ws) for m in (m1,m2,m3)]
    if not np.all(p1<=p2+1e-5) or not np.all(p2<=p3+1e-5):raise ValueError('SDF envelope invariant failed')
    dA=nd.distance_transform_edt(~A,sampling=ws).astype('f4') if A.any() else None
    protect=1-np.exp(-dA*dA/(2*c.anchor_sigma_mm**2)) if A.any() else np.ones(I.shape,'f4')
    diag={'crop_lo':lo,'crop_hi':hi,'crop_shape':list(crop_shape),'spacing_mm':sp.tolist(),'axis_permutation':list(perm),'mode':mode,'anchor_count':int(A.sum()),'shell_voxels':int(dis.sum()),'warnings':[]}
    def finish(main,aux,final,phi,chosen):
        for name,m in [('main',main),('aux',aux),('final',final)]:
            if np.any(m3&~m) or np.any(m&~m1) or not np.all(surf(m)[A]):raise RuntimeError(f'Consensus protection failed in {name}')
        diag.update(selected=chosen,changes_vs_ge2=int((final!=m2).sum()),changes_vs_main=int((final!=main).sum()),anchors_preserved=int((surf(final)&A).sum()),max_field_residual_mm=float(np.max(abs(phi-p2))))
        fields={'field':phi.transpose(inv).copy(),'initial_field':p2.transpose(inv).copy()} if c.save_fields else {}
        return {k:v.transpose(inv).copy() for k,v in [('ge2',m2),('main_A',main),('aux_B',aux),('refined',final),('anchors',A)]},crop,fields,diag
    if not dis.any():return finish(m2,m2,m2,p2,'ge2_identical_masks')
    if dis.sum()>c.max_graph_voxels:raise MemoryError(f'Disagreement graph has {dis.sum()} nodes, exceeds max_graph_voxels; increase RAM budget explicitly')
    I,diag['intensity']=preprocess(I,m1,ws,c)
    sigma=graph_scales(I,dis,A,ws,c);diag['graph_sigma_work_axes']=sigma.tolist()
    if mode=='3d':din=nd.distance_transform_edt(core,sampling=ws);dout=nd.distance_transform_edt(outside,sampling=ws)
    else:
        din=np.stack([nd.distance_transform_edt(core[:,:,k],sampling=ws[:2]) for k in range(I.shape[2])],axis=2)
        dout=np.stack([nd.distance_transform_edt(outside[:,:,k],sampling=ws[:2]) if not outside[:,:,k].all() else np.full(I.shape[:2],100.) for k in range(I.shape[2])],axis=2)
    pos=core&(din>=2)&(abs(p2)<=c.train_band_mm);neg=outside&(dout>=2)&(abs(p2)<=c.train_band_mm);band=abs(p2)<=c.optimization_band_mm
    def sample(pos,neg,seed,cap):
        rng=np.random.default_rng(seed);tr=[];ys=[]
        for z in range(I.shape[2]):
            pp=np.argwhere(pos[:,:,z]);nn=np.argwhere(neg[:,:,z]);n=min(cap,len(pp),len(nn))
            if n<20:continue
            for a,y in [(pp,1),(nn,0)]:
                a=a[rng.choice(len(a),n,replace=False)];tr.append(np.c_[a,np.full(n,z)]);ys.append(np.full(n,y))
        if not tr:
            pp=np.argwhere(pos);nn=np.argwhere(neg);n=min(len(pp),len(nn),cap*4)
            if n<20:return np.empty((0,3),int),np.empty(0,int)
            return np.concatenate([pp[rng.choice(len(pp),n,False)],nn[rng.choice(len(nn),n,False)]]),np.r_[np.ones(n,int),np.zeros(n,int)]
        return np.concatenate(tr),np.concatenate(ys)
    tr,y=sample(pos,neg,c.sample_seed,1000)
    nr,ny=sample(core&(din<=c.near_mm)&band,outside&(dout<=c.near_mm)&band,c.sample_seed,700)
    del din,dout,pos,neg,band
    if len(tr)==0 and len(nr)==0:
        diag['warnings'].append('No balanced region samples; preserve ge2');return finish(m2,m2,m2,p2,'ge2_insufficient_region')
    unique=np.unique(tr[:,2] if len(tr) else nr[:,2]);trall=np.concatenate([tr,nr]);yall=np.r_[y,ny];del tr,nr,y,ny
    if len(yall)>2*c.max_training_per_class:
        rng=np.random.default_rng(c.sample_seed);ix=np.sort(np.concatenate([rng.choice(np.flatnonzero(yall==v),min(c.max_training_per_class,int((yall==v).sum())),False) for v in (0,1)]));trall=trall[ix];yall=yall[ix]
    if min(np.bincount(yall,minlength=2))<20:return finish(m2,m2,m2,p2,'ge2_insufficient_region')
    xall,xx=features(I,ws,trall,dis,mode);zall=trall[:,2];xyz=np.argwhere(dis);qz=xyz[:,2];inner=m2&~m3;outer=m1&~m2;diag['region_training_records']=len(yall)
    def fit(x,y,weights=None):
        sc=StandardScaler().fit(x,sample_weight=weights);lr=LogisticRegression(C=.3,max_iter=250).fit(sc.transform(x),y,sample_weight=weights);gb=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=3,random_state=c.sample_seed).fit(x,y,sample_weight=weights);return sc,lr,gb
    def pred(model,x):
        sc,lr,gb=model;return np.stack([np.clip(lr.decision_function(sc.transform(x)),-6,6),np.clip(gb.decision_function(x),-6,6)])
    def evidence(f):return f.mean(0)*np.exp(-abs(f[0]-f[1])/3)
    def scatter(v):
        a=np.zeros_like(p2);a[dis]=v;return a
    cv=[]
    if c.min_region_cv is not None:
        for zz in np.array_split(np.unique(zall),3):
            if not len(zz):continue
            test=np.isin(zall,zz);gap=max(1,int(np.ceil(4/ws[2])));train=(zall<zz.min()-gap)|(zall>zz.max()+gap)
            if min(np.bincount(yall[train],minlength=2))>=20 and len(np.unique(yall[test]))==2:
                f=pred(fit(xall[train],yall[train]),xall[test]);cv.append(float(balanced_accuracy_score(yall[test],evidence(f)>0)))
        if len(cv)<2 or np.mean(cv)<c.min_region_cv:
            diag['region_cv']=cv;diag['warnings'].append('Region pseudo-label CV inadequate; preserve ge2');return finish(m2,m2,m2,p2,'ge2_region_cv_fallback')
    diag['region_cv']=cv
    step=4 if mode=='legacy' else max(1,int(round(c.axial_step_mm/ws[2])))
    trainrad=5 if mode=='legacy' else c.axial_train_mm/ws[2];sig=3. if mode=='legacy' else c.axial_sigma_mm/ws[2];support=7 if mode=='legacy' else c.axial_support_mm/ws[2]
    def axial(weights=None):
        f=np.zeros((2,len(xyz)),'f4');wsum=np.zeros(I.shape[2],'f4');zz_all=np.arange(I.shape[2])
        for center in np.unique(np.r_[unique[::step],unique[-1]]):
            sel=abs(zall-center)<=trainrad
            if len(np.unique(yall[sel]))<2:continue
            sw=None
            if weights is not None:
                sw=weights[sel].copy();ys=yall[sel];sw/=np.where(ys==1,sw[ys==1].sum(),sw[ys==0].sum());sw*=len(sw)/2
            model=fit(xall[sel],yall[sel],sw);w=np.exp(-((zz_all-center)/sig)**2/2).astype('f4');w[abs(zz_all-center)>support]=0;b=w[qz]>0
            if b.any():f[:,b]+=pred(model,xx[b])*w[qz[b]]
            wsum+=w
        f/=np.maximum(wsum[qz],1e-6)[None,:];b=wsum[qz]==0
        if b.any():f[:,b]=pred(fit(xall,yall),xx[b])
        return f
    ax=axial();ea=evidence(ax);physical=xyz*ws;trainphysical=trall*ws;ncent=min(c.local_centers,len(xyz));centers=KMeans(n_clusters=ncent,n_init=3,random_state=c.sample_seed).fit(physical).cluster_centers_;td=cdist(trainphysical,centers);qd=cdist(physical,centers);fsum=np.zeros((2,len(xyz)));wacc=np.zeros(len(xyz));counts=[]
    for j in range(len(centers)):
        ix=td[:,j]<=c.local_radius_mm;nn=[int((ix&(yall==k)).sum()) for k in (0,1)];counts.append(nn)
        if min(nn)<100:continue
        rg=np.random.default_rng(c.sample_seed+j);n=min(*nn,3500);sel=np.r_[rg.choice(np.flatnonzero(ix&(yall==0)),n,replace=False),rg.choice(np.flatnonzero(ix&(yall==1)),n,replace=False)];model=fit(xall[sel],yall[sel]);b=qd[:,j]<=c.local_radius_mm;w=np.exp(-qd[b,j]**2/(2*(c.local_radius_mm/2)**2))
        if b.any():fsum[:,b]+=pred(model,xx[b])*w;wacc[b]+=w
    f=ax.copy();ok=wacc>1e-6;f[:,ok]=fsum[:,ok]/wacc[ok];ep=evidence(f);eb=.5*(ep+ea);diag['physical']={'coverage':float(ok.mean()),'counts':counts};del td,qd,fsum,wacc,f
    shell_e=[]
    for sh in (inner,outer):
        if not sh.any():shell_e.append(ea);continue
        d=nd.distance_transform_edt(~sh,sampling=ws)[tuple(trall.T)];w=.2+.8*np.exp(-d*d/(2*c.shell_sigma_mm**2));shell_e.append(evidence(axial(w)))
    es=np.where(inner[dis],shell_e[0],shell_e[1]);ems={'physical30':scatter(ep),'blend':scatter(eb),'shellblend':scatter(.5*(es+eb))};del xall,xx,ax,ea,ep,eb,es,shell_e,xyz,physical,trainphysical
    pair=(p2+p3)/2 if tuple(c.prior_weights)==(0.,.5,.5) else c.prior_weights[0]*p1+c.prior_weights[1]*p2+c.prior_weights[2]*p3
    def project(p):return np.clip(p2+np.clip(p-p2,-c.cumulative_cap_mm,c.cumulative_cap_mm),p1,p3)
    def asmask(p):return np.where(dis,p<=0,m2)
    phi=p2.copy();gs=(.8,.8,.8 if mode=='3d' else 0)
    for it in range(c.main_rounds):
        m=graphcut(-(.5*pair+.5*phi)/2+c.main_image_weight*ems['shellblend'],dis,m2,I,ws,lam=c.graph_smoothness,sigma=sigma);delta=sm(np.clip(sdf(m,ws)-phi,-c.residual_clip_mm,c.residual_clip_mm),gs,ws);phi=project(phi+protect*delta)
    phiA=phi;mainmask=asmask(phiA)
    E,diag['edge_training']=edge_model(I,ws,core,outside,dis,A,axes=(0,1,2) if mode=='3d' else (0,1),relative=c.relative_profiles,min_positive=c.min_boundary_positive,min_cv=c.min_boundary_cv,guard_mm=None if mode=='legacy' else 4.)
    if not diag['edge_training']['enabled']:
        diag['warnings'].append('Directional auxiliary unavailable; preserve main A');return finish(mainmask,mainmask,mainmask,phiA,'main_A_boundary_fallback')
    L0=-pair/2+c.main_image_weight*ems['shellblend'];L=-pair/2+c.aux_image_weight*ems[c.aux_appearance];k=c.edge_strength
    B=cut(L,dis,m2,I,ws,E,k,lam=c.graph_smoothness,sigma=sigma);free=dis&(B!=mainmask);res=np.clip(sdf(B,ws)-phiA,-c.residual_clip_mm,c.residual_clip_mm)
    target=cut(L0+c.arbitration_penalty*np.where(mainmask,1.,-1.),free,mainmask,I,ws,E,k,lam=c.graph_smoothness,sigma=sigma);gate=free&(target!=mainmask);q=project(phiA+gate*res);final=asmask(q)
    if np.any((final!=mainmask)&~free):raise RuntimeError('Conflict-domain invariant failed')
    eA=energy(mainmask,L0,dis,I,ws,E,1.,sigma=sigma,lam=c.graph_smoothness);ef=energy(final,L0,dis,I,ws,E,1.,sigma=sigma,lam=c.graph_smoothness);edits=int((final!=mainmask).sum());diag['arbitration']={'conflict_voxels':int(free.sum()),'gate_voxels':int(gate.sum()),'actual_edits':edits,'proxy_main':eA,'proxy_candidate':ef+c.proxy_edit_penalty*edits}
    chosen='dual_fixed'
    if c.selection=='proxy' and (ef+c.proxy_edit_penalty*edits>eA+1e-8 or edits>c.max_edit_fraction*int(dis.sum())):
        final,q,chosen=mainmask,phiA,'main_A_proxy_fallback'
    return finish(mainmask,B,final,q,chosen)

def main(args):
    c=Config.load(args.config)
    if args.set:
        for s in args.set:
            k,v=s.split('=',1)
            if k not in c.to_dict():raise ValueError(f'Unknown parameter: {k}')
            setattr(c,k,json.loads(v))
        c.validate()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):raise ValueError('Output must be an empty directory; do not overwrite frozen results')
    t=time.time();im=load(args.image,args.assume_mm,args.backend);ms=[];inputinfo={}
    for name,path in [('ge1',args.ge1),('ge2',args.ge2),('ge3',args.ge3)]:
        v=load(path,args.assume_mm,args.backend);check_grid(im,v);ms.append(labels(v.array,args.labels));inputinfo[name]=v.info;del v
    a=n4_correct(im.array,im) if c.n4 else im.array
    with threadpool_limits(limits=c.threads):pred,crop,fields,diag=run_arrays(a,ms,im.spacing,c)
    diag.update(image_io=im.info,mask_io=inputinfo,elapsed_seconds=time.time()-t,n4=c.n4,labels=args.labels,config=c.to_dict())
    paths={}
    for name,m in pred.items():
        full=np.zeros(im.array.shape,'u2');full[crop]=m;path=out/(name+'.nii.gz');write(path,full,im);paths[path.name]=digest(path);del full
    if fields:
        np.savez_compressed(out/'fields_crop.npz',**fields,crop_lo=diag['crop_lo'],crop_hi=diag['crop_hi'],spacing=im.spacing,affine=im.affine);paths['fields_crop.npz']=digest(out/'fields_crop.npz')
    (out/'diagnostics.json').write_text(json.dumps(diag,indent=2));paths['diagnostics.json']=digest(out/'diagnostics.json')
    code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py') if p.name not in ('evaluate.py','batch.py')}
    (out/'freeze.json').write_text(json.dumps({'truth_read':False,'inputs':{n:{'path':str(Path(p).resolve()),'sha256':digest(p)} for n,p in [('image',args.image),('ge1',args.ge1),('ge2',args.ge2),('ge3',args.ge3)]},'outputs':paths,'code':code},indent=2));print(json.dumps({k:diag[k] for k in ('selected','changes_vs_ge2','anchors_preserved','elapsed_seconds')},indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('image','ge1','ge2','ge3','config','out'):p.add_argument('--'+n,required=True)
    p.add_argument('--labels',nargs='+',type=int,help='Explicit target labels; omit for 0/1 binary input masks')
    p.add_argument('--set',action='append',help='Override key=JSON value')
    p.add_argument('--assume-mm',action='store_true');p.add_argument('--backend',choices=['auto','native','nibabel'],default='auto')
    main(p.parse_args())
