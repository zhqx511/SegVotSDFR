"""t284u multi-arm ablation refine: shared region features, independent arm outputs.
Ablation modes (xiaorongshiyan.txt):
 A0 Vote2 baseline (no Stage II)
 A1 Main A only (5 rounds), no B/arbitration
 A2 Aux B only, no main iterations/arbitration
 A3 A+B fixed 0.5 residual fusion (no conflict arbitration)
 A4 Full with edge_strength/kappa=0
 A5 Single-pass discrete (first graphcut only; no SDF residual/iterations/B)
 A5b main_rounds=1 with SDF residual/smooth/anchor; no B/arbitration
 A6 Full v7.1
Not test-set tuning. GT never used here.
"""
from __future__ import annotations
import argparse, json, time, hashlib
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
from image_io import load, write, check_grid
from preprocessing import preprocess, graph_scales, n4_correct
from legacy_support import surf, sdf, sm, graphcut
from dual import edge_model, cut, energy

ARMS = ('A0','A1','A2','A3','A4','A5','A5b','A6')

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()

def labels(a,ids):
    if not np.isfinite(a).all() or np.any(a!=np.rint(a)): raise ValueError('Masks must be integer labels, not probabilities')
    if ids is None:
        if not np.all((a==0)|(a==1)): raise ValueError('Specify --labels for non-binary input masks')
        return a>0
    return np.isin(a,ids)

def features(I,sp,tr,dis,mode):
    n=len(tr);p=int(dis.sum());xt=np.empty((n,15),'f4');xx=np.empty((p,15),'f4');idx=tuple(tr.T);j=0
    def put(a):
        nonlocal j
        xt[:,j]=a[idx];xx[:,j]=a[dis];j+=1
    put(I);sq=I*I;g2=None
    for s in (1.,2.,4.):
        sig=(s,s,s if mode=='3d' else 0);g=sm(I,sig,sp);put(g);put(np.sqrt(np.maximum(sm(sq,sig,sp)-g*g,0)))
        grad=np.hypot(np.gradient(g,sp[0],axis=0),np.gradient(g,sp[1],axis=1))
        if mode=='3d': grad=np.hypot(grad,np.gradient(g,sp[2],axis=2))
        put(grad)
        if s==2.: g2=g
    put(sm(I,(2.,2.,3.),sp));put(I-g2)
    for s in (1.5,3.,6.): put(I-sm(I,(s,s,s if mode=='3d' else 0),sp))
    return xt,xx

def _pack_out(main,aux,final,phi,chosen,m1,m2,m3,A,p2,dis,c,inv,diag):
    for name,m in [('main',main),('aux',aux),('final',final)]:
        if np.any(m3&~m) or np.any(m&~m1) or not np.all(surf(m)[A]):
            raise RuntimeError(f'Consensus protection failed in {name}')
    d=dict(diag)
    d.update(selected=chosen,changes_vs_ge2=int((final!=m2).sum()),changes_vs_main=int((final!=main).sum()),
             anchors_preserved=int((surf(final)&A).sum()),max_field_residual_mm=float(np.max(abs(phi-p2))))
    fields={'field':phi.transpose(inv).copy(),'initial_field':p2.transpose(inv).copy()} if c.save_fields else {}
    preds={k:v.transpose(inv).copy() for k,v in [('ge2',m2),('main_A',main),('aux_B',aux),('refined',final),('anchors',A)]}
    return preds,fields,d

def run_all_arms(image,masks,sp,c,arms=ARMS):
    """Shared preprocessing/region evidence; independent arm outputs.
    Returns dict arm -> (preds_dict, fields, diag)
    """
    c.validate();sp=np.asarray(sp,float);shape=image.shape
    if image.ndim!=3 or any(n<2 for n in shape) or not np.isfinite(sp).all() or np.any(sp<=0): raise ValueError('Invalid 3D grid')
    if len(masks)!=3 or any(m.shape!=shape for m in masks): raise ValueError('Need three same-grid masks')
    m1,m2,m3=[np.asarray(m,bool) for m in masks]
    if not all(m.any() for m in (m1,m2,m3)): raise ValueError('Empty target mask; verify label selection')
    if m1.all(): raise ValueError('Outer mask covers full FOV')
    if np.any(m3&~m2) or np.any(m2&~m1): raise ValueError('Nested constraint violated: require ge3 subset ge2 subset ge1; do not silently repair')
    lo=[];hi=[]
    for ax in range(3):
        coords=np.flatnonzero(np.any(m1,axis=tuple(j for j in range(3) if j!=ax)));margin=int(np.ceil(c.roi_mm/sp[ax]));lo.append(max(0,int(coords[0])-margin));hi.append(min(shape[ax],int(coords[-1])+1+margin))
    crop=tuple(slice(a,b) for a,b in zip(lo,hi));crop_shape=tuple(b-a for a,b in zip(lo,hi))
    if np.prod(crop_shape)>c.max_crop_voxels: raise MemoryError(f'Crop {crop_shape} exceeds max_crop_voxels={c.max_crop_voxels}; raise with sufficient RAM or prepare a smaller registered ROI. No silent downsampling.')
    axis=2 if c.spatial_mode=='legacy' else (int(np.argmax(sp)) if c.plane_axis is None else c.plane_axis)
    perm=tuple(j for j in range(3) if j!=axis)+(axis,);inv=np.argsort(perm);ws=sp[list(perm)]
    mode=c.spatial_mode
    if mode=='auto': mode='3d' if max(sp)/min(sp)<1.5 else '2.5d'
    I=np.asarray(image[crop].transpose(perm),'f4');m1c,m2c,m3c=[m[crop].transpose(perm).copy() for m in (m1,m2,m3)]
    core=m3c;outside=~m1c;dis=m1c&~m3c;A=surf(m1c)&surf(m2c)&surf(m3c)
    p1,p2,p3=[sdf(m,ws) for m in (m1c,m2c,m3c)]
    if not np.all(p1<=p2+1e-5) or not np.all(p2<=p3+1e-5): raise ValueError('SDF envelope invariant failed')
    dA=nd.distance_transform_edt(~A,sampling=ws).astype('f4') if A.any() else None
    protect=1-np.exp(-dA*dA/(2*c.anchor_sigma_mm**2)) if A.any() else np.ones(I.shape,'f4')
    base_diag={'crop_lo':lo,'crop_hi':hi,'crop_shape':list(crop_shape),'spacing_mm':sp.tolist(),'axis_permutation':list(perm),'mode':mode,'anchor_count':int(A.sum()),'shell_voxels':int(dis.sum()),'warnings':[]}
    results={}
    def finish(main,aux,final,phi,chosen,extra=None):
        d=dict(base_diag)
        if extra: d.update(extra)
        return _pack_out(main,aux,final,phi,chosen,m1c,m2c,m3c,A,p2,dis,c,inv,d)

    # A0: Vote2 only
    if 'A0' in arms:
        preds,fields,d=finish(m2c,m2c,m2c,p2,'A0_vote2_baseline')
        results['A0']=(preds,fields,d,crop)

    if set(arms) <= {'A0'}:
        return results

    if not dis.any():
        for arm in arms:
            if arm=='A0': continue
            preds,fields,d=finish(m2c,m2c,m2c,p2,'ge2_identical_masks')
            results[arm]=(preds,fields,d,crop)
        return results
    if dis.sum()>c.max_graph_voxels:
        raise MemoryError(f'Disagreement graph has {dis.sum()} nodes, exceeds max_graph_voxels; increase RAM budget explicitly')

    I,base_diag['intensity']=preprocess(I,m1c,ws,c)
    sigma=graph_scales(I,dis,A,ws,c);base_diag['graph_sigma_work_axes']=sigma.tolist()
    if mode=='3d':
        din=nd.distance_transform_edt(core,sampling=ws);dout=nd.distance_transform_edt(outside,sampling=ws)
    else:
        din=np.stack([nd.distance_transform_edt(core[:,:,k],sampling=ws[:2]) for k in range(I.shape[2])],axis=2)
        dout=np.stack([nd.distance_transform_edt(outside[:,:,k],sampling=ws[:2]) if not outside[:,:,k].all() else np.full(I.shape[:2],100.) for k in range(I.shape[2])],axis=2)
    pos=core&(din>=2)&(abs(p2)<=c.train_band_mm);neg=outside&(dout>=2)&(abs(p2)<=c.train_band_mm);band=abs(p2)<=c.optimization_band_mm
    def sample(pos,neg,seed,cap):
        rng=np.random.default_rng(seed);tr=[];ys=[]
        for z in range(I.shape[2]):
            pp=np.argwhere(pos[:,:,z]);nn=np.argwhere(neg[:,:,z]);n=min(cap,len(pp),len(nn))
            if n<20: continue
            for a,y in [(pp,1),(nn,0)]:
                a=a[rng.choice(len(a),n,replace=False)];tr.append(np.c_[a,np.full(n,z)]);ys.append(np.full(n,y))
        if not tr:
            pp=np.argwhere(pos);nn=np.argwhere(neg);n=min(len(pp),len(nn),cap*4)
            if n<20: return np.empty((0,3),int),np.empty(0,int)
            return np.concatenate([pp[rng.choice(len(pp),n,False)],nn[rng.choice(len(nn),n,False)]]),np.r_[np.ones(n,int),np.zeros(n,int)]
        return np.concatenate(tr),np.concatenate(ys)
    tr,y=sample(pos,neg,c.sample_seed,1000)
    nr,ny=sample(core&(din<=c.near_mm)&band,outside&(dout<=c.near_mm)&band,c.sample_seed,700)
    del din,dout,pos,neg,band
    if len(tr)==0 and len(nr)==0:
        base_diag['warnings'].append('No balanced region samples; preserve ge2')
        for arm in arms:
            if arm=='A0': continue
            preds,fields,d=finish(m2c,m2c,m2c,p2,'ge2_insufficient_region')
            results[arm]=(preds,fields,d,crop)
        return results
    unique=np.unique(tr[:,2] if len(tr) else nr[:,2]);trall=np.concatenate([tr,nr]);yall=np.r_[y,ny];del tr,nr,y,ny
    if len(yall)>2*c.max_training_per_class:
        rng=np.random.default_rng(c.sample_seed);ix=np.sort(np.concatenate([rng.choice(np.flatnonzero(yall==v),min(c.max_training_per_class,int((yall==v).sum())),False) for v in (0,1)]));trall=trall[ix];yall=yall[ix]
    if min(np.bincount(yall,minlength=2))<20:
        for arm in arms:
            if arm=='A0': continue
            preds,fields,d=finish(m2c,m2c,m2c,p2,'ge2_insufficient_region')
            results[arm]=(preds,fields,d,crop)
        return results
    xall,xx=features(I,ws,trall,dis,mode);zall=trall[:,2];xyz=np.argwhere(dis);qz=xyz[:,2];inner=m2c&~m3c;outer=m1c&~m2c;base_diag['region_training_records']=len(yall)
    def fit(x,y,weights=None):
        sc=StandardScaler().fit(x,sample_weight=weights);lr=LogisticRegression(C=.3,max_iter=250).fit(sc.transform(x),y,sample_weight=weights);gb=HistGradientBoostingClassifier(max_iter=75,max_leaf_nodes=15,min_samples_leaf=40,l2_regularization=3,random_state=c.sample_seed).fit(x,y,sample_weight=weights);return sc,lr,gb
    def pred(model,x):
        sc,lr,gb=model;return np.stack([np.clip(lr.decision_function(sc.transform(x)),-6,6),np.clip(gb.decision_function(x),-6,6)])
    def evidence(f): return f.mean(0)*np.exp(-abs(f[0]-f[1])/3)
    def scatter(v):
        a=np.zeros_like(p2);a[dis]=v;return a
    cv=[]
    if c.min_region_cv is not None:
        for zz in np.array_split(np.unique(zall),3):
            if not len(zz): continue
            test=np.isin(zall,zz);gap=max(1,int(np.ceil(4/ws[2])));train=(zall<zz.min()-gap)|(zall>zz.max()+gap)
            if min(np.bincount(yall[train],minlength=2))>=20 and len(np.unique(yall[test]))==2:
                f=pred(fit(xall[train],yall[train]),xall[test]);cv.append(float(balanced_accuracy_score(yall[test],evidence(f)>0)))
        if len(cv)<2 or np.mean(cv)<c.min_region_cv:
            base_diag['region_cv']=cv;base_diag['warnings'].append('Region pseudo-label CV inadequate; preserve ge2')
            for arm in arms:
                if arm=='A0': continue
                preds,fields,d=finish(m2c,m2c,m2c,p2,'ge2_region_cv_fallback')
                results[arm]=(preds,fields,d,crop)
            return results
    base_diag['region_cv']=cv
    step=4 if mode=='legacy' else max(1,int(round(c.axial_step_mm/ws[2])))
    trainrad=5 if mode=='legacy' else c.axial_train_mm/ws[2];sig=3. if mode=='legacy' else c.axial_sigma_mm/ws[2];support=7 if mode=='legacy' else c.axial_support_mm/ws[2]
    def axial(weights=None):
        f=np.zeros((2,len(xyz)),'f4');wsum=np.zeros(I.shape[2],'f4');zz_all=np.arange(I.shape[2])
        for center in np.unique(np.r_[unique[::step],unique[-1]]):
            sel=abs(zall-center)<=trainrad
            if len(np.unique(yall[sel]))<2: continue
            sw=None
            if weights is not None:
                sw=weights[sel].copy();ys=yall[sel];sw/=np.where(ys==1,sw[ys==1].sum(),sw[ys==0].sum());sw*=len(sw)/2
            model=fit(xall[sel],yall[sel],sw);w=np.exp(-((zz_all-center)/sig)**2/2).astype('f4');w[abs(zz_all-center)>support]=0;b=w[qz]>0
            if b.any(): f[:,b]+=pred(model,xx[b])*w[qz[b]]
            wsum+=w
        f/=np.maximum(wsum[qz],1e-6)[None,:];b=wsum[qz]==0
        if b.any(): f[:,b]=pred(fit(xall,yall),xx[b])
        return f
    ax=axial();ea=evidence(ax);physical=xyz*ws;trainphysical=trall*ws;ncent=min(c.local_centers,len(xyz));centers=KMeans(n_clusters=ncent,n_init=3,random_state=c.sample_seed).fit(physical).cluster_centers_;td=cdist(trainphysical,centers);qd=cdist(physical,centers);fsum=np.zeros((2,len(xyz)));wacc=np.zeros(len(xyz));counts=[]
    for j in range(len(centers)):
        ix=td[:,j]<=c.local_radius_mm;nn=[int((ix&(yall==k)).sum()) for k in (0,1)];counts.append(nn)
        if min(nn)<100: continue
        rg=np.random.default_rng(c.sample_seed+j);n=min(*nn,3500);sel=np.r_[rg.choice(np.flatnonzero(ix&(yall==0)),n,replace=False),rg.choice(np.flatnonzero(ix&(yall==1)),n,replace=False)];model=fit(xall[sel],yall[sel]);b=qd[:,j]<=c.local_radius_mm;w=np.exp(-qd[b,j]**2/(2*(c.local_radius_mm/2)**2))
        if b.any(): fsum[:,b]+=pred(model,xx[b])*w;wacc[b]+=w
    f=ax.copy();ok=wacc>1e-6;f[:,ok]=fsum[:,ok]/wacc[ok];ep=evidence(f);eb=.5*(ep+ea);base_diag['physical']={'coverage':float(ok.mean()),'counts':counts};del td,qd,fsum,wacc,f
    shell_e=[]
    for sh in (inner,outer):
        if not sh.any(): shell_e.append(ea); continue
        d=nd.distance_transform_edt(~sh,sampling=ws)[tuple(trall.T)];w=.2+.8*np.exp(-d*d/(2*c.shell_sigma_mm**2));shell_e.append(evidence(axial(w)))
    es=np.where(inner[dis],shell_e[0],shell_e[1]);ems={'physical30':scatter(ep),'blend':scatter(eb),'shellblend':scatter(.5*(es+eb))};del xall,xx,ax,ea,ep,eb,es,shell_e,xyz,physical,trainphysical
    pair=(p2+p3)/2 if tuple(c.prior_weights)==(0.,.5,.5) else c.prior_weights[0]*p1+c.prior_weights[1]*p2+c.prior_weights[2]*p3
    def project(p): return np.clip(p2+np.clip(p-p2,-c.cumulative_cap_mm,c.cumulative_cap_mm),p1,p3)
    def asmask(p): return np.where(dis,p<=0,m2c)
    gs=(.8,.8,.8 if mode=='3d' else 0)
    Lshell=-pair/2+c.main_image_weight*ems['shellblend']

    # ---- helpers for main branch ----
    def run_main(rounds, with_sdf=True):
        phi=p2.copy(); last_m=m2c
        for it in range(rounds):
            m=graphcut(-(.5*pair+.5*phi)/2+c.main_image_weight*ems['shellblend'],dis,m2c,I,ws,lam=c.graph_smoothness,sigma=sigma)
            last_m=m
            if with_sdf:
                delta=sm(np.clip(sdf(m,ws)-phi,-c.residual_clip_mm,c.residual_clip_mm),gs,ws)
                phi=project(phi+protect*delta)
            else:
                # A5: stop after first discrete cut; no SDF residual
                break
        if with_sdf:
            return phi, asmask(phi), last_m
        # A5 export first discrete mask in U, Vote2 outside U
        return p2, np.where(dis, last_m, m2c), last_m

    need_main5 = any(a in arms for a in ('A1','A3','A4','A6'))
    need_main1_sdf = 'A5b' in arms
    need_main1_disc = 'A5' in arms
    need_B = any(a in arms for a in ('A2','A3','A4','A6'))

    phiA=mainmask=None; phi1=main1=None; disc5=None
    if need_main5 or need_B or need_main1_sdf or need_main1_disc:
        if need_main5 or need_B:
            phiA, mainmask, disc5 = run_main(c.main_rounds, with_sdf=True)
        if need_main1_sdf:
            phi1, main1, _ = run_main(1, with_sdf=True)
        disc_only=None
        if need_main1_disc:
            _, disc_only, _ = run_main(1, with_sdf=False)

    # A1
    if 'A1' in arms:
        preds,fields,d=finish(mainmask,mainmask,mainmask,phiA,'A1_main_A_only',{'arm':'A1'})
        results['A1']=(preds,fields,d,crop)

    # A5
    if 'A5' in arms:
        preds,fields,d=finish(disc_only,disc_only,disc_only,p2,'A5_single_pass_discrete',{'arm':'A5','note':'first_graphcut_only_no_sdf'})
        results['A5']=(preds,fields,d,crop)

    # A5b
    if 'A5b' in arms:
        preds,fields,d=finish(main1,main1,main1,phi1,'A5b_main_one_round_sdf',{'arm':'A5b','main_rounds':1})
        results['A5b']=(preds,fields,d,crop)

    # Boundary model (shared for A2/A3/A4/A6)
    E=None; edge_diag=None; B=None
    if need_B:
        E,edge_diag=edge_model(I,ws,core,outside,dis,A,axes=(0,1,2) if mode=='3d' else (0,1),relative=c.relative_profiles,min_positive=c.min_boundary_positive,min_cv=c.min_boundary_cv,guard_mm=None if mode=='legacy' else 4.)
        base_diag['edge_training']=edge_diag
        if not edge_diag['enabled']:
            base_diag['warnings'].append('Directional auxiliary unavailable')
            # A2 falls back to ge2; A3/A4/A6 fall back to main_A
            if 'A2' in arms:
                preds,fields,d=finish(m2c,m2c,m2c,p2,'A2_boundary_fallback_ge2',{'arm':'A2'})
                results['A2']=(preds,fields,d,crop)
            for arm,phi_use,main_use,tag in (
                ('A3',phiA,mainmask,'A3_boundary_fallback_mainA'),
                ('A4',phiA,mainmask,'A4_boundary_fallback_mainA'),
                ('A6',phiA,mainmask,'A6_boundary_fallback_mainA'),
            ):
                if arm in arms:
                    preds,fields,d=finish(main_use,main_use,main_use,phi_use,tag,{'arm':arm})
                    results[arm]=(preds,fields,d,crop)
            return results
        L0=-pair/2+c.main_image_weight*ems['shellblend']
        L=-pair/2+c.aux_image_weight*ems[c.aux_appearance]
        B=cut(L,dis,m2c,I,ws,E,c.edge_strength,lam=c.graph_smoothness,sigma=sigma)

        # A2: aux only
        if 'A2' in arms:
            preds,fields,d=finish(B,B,B,sdf(B,ws),'A2_aux_B_only',{'arm':'A2','edge_training':edge_diag})
            results['A2']=(preds,fields,d,crop)

        # A3: fixed 0.5 residual fusion in conflict domain
        if 'A3' in arms:
            free=dis&(B!=mainmask)
            res=np.clip(sdf(B,ws)-phiA,-c.residual_clip_mm,c.residual_clip_mm)
            q=project(phiA+0.5*free*res); final=asmask(q)
            if np.any((final!=mainmask)&~free): raise RuntimeError('A3 conflict-domain invariant failed')
            arb={'conflict_voxels':int(free.sum()),'accepted_modifications':int((final!=mainmask).sum()),
                 'fusion':'fixed_0.5_residual','arbitration':False}
            preds,fields,d=finish(mainmask,B,final,q,'A3_fixed_fusion',{'arm':'A3','arbitration':arb,'edge_training':edge_diag})
            results['A3']=(preds,fields,d,crop)

        def run_full(k, arm_name, selection=None):
            sel = c.selection if selection is None else selection
            Bk=cut(L,dis,m2c,I,ws,E,k,lam=c.graph_smoothness,sigma=sigma) if k!=c.edge_strength else B
            free=dis&(Bk!=mainmask)
            res=np.clip(sdf(Bk,ws)-phiA,-c.residual_clip_mm,c.residual_clip_mm)
            target=cut(L0+c.arbitration_penalty*np.where(mainmask,1.,-1.),free,mainmask,I,ws,E,k,lam=c.graph_smoothness,sigma=sigma)
            gate=free&(target!=mainmask); q=project(phiA+gate*res); final=asmask(q)
            if np.any((final!=mainmask)&~free): raise RuntimeError('Conflict-domain invariant failed')
            eA=energy(mainmask,L0,dis,I,ws,E,1.,sigma=sigma,lam=c.graph_smoothness)
            ef=energy(final,L0,dis,I,ws,E,1.,sigma=sigma,lam=c.graph_smoothness)
            edits=int((final!=mainmask).sum())
            arb={'conflict_voxels':int(free.sum()),'gate_voxels':int(gate.sum()),'actual_edits':edits,
                 'proxy_main':eA,'proxy_candidate':ef+c.proxy_edit_penalty*edits,
                 'edge_strength':k,'arbitration':True}
            chosen=f'{arm_name}_dual'
            out_final,out_q=final,q
            if sel=='proxy' and (ef+c.proxy_edit_penalty*edits>eA+1e-8 or edits>c.max_edit_fraction*int(dis.sum())):
                out_final,out_q,chosen=mainmask,phiA,f'{arm_name}_main_A_proxy_fallback'
                arb['proxy_fallback']=True
            preds,fields,d=finish(mainmask,Bk,out_final,out_q,chosen,{'arm':arm_name,'arbitration':arb,'edge_training':edge_diag})
            return preds,fields,d

        if 'A4' in arms:
            preds,fields,d=run_full(0.0,'A4')
            results['A4']=(preds,fields,d,crop)
        if 'A6' in arms:
            preds,fields,d=run_full(c.edge_strength,'A6')
            results['A6']=(preds,fields,d,crop)

    return results

def write_arm(out, image_vol, preds, fields, diag, input_paths, elapsed, arm):
    out=Path(out); out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f'Output must be empty: {out}')
    paths={}
    for name,m in preds.items():
        if name=='anchors':
            full=np.zeros(image_vol.array.shape,'u2'); full[diag_crop_to_slices(diag)]=m
            # anchors written below with crop
            continue
        full=np.zeros(image_vol.array.shape,'u2'); full[diag_crop_to_slices(diag)]=m
        path=out/(name+'.nii.gz'); write(path,full,image_vol); paths[path.name]=digest(path)
    # anchors
    if 'anchors' in preds:
        full=np.zeros(image_vol.array.shape,'u2'); full[diag_crop_to_slices(diag)]=preds['anchors']
        path=out/'anchors.nii.gz'; write(path,full,image_vol); paths[path.name]=digest(path)
    diag=dict(diag); diag.update(elapsed_seconds=elapsed, arm=arm, config_snapshot=None)
    (out/'diagnostics.json').write_text(json.dumps(diag,indent=2,default=float)); paths['diagnostics.json']=digest(out/'diagnostics.json')
    code={p.name:digest(p) for p in Path(__file__).parent.glob('*.py') if p.name not in ('evaluate.py','batch.py','run_882_batch.py','run_ablation_882.py')}
    freeze={'truth_read':False,'skip_code_hash':False,'arm':arm,'inputs':{n:{'path':str(Path(p).resolve()),'sha256':digest(p)} for n,p in input_paths.items()},'outputs':paths,'code':code}
    (out/'freeze.json').write_text(json.dumps(freeze,indent=2))
    return paths

def diag_crop_to_slices(diag):
    lo=diag['crop_lo']; hi=diag['crop_hi']
    return tuple(slice(a,b) for a,b in zip(lo,hi))
