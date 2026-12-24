"""Independent 2-D/3-D implicit-field refinement. No ground truth dependency.
Coordinates: array axis order, millimetres from voxel-centre index zero.
"""
# Paper mapping: Stage II - Sec. 3.4.3 main branch (continuous-discrete SDF alternation) and nested projection; guarded output rules in Sec. 3.4.4 / Appendix B. Upstream file: code/stage2/guarded_sdf/core.py.
from dataclasses import dataclass
import time
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from .config import Config

@dataclass
class Result:
    mask: np.ndarray
    diagnostics: dict
    field: np.ndarray | None = None  # final sign-consistent implicit field, not exact SDF
    raw_field: np.ndarray | None = None  # before topology cleanup
    support: np.ndarray | None = None
    uncertainty: np.ndarray | None = None # heuristic, NaN outside evaluated region


def sdf(mask, spacing):
    """Centre-based physical EDT approximation, negative inside; zero interpolated.
    Padded background defines object boundary if it touches the image border.
    """
    m=np.pad(np.asarray(mask,bool),1,constant_values=False)
    d=ndi.distance_transform_edt(~m,sampling=spacing)-ndi.distance_transform_edt(m,sampling=spacing)
    d-=np.where(m,-min(spacing)/2,min(spacing)/2)
    return d[(slice(1,-1),)*m.ndim].astype(np.float32)


def sample(a,p,sp):
    p=np.asarray(p)
    return ndi.map_coordinates(a,(p/np.asarray(sp)).reshape(-1,p.shape[-1]).T,order=1,mode='nearest',prefilter=False).reshape(p.shape[:-1])


def gauss(a,s,sp):return ndi.gaussian_filter(a,np.asarray(s)/sp,mode='nearest')
def unit(a):return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)
def grad(a,sp):return np.stack([np.gradient(a,h,axis=i) if a.shape[i]>1 else np.zeros_like(a) for i,h in enumerate(sp)],axis=-1).astype('f4')
def surface(m):return m & ~ndi.binary_erosion(m,structure=ndi.generate_binary_structure(m.ndim,1),border_value=0)
def _offsets(radius,step):
    v=np.arange(step,radius+1e-6,step);v=np.unique(np.r_[v,radius]);return np.r_[-v[::-1],0.,v]


class Features:
    def __init__(self,img,sp,ref,c):
        self.img=img;self.sp=sp;self.c=c;self.n=unit(grad(ref,sp));self.offsets=_offsets(c.profile_radius_mm,c.profile_step_mm)
        self.smooth=[gauss(img,s,sp) for s in c.intensity_scales_mm]
        self.sd=np.sqrt(np.maximum(gauss(img**2,c.intensity_scales_mm[1],sp)-self.smooth[1]**2,0))
        self.gm=np.linalg.norm(grad(self.smooth[0],sp),axis=-1)
    def normals(self,p):return unit(np.stack([sample(self.n[...,j],p,self.sp) for j in range(len(self.sp))],-1))
    def __call__(self,p):
        p=np.asarray(p);n=self.normals(p);ts=self.offsets;q=p[:,None,:]+n[:,None,:]*ts[None,:,None]
        P=sample(self.smooth[0],q,self.sp);P2=sample(self.smooth[1],q,self.sp)
        G=np.diff(P,axis=-1)/np.diff(ts);Gn=G/(np.sum(abs(G),axis=-1,keepdims=True)+self.c.gradient_normalizer)
        k=min(3,(len(ts)-1)//2);inn=P[:,:k].mean(1);out=P[:,-k:].mean(1);mid=len(ts)//2
        gi=(P[:,mid+1]-P[:,mid-1])/(ts[mid+1]-ts[mid-1]);gw=(P2[:,mid+1]-P2[:,mid-1])/(ts[mid+1]-ts[mid-1])
        scalars=[inn,out,inn-out,P[:,:k].std(1),P[:,-k:].std(1),gi,gw,sample(self.img,p,self.sp),*[sample(s,p,self.sp) for s in self.smooth],sample(self.sd,p,self.sp),sample(self.gm,p,self.sp)]
        axis=self.c.plane_axis if self.c.plane_axis is not None else (2 if len(self.sp)==3 else None)
        scalars.append(np.sqrt(np.maximum(0,1-n[:,axis]**2)) if axis is not None else np.ones(len(p)))
        return np.concatenate([P-inn[:,None],Gn,np.stack(scalars,axis=-1)],axis=1).astype('f4')


def _normals(A,provided,features,c,sp,groups):
    ref=features.normals(A);n=ref.copy();mode=c.normal_mode
    if mode=='supplied' and provided is None:raise ValueError('normal_mode=supplied requires outward normals')
    if provided is not None and mode in ('auto','supplied'):
        n=unit(provided);return n,np.ones(len(A)), 'supplied'
    if mode=='initial':
        if c.plane_axis is not None:n[:,c.plane_axis]=0;n=unit(n)
        return n,np.linalg.norm(n,axis=1), 'initial'
    # Estimate tangent geometry only from observations, orient by initial SDF gradient.
    axis=c.plane_axis;plane=np.rint(A[:,axis]/sp[axis]).astype(int) if axis is not None else np.zeros(len(A),int)
    conf=np.full(len(A),.6);axes=[i for i in range(A.shape[1]) if i!=axis]
    for key in np.unique(plane):
        ids=np.flatnonzero(plane==key);pts=A[ids][:,axes];tree=cKDTree(pts)
        ds,ix=tree.query(pts,k=min(c.normal_neighbors,len(ids)));ds=ds.reshape(len(ids),-1);ix=ix.reshape(len(ids),-1)
        for j,i in enumerate(ids):
            ok=(ds[j]<=c.normal_radius_mm)&(groups[ids[ix[j]]]==groups[i]);v=pts[ix[j,ok]]
            if len(v)<len(axes)+1:continue
            d=v-v.mean(0);val,vec=np.linalg.eigh(d.T@d);nn=np.zeros(A.shape[1]);nn[axes]=vec[:,0]
            # Degenerate collinear 3D points do not determine a unique surface normal.
            if val[-1]<1e-9 or (len(axes)==3 and val[1]<1e-4*val[-1]):continue
            a=float(nn@ref[i]);n[i]=nn if a>=0 else -nn;conf[i]=max(.1,abs(a))
    if axis is not None:n[:,axis]=0;n=unit(n)
    conf[np.linalg.norm(n,axis=1)<.5]=0
    return n,conf,'pca_initial_oriented'


def _fit(features,A,n,groups,quality,c,extent,report):
    offs=_offsets(c.train_radius_mm,c.train_step_mm)
    q=A[:,None,:]+n[:,None,:]*offs[None,:,None]
    y=np.broadcast_to(offs,q.shape[:2]).ravel();points=q.reshape(-1,A.shape[1]);valid=np.all((points>=0)&(points<=extent+1e-6),axis=1)
    _,inv,counts=np.unique(groups,return_inverse=True,return_counts=True)
    sw=np.repeat(quality/np.maximum(counts[inv],1)**c.group_balance_exponent,len(offs));valid &= (sw>0)
    valid_ids=np.flatnonzero(valid);rng=np.random.default_rng(c.seed)
    if len(valid_ids)>c.max_train_samples:valid_ids=np.sort(rng.choice(valid_ids,c.max_train_samples,replace=False))
    y=y[valid_ids];points=points[valid_ids];sw=sw[valid_ids];sw/=max(sw.mean() if len(sw) else 1,1e-8)
    region=abs(y)>=max(c.region_exclusion_mm,c.anchor_tolerance_mm+1e-6);edge=(abs(y)<=c.boundary_positive_mm)|(abs(y)>=c.boundary_negative_mm)
    if len(A)<c.min_anchors or region.sum()<4 or np.unique(y[region]<0).size<2 or np.unique(abs(y[edge])<=c.boundary_positive_mm).size<2:
        report['warnings'].append('Insufficient valid oriented training samples; anchor-only fallback.');return None
    X=np.concatenate([features(points[i:i+c.chunk_size]) for i in range(0,len(points),c.chunk_size)])
    sc=StandardScaler().fit(X,sample_weight=sw);X=sc.transform(X)
    lr=LogisticRegression(C=c.logistic_c,max_iter=c.logistic_max_iter,random_state=c.seed).fit(X[region],y[region]<0,sample_weight=sw[region])
    slope=np.clip(np.sum(sw[region]*y[region]*-lr.decision_function(X[region]))/max(np.sum(sw[region]*y[region]**2),1e-8),c.region_slope_min,c.region_slope_max)
    ye=abs(y[edge])<=c.boundary_positive_mm;we=sw[edge].copy();we[ye]*=we[~ye].sum()/max(we[ye].sum(),1e-8)
    bc=LogisticRegression(C=c.logistic_c,max_iter=c.logistic_max_iter,random_state=c.seed).fit(X[edge],ye,sample_weight=we)
    rr=Ridge(alpha=c.ridge_alpha).fit(X,y,sample_weight=sw);rw=sw*np.minimum(1,c.robust_regression_mm/(abs(rr.predict(X)-y)+1e-6));rr.fit(X,y,sample_weight=rw)
    hr=None
    if c.use_boost and len(y)>=2*c.boost_min_samples:
        hr=HistGradientBoostingRegressor(max_iter=c.boost_iterations,max_leaf_nodes=c.boost_leaves,min_samples_leaf=c.boost_min_samples,l2_regularization=c.boost_l2,random_state=c.seed).fit(X,y,sample_weight=rw)
    report.update(training_samples=int(len(y)),feature_dim=int(X.shape[1]),region_slope=float(slope),boost_used=hr is not None)
    return sc,lr,bc,rr,hr,slope


def _fields(model,features,points,idx,shape,c):
    f={k:np.zeros(shape,'f4') for k in ('reg','edge','dist','agree','ood')}
    if model is None:return f
    sc,lr,bc,rr,hr,slope=model
    for i in range(0,len(points),c.chunk_size):
        p=points[i:i+c.chunk_size];j=tuple(idx[i:i+c.chunk_size].T);X=sc.transform(features(p));dr=rr.predict(X);dn=hr.predict(X) if hr is not None else dr
        f['reg'][j]=np.clip(-lr.decision_function(X)/slope,-c.prediction_clip_mm,c.prediction_clip_mm)
        f['edge'][j]=np.clip(bc.decision_function(X),-5,5);f['dist'][j]=np.clip((dr+dn)/2,-c.prediction_clip_mm,c.prediction_clip_mm)
        # With no second model, do not report perfect agreement as observed evidence.
        f['agree'][j]=np.exp(-abs(dr-dn)/c.model_agreement_mm) if hr is not None else .5
        f['ood'][j]=np.exp(-np.mean(np.maximum(abs(X)-c.ood_z,0)**2,axis=1))
    return f


def _cleanup(mask,c,spacing):
    p=mask.copy()
    if c.topology in ('largest','largest_fill','remove_small'):
        lab,k=ndi.label(p);cnt=np.bincount(lab.ravel());cnt[0]=0
        if k and c.topology in ('largest','largest_fill'):p=lab==cnt.argmax()
        elif k and c.topology=='remove_small':
            keep=cnt*np.prod(spacing)>=c.min_component_mm3;keep[0]=False;p=keep[lab]
    if c.topology in ('fill','largest_fill'):p=ndi.binary_fill_holes(p)
    return p


def _upsample(a,shape,stride):
    if np.all(stride==1):return a.copy()
    # Slab-wise interpolation limits temporary coordinate memory.
    out=np.empty(shape,'f4');axes=[np.arange(n,dtype='f4')/s for n,s in zip(shape,stride)]
    for start in range(0,shape[0],32):
        sl=slice(start,min(start+32,shape[0]));coords=np.meshgrid(axes[0][sl],*axes[1:],indexing='ij');out[sl]=ndi.map_coordinates(a,coords,order=1,mode='nearest',prefilter=False)
    return out


def refine(image, initial_mask, anchors, spacing=None, *, normals=None, groups=None, quality=None, config=None):
    """Refine binary mask. Anchors are N x ndim physical axis coordinates in mm.
    Normals, when provided, are outward unit vectors in the same physical basis.
    groups: per-anchor segment IDs; quality: optional scores in [0,1].
    No GT, file I/O or global mutable state. Empty/invalid masks raise ValueError.
    """
    c=config or Config()
    if isinstance(c,dict):c=Config.from_dict(c)
    with threadpool_limits(limits=c.threads):return _refine(image,initial_mask,anchors,spacing,normals,groups,quality,c)


def _refine(image,initial_mask,anchors,spacing,normals,groups,quality,c):
    t0=time.perf_counter();img=np.asarray(image);m=np.asarray(initial_mask);nd=img.ndim;c.validate(nd)
    if nd not in (2,3) or m.shape!=img.shape or any(v<2 for v in img.shape):raise ValueError('matching 2D or 3D arrays, each dimension >=2, required')
    if not np.isfinite(img).all() or not np.isfinite(m).all() or not np.all((m==0)|(m==1)):raise ValueError('image must be finite; mask must be binary (select a target label first)')
    m=m.astype(bool);sp=np.ones(nd) if spacing is None else np.asarray(spacing,float)
    if sp.shape!=(nd,) or not np.isfinite(sp).all() or np.any(sp<=0):raise ValueError('spacing must contain positive finite mm per axis')
    if not m.any() or m.all():raise ValueError('initial mask must contain foreground and background')
    A=np.asarray(anchors,float)
    if A.ndim!=2 or A.shape[1]!=nd or len(A)==0 or not np.isfinite(A).all():raise ValueError('nonempty finite N x ndim anchors required')
    if np.any(A<0) or np.any(A>(np.array(m.shape)-1)*sp+1e-6):raise ValueError('anchors outside image; check coordinate convention')
    if normals is not None:
        normals=np.asarray(normals,float)
        if normals.shape!=A.shape or not np.isfinite(normals).all() or np.any(np.linalg.norm(normals,axis=1)<1e-8):raise ValueError('invalid supplied normals')
    if groups is None:
        groups=np.unique(np.floor(A/c.auto_group_mm).astype(int),axis=0,return_inverse=True)[1] if c.auto_group_mm>0 else np.zeros(len(A),int)
    groups=np.asarray(groups)
    if groups.shape!=(len(A),):raise ValueError('groups must be N-vector')
    q=np.ones(len(A)) if quality is None else np.asarray(quality,float)
    if q.shape!=(len(A),) or not np.isfinite(q).all() or np.any((q<0)|(q>1)) or not q.any():raise ValueError('quality must be N-vector in [0,1], at least one positive')
    report={'version':'2.0.0','warnings':[],'input_shape':list(m.shape),'spacing_mm':sp.tolist(),'anchors_input':len(A),'config':c.to_dict()}
    if np.any(q==0):
        k=q>0;A=A[k];groups=groups[k];q=q[k];normals=None if normals is None else normals[k]
    # Remove duplicate observations deterministically (preserve first record).
    _,ids=np.unique(A,axis=0,return_index=True);ids=np.sort(ids)
    if len(ids)>c.max_anchors:
        rng=np.random.default_rng(c.seed);ids=np.sort(rng.choice(ids,c.max_anchors,replace=False));report['warnings'].append('Anchor count capped by deterministic seeded sampling.')
    A=A[ids];groups=groups[ids];q=q[ids];normals=None if normals is None else normals[ids]
    report['anchors_used']=len(A)
    # Crop using observed inputs only. Use axis projections, not argwhere of entire volume.
    bbox=[]
    for ax in range(nd):
        occupied=np.flatnonzero(np.any(m,axis=tuple(j for j in range(nd) if j!=ax)));bbox.append((occupied[0],occupied[-1]))
    margin=np.ceil((max(c.max_band_mm if c.auto_expand_band else c.band_mm,c.band_mm)+c.profile_radius_mm+c.train_radius_mm+4*max(c.intensity_scales_mm+[c.reference_sigma_mm])+c.crop_extra_mm)/sp).astype(int)
    lo=np.maximum(0,np.minimum(np.array(bbox)[:,0],np.floor(A.min(0)/sp).astype(int))-margin) if c.crop else np.zeros(nd,int)
    hi=np.minimum(m.shape,np.maximum(np.array(bbox)[:,1],np.ceil(A.max(0)/sp).astype(int))+margin+1) if c.crop else np.array(m.shape)
    if np.prod(hi-lo)>c.max_native_crop_voxels:raise ValueError('native crop exceeds max_native_crop_voxels; supply smaller ROI or increase limit if memory permits')
    crop=tuple(slice(int(a),int(b)) for a,b in zip(lo,hi));A=A-lo*sp;mc=m[crop];im=img[crop].astype('f4',copy=True)
    if c.intensity_clip is not None:im=np.clip(im,*c.intensity_clip)
    if not np.isfinite(im).all():raise ValueError('image exceeds float32 numeric range')
    if c.intensity_normalization=='percentile':
        il,ih=np.percentile(im,c.intensity_percentiles)
        im=np.clip((im-il)/max(float(ih-il),1e-6),0,1)*c.intensity_range
        report['intensity_normalization_bounds']=[float(il),float(ih)]
    report.update(crop_start=lo.tolist(),crop_stop=hi.tolist());native=sdf(mc,sp);aa0=sample(native,A,sp);e=float(np.quantile(abs(aa0),c.error_quantile));report['observed_error_quantile_mm']=e
    band_mm=c.band_mm
    if c.auto_expand_band:band_mm=min(c.max_band_mm,max(band_mm,float(np.quantile(abs(aa0),c.band_expand_quantile))+c.anchor_band_margin_mm))
    outside=abs(aa0)>band_mm
    if outside.any():report['warnings'].append(f'{outside.sum()} anchors outside initial permitted band; they cannot be guaranteed reachable. Increase max_band_mm or inspect anchors.')
    report['effective_band_mm']=band_mm
    stride=np.array(([c.work_stride]*nd if nd==2 else [c.work_stride,c.work_stride,1]) if isinstance(c.work_stride,int) else c.work_stride,int)
    if isinstance(c.work_stride,int) and c.plane_axis is not None:
        stride[:]=c.work_stride;stride[c.plane_axis]=1
    ws=sp*stride;sl=tuple(slice(None,None,int(s)) for s in stride);ph=native[sl].copy();shape=ph.shape
    if np.prod(shape)>c.max_work_voxels:raise ValueError('work grid exceeds max_work_voxels; increase stride or limit ROI')
    band=abs(ph)<=band_mm;idx=np.argwhere(band)
    if not len(idx):raise ValueError('empty work band; reduce work_stride')
    pts=idx*ws;it=tuple(idx.T);report.update(work_shape=list(shape),work_spacing_mm=ws.tolist(),work_band_voxels=len(idx))
    ft=Features(im,sp,gauss(native,c.reference_sigma_mm,sp),c)
    n,orient,mode=_normals(A,normals,ft,c,sp,groups);report.update(normal_source=mode,orientation_alignment_mean=float(np.mean(orient)))
    if mode!='supplied':report['warnings'].append('Normal orientation inferred from initial mask; inaccurate initial boundaries can reverse inside/outside labels.')
    model=None if c.mode=='anchor' else _fit(ft,A,n,groups,q*orient,c,(np.array(mc.shape)-1)*sp,report)
    f=_fields(model,ft,pts,idx,shape,c)
    del ft
    tree=cKDTree(A);k=min(c.anchor_neighbors,len(A));ds,nn=tree.query(pts,k=k);ds=ds.reshape(-1,k);nn=nn.reshape(-1,k)
    d=np.full(shape,np.inf,'f4');d[it]=ds[:,0];C=np.exp(-d**2/(2*c.support_sigma_mm**2));near=np.exp(-d**2/(2*c.near_sigma_mm**2))
    plane_mask=None
    if c.freeze_unanchored_planes and c.plane_axis is not None:
        plane_ids=np.rint(A[:,c.plane_axis]/sp[c.plane_axis]).astype(int)
        if c.min_anchors_per_plane>0:
            pc=np.bincount(plane_ids[(plane_ids>=0)&(plane_ids<shape[c.plane_axis])],minlength=shape[c.plane_axis])
            ap=np.flatnonzero(pc>=c.min_anchors_per_plane)
        else:
            ap=np.unique(plane_ids)
        pm=np.zeros(shape[c.plane_axis],bool);pm[ap[(ap>=0)&(ap<len(pm))]]=True
        sh=[1]*nd;sh[c.plane_axis]=len(pm);plane_mask=np.broadcast_to(pm.reshape(sh),shape)
    # normalized interpolation of anchor residuals, distance decay applied separately
    aw=np.exp(-.5*((ds**2-ds[:,:1]**2)/c.near_sigma_mm**2))*q[nn];aw/=np.maximum(aw.sum(1,keepdims=True),1e-12)
    qa=np.sum(aw*q[nn],axis=1);near[it]*=qa
    bpts=np.argwhere(surface(mc))*sp;cov=float(np.mean(tree.query(bpts)[0]<=c.coverage_radius_mm));report['coverage']=cov
    if cov<c.coverage_reference:report['warnings'].append('Low anchor coverage: appearance extrapolation may be unreliable.')
    # Extend edge scores by nearest valid value before smoothing, not artificial zeros.
    if model is not None:
        ni=ndi.distance_transform_edt(~band,sampling=ws,return_distances=False,return_indices=True);edge=f['edge'][tuple(ni)];eg=grad(gauss(edge,c.intensity_scales_mm[0],ws),ws);del ni,edge
    else:eg=np.zeros(shape+(nd,),'f4')
    rel=(c.reliable_floor+(1-c.reliable_floor)*C)*(c.model_floor+(1-c.model_floor)*f['agree'])*(c.ood_floor+(1-c.ood_floor)*f['ood'])*(c.coverage_floor+(1-c.coverage_floor)*min(1,cov/c.coverage_reference))
    base=np.clip(c.iteration_cap_scale*e+c.iteration_cap_offset_mm,c.iteration_cap_min_mm,c.iteration_cap_max_mm)
    cap=base*(c.iteration_far_fraction+(1-c.iteration_far_fraction)*C)+c.anchor_bonus_mm*near
    cap[it]=np.maximum(cap[it],np.minimum(abs(aa0[nn[:,0]])+c.anchor_bonus_mm,c.iteration_cap_max_mm)*near[it])
    cap=np.minimum(cap,band_mm)
    logs={};original_volume=int((ph<=0).sum());volume_limit=c.max_volume_change_fraction
    def optimize(mode):
        phi=ph.copy();adaptive=c.adaptive_controls and mode in ('main','enhanced');trace=[]
        cp=cap if adaptive else min(c.fixed_iteration_cap_mm,band_mm);rr=rel if adaptive else 1.
        for si,s in enumerate(c.stages):
            stall=0
            for ti in range(s.iterations):
                af=sample(phi,A,ws);aerr=abs(af);active=band&(abs(phi)<=s.band_mm)
                # Strong centre + Huber-like dead-zone remainder; no GT labels fixed.
                res=np.sign(af)*(c.anchor_center_weight*aerr+(1-c.anchor_center_weight)*np.maximum(aerr-c.anchor_tolerance_mm,0))
                force=np.zeros(shape,'f4');force[it]=-c.anchor_weight*(np.sum(aw*np.clip(res[nn],-c.anchor_force_clip_mm,c.anchor_force_clip_mm),axis=1))*near[it]
                if model is not None:
                    if mode in ('region','joint','main','enhanced'):force+=c.region_weight*rr*np.clip(f['reg']-phi,-c.force_clip_mm,c.force_clip_mm)*active
                    if mode in ('distance','joint','enhanced'):force+=c.distance_weight*rr*np.clip(f['dist']-phi,-c.force_clip_mm,c.force_clip_mm)*active
                    if mode in ('joint','main','enhanced'):
                        ef=-np.sum(eg*unit(grad(phi,ws)),axis=-1);force+=s.edge_weight*rr*np.clip(ef,-c.edge_clip,c.edge_clip)*active
                force+=s.geometry_weight*(gauss(phi,s.sigma_mm,ws)-phi)*active
                force-=(c.prior_weight+(c.prior_uncertain_weight*(1-C) if adaptive else 0))*np.clip(phi-ph,-c.prior_clip_mm,c.prior_clip_mm)*active
                update=np.clip(gauss(force,s.sigma_mm*c.update_smoothing_factor,ws),-s.step_mm,s.step_mm)*band
                if adaptive:update*=np.maximum(c.update_floor+(1-c.update_floor)*f['agree'],near)
                elif mode=='anchor':update*=c.anchor_update_floor+(1-c.anchor_update_floor)*near
                if plane_mask is not None:update*=plane_mask
                accepted=False
                for bt in range(c.backtrack_steps+1 if c.backtracking else 1):
                    cand=ph+np.clip(phi+update*(.5**bt)-ph,-cp,cp);cand[~band]=ph[~band]
                    new=abs(sample(cand,A,ws));ok=np.isfinite(cand).all()
                    if c.backtracking:
                        ok &= (np.average(new,weights=q)<=np.average(aerr,weights=q)+c.anchor_accept_increase_mm and np.quantile(new,.9)<=np.quantile(aerr,.9)+c.anchor_accept_q90_increase_mm)
                    if volume_limit is not None:ok &= abs(int((cand<=0).sum())-original_volume)<=volume_limit*max(1,original_volume)
                    if ok:accepted=True;break
                change=float(np.max(abs(cand-phi))) if accepted else 0.
                if accepted:phi=cand.astype('f4')
                trace.append(dict(stage=si,iteration=ti,accepted=bool(accepted),backtracks=bt,update_max_mm=change,anchor_mean_mm=float(np.average(abs(sample(phi,A,ws)),weights=q))))
                stall=stall+1 if change<c.stop_update_mm or not accepted else 0
                if stall>=c.stop_patience:break
        logs[mode]=trace;return phi
    if c.mode=='guarded':
        main=optimize('main' if model is not None else 'anchor');enh=optimize('enhanced') if model is not None else main
        w=c.fusion_max_weight*np.clip((e-c.fusion_error_start_mm)/c.fusion_error_span_mm,0,1)*(c.fusion_agreement_floor+(1-c.fusion_agreement_floor)*f['agree']);blend=main+w*np.clip(enh-main,-c.fusion_clip_mm,c.fusion_clip_mm)
        R=np.clip(c.final_cap_scale*e+c.final_cap_offset_mm,c.final_cap_min_mm,c.final_cap_max_mm)*(c.final_far_fraction+(1-c.final_far_fraction)*C)+c.final_anchor_bonus_mm*near
        if c.local_anchor_cap:
            R[it]=np.maximum(R[it],np.minimum(abs(aa0[nn[:,0]])+c.final_anchor_bonus_mm,c.final_cap_max_mm+c.final_anchor_bonus_mm)*near[it])
        R=np.minimum(R,band_mm);phi=ph+np.clip(blend-ph,-R,R)
    else:
        phi=optimize(c.mode if model is not None else 'anchor');R=cap if c.adaptive_controls and c.mode in ('main','enhanced') else np.full(shape,min(c.fixed_iteration_cap_mm,band_mm),'f4')
    # enforce native band and cap after interpolation, not only on coarse samples
    residual=_upsample(phi-ph,mc.shape,stride);native_cap=_upsample(R,mc.shape,stride);native_band=abs(native)<=band_mm
    raw=native+np.clip(residual,-native_cap,native_cap)*native_band;pred=raw<=0;pred[~native_band]=mc[~native_band];raw[~native_band]=native[~native_band]
    proposed=_cleanup(pred,c,sp);allowed=native_band.copy()
    if c.topology_respect_cap:allowed &= abs(native)<=native_cap+1e-6
    final=np.where(allowed,proposed,pred);report['topology_changed_voxels']=int(np.count_nonzero(final!=pred))
    if not final.any() or final.all() or (volume_limit is not None and abs(int(final.sum())-int(mc.sum()))>volume_limit*int(mc.sum())):
        report['warnings'].append('Final empty/full mask or volume limit violation; reverted to initial mask.');final=mc.copy();raw=native.copy()
    # field after cleanup: preserve raw magnitudes unless cleanup changes sign.
    consistent=np.where(final,-np.maximum(abs(raw),1e-6),np.maximum(abs(raw),1e-6)).astype('f4')
    if c.topology_respect_cap:
        # A sign flip exactly at the cap may be impossible with finite margin.
        bad=abs(consistent-native)>native_cap+1e-5;bad &= final!=pred
        final[bad]=pred[bad];consistent[bad]=raw[bad]
    out=m.copy();out[crop]=final
    report.update(iterations=logs,anchor_initial_mean_abs_field_mm=float(np.average(abs(aa0),weights=q)),anchor_outside_band=int(outside.sum()),max_native_residual_mm=float(np.max(abs(consistent-native))),anchor_final_mean_abs_field_mm=float(np.average(abs(sample(consistent,A,sp)),weights=q)),changed_voxels=int(np.count_nonzero(out!=m)),volume_initial=float(m.sum()*np.prod(sp)),volume_final=float(out.sum()*np.prod(sp)),volume_units='mm2' if nd==2 else 'mm3',elapsed_seconds=float(time.perf_counter()-t0),field_is_exact_sdf=False)
    if not c.return_fields:return Result(out,report)
    full=sdf(m,sp);full_raw=full.copy();full_raw[crop]=raw;full[crop]=consistent
    support=np.full(m.shape,np.nan,'f4');unc=np.full(m.shape,np.nan,'f4');support[crop]=np.where(native_band,_upsample(C,mc.shape,stride),np.nan);unc[crop]=np.where(native_band,1-np.clip(_upsample(rel,mc.shape,stride),0,1) if model is not None else np.ones(mc.shape),np.nan)
    return Result(out,report,full,full_raw,support,unc)
