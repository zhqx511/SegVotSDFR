"""Directional boundary evidence and graph-based conflict arbitration, no GT."""
# Paper mapping: Stage II - Sec. 3.4.3 auxiliary branch (directional boundary learning) and Sec. 3.4.4 conflict-domain arbitration (graph cut). Upstream file: code/stage2/dual.py.
import numpy as np
from scipy import ndimage as nd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow,breadth_first_order
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score
from legacy_support import sm

def faces(axis):
 a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None);return tuple(a),tuple(b)

def edge_model(I,sp,core,outside,dis,A,axes=(0,1),relative=False,min_positive=40,min_cv=None,guard_mm=None):
 J=sm(I,tuple(.65 if j in axes else 0 for j in range(3)),sp);K=sm(I,tuple(1.6 if j in axes else 0 for j in range(3)),sp);rng=np.random.default_rng(711);data=[];labs=[];zs=[];query={}
 near=nd.distance_transform_edt(~(dis|A),sampling=sp)<=8
 def feat(q,ax,d):
  if len(q)==0:return np.empty((0,50 if relative else 32),dtype="f4")
  v=q.astype(float);v[:,ax]+=.5;arr=[]
  for im in (J,K):
   pp=[]
   for t in (-4,-2,-1,-.4,.4,1,2,4):
    p=v.copy();p[:,ax]+=d*t/sp[ax];pp.append(nd.map_coordinates(im,p.T,order=1,mode='nearest',prefilter=False))
   pp=np.stack(pp,1);arr.extend([pp,np.diff(pp,axis=1),(pp[:,:4].mean(1)-pp[:,4:].mean(1))[:,None]])
   if relative:
    centered=pp-np.median(pp,axis=1,keepdims=True);scale=np.maximum(np.percentile(pp,75,axis=1)-np.percentile(pp,25,axis=1),.15)
    arr.append(centered/scale[:,None]);arr.append(((pp[:,:4].mean(1)-pp[:,4:].mean(1))/scale)[:,None])
  return np.concatenate(arr,axis=1)
 for ax in axes:
  a,b=faces(ax);query[ax]=np.argwhere(dis[a]|dis[b])
  for d in (1,-1):
   pos=(core[a]&outside[b]) if d==1 else (outside[a]&core[b]);neg=((core[a]&core[b])|(outside[a]&outside[b]))&near[a];pq=np.argwhere(pos);nq=np.argwhere(neg);n=min(16000,len(nq),3*len(pq));nq=nq[rng.choice(len(nq),n,replace=False)];data.extend([feat(pq,ax,d),feat(nq,ax,d)]);labs.extend([np.ones(len(pq),int),np.zeros(len(nq),int)]);zs.extend([pq[:,2],nq[:,2]])
 X=np.concatenate(data);y=np.concatenate(labs);z=np.concatenate(zs)
 def disabled(reason,cv=()):
  return [(np.zeros(I[a].shape,'f4'),np.zeros(I[a].shape,'f4')) for a,b in map(faces,range(3))],dict(training_records=len(y),positive=int(y.sum()),fold_balanced_accuracy=list(cv),enabled=False,reason=reason)
 if y.sum()<min_positive or (y==0).sum()<min_positive:return disabled('insufficient boundary samples')
 def fit(ix):
  yy=y[ix];w=np.where(yy==1,.5/max(1,yy.sum()),.5/max(1,(yy==0).sum()))*len(yy);sc=StandardScaler().fit(X[ix],sample_weight=w);lr=LogisticRegression(C=.3,max_iter=200).fit(sc.transform(X[ix]),yy,sample_weight=w);gb=HistGradientBoostingClassifier(max_iter=65,max_leaf_nodes=15,min_samples_leaf=35,l2_regularization=3,random_state=711).fit(X[ix],yy,sample_weight=w);return sc,lr,gb
 def score(g,x):
  sc,lr,gb=g;u=np.clip(lr.decision_function(sc.transform(x)),-5,5);v=np.clip(gb.decision_function(x),-5,5);return (.5*(u+v)*np.exp(-abs(u-v)/4)).astype('f4')
 cv=[]
 for zz in np.array_split(np.unique(z[y==1]),3):
  if len(zz)==0:continue
  test=np.isin(z,zz);gap=1 if guard_mm is None else int(np.ceil(guard_mm/sp[2]));train=np.min(abs(z[:,None]-zz[None,:]),axis=1)>gap
  if len(np.unique(y[test]))==2 and len(np.unique(y[train]))==2:cv.append(float(balanced_accuracy_score(y[test],score(fit(train),X[test])>0)))
 if min_cv is not None and (len(cv)<2 or np.mean(cv)<min_cv):return disabled('boundary pseudo-label validation below threshold',cv)
 g=fit(np.ones(len(y),bool));E=[]
 for ax in range(3):
  a,b=faces(ax);u=np.zeros(I[a].shape,'f4');v=u.copy()
  if ax in axes:
   q=query[ax]
   if len(q):u[tuple(q.T)]=score(g,feat(q,ax,1));v[tuple(q.T)]=score(g,feat(q,ax,-1))
  E.append((u,v))
 return E,dict(training_records=len(y),positive=int(y.sum()),fold_balanced_accuracy=cv,enabled=True,features=X.shape[1],axes=list(axes))

def cut(L,free,base,I,sp,E,k=0.,lam=1.,sigma=(30.,30.,30.)):
 ids=np.full(free.shape,-1,np.int32);ids[free]=np.arange(free.sum());N=int(free.sum())
 if not N:return base.copy()
 src=N;sink=N+1;fg=np.logaddexp(0,-L[free]);bg=np.logaddexp(0,L[free]);rs=[];cs=[];vs=[]
 for ax in range(3):
  a,b=faces(ax);i,j=ids[a],ids[b];w=lam*(min(sp)/sp[ax])*np.exp(-((I[a]-I[b])/sigma[ax])**2/2);u,v=E[ax];wa=w*np.exp(-k*np.tanh(u/2));wb=w*np.exp(-k*np.tanh(v/2))
  both=(i>=0)&(j>=0);rs.extend([i[both],j[both]]);cs.extend([j[both],i[both]]);vs.extend([wa[both],wb[both]])
  for ii,jj,fixed,wfg,wbg in [(i,j,base[b],wa,wb),(j,i,base[a],wb,wa)]:
   ok=(ii>=0)&(jj<0);kk=ii[ok];val=fixed[ok];np.add.at(bg,kk[val],wbg[ok][val]);np.add.at(fg,kk[~val],wfg[ok][~val])
 allid=np.arange(N);rs.extend([np.full(N,src),allid]);cs.extend([allid,np.full(N,sink)]);vs.extend([bg,fg]);cap=coo_matrix((np.maximum(0,np.rint(np.concatenate(vs)*1000)).astype(np.int32),(np.concatenate(rs),np.concatenate(cs))),shape=(N+2,N+2)).tocsr();cap.eliminate_zeros();res=(cap-maximum_flow(cap,src,sink,method='dinic').flow).tocsr();res.data=np.maximum(res.data,0);res.eliminate_zeros();reach=breadth_first_order(res,src,directed=True,return_predecessors=False);f=np.zeros(N+2,bool);f[reach]=True;out=base.copy();out[free]=f[:N];return out

def energy(m,L,dis,I,sp,E,k,sigma=(30.,30.,30.),lam=1.):
 v=float(np.logaddexp(0,-np.where(m[dis],1,-1)*L[dis]).sum())
 for ax in range(3):
  a,b=faces(ax);w=lam*(min(sp)/sp[ax])*np.exp(-((I[a]-I[b])/sigma[ax])**2/2);u,q=E[ax];v+=float((w*np.exp(-k*np.tanh(u/2))*(m[a]&~m[b])).sum()+(w*np.exp(-k*np.tanh(q/2))*(~m[a]&m[b])).sum())
 return v
