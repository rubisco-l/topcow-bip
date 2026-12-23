"""七分类 D 组特征消融。python -m scripts.step5.feature_selection"""
import numpy as np
from joblib import Parallel, delayed
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from . import seven as s
from .seven import f,ids,Y,valid

OUT=s.OUT.parent/'selection105'
BASE='abs_x y z diameter_mm axis_x axis_y axis_z log_length bottleneck crosses degree_min cycle border log_lr log_ap'.split()
MORE='diameter_sd tortuosity distance degree_max diameter_ratio circularity eccentricity lateral midline span_si thin_ratio min_neighbor max_neighbor'.split()
KEYS=np.array(BASE+MORE)
X=np.column_stack([s.X]+[f.col(k) for k in MORE])
METHODS=['Base','All','Pearson','L1','Layer','MI','Fisher','PCA','Forward']
K=15

def standard(a,b):
    med=np.nanmedian(a,axis=0)
    train=np.where(np.isnan(a),med,a)
    scale=StandardScaler().fit(train)
    return scale.transform(train),scale.transform(np.where(np.isnan(b),med,b))

def fisher(a,y):
    between=np.zeros(a.shape[1])
    within=between.copy()
    for k in np.unique(y):
        g=a[y==k]
        between+=len(g)*(g.mean(0)-a.mean(0))**2
        within+=len(g)*g.var(0)
    return between/(within+1e-10)

def forward(raw,y,patient,seed):
    # 用三折最近类中心平衡准确率作前向搜索代理，最终仍由 FCM 分类。
    ds=np.empty((len(y),7,raw.shape[1]),dtype='f')
    cases=np.unique(patient)
    for tr,te in KFold(3,shuffle=True,random_state=seed).split(cases):
        a,b=np.isin(patient,cases[tr]),np.isin(patient,cases[te])
        u,v=standard(raw[a],raw[b])
        centers=np.stack([u[y[a]==j].mean(0) for j in range(7)])
        ds[b]=(v[:,None]-centers)**2
    weight=1/np.bincount(y)[y]
    chosen=[]
    total=np.zeros(ds.shape[:2],dtype='f')
    for _ in range(K):
        pred=(ds+total[:,:,None]).argmin(1)
        gain=((pred==y[:,None])*weight[:,None]).sum(0)
        gain[chosen]=-1
        j=gain.argmax()
        chosen.append(j)
        total+=ds[:,:,j]
    return chosen

def select(a,tr,seed):
    keep=[]
    corr=np.abs(np.corrcoef(a.T))
    for i in range(len(KEYS)):
        if not keep or corr[i,keep].max()<.85:
            keep.append(i)
    m=tr&valid
    u,y=a[valid[tr]],Y[m]
    sparse=np.zeros(u.shape[1],bool)
    for k in range(7):
        model=LogisticRegression(solver='liblinear',l1_ratio=1,C=.025,class_weight='balanced',random_state=seed,max_iter=500)
        model.fit(u,y==k)
        sparse|=abs(model.coef_[0])>1e-7
    discrete=np.array([len(np.unique(col))<15 for col in u.T])
    mi_input=u.copy()
    for j in np.flatnonzero(discrete):
        mi_input[:,j]=np.unique(u[:,j],return_inverse=True)[1]
    mi=mutual_info_classif(mi_input,y,discrete_features=discrete,random_state=seed)
    top=lambda v:np.argsort(-v)[:K]
    # 各层目标类单列，其余类别合并为其他。
    layer=[top(fisher(u,np.where((y>=i)&(y<j),y,-1))) for i,j in [(0,2),(2,5),(5,7)]]
    return dict(Base=np.arange(K),All=np.arange(len(KEYS)),Pearson=keep,L1=np.flatnonzero(sparse),
                Layer=layer,MI=top(mi),Fisher=top(fisher(u,y)),Forward=forward(X[m],y,ids[m],seed))

def cluster(a,b,tr,seed):
    centers=KMeans(7,n_init=10,random_state=seed).fit(a).cluster_centers_
    for _ in range(100):
        w=f.memberships(a,centers,1.35)**1.35
        new=(w.T@a)/w.sum(0)[:,None].clip(1e-12)
        change=abs(new-centers).max()
        centers=new
        if change<1e-4:break
    w=f.memberships(a,centers,1.35)[valid[tr]]
    truth=np.eye(7)[Y[tr&valid]]
    dice=2*(w.T@truth)/(w.sum(0)[:,None]+truth.sum(0)).clip(1e-12)
    rows,cols=linear_sum_assignment(-dice)
    return f.memberships(b,centers,1.35)[:,rows[np.argsort(cols)]]

def infer(train,test,seed,fold,log=None):
    tr,te=np.isin(ids,train),np.isin(ids,test)
    a,b=standard(X[tr],X[te])
    sets=select(a,tr,seed)
    result=[]
    for method in METHODS:
        pieces=[]
        for level,inds in enumerate(sets['Layer'] if method=='Layer' else [sets.get(method)]):
            if method=='PCA':
                p=PCA(.95,svd_solver='full').fit(a)
                u,v=p.transform(a),p.transform(b)
                names='PC1-PC'+str(u.shape[1])
            else:
                u,v=a[:,inds],b[:,inds]
                names=' '.join(KEYS[inds])
            if log is not None:
                log.append(dict(seed=seed,fold=fold,method=method,layer=level+1,dim=u.shape[1],features=names))
            q=cluster(u,v,tr,seed)
            pieces.append(q[:,[slice(0,2),slice(2,5),slice(5,7)][level]] if method=='Layer' else q)
        result.append(s.layers(s.normalize(np.column_stack(pieces)),te,True))
    return te,np.stack(result,axis=1)

def run(seed):
    with threadpool_limits(limits=1):
        metrics,log,patients=[],[],[]
        scores=np.zeros((len(ids),len(METHODS),7))
        picks=np.zeros((*scores.shape[:2],3),bool)
        calls=np.zeros((105,len(METHODS),3),bool)
        for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(f.cases),1):
            inner=np.zeros_like(picks,float)
            for a,b in KFold(3,shuffle=True,random_state=seed).split(tr):
                idx,q=infer(tr[a],tr[b],seed,fold)
                inner[idx]=s.comm(q,idx)
            idx,q=infer(tr,te,seed,fold,log)
            scores[idx]=q
            edge=s.comm(q,idx)
            peak=s.peaks(s.comm(scores,slice(None)),te)
            ip=s.peaks(inner,tr)
            sel=np.isin(ids,tr)&f.known
            for j,key in enumerate(METHODS):
                for sl in [slice(0,1),slice(1,3)]:
                    et=f.threshold(f.target[sel,sl],inner[sel,j,sl],False)
                    pt=f.threshold(f.present[tr,sl],ip[:,j,sl],True)
                    picks[idx,j,sl]=edge[:,j,sl]>=et
                    calls[te,j,sl]=peak[:,j,sl]>=pt
                for h,i in enumerate(te):
                    patients.append(dict(seed=seed,fold=fold,case=f.cases[i],method=key,
                        **{name:int(calls[i,j,k]) for k,name in enumerate(f.NAMES)}))
            print(seed,fold,flush=True)
        assert np.allclose(scores.sum(2),1)
        pred=scores.argmax(2)
        for j,key in enumerate(METHODS):
            def add(task,label,y,p):
                metrics.append(dict(seed=seed,method=key,task=task,label=label,**f.stats(y,p)))
            for i,name in enumerate(s.NAMES):
                add('seven',name,Y[valid]==i,pred[valid,j]==i)
            for i,name in enumerate(f.NAMES):
                add('screen',name,f.target[f.known,i],picks[f.known,j,i])
                add('patient',name,f.present[:,i],calls[:,j,i])
        return metrics,log,patients

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results=Parallel(n_jobs=3)(delayed(run)(seed) for seed in s.SEEDS)
    metrics,log,patients=([r for g in results for r in g[j]] for j in range(3))
    for name,rows in [('metrics',metrics),('features',log),('patients',patients)]:
        f.write_csv(OUT/(name+'.csv'),rows)
    prior={(int(r['seed']),r['task'],r['label']):r for r in f.read(s.OUT/'metrics.csv') if r['method']=='D'}
    for row in metrics:
        if row['method']=='Base':
            old=prior[row['seed'],row['task'],row['label']]
            assert all(row[k]==int(old[k]) for k in ('tp','fp','fn','tn'))
    summary=[]
    for key in METHODS:
        for task,labels in [('seven',s.NAMES+['Macro']),('screen',f.NAMES),('patient',f.NAMES)]:
            for label in labels:
                row=dict(method=key,task=task,label=label,dim=np.mean([r['dim'] for r in log if r['method']==key]))
                for col in ['precision','recall','specificity','f1','balanced']:
                    vec=[np.mean([r[col] for r in metrics if r['seed']==seed and r['method']==key and r['task']==task
                                  and (label=='Macro' or r['label']==label)]) for seed in s.SEEDS]
                    row[col]=np.mean(vec)
                    row[col+'_sd']=np.std(vec,ddof=1)
                summary.append(row)
    f.write_csv(OUT/'summary.csv',summary)

if __name__=='__main__':main()
