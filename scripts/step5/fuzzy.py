"""分型交通动脉实验：患者级外五折、内三折。输入 Step 4 的优化图特征。"""
import argparse
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from .cluster import ROOT,write_csv
from .batch_summary import read
from .optimize import BASE,EXTRA,predict

OUT=ROOT/'results/step5/fuzzy105'
NAMES=['Acom','L-Pcom','R-Pcom']
METHODS=['KM','FCM','Rule','Hybrid']
rows=read(ROOT/'results/step5/optimized105/edges.csv')
cases,ids=np.unique([r['case'] for r in rows],return_inverse=True)
known=np.array([int(r['truth'])>=0 for r in rows])
target=np.array([[int(r['truth'])==2 and r['dominant']==n for n in NAMES] for r in rows])
official={(r['case'],r['vessel']):int(r['official']) for r in read(ROOT/'results/step5/batch105/presence.csv')}
present=np.array([[official[c,n] for n in NAMES] for c in cases],bool)
assert len(cases)==105 and target.sum(0).tolist()==[75,53,47]


def col(k):
    return np.array([float(r[k]) for r in rows])


def ramp(x,lo,hi):
    return np.clip((x-lo)/(hi-lo),0,1)


def inputs():
    """位置为 ROI 中心相对坐标，跨度为毫米。软约束允许短段、较粗血管和断端。"""
    x,y,z=map(col,'xyz')
    length=col('length_mm')
    junction=ramp(col('degree_min'),1,3)
    internal=(.35+.65*junction)*(1-.65*col('border'))
    thin=1-ramp(col('bottleneck'),1.2,3.2)
    central=1-ramp(abs(x),.035,.19)
    anterior=ramp(y,-.06,.16)
    transverse=.5*(col('axis_x')+col('span_lr')/length)
    frontback=.5*(col('axis_y')+col('span_ap')/length)
    a=central*(.2+.8*anterior)*(.3+.7*internal)*(
        .30*(1-ramp(length,4,12))+.30*transverse+.15*thin+.15*col('crosses')+.1*col('cycle'))
    p=(.2+.8*(1-ramp(abs(y),.07,.32)))*(.25+.75*internal)*(
        .35*frontback+.25*ramp(col('span_ap'),1,9)+.20*thin+.10*ramp(col('min_neighbor'),.7,1.6)+.10*col('cycle'))
    side=ramp(abs(x),0,.13)*(1-ramp(abs(x),.3,.48))
    common=['length_mm','diameter_mm','bottleneck','degree_min','cycle','border','min_neighbor']
    def mat(keys,*extra):
        return np.column_stack([col(k) for k in common+keys]+list(extra))
    xa=mat(['y','z','crosses','span_lr','axis_x'],abs(x),central,anterior,transverse)
    xp=mat(['y','z','span_ap','axis_y','span_si','diameter_ratio'],abs(x),side,frontback)
    return xa,xp,np.column_stack([a,p*side*(x<0),p*side*(x>=0)])


XA,XP,RULE=inputs()


def memberships(x,centers,m):
    d=cdist(x,centers,'sqeuclidean').clip(1e-12)
    weights=(d.min(1,keepdims=True)/d)**(1/(m-1))
    return weights/weights.sum(1,keepdims=True)


def fit_clusters(x,train,test,y,seed):
    """相同 24 簇。FCM 由 K-means 初始化，训练折已标注段估计每簇富集度。"""
    scale=make_pipeline(SimpleImputer(strategy='median'),StandardScaler())
    a=scale.fit_transform(x[train])
    b=scale.transform(x[test])
    km=KMeans(n_clusters=24,n_init=10,random_state=seed).fit(a)
    cnt=np.bincount(km.labels_[known[train]],minlength=24)
    hit=np.bincount(km.labels_[y[train]],minlength=24)
    hard=(hit/cnt.clip(1))[km.predict(b)]
    centers=km.cluster_centers_
    m=1.35
    for _ in range(100):
        w=memberships(a,centers,m)**m
        updated=(w.T@a)/w.sum(0)[:,None].clip(1e-12)
        change=abs(updated-centers).max()
        centers=updated
        if change<1e-4:
            break
    w=memberships(a,centers,m)**m
    rates=w[y[train]].sum(0)/w[known[train]].sum(0).clip(1e-12)
    soft=memberships(b,centers,m)@rates
    return hard,soft


def infer(tr,te,seed):
    train=np.isin(ids,tr)
    test=np.isin(ids,te)
    raw=np.zeros((test.sum(),3,4))
    for j,(x,y) in enumerate([(XA,target[:,0]),(XP,target[:,1:].any(1))]):
        h,f=fit_clusters(x,train,test,y,seed)
        if j==0:
            raw[:,0,:2]=np.c_[h,f]
        else:
            left=col('x')[test]<0
            raw[np.arange(len(h)),np.where(left,1,2),:2]=np.c_[h,f]
    raw[:,:,2]=RULE[test]
    raw[:,:,3]=np.sqrt(raw[:,:,1]*raw[:,:,2])
    assert np.isfinite(raw).all()
    return test,raw


def threshold(y,s,patient):
    """段级最大化 F1，病例级最大化平衡准确率。只用内折预测，允许全部拒识。"""
    y=y.ravel()
    s=s.ravel()
    order=np.argsort(-s)
    t=s[order]
    hits=np.cumsum(y[order])
    count=np.arange(1,len(t)+1)
    score=(hits/max(y.sum(),1)-(count-hits)/max((~y).sum(),1) if patient
           else 2*hits/(count+y.sum()))
    score[(t<=0)|np.r_[t[1:]==t[:-1],False]]=-np.inf
    return float(t[score.argmax()]) if score.max()>0 else 1.01


def cutoffs(y,s,patient):
    t=np.zeros((3,4))
    for sl in [slice(0,1),slice(1,3)]:
        for j in range(4):
            t[sl,j]=threshold(y[:,sl],s[:,sl,j],patient)
    return t


def stats(y,p):
    a,b,c,d=[int(v.sum()) for v in [y&p,~y&p,y&~p,~y&~p]]
    se=a/max(a+c,1)
    sp=d/max(b+d,1)
    return dict(tp=a,fp=b,fn=c,tn=d,precision=a/max(a+b,1),recall=se,specificity=sp,
                f1=2*a/max(2*a+b+c,1),balanced=(se+sp)/2)


def run(seed,save):
    scores=np.zeros((len(rows),3,4))
    masks=np.zeros_like(scores,dtype=bool)
    calls=np.zeros((len(cases),3,4),bool)
    fold=np.zeros(len(cases),int)
    thresholds=[]
    for k,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(cases),1):
        inner=np.zeros_like(scores)
        for a,b in KFold(3,shuffle=True,random_state=seed).split(tr):
            idx,r=infer(tr[a],tr[b],seed)
            inner[idx]=r
        sel=np.isin(ids,tr)&known
        et=cutoffs(target[sel],inner[sel],False)
        peaks=np.stack([inner[ids==i].max(0) for i in tr])
        pt=cutoffs(present[tr],peaks,True)
        idx,r=infer(tr,te,seed)
        scores[idx]=r
        masks[idx]=r>=et
        calls[te]=np.stack([scores[ids==i].max(0) for i in te])>=pt
        fold[te]=k
        for j,key in enumerate(METHODS):
            for i,name in enumerate(NAMES):
                thresholds.append(dict(fold=k,method=key,artery=name,edge=et[i,j],patient=pt[i,j]))
    assert fold.min()>0
    report=[]
    for j,key in enumerate(METHODS):
        for i,name in enumerate(NAMES+['Any']):
            y,p=(target[:,i],masks[:,i,j]) if i<3 else (target.any(1),masks[:,:,j].any(1))
            report.append(dict(seed=seed,level='edge',method=key,artery=name,**stats(y[known],p[known])))
            if i<3:
                report.append(dict(seed=seed,level='patient',method=key,artery=name,**stats(present[:,i],calls[:,i,j])))
    old=predict(np.column_stack([col(k) for k in BASE+EXTRA]),np.array([int(r['truth']) for r in rows]),ids,seed)>=.2
    report.append(dict(seed=seed,level='edge',method='Previous',artery='Any',**stats(target.any(1)[known],old[known])))
    if save:
        assert np.array_equal(old,col('pick_extra').astype(bool))
        write_csv(OUT/'thresholds.csv',thresholds)
        write_csv(OUT/'patients.csv',[dict(case=c,fold=fold[h],artery=name,official=int(present[h,i]),
            **{key:int(calls[h,i,j]) for j,key in enumerate(METHODS)}) for h,c in enumerate(cases) for i,name in enumerate(NAMES)])
        write_csv(OUT/'edges.csv',[dict(case=r['case'],edge_id=r['edge_id'],fold=fold[ids[h]],known=int(known[h]),
            artery=name,positive=int(target[h,i]),**{key:scores[h,i,j] for j,key in enumerate(METHODS)},
            **{'pick_'+key:int(masks[h,i,j]) for j,key in enumerate(METHODS)}) for h,r in enumerate(rows) for i,name in enumerate(NAMES)])
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--repeat',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    results=[]
    with threadpool_limits(limits=1):
        for seed in ([42,7,19,73,101] if args.repeat else [42]):
            results.extend(run(seed,seed==42))
            write_csv(OUT/'metrics.csv',results)
            print(seed,flush=True)
