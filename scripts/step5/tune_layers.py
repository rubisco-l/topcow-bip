"""分层 Fisher + FCM 的患者级嵌套交叉验证。python -m scripts.step5.tune_layers"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold
from scipy.optimize import linear_sum_assignment
from joblib import Parallel,delayed
from threadpoolctl import threadpool_limits
from . import feature_selection as fs
from .seven import f,ids,Y,valid
from . import seven as s

OUT=fs.OUT.parent/'tune105'
LEVELS=[(0,2),(2,5),(5,7)]
DIMS=[15,5,8,10,12,20]
COUNTS=[7,10,14,21]
METHODS=['Base','Dim','Clusters','Both']
BASE=((15,7),)*3


def cluster(a,b,tr,seed,k):
    if k==7:
        return fs.cluster(a,b,tr,seed)
    centers=KMeans(k,n_init=10,random_state=seed).fit(a).cluster_centers_
    for _ in range(100):
        w=f.memberships(a,centers,1.35)**1.35
        new=(w.T@a)/w.sum(0)[:,None].clip(1e-12)
        change=abs(new-centers).max()
        centers=new
        if change<1e-4:break
    w=f.memberships(a,centers,1.35)[valid[tr]]
    truth=np.eye(7)[Y[tr&valid]]
    dice=2*(w.T@truth)/(w.sum(0)[:,None]+truth.sum(0)).clip(1e-12)
    # 先为每个类别保留一个代表簇，额外簇按训练折最高软 Dice 归类，隶属度求和。
    rows,cols=linear_sum_assignment(-dice)
    assign=dice.argmax(1)
    assign[rows]=cols
    return f.memberships(b,centers,1.35)@np.eye(7)[assign]


class Partition:
    def __init__(self,tr,te,seed):
        self.train=np.isin(ids,tr)
        self.test=np.isin(ids,te)
        assert not (self.train&self.test).any()
        self.a,self.b=fs.standard(fs.X[self.train],fs.X[self.test])
        u=self.a[valid[self.train]]
        y=Y[self.train&valid]
        self.rank=[np.argsort(-fs.fisher(u,np.where((y>=i)&(y<j),y,-1))) for i,j in LEVELS]
        self.cache={}
        self.seed=seed

    def predict(self,params):
        parts=[]
        for layer,(d,k) in enumerate(params):
            key=(layer,d,k)
            if key not in self.cache:
                ix=self.rank[layer][:d]
                lo,hi=LEVELS[layer]
                q=cluster(self.a[:,ix],self.b[:,ix],self.train,self.seed,k)
                self.cache[key]=q[:,lo:hi]
            parts.append(self.cache[key])
        return s.normalize(np.column_stack(parts))


def run_fold(seed,fold,tr,te):
    with threadpool_limits(limits=1):
        inner=[Partition(tr[a],tr[b],seed) for a,b in KFold(3,shuffle=True,random_state=seed).split(tr)]
        outer=Partition(tr,te,seed)
        train,test=outer.train,outer.test
        saved={}
        def evaluate(params):
            if params not in saved:
                # 图邻接仅限同一病例，因此可以合并三个验证折后执行固定规则。
                q=np.zeros_like(s.rule)
                for part in inner:q[part.test]=part.predict(params)
                vals=np.zeros_like(q)
                vals[train]=s.layers(q[train],train,True)
                m=train&valid
                p=vals[m].argmax(1)
                merit=np.mean([f.stats(Y[m]==i,p==i)['f1'] for i in range(7)])
                saved[params]=(merit,vals)
            return saved[params]
        def tune(params,axis,grid):
            # 逐层坐标搜索，遇到并列保留原配置。
            for layer in range(3):
                choices=[params]
                for value in grid:
                    cand=[list(pair) for pair in params]
                    cand[layer][axis]=value
                    choices.append(tuple(map(tuple,cand)))
                params=max(choices,key=lambda c:evaluate(c)[0])
            return params
        dims=tune(BASE,0,DIMS)
        counts=tune(BASE,1,COUNTS)
        both=tune(dims,1,COUNTS)
        configs=[BASE,dims,counts,max([dims,counts,both],key=lambda c:evaluate(c)[0])]
        pred,edge,calls,log=[],[],[],[]
        for key,config in zip(METHODS,configs):
            merit,inner_scores=evaluate(config)
            vals=s.layers(outer.predict(config),test,True)
            assert np.isfinite(vals).all() and np.allclose(vals.sum(1),1)
            pred.append(vals.argmax(1))
            fit=s.comm(inner_scores[:,None,:],slice(None))[:,0]
            held=s.comm(vals[:,None,:],test)[:,0]
            peaks=s.peaks(fit,tr)
            sel=train&f.known
            et,pt=np.zeros(3),np.zeros(3)
            for sl in (slice(0,1),slice(1,3)):
                et[sl]=f.threshold(f.target[sel,sl],fit[sel,sl],False)
                pt[sl]=f.threshold(f.present[tr,sl],peaks[:,sl],True)
            edge.append(held>=et)
            calls.append(np.stack([held[ids[test]==i].max(0) for i in te])>=pt)
            log.append(dict(seed=seed,fold=fold,method=key,inner_macro=merit,
                **{f'd{j+1}':p[0] for j,p in enumerate(config)},
                **{f'k{j+1}':p[1] for j,p in enumerate(config)},
                edge_a=et[0],edge_p=et[1],patient_a=pt[0],patient_p=pt[1]))
        print(seed,fold,configs[-1],flush=True)
        return seed,fold,te,np.stack(pred,1),np.stack(edge,1),np.stack(calls,1),log


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    jobs=[(seed,k,tr,te) for seed in s.SEEDS for k,(tr,te) in enumerate(
        KFold(5,shuffle=True,random_state=seed).split(f.cases),1)]
    results=Parallel(n_jobs=5)(delayed(run_fold)(*job) for job in jobs)
    metrics,log,cases,edges=[],[],[],[]
    for seed in s.SEEDS:
        p=np.full((len(ids),4),-1)
        e=np.zeros((len(ids),4,3),bool)
        c=np.zeros((105,4,3),bool)
        fold=np.zeros(105,int)
        for z,k,te,pr,ed,ca,rows in results:
            if z!=seed:continue
            m=np.isin(ids,te)
            assert not fold[te].any()
            fold[te]=k
            p[m],e[m],c[te]=pr,ed,ca
            log.extend(rows)
        assert fold.min()>0 and p.min()>=0
        for i,r in enumerate(f.rows):
            edges.append(dict(seed=seed,case=r['case'],edge=r['edge_id'],fold=fold[ids[i]],
                reference=s.NAMES[Y[i]] if valid[i] else 'excluded',
                **{key:s.NAMES[p[i,j]] for j,key in enumerate(METHODS)}))
        for j,key in enumerate(METHODS):
            def add(task,name,y,call):
                metrics.append(dict(seed=seed,method=key,task=task,label=name,**f.stats(y,call)))
            for i,name in enumerate(s.NAMES):
                add('seven',name,Y[valid]==i,p[valid,j]==i)
            for i,name in enumerate(f.NAMES):
                add('screen',name,f.target[f.known,i],e[f.known,j,i])
                add('patient',name,f.present[:,i],c[:,j,i])
                for n,case in enumerate(f.cases):
                    cases.append(dict(seed=seed,fold=fold[n],method=key,case=case,label=name,
                                      truth=int(f.present[n,i]),call=int(c[n,j,i])))
    for name,rows in [('metrics',metrics),('parameters',log),('patients',cases),('edges',edges)]:
        f.write_csv(OUT/(name+'.csv'),rows)
    old={(int(r['seed']),r['task'],r['label']):r for r in f.read(fs.OUT/'metrics.csv') if r['method']=='Layer'}
    for r in metrics:
        if r['method']=='Base':
            ref=old[r['seed'],r['task'],r['label']]
            assert all(r[k]==int(ref[k]) for k in ['tp','fp','fn','tn'])
    summary=[]
    for key in METHODS:
        for task,labels in [('seven',s.NAMES+['Macro']),('screen',f.NAMES),('patient',f.NAMES)]:
            for label in labels:
                row=dict(method=key,task=task,label=label)
                for col in ['precision','recall','specificity','f1','balanced']:
                    vals=[np.mean([r[col] for r in metrics if r['seed']==seed and r['method']==key
                        and r['task']==task and (label=='Macro' or label==r['label'])]) for seed in s.SEEDS]
                    row[col]=np.mean(vals)
                    row[col+'_sd']=np.std(vals,ddof=1)
                summary.append(row)
    f.write_csv(OUT/'summary.csv',summary)

if __name__=='__main__':main()
