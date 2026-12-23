"""沿用上轮相同患者折的参数，扩展簇数、独立筛选 Acom/Pcom。"""
import numpy as np
from sklearn.model_selection import KFold
from joblib import Parallel,delayed
from threadpoolctl import threadpool_limits
from . import tune_layers as prev
from .tune_layers import fs, f, s, ids, valid, Y, cluster, DIMS, COUNTS

OUT=fs.OUT.parent/'expand105'
METHODS=['Base','Wide','Split','Combined']
EXTRA=[28,35,42]
LEVELS=prev.LEVELS+[(5,6),(6,7)]
START={(int(r['seed']),int(r['fold'])):r for r in f.read(prev.OUT/'parameters.csv') if r['method']=='Both'}


class Partition(prev.Partition):
    def __init__(self,tr,te,seed):
        super().__init__(tr,te,seed)
        u=self.a[valid[self.train]]
        y=Y[self.train&valid]
        for label in (5,6):
            self.rank.append(np.argsort(-fs.fisher(u,(y==label).astype(int))))

    def predict(self,params):
        parts=[]
        branches=[0,1,2] if len(params)==3 else [0,1,3,4]
        for layer,(d,k) in zip(branches,params):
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
        def tune(params,axis,grid,levels):
            # 逐层坐标搜索，遇到并列保留原配置。
            for layer in levels:
                choices=[params]
                for value in grid:
                    cand=[list(pair) for pair in params]
                    cand[layer][axis]=value
                    choices.append(tuple(map(tuple,cand)))
                params=max(choices,key=lambda c:evaluate(c)[0])
            return params

        row=START[seed,fold]
        base=tuple((int(row['d'+str(i)]),int(row['k'+str(i)])) for i in (1,2,3))
        assert abs(evaluate(base)[0]-float(row['inner_macro']))<1e-5
        wide=tune(base,1,EXTRA,range(3))
        # 独立分支在 7 簇条件下各自筛选维数，再逐支搜索簇数。
        split=base[:2]+((base[2][0],7),)*2
        split=tune(split,0,DIMS,(2,3))
        split=tune(split,1,COUNTS,(2,3))
        both=wide[:2]+split[2:]
        both=tune(both,1,COUNTS+EXTRA,(2,3))
        configs=[base,wide,split,both]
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
                **{f'd{j+1}':p[0] for j,p in enumerate(config if len(config)==4 else config+config[-1:])},
                **{f'k{j+1}':p[1] for j,p in enumerate(config if len(config)==4 else config+config[-1:])},
                edge_a=et[0],edge_p=et[1],patient_a=pt[0],patient_p=pt[1]))
        print(seed,fold,configs[-1],flush=True)
        return seed,fold,te,np.stack(pred,1),np.stack(edge,1),np.stack(calls,1),log


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    jobs=[(seed,k,tr,te) for seed in s.SEEDS for k,(tr,te) in enumerate(
        KFold(5,shuffle=True,random_state=seed).split(f.cases),1)]
    results=Parallel(n_jobs=6)(delayed(run_fold)(*job) for job in jobs)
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
    old={(int(r['seed']),r['task'],r['label']):r for r in f.read(prev.OUT/'metrics.csv') if r['method']=='Both'}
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
