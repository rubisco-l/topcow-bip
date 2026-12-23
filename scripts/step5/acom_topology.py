"""Acom 局部重分段与解剖拓扑消融。保留 Step 4 原图，用连续点区间表示子段。"""
import numpy as np
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits
from ..step4 import ROOT, saved_cases, reference, vessel_graph
from . import fuzzy as f

OUT=ROOT/'results/step5/acom_topology'
METHODS=['Hybrid','Split','Topology','Both']
SEEDS=[42,7,19,73,101]


def branch(g,node,e,sign):
    # 相邻分支有无朝预期半球外展的走向，取前 8 mm。
    support=0.
    for _,_,b in g.edges(node,data=True):
        if b['id']==e['id']:
            continue
        p=b['mm']
        if np.linalg.norm(p[-1]-g.nodes[node]['mm'])<np.linalg.norm(p[0]-g.nodes[node]['mm']):
            p=p[::-1]
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        support=max(support,np.max(sign*(p[s<=8,0]-p[0,0])))
    return min(1.,support/3)


def prior(g,u,v,e,p,cut=False):
    d=p[-1]-p[0]
    sign=np.sign(d[0])
    left=branch(g,u,e,-sign)
    right=.45 if cut else branch(g,v,e,sign)
    vertical=abs(d[2])/max(.01,np.linalg.norm(d))
    return (.42+.58*np.sqrt(left*right))*(1-.85*f.ramp(vertical,.62,.9))


def split(g,u,v,e,r,center):
    # 从分叉点沿长段搜索横向走行转为非横向的位置。仅保留最强的一个连接候选。
    best=(0.,0,0,1.)
    if abs(float(r['x']))>.2 or float(r['y'])<.02 or e['length_mm']<7:
        return best
    for rev,a,b in [(False,u,v),(True,v,u)]:
        if g.degree(a)<3:
            continue
        p=e['mm'][::-1] if rev else e['mm']
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        for k in np.flatnonzero((s>=2)&(s<=8)&(s[-1]-s>=3)):
            d=p[k]-p[0]
            h=p[np.searchsorted(s,s[k]+2.5)]-p[k]
            lateral=abs(d[0])/s[k]
            if lateral<.5 or abs(h[0])>1.15 or abs(d[0])<1.6:
                continue
            turn=1-np.dot(d,h)/max(.01,np.linalg.norm(d)*np.linalg.norm(h))
            if turn<.32:
                continue
            mid=abs((p[k,0]+p[0,0])/2-center[0])
            score=.52*lateral*(1-f.ramp(mid,3,10))*f.ramp(float(r['y']),.02,.16)*(.6+.4*min(turn,1))
            if score>best[0]:
                start,end=(len(p)-1-k,len(p)) if rev else (0,k+1)
                best=(score,start,end,prior(g,a,b,e,p[:k+1],True))
    return best


def extract():
    parts=[]
    for case,_,mask,aff in saved_cases(ROOT.parent/'Step4个人任务',['all']):
        aff=aff.astype('f').astype(float)
        g=vessel_graph(mask,aff)
        center=np.median(np.vstack([e['mm'] for _,_,e in g.edges(data=True)]),axis=0)
        gt=reference(case,mask.shape,aff,ROOT/'annotations/TopCoW2024')
        for u,v,e in g.edges(data=True):
            r=f.rows[len(parts)]
            assert case==r['case'] and e['id']==int(r['edge_id']) and abs(e['length_mm']-float(r['length_mm']))<.0001
            score,i,j,sub=split(g,u,v,e,r,center)
            factor=prior(g,u,v,e,e['mm'])
            # 仅事后评价使用真实标签。按原图边内采样点计数，含背景。
            t=gt[tuple(e['vox'].T)]==10
            parts.append(dict(case=case,edge=e['id'],factor=factor,split_score=score,start=i,stop=j,
                              sub_factor=sub,n=len(t),hits=int(t.sum()),sub_hits=int(t[i:j].sum())))
    assert len(parts)==len(f.rows)
    return parts


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parts=extract()
    f.write_csv(OUT/'segments.csv',parts)
    def col(k):
        return np.array([r[k] for r in parts])
    factor,sub,weight=map(col,['factor','split_score','sub_factor'])
    hits,n=col('hits'),col('n')
    def predict(tr,te,seed):
        train,test=np.isin(f.ids,tr),np.isin(f.ids,te)
        _,soft=f.fit_clusters(f.XA,train,test,f.target[:,0],seed)
        raw=np.sqrt(soft*f.RULE[test,0])
        topo=raw*factor[test]
        return test,np.column_stack([raw,np.maximum(raw,sub[test]),topo,np.maximum(topo,sub[test]*weight[test])])
    metrics,details=[],[]
    for seed in SEEDS:
        scores=np.zeros((len(parts),4))
        picks=np.zeros_like(scores,dtype=bool)
        calls=np.zeros((105,4),bool)
        for fold,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=seed).split(f.cases),1):
            inner=np.zeros_like(scores)
            for a,b in KFold(3,shuffle=True,random_state=seed).split(tr):
                idx,inner_scores=predict(tr[a],tr[b],seed)
                inner[idx]=inner_scores
            sel=np.isin(f.ids,tr)&f.known
            peaks=np.stack([inner[f.ids==i].max(0) for i in tr])
            idx,outer=predict(tr,te,seed)
            scores[idx]=outer
            for j,key in enumerate(METHODS):
                et=f.threshold(f.target[sel,0],inner[sel,j],False)
                pt=f.threshold(f.present[tr,0],peaks[:,j],True)
                picks[idx,j]=scores[idx,j]>=et
                for i in te:
                    ids=np.flatnonzero(f.ids==i)
                    z=ids[scores[ids,j].argmax()]
                    calls[i,j]=scores[z,j]>=pt
                    details.append(dict(seed=seed,fold=fold,case=f.cases[i],method=key,official=int(f.present[i,0]),
                        call=int(calls[i,j]),peak=scores[z,j],edge=parts[z]['edge'],patient_threshold=pt,edge_threshold=et))
        for j,key in enumerate(METHODS):
            for level,y,p in [('patient',f.present[:,0],calls[:,j]),('edge',f.target[f.known,0],picks[f.known,j])]:
                result=f.stats(y,p)
                if j==0:
                    old,=[r for r in f.read(f.OUT/'metrics.csv') if r['seed']==str(seed) and r['method']=='Hybrid'
                          and r['artery']=='Acom' and r['level']==level]
                    assert all(int(old[k])==result[k] for k in ['tp','fp','fn','tn'])
                metrics.append(dict(seed=seed,method=key,level=level,**result))
            use=(scores[:,j]>scores[:,j-j%2])&picks[:,j]
            tp=np.where(use,col('sub_hits'),hits)[picks[:,j]].sum()
            total=np.where(use,col('stop')-col('start'),n)[picks[:,j]].sum()
            metrics.append(dict(seed=seed,method=key,level='point',tp=tp,fp=total-tp,fn=hits.sum()-tp,
                tn=n.sum()-hits.sum()-total+tp,precision=tp/max(total,1),recall=tp/hits.sum(),
                specificity=1-(total-tp)/(n.sum()-hits.sum()),f1=2*tp/(total+hits.sum()),
                balanced=.5*(tp/hits.sum()+1-(total-tp)/(n.sum()-hits.sum()))))
            if seed==42:
                f.write_csv(OUT/(key+'.csv'),[dict(case=r['case'],edge=r['edge'],score=scores[i,j],
                    pick=int(picks[i,j]),use_sub=int(use[i])) for i,r in enumerate(parts)])
        print(seed,flush=True)
    f.write_csv(OUT/'metrics.csv',metrics)
    f.write_csv(OUT/'patients.csv',details)
    summary=[]
    for level in ['patient','edge','point']:
        for key in METHODS:
            group=[r for r in metrics if r['level']==level and r['method']==key]
            row=dict(level=level,method=key)
            for name in ['precision','recall','specificity','f1','balanced']:
                vals=[r[name] for r in group]
                row[name]=np.mean(vals)
                row[name+'_sd']=np.std(vals,ddof=1)
            summary.append(row)
    f.write_csv(OUT/'summary.csv',summary)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
