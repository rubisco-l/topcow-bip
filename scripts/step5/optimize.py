"""交通动脉候选筛选：约束、分型聚类和患者级交叉验证。"""
import argparse
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from ..step4 import saved_cases,vessel_graph
from .batch_summary import read
from .cluster import ROOT, GROUPS, write_csv

OUT=ROOT/'results/step5/optimized105'
BASE=sum([GROUPS[k] for k in 'ABCD'],[])


def extract(package,rows):
    """不依赖标注，以每例中心线的中位位置近似中线，保留左右对称性。"""
    table={(r['case'],int(r['edge_id'])):r for r in rows}
    for case,_,mask,aff in saved_cases(package,['all']):
        g=vessel_graph(mask,aff.astype('f').astype(float))
        center=np.median(np.vstack([e['mm'] for _,_,e in g.edges(data=True)]),axis=0)
        for u,v,e in g.edges(data=True):
            r=table[case,e['id']]
            assert abs(e['length_mm']-float(r['length_mm']))<.0001
            p=e['mm']-center
            delta=abs(p[0]-p[-1])
            radius=e['radius_mm']
            # 两端分别计算相邻最粗血管与本段的半径比。
            ratios=[]
            for node in (u,v):
                adjacent=[t['radius_mm'].mean() for _,_,t in g.edges(node,data=True) if t['id']!=e['id']]
                ratios.append(max(adjacent,default=0)/radius.mean())
            r.update(lateral=abs(p[:,0].mean()),midline=min(abs(p[0,0]),abs(p[-1,0])),
                     crosses=int(p[0,0]*p[-1,0]<0),span_lr=delta[0],span_ap=delta[1],span_si=delta[2],
                     bottleneck=2*np.percentile(radius,20),thin_ratio=np.percentile(radius,20)/radius.max(),
                     min_neighbor=min(ratios),max_neighbor=max(ratios),
                     border=int(g.nodes[u]['border'] or g.nodes[v]['border']))
    write_csv(OUT/'geometry.csv',[{k:r[k] for k in ['case','edge_id']+BASE+EXTRA} for r in rows])


EXTRA='lateral midline crosses span_lr span_ap span_si bottleneck thin_ratio min_neighbor max_neighbor border'.split()


def scores(y,p):
    tp=int(sum((y==2)&p))
    fp=int(sum((y>=0)&(y!=2)&p))
    fn=int(sum((y==2)&~p))
    return dict(tp=tp,fp=fp,fn=fn,unknown=int(sum((y<0)&p)),precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn))


def predict(x,y,ids,seed):
    """每折仅由训练病例估计标准化参数和聚类中心。簇交通段占比至少 20% 才提名。"""
    cases=np.unique(ids)
    out=np.zeros(len(ids))
    for tr,te in KFold(5,shuffle=True,random_state=seed).split(cases):
        train=np.isin(ids,cases[tr])
        test=np.isin(ids,cases[te])
        scale=make_pipeline(SimpleImputer(strategy='median'),StandardScaler())
        a=scale.fit_transform(x[train])
        model=KMeans(n_clusters=24,random_state=seed,n_init=10).fit(a)
        labels=model.labels_
        known=np.bincount(labels[y[train]>=0],minlength=24)
        hits=np.bincount(labels[y[train]==2],minlength=24)
        rate=hits/known.clip(1)
        out[test]=rate[model.predict(scale.transform(x[test]))]
    return out


def three(x,y,ids):
    """复用原逐例三簇及留一命名协议，只替换特征。"""
    means,labels,clusters={},{},{}
    for case in np.unique(ids):
        sel=ids==case
        a=make_pipeline(SimpleImputer(strategy='median',keep_empty_features=True),StandardScaler()).fit_transform(x[sel])
        model=KMeans(n_clusters=3,n_init=50,random_state=42).fit(a)
        labels[case]=model.labels_
        clusters[case]=model.cluster_centers_
        means[case]=np.stack([a[y[sel]==k].mean(0) if (y[sel]==k).any() else np.full(a.shape[1],np.nan) for k in range(3)])
    out=np.zeros(len(ids),bool)
    for case in labels:
        avg=np.nanmean([m for c,m in means.items() if c!=case],axis=0)
        _,assignment=linear_sum_assignment(cdist(clusters[case],avg,'sqeuclidean'))
        out[ids==case]=assignment[labels[case]]==2
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--package',type=Path,default=ROOT.parent/'Step4个人任务')
    parser.add_argument('--cached',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    rows=read(ROOT/'results/step5/batch105/edges.csv')
    if args.cached:
        for a,b in zip(rows,read(OUT/'geometry.csv'),strict=True):
            assert (a['case'],a['edge_id'])==(b['case'],b['edge_id'])
            a.update(b)
    else:
        extract(args.package,rows)
    y=np.array([int(r['truth']) for r in rows])
    ids=np.array([r['case'] for r in rows])
    assert len(np.unique(ids))==105
    def col(k):return np.array([float(r[k]) for r in rows])
    base=col('loo_D')==2
    internal=(col('degree_min')>=3)&(col('border')==0)
    gate=internal & (col('diameter_ratio')<1)
    fixed=dict(original=base,internal=base&internal,narrow=base&gate,rule_only=gate)
    t=three(np.stack([col(k) for k in BASE+EXTRA],axis=1),y,ids)
    fixed.update(three_extra=t,three_gate=t&internal)
    report=[]
    detail=[]
    for seed in (42,7,19,73,101):
        methods=fixed.copy()
        for tag,features in [('base',BASE),('extra',BASE+EXTRA)]:
            x=np.stack([col(k) for k in features],axis=1)
            prob=predict(x,y,ids,seed)
            methods[tag]=prob>=.2
            methods[tag+'_gate']=methods[tag]&internal
            if seed==42:
                for r,p in zip(rows,prob):r[tag+'_rate']=p
        for method,p in methods.items():
            rec=dict(seed=seed,method=method,**scores(y,p))
            for name in ('Acom','L-Pcom','R-Pcom'):
                subset=(y==2)&np.array([r['dominant']==name for r in rows])
                rec[name]=int(sum(subset&p))
            report.append(rec)
            if seed==42:
                for row,flag in zip(rows,p):row['pick_'+method]=int(flag)
                for case in np.unique(ids):
                    sel=ids==case
                    detail.append(dict(case=case,method=method,**scores(y[sel],p[sel])))
        print('Completed',seed,flush=True)
    write_csv(OUT/'runs.csv',report)
    write_csv(OUT/'cases.csv',detail)
    write_csv(OUT/'edges.csv',rows)
    summary=[]
    for method in methods:
        rr=[r for r in report if r['method']==method]
        vals=[r['f1'] for r in rr]
        d=[r for r in detail if r['method']==method]
        summary.append(dict(**rr[0],mean_f1=np.mean(vals),low=min(vals),high=max(vals),
                     alerts=sum(r['tp']+r['fn']==0 and r['fp']>0 for r in d),
                     missed_cases=sum(r['fn']>0 and not r['tp'] for r in d)))
    write_csv(OUT/'summary.csv',summary)
    rates=np.array([float(r['extra_rate']) for r in rows])
    write_csv(OUT/'thresholds.csv',[dict(threshold=t,**scores(y,rates>=t))
        for t in (.05,.1,.15,.2,.25,.3,.4,.5)])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
