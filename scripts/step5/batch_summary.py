"""按患者留一，用其余病例的类中心为当前病例的三个簇一一命名。"""
import csv
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score
from .cluster import GROUPS, write_csv


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def ratio(a,b):
    return a/b if b else np.nan


def summarize(out,cases):
    data={}
    combined=[]
    metrics={}
    for case in cases:
        with np.load(out/'cases'/f'{case}.npz') as a:
            data[case]=dict(a)
        metrics[case]={r['group']:r for r in read(out/'cases'/f'{case}_metrics.csv')}
        combined.extend(dict(case=case,**r) for r in read(out/'cases'/f'{case}.csv'))
    detail=[]
    summary=[]
    sub=[]
    for group in GROUPS:
        # 各病例先计算类中心，再对病例等权平均。参考标签不参与本病例分簇和命名。
        centers={}
        for case,d in data.items():
            x=d['x'+group]
            centers[case]=np.array([x[d['y']==k].mean(0) if (d['y']==k).any()
                                    else np.full(x.shape[1],np.nan) for k in range(3)])
        records=[]
        for case,d in data.items():
            proto=np.nanmean([v for key,v in centers.items() if key!=case],axis=0)
            c=d[group]
            x=d['x'+group]
            clusters=np.array([x[c==k].mean(0) for k in range(3)])
            _,assign=linear_sum_assignment(cdist(clusters,proto,'sqeuclidean'))
            pred=assign[c]
            y=d['y']
            valid=y>=0
            pos=y==2
            tp=int(((pred==2)&pos).sum())
            fp=int(((pred==2)&valid&~pos).sum())
            n=int(pos.sum())
            stats=metrics[case][group]
            r=dict(case=case,group=group,edges=len(y),known=int(valid.sum()),positive=n,
                   tp=tp,fp=fp,fn=n-tp,unknown_candidates=int(((pred==2)&~valid).sum()),
                   precision=ratio(tp,tp+fp),recall=ratio(tp,n),f1=ratio(2*tp,n+tp+fp),
                   same_cluster=int(len(set(c[pos]))==1) if n>=2 else None,
                   macro_f1=f1_score(y[valid],pred[valid],labels=[0,1,2],average='macro',zero_division=0),
                   **{k:float(stats[k]) for k in ('ARI','NMI','silhouette','mapped_macro_f1')})
            for label in ('Acom','L-Pcom','R-Pcom'):
                sel=pos&(d['dominant']==label)
                r[label+'_n']=int(sel.sum())
                r[label+'_tp']=int((sel&(pred==2)).sum())
            d['pred'+group]=pred
            records.append(r)
        detail.extend(records)
        def col(key):return np.array([r[key] for r in records],float)
        def total(key):return int(col(key).sum())
        tp,fp,fn=map(total,('tp','fp','fn'))
        n=col('positive')
        f=col('f1')[n>0]
        ari=col('ARI')
        a=dict(group=group,ARI=ari.mean(),ARI_sd=ari.std(),NMI=col('NMI').mean(),
            silhouette=col('silhouette').mean(),same_case_macro=col('mapped_macro_f1').mean(),
            loo_macro=col('macro_f1').mean(),tp=tp,fp=fp,fn=fn,
            precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn),
            f1_q25=np.percentile(f,25),f1_median=np.median(f),f1_q75=np.percentile(f,75),
            f1_zero=int((f==0).sum()),all_recalled=int(((n>0)&(col('fn')==0)).sum()),
            together=int(np.nansum(col('same_cluster'))),multi=int((n>=2).sum()),
            no_positive=int((n==0).sum()),false_alerts=int(((n==0)&(col('fp')>0)).sum()),
            unknown_candidates=total('unknown_candidates'))
        summary.append(a)
        for label in ('Acom','L-Pcom','R-Pcom'):
            hits=total(label+'_tp')
            count=total(label+'_n')
            sub.append(dict(group=group,vessel=label,hits=hits,edges=count,recall=ratio(hits,count)))
    for r in combined:
        d=data[r['case']]
        for k in GROUPS:
            r['loo_'+k]=int(d['pred'+k][int(r['edge_id'])])
    for name,rows in [('edges',combined),('cases',detail),('summary',summary),('communicating',sub)]:
        write_csv(out/(name+'.csv'),rows)
    print(len(combined),'edges',sum(int(r['truth'])<0 for r in combined),'unknown')
