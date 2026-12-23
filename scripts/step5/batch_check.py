"""核对 028、官方连接覆盖率和重复初始化稳定性。"""
import re
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from .batch_cluster import OUT,ROOT,write_csv
from .batch_summary import read

def main():
    edges=read(OUT/'edges.csv')
    cases=sorted(set(r['case'] for r in edges))
    assert len(cases)==105 and len({(r['case'],r['edge_id']) for r in edges})==len(edges)
    assert read(OUT/'cases/028_metrics.csv')==read(ROOT/'results/step5/028/clustering/metrics.csv')
    status=[]
    stability=[]
    for case in cases:
        file=ROOT/'annotations/TopCoW2024/antpos_edges_labelsTr'/f'topcow_mr_{case}.yml'
        annotation=dict(re.findall(r'([\w-]+):\s*([01])',file.read_text()))
        for artery in ['Acom','L-Pcom','R-Pcom']:
            matched=[r for r in edges if r['case']==case and r['truth']=='2' and r['dominant']==artery]
            status.append(dict(case=case,vessel=artery,official=int(annotation[artery]),edges=len(matched),
                               candidate_D=sum(r['loo_D']=='2' for r in matched)))
        with np.load(OUT/'cases'/f'{case}.npz') as d:
            for k in 'ABCDE':
                scores=[adjusted_rand_score(d[k],KMeans(n_clusters=3,n_init=50,random_state=seed).fit_predict(d['x'+k]))
                        for seed in [7,19,73]]
                stability.append(dict(case=case,group=k,mean_ARI=np.mean(scores),min_ARI=min(scores),identical=int(min(scores)==1)))
    write_csv(OUT/'presence.csv',status)
    write_csv(OUT/'seeds.csv',stability)
    for k in 'ABCDE':
        s=[r for r in stability if r['group']==k]
        print(k,np.mean([r['mean_ARI'] for r in s]),sum(r['identical'] for r in s))
    for a in ['Acom','L-Pcom','R-Pcom']:
        s=[r for r in status if r['vessel']==a and r['official']]
        print(a,len(s),sum(r['edges']>0 for r in s),sum(r['candidate_D']>0 for r in s))
if __name__=='__main__':
    main()
