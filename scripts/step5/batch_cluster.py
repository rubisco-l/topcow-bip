"""105 例逐例聚类和跨病例簇命名。用 python -m scripts.step5.batch_cluster 运行。"""
import argparse
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from ..step4 import saved_cases, vessel_graph, reference
from .cluster import ROOT, GROUPS, features, fit, match, evaluate, write_csv

OUT=ROOT/'results/step5/batch105'


def extract(case,mask,aff):
    # 匹配 Step 4 NIfTI 存盘的仿射精度。
    aff=aff.astype('f').astype(float)
    graph=vessel_graph(mask,aff)
    rows=features(graph,mask,aff)
    fitted=fit(rows)
    ref=reference(case,mask.shape,aff,ROOT/'annotations/TopCoW2024')
    labels=match(graph,ref)
    truth=np.array([r['truth'] for r in labels])
    stats=evaluate(fitted,truth)
    arrays=dict(y=truth,dominant=np.array([r['dominant'] for r in labels]))
    for k,(x,c) in fitted.items():
        arrays[k]=c
        arrays['x'+k]=x
    for j,r in enumerate(rows):
        r.update(labels[j])
        r.update({'cluster_'+k:int(arrays[k][j])+1 for k in GROUPS})
    write_csv(OUT/'cases'/f'{case}.csv',rows)
    write_csv(OUT/'cases'/f'{case}_metrics.csv',stats)
    np.savez_compressed(OUT/'cases'/f'{case}.npz',**arrays)
    return case


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--package',type=Path,default=ROOT.parent/'Step4个人任务')
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--resume',action='store_true',help='仅在输入和参数均未改变时复用结果')
    args=p.parse_args()
    (OUT/'cases').mkdir(parents=True,exist_ok=True)
    cases=list(saved_cases(args.package,['all']))
    assert len(cases)==105
    Parallel(n_jobs=args.jobs,verbose=5)(delayed(extract)(case,after,aff)
        for case,_,after,aff in cases if not (args.resume and (OUT/'cases'/f'{case}.npz').exists()))
    from .batch_summary import summarize
    summarize(OUT,[case for case,*_ in cases])


if __name__=='__main__':
    main()
