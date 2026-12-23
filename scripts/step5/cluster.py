"""Step 4 多重图的无监督三分类。拟合完所有特征组后才加载官方标注。"""
import argparse
import json
import networkx as nx
import nibabel as nib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (silhouette_score, adjusted_rand_score,
                             normalized_mutual_info_score, confusion_matrix, f1_score)
from ..step4 import reference, vessel_graph
from .step5_features import ROOT, NAMES, write_csv
from .step5_sections import frames, cut, describe

GROUPS = {
    'A': ['length_mm','diameter_mm','diameter_sd','tortuosity'],
    'B': ['x','y','z','distance'],
    'C': ['axis_x','axis_y','axis_z'],
    'D': ['degree_min','degree_max','cycle','diameter_ratio'],
    'E': ['circularity','eccentricity']
}
CLASSES = ['供血主干','主要脑动脉','交通动脉']
LABEL = {k:0 if k in (1,4,6) else 2 if k in (8,9,10) else 1 for k in NAMES}


def features(g,mask,aff):
    """仅使用预测图。方向取绝对值，两端度数排序，消除无向边的方向歧义。"""
    inv = np.linalg.inv(aff)
    center = nib.affines.apply_affine(aff,(np.array(mask.shape)-1)/2)
    extent = abs(aff[:3,:3]) @ np.array(mask.shape)
    bridges = {frozenset(edge) for edge in nx.bridges(g)}
    rows=[]
    for u,v,e in g.edges(data=True):
        xyz=e['mm']
        d=2*e['radius_mm']
        chord=np.linalg.norm(xyz[0]-xyz[-1])
        axis=abs(np.linalg.svd(xyz-xyz.mean(0),full_matrices=False)[2][0])
        x,y,z=(xyz.mean(0)-center)/extent
        nearby={other['id']:other['radius_mm'].mean()*2
                for node in (u,v) for _,_,other in g.edges(node,data=True)
                if other['id']!=e['id']}
        shapes=[]
        if e['length_mm']>3:
            for j,(_,end,axes) in enumerate(frames(xyz)):
                if end<1.5 or not np.isfinite(axes).all():
                    continue
                q,_=cut(mask,inv,xyz[j],axes)
                if q is not None:
                    feat,*_=describe(q)
                    shapes.append([feat['circularity'],feat['eccentricity']])
        circ,ecc=np.mean(shapes,axis=0) if shapes else [np.nan,np.nan]
        rows.append(dict(edge_id=e['id'],source=u,target=v,points=len(d),
            length_mm=e['length_mm'],diameter_mm=d.mean(),diameter_sd=d.std(),
            tortuosity=e['length_mm']/chord if chord>1e-6 else np.nan,
            x=x,y=y,z=z,distance=np.linalg.norm([x,y,z]),
            axis_x=axis[0],axis_y=axis[1],axis_z=axis[2],
            degree_min=min(g.degree[u],g.degree[v]),degree_max=max(g.degree[u],g.degree[v]),
            cycle=int(frozenset((u,v)) not in bridges),
            diameter_ratio=d.mean()/np.mean(list(nearby.values())) if nearby else np.nan,
            sections=len(shapes),circularity=circ,eccentricity=ecc))
    return rows


def fit(rows):
    results={}
    keys=[]
    for group,extra in GROUPS.items():
        keys+=extra
        x=np.array([[r[k] for k in keys] for r in rows],float)
        x=SimpleImputer(strategy='median',keep_empty_features=True).fit_transform(x)
        x=StandardScaler().fit_transform(x)
        model=KMeans(n_clusters=3,n_init=50,random_state=42).fit(x)
        results[group]=(x,model.labels_)
    return results


def match(g,ref):
    """参考覆盖率按全部点计算，纯度按有参考标签的点计算。"""
    rows=[]
    for _,_,e in g.edges(data=True):
        ids=ref[tuple(e['vox'].T)].astype(int)
        labels=ids[ids>0]
        counts=np.bincount(labels,minlength=16)
        coarse=np.bincount([LABEL[k] for k in labels],minlength=3)
        winner=int(coarse.argmax()) if coarse.max() and (coarse==coarse.max()).sum()==1 else -1
        rows.append(dict(edge_id=e['id'],dominant=NAMES.get(counts.argmax(),'background'),
            coverage=len(labels)/len(ids),purity=counts.max()/max(len(labels),1),
            coarse_purity=coarse.max()/max(len(labels),1),truth=winner,
            reference=CLASSES[winner] if winner>=0 else '未定',
            composition=' / '.join(f'{NAMES.get(i,"BG")} {n}' for i,n in enumerate(np.bincount(ids)) if n)))
    return rows


def evaluate(results,truth):
    valid=truth>=0
    metrics=[]
    for group,(x,pred) in results.items():
        y,c=truth[valid],pred[valid]
        matrix=confusion_matrix(y,c,labels=[0,1,2])
        a,b=linear_sum_assignment(-matrix)
        lookup=np.empty(3,int)
        lookup[b]=a
        metrics.append(dict(group=group,n=len(y),features=x.shape[1],
            silhouette=silhouette_score(x,pred),ARI=adjusted_rand_score(y,c),
            NMI=normalized_mutual_info_score(y,c),
            mapped_macro_f1=f1_score(y,lookup[c],average='macro',labels=[0,1,2],zero_division=0),
            mapping=' / '.join(CLASSES[k] for k in lookup),counts=json.dumps(matrix.tolist())))
    return metrics


def main(case):
    from .cluster_plot import render
    src=ROOT/'results/step4'/case/'after'
    image=nib.load(src/'mask.nii.gz')
    mask=np.asarray(image.dataobj)>0
    g=vessel_graph(mask,image.affine)
    rows=features(g,mask,image.affine)
    results=fit(rows)
    ref=reference(case,mask.shape,image.affine,ROOT/'annotations/TopCoW2024')
    labels=match(g,ref)
    truth=np.array([r['truth'] for r in labels])
    metrics=evaluate(results,truth)
    out=ROOT/'results/step5'/case/'clustering'
    out.mkdir(parents=True,exist_ok=True)
    for j,r in enumerate(labels):
        assert r['edge_id']==rows[j]['edge_id']==j
        r.update({'cluster_'+k:int(v[1][j])+1 for k,v in results.items()})
    write_csv(out/'features.csv',rows)
    write_csv(out/'labels.csv',labels)
    write_csv(out/'metrics.csv',metrics)
    render(out,case,g,rows,labels,results,truth,CLASSES)
    print(out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=int,default=28)
    main(f'{parser.parse_args().case:03d}')
