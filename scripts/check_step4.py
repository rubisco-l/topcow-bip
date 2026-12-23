"""从仓库根目录运行，检查 001/028 导出以及组员提供的全部掩膜。"""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
from step4 import ROOT, saved_cases, reference, vessel_graph

package = Path(sys.argv[1])
out = ROOT/'results/step4'


def table(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def check(folder):
    image=nib.load(folder/'mask.nii.gz')
    mask=np.asarray(image.dataobj)>0
    graph=vessel_graph(mask,image.affine)
    edges=table(folder/'edges.csv')
    points=table(folder/'points.csv')
    assert len(edges)==graph.number_of_edges()
    assert len(table(folder/'nodes.csv'))==len(graph)
    for u,v,e in graph.edges(data=True):
        key=e['id']
        row=edges[key]
        assert (u,v)==(int(row['source']),int(row['target']))
        assert np.allclose(json.loads(row['path_mm']),e['mm'],atol=.0001)
        pts=[r for r in points if int(r['edge_id'])==key]
        vox=np.array([[int(r[k]) for k in 'ijk'] for r in pts])
        assert np.array_equal(vox,e['vox']) and mask[tuple(vox.T)].all()
        assert np.allclose(nib.affines.apply_affine(image.affine,vox),e['mm'])
        assert np.allclose([float(r['radius_mm']) for r in pts],e['radius_mm'])
        assert any(np.array_equal(vox[0],p) for p in graph.nodes[u]['vox'])
        assert any(np.array_equal(vox[-1],p) for p in graph.nodes[v]['vox'])
    print(folder.parent.name,folder.name,len(edges),len(points))


for name in ['reference','predicted']:
    check(out/'001'/name)
for name in ['before','after','reference']:
    check(out/'028'/name)
    if name!='reference':
        for file in ['mask.nii.gz','skeleton.nii.gz']:
            a,b=[nib.load(p/'028'/name/file) for p in (out,package/'results')]
            assert np.allclose(a.affine,b.affine) and np.array_equal(a.dataobj,b.dataobj)
cases=set()
for case,before,after,affine in saved_cases(package,['all']):
    ref=reference(case,before.shape,affine,ROOT/'annotations/TopCoW2024')
    assert before.shape==after.shape==ref.shape and before.any() and after.any()
    cases.add(case)
assert len(cases)==105 and '001' not in cases
print('Verified',len(cases),'paired masks and ROI grids')
