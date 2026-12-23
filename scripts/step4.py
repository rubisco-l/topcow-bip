"""导出任务四已保存结果，或从任意三维二值 NIfTI 重建表面和骨架图。"""
from pathlib import Path
import argparse,base64,csv,json,zlib
import networkx as nx
import nibabel as nib
import numpy as np
from scipy import ndimage as nd
from skimage.measure import marching_cubes
from skimage.morphology import skeletonize

ROOT=Path(__file__).resolve().parents[1]
CONNECTIVITY=np.ones((3,3,3),bool)

def vessel_graph(mask, affine):
    """沿用组员王弘晰 export.py 的 Lee 骨架与多重图，节点簇保留原始体素。"""
    mask=np.asarray(mask)>0
    sk = skeletonize(mask, method="lee")
    degree = nd.convolve(sk.astype("u1"), CONNECTIVITY.astype("u1"), mode="constant") - sk
    clusters,n = nd.label(sk & (degree>=3), CONNECTIVITY)
    points = set(map(tuple, np.argwhere(sk)))
    offsets = np.argwhere(CONNECTIVITY)-1
    offsets = offsets[np.any(offsets!=0, axis=1)]
    neighbors = {p: sorted(points.intersection(map(tuple, offsets+p))) for p in points}
    graph = nx.MultiGraph()
    owner = {}
    graph.graph["skeleton"] = sk
    spacing = nib.affines.voxel_sizes(affine)
    radius = nd.distance_transform_edt(np.pad(mask,1), sampling=spacing)[1:-1,1:-1,1:-1]
    def add_node(group,kind):
        idx = len(graph)
        xyz = np.array(group)
        graph.add_node(idx, kind=kind, vox=xyz, mm=nib.affines.apply_affine(affine,xyz.mean(0)),
                       border=bool(np.any((xyz==0)|(xyz==np.array(mask.shape)-1))))
        for p in group:
            owner[p] = idx
    for i in range(1,n+1):
        add_node(list(map(tuple,np.argwhere(clusters==i))),"junction")
    for p in sorted(points):
        if degree[p]<=1:
            add_node([p],"end" if degree[p] else "isolated")
    # 封闭曲线可能完全没有端点，选一个锚点保留自环。
    components,k = nd.label(sk,CONNECTIVITY)
    for i in range(1,k+1):
        if not any(components[p]==i for p in owner):
            add_node([min(p for p in points if components[p]==i)],"loop")
    seen = set()
    for p,node in owner.items():
        for q in neighbors[p]:
            if owner.get(q)==node or (p,q) in seen:
                continue
            path = [p,q]
            while path[-1] not in owner:
                assert len(path)<=len(points)+1
                prev,cur = path[-2:]
                path.append(next(r for r in neighbors[cur] if r!=prev))
            for u,w in zip(path,path[1:]):
                seen.update([(u,w),(w,u)])
            line = nib.affines.apply_affine(affine,np.asarray(path))
            graph.add_edge(node,owner[path[-1]],vox=np.array(path),mm=line,
                           radius_mm=np.array([radius[r] for r in path]),
                           length_mm=np.linalg.norm(np.diff(line,axis=0),axis=1).sum())
    assert all((p,q) in seen or (p in owner and owner[p]==owner.get(q))
               for p in points for q in neighbors[p])
    assert nx.number_connected_components(graph)==k
    # NetworkX 无向边迭代方向可能与追踪方向不同，三组逐点数据同步翻转。
    for i,(u,v,key,e) in enumerate(graph.edges(keys=True,data=True)):
        if owner[tuple(e['vox'][0])] != u:
            for field in ('vox','mm','radius_mm'):
                e[field]=e[field][::-1]
        e['id']=i
    return graph

def surface(mask, affine):
    verts,faces,_,_ = marching_cubes(np.pad(mask.astype("f"),1),0.5)
    return nib.affines.apply_affine(affine,verts-1), faces



def write_csv(file,header,rows):
    with file.open('w',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp)
        w.writerow(header)
        w.writerows(rows)

def reconstruct(mask,affine,folder):
    """输入 ROI 二值数组和其自身的 affine，坐标单位 mm。"""
    mask=np.asarray(mask)>0
    if mask.ndim!=3 or not mask.any():
        raise ValueError('需要非空的三维血管掩膜')
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    g=vessel_graph(mask,affine)
    for name,data in [('mask',mask),('skeleton',g.graph['skeleton'])]:
        image=nib.Nifti1Image(data.astype('u1'),affine)
        image.header.set_xyzt_units('mm')
        nib.save(image,folder/(name+'.nii.gz'))
    write_csv(folder/'nodes.csv',['id','kind','x_mm','y_mm','z_mm','border'],
              ((i,d['kind'],*d['mm'],int(d['border'])) for i,d in g.nodes(data=True)))
    rows=[]
    for i,(u,v,e) in enumerate(g.edges(data=True)):
        xyz=e['mm']
        rows.append((i,u,v,e['length_mm'],e['radius_mm'].mean(),json.dumps(xyz.round(5).tolist())))
    write_csv(folder/'edges.csv',['id','source','target','length_mm','mean_radius_mm','path_mm'],rows)
    vertices,faces=surface(mask,affine)
    with (folder/'surface.ply').open('w',encoding='ascii',newline='\n') as fp:
        fp.write(f'ply\nformat ascii 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        np.savetxt(fp,vertices,fmt='%.5f')
        np.savetxt(fp,faces,fmt='3 %d %d %d')


    write_csv(folder/'points.csv',['edge_id','point','i','j','k','x_mm','y_mm','z_mm','radius_mm'],
              ((e['id'],j,*vox,*xyz,r) for _,_,e in g.edges(data=True)
               for j,(vox,xyz,r) in enumerate(zip(e['vox'],e['mm'],e['radius_mm']))))
    return g


def saved_cases(package, cases):
    """只解码原始和优化后的掩膜，不执行 Notebook 单元或加载 pickle。"""
    directory = Path(package)/'step4'
    notebook = next(directory.glob('01*.ipynb'))
    masks = json.loads(notebook.read_text(encoding='utf8'))['metadata']['review_masks']
    ids = sorted(masks) if cases == ['all'] else [f'{int(c):03d}' for c in cases]
    missing = set(ids)-masks.keys()
    if missing:
        raise ValueError(f'未提供优化结果 {sorted(missing)}，请用 --mask 或 run_mra.py --step4 仅重建')
    with np.load(directory/'predictions.npz', allow_pickle=False) as bank:
        for case in ids:
            shape,code = masks[case]
            size = int(np.prod(shape))
            packed = np.frombuffer(zlib.decompress(base64.b64decode(code)),dtype='u1')
            first,delta = np.unpackbits(packed,count=2*size).reshape(2,*shape).astype(bool)
            raw = np.unpackbits(bank['raw'+case],count=size).reshape(shape).astype(bool)
            yield case,raw,first^delta,bank['affine'+case]


def reference(case,shape,affine,root):
    """裁剪官方标注并核实 ROI 网格，保留完整类别用于事后监督。"""
    if __package__:
        from .mra_common import read_roi
    else:
        from mra_common import read_roi
    stem = 'topcow_mr_'+case
    image = nib.load(root/'cow_seg_labelsTr'/(stem+'.nii.gz'))
    start,size = read_roi(root/'roi_loc_labelsTr'/(stem+'.txt'))
    expected = image.affine.copy()
    expected[:3,3] = nib.affines.apply_affine(expected,start)
    if tuple(size)!=shape or not np.allclose(expected,affine,atol=.001,rtol=0):
        raise ValueError(f'{case} ROI 网格不一致')
    return np.asarray(image.dataobj[tuple(slice(i,i+n) for i,n in zip(start,size))])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--mask',type=Path)
    source.add_argument('--package',type=Path,help='组员 Step4个人任务 目录')
    p.add_argument('--cases',nargs='+',default=['028'])
    p.add_argument('--out',type=Path,default=ROOT/'results/step4')
    p.add_argument('--annotations',type=Path,default=ROOT/'annotations/TopCoW2024')
    args=p.parse_args()
    if args.mask:
        image=nib.load(args.mask)
        reconstruct(np.asarray(image.dataobj),image.affine,args.out/'custom')
    else:
        for case,raw,final,affine in saved_cases(args.package,args.cases):
            folder=args.out/case
            ref=reference(case,raw.shape,affine,args.annotations)
            for name,mask in [('before',raw),('after',final),('reference',ref>0)]:
                g=reconstruct(mask,affine,folder/name)
                print(case,name,len(g),g.number_of_edges(),nx.number_connected_components(g))
            xyz=np.argwhere(raw^final)
            write_csv(folder/'changes.csv',['change','i','j','k','x_mm','y_mm','z_mm'],
                      (('add' if final[tuple(q)] else 'remove',*q,*pt)
                       for q,pt in zip(xyz,nib.affines.apply_affine(affine,xyz))))
