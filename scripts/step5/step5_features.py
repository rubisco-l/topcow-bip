"""逐类测量 TopCoW 完整标注。输入与输出路径可独立指定。"""
import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
from skimage.morphology import skeletonize

ROOT = Path(__file__).resolve().parents[2]
NAMES = dict(zip([*range(1, 13), 15],
                 'BA R-PCA L-PCA R-ICA R-MCA L-ICA L-MCA R-Pcom L-Pcom Acom R-ACA L-ACA 3rd-A2'.split()))
N26 = np.ones((3, 3, 3), bool)


def main_path(mask, affine):
    """最大连通块上，按物理距离找骨架端点间最长的最短路径。"""
    labels, count = ndi.label(mask, N26)
    largest = np.bincount(labels.ravel())[1:].argmax() + 1
    skeleton = skeletonize(labels == largest)
    points = np.argwhere(skeleton)
    xyz = nib.affines.apply_affine(affine, points)
    edges = cKDTree(points).query_pairs(1, p=np.inf, output_type='ndarray')
    i, j = edges.T
    weights = np.linalg.norm(xyz[i] - xyz[j], axis=1)
    graph = csr_matrix((weights, (i, j)), shape=(len(points),)*2)
    graph = graph + graph.T
    ends = np.flatnonzero(graph.getnnz(axis=1) == 1)
    junctions = skeleton & (ndi.convolve(skeleton.astype(int), N26, mode="constant") >= 4)
    info = dict(components=count, skeleton_ends=len(ends),
                junction_clusters=ndi.label(junctions, N26)[1])
    if len(ends) < 2:
        return info, None
    dist, prev = dijkstra(graph, indices=ends, return_predecessors=True)
    pairs = dist[:, ends]
    pairs[~np.isfinite(pairs)] = 0
    src, dst = np.unravel_index(pairs.argmax(), pairs.shape)
    if pairs[src, dst] == 0:
        return info, None
    path = [ends[dst]]
    while path[-1] != ends[src]:
        path.append(prev[src, path[-1]])
    center = xyz[path]
    chord = np.linalg.norm(center[0] - center[-1])
    spacing = nib.affines.voxel_sizes(affine)
    diameter = 2 * ndi.distance_transform_edt(mask, sampling=spacing)[tuple(points[path].T)]
    length = pairs[src, dst]
    info.update(length_mm=length, chord_mm=chord, tortuosity=length/chord,
                mean_diameter_mm=diameter.mean(), median_diameter_mm=np.median(diameter),
                p10_mm=np.percentile(diameter, 10), p90_mm=np.percentile(diameter, 90))
    return info, (center, diameter)


def measure(file, case, modality):
    image = nib.load(file)
    data = np.asarray(image.dataobj)
    boxes = ndi.find_objects(data, max_label=15)
    if set(np.unique(data)) - {0, *NAMES}:
        raise ValueError('未知标签')
    rows, samples, models = [], [], {}
    for label, name in NAMES.items():
        region = boxes[label-1]
        row = dict(case_id=case, modality=modality, label=label, vessel=name,
                   annotated=int(region is not None))
        rows.append(row)
        if region is None:
            continue
        mask = np.pad(data[region] == label, 1)
        affine = image.affine.copy()
        affine[:3, 3] = nib.affines.apply_affine(image.affine, [s.start-1 for s in region])
        row.update(voxels=mask.sum(), volume_mm3=mask.sum()*abs(np.linalg.det(affine[:3, :3])))
        stats, path = main_path(mask, affine)
        row.update(stats)
        if path is not None:
            for k, ((x, y, z), diameter) in enumerate(zip(*path)):
                samples.append(dict(case_id=case, modality=modality, vessel=name, point=k,
                                    x_mm=x, y_mm=y, z_mm=z, diameter_mm=diameter))
        vertices, faces, _, _ = marching_cubes(mask.astype(float), 0.5)
        models[name] = nib.affines.apply_affine(affine, vertices), faces, path
    roi = ndi.find_objects((data > 0).astype(np.uint8), max_label=1)[0]
    offset = [s.start for s in roi]
    angles = []
    for parent, left, right in [(1, 2, 3), (4, 5, 11), (6, 7, 12)]:
        # 用子支与母支的接触面估计起点，再沿各自中心线向远端取 5 mm。
        adjacent = ndi.binary_dilation(data[roi] == parent, N26)
        directions = []
        for child in (left, right):
            contact = np.argwhere(adjacent & (data[roi] == child))
            if not len(contact) or models[NAMES[child]][2] is None:
                break
            base = nib.affines.apply_affine(image.affine, contact.mean(0) + offset)
            line = models[NAMES[child]][2][0]
            if np.linalg.norm(line[-1]-base) < np.linalg.norm(line[0]-base):
                line = line[::-1]
            if np.linalg.norm(line[0]-base) > 5:
                break
            arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
            if arc[-1] < 5:
                break
            direction = np.array([np.interp(5, arc, col) for col in line.T]) - base
            if np.linalg.norm(direction) < 1e-6:
                break
            directions.append(direction / np.linalg.norm(direction))
        angle = None
        if len(directions) == 2:
            angle = np.degrees(np.arccos(np.clip(np.dot(*directions), -1, 1)))
        angles.append(dict(case_id=case, modality=modality, parent=NAMES[parent],
                           child_a=NAMES[left], child_b=NAMES[right], angle_deg=angle))
    return rows, samples, models, angles


def write_csv(file, rows):
    with file.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 5) if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


if __name__ == '__main__':
    from .step5_plot import render
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=int, default=1)
    parser.add_argument('--data', type=Path, default=ROOT/'annotations/TopCoW2024')
    parser.add_argument('--out', type=Path, default=ROOT/'results/step5')
    args = parser.parse_args()
    case = f'{args.case:03d}'
    out = args.out/case
    out.mkdir(parents=True, exist_ok=True)
    features, samples, models, angles = [], [], {}, []
    for mod, title in [('ct', 'CTA'), ('mr', 'MRA')]:
        file = args.data/'cow_seg_labelsTr'/f'topcow_{mod}_{case}.nii.gz'
        rows, pts, models[title], pairs = measure(file, case, title)
        features.extend(rows)
        samples.extend(pts)
        angles.extend(pairs)
    write_csv(out/"angles.csv", angles)
    write_csv(out/'vessels.csv', features)
    write_csv(out/'centerlines_ras.csv', samples)
    render(out, case, features, models)
    print(out)
