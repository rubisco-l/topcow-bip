"""001 完整标注的正交截面。长度单位 mm，方向在 RAS 物理空间计算。"""
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi
from skimage.measure import find_contours, points_in_poly
from .step5_features import ROOT, NAMES, measure, write_csv

OUT = ROOT/'results/step5/001/sections'
STEP = .08
P = (2, 4, 10, 100)


def frames(xyz):
    """弧长域内做局部线性回归，平行投影上一帧横轴以减少切面翻转。"""
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
    prev = None
    for pos in s:
        w = np.exp(-.5*((s-pos)/1.2)**2)*np.gradient(s)
        tangent = (w*(s-np.average(s, weights=w))) @ xyz
        tangent /= np.linalg.norm(tangent)
        if prev is None or abs(prev @ tangent) > .98:
            prev = np.eye(3)[np.argmin(abs(tangent))]
        u = prev - (prev @ tangent)*tangent
        prev = u / np.linalg.norm(u)
        yield pos, min(pos, s[-1]-pos), np.stack([prev, np.cross(tangent, prev), tangent])


def cut(mask, inv, point, frame, step=STEP):
    """二值体线性插值。仅保留包围骨架点的闭合 0.5 等值线。"""
    n = int(np.ceil(6/step))
    yy, xx = np.mgrid[-n:n+1, -n:n+1]*step
    xy = np.stack((xx, yy), -1)
    vox = nib.affines.apply_affine(inv, point + xy @ frame[:2])
    plane = ndi.map_coordinates(mask, vox.transpose(2,0,1), order=1, output=float)
    curves = [(q[:, ::-1]-n)*step for q in find_contours(plane, .5)]
    loops = [q for q in curves if np.allclose(q[0], q[-1]) and points_in_poly([[0,0]], q)[0]]
    if not loops or plane[n,n] < .5:
        return None, 'open'
    q = min(loops, key=lambda c: np.ptp(c, axis=0).sum())
    if any(r is not q and points_in_poly(r[:1], q)[0] for r in curves):
        return None, 'hole'
    return q, 'valid'


def describe(q):
    """多边形面积矩给出质心和等二阶矩椭圆。Lab7 复数轮廓按弧长等距采样。"""
    a, b = q[:-1], q[1:]
    cross = a[:,0]*b[:,1]-a[:,1]*b[:,0]
    if cross.sum() < 0:
        return describe(q[::-1])
    area = cross.sum()/2
    centroid = cross @ (a+b)/(6*area)
    moment = sum((x.T*cross) @ x for x in (a, b, a+b))/(24*area)
    eig, vec = np.linalg.eigh(moment-np.outer(centroid, centroid))
    minor, major = 4*np.sqrt(np.maximum(eig, 0))
    phi = np.linspace(0, 2*np.pi, 129)
    ellipse = centroid + np.c_[minor*np.cos(phi), major*np.sin(phi)] @ vec.T/2
    arc = np.r_[0., np.cumsum(np.linalg.norm(b-a, axis=1))]
    perimeter = arc[-1]
    z = np.interp(np.arange(128)*perimeter/128, arc, q[:,0]+1j*q[:,1])
    delta = z-complex(*centroid)
    compact = perimeter**2/area
    stats = dict(area_mm2=area, perimeter_mm=perimeter, equivalent_mm=2*np.sqrt(area/np.pi),
                 circularity=4*np.pi/compact, compactness=compact, major_mm=major, minor_mm=minor,
                 eccentricity=np.sqrt(max(0, 1-(minor/major)**2)), radial_cv=np.std(abs(delta))/np.mean(abs(delta)))
    coeff = np.fft.fft(z)
    order = np.argsort(np.abs(np.fft.fftfreq(len(z))), kind='stable')
    for k in P:
        stats[f'fd{k}_rmse_mm'] = np.linalg.norm(coeff[order[k:]])/len(z)
    return stats, np.c_[z.real,z.imag], ellipse, centroid


def compute():
    rows, summary, views = [], [], {}
    for tag, mod in [('ct','CTA'), ('mr','MRA')]:
        file = ROOT/'annotations/TopCoW2024/cow_seg_labelsTr'/f'topcow_{tag}_001.nii.gz'
        img = nib.load(file)
        _, _, models, _ = measure(file, '001', mod)
        data = np.asarray(img.dataobj)
        bounds = ndi.find_objects(data)
        for label, name in NAMES.items():
            if name not in models:
                continue
            verts, faces, (xyz, edt) = models[name]
            region = bounds[label-1]
            mask = np.pad(data[region]==label, 2)
            inv = np.linalg.inv(img.affine)
            inv[:3,3] -= np.array([r.start for r in region])-2
            group, sections = [], []
            for j, (pos, end, axes) in enumerate(frames(xyz)):
                row = dict(case='001', modality=mod, vessel=name, label=label, point=j,
                           s_mm=pos, edt_mm=edt[j], status='end' if end<1.5 else 'ok')
                for prefix, vector in zip(('center','u','v','normal'), [xyz[j], *axes]):
                    row.update({prefix+'_'+axis: val for axis,val in zip('xyz',vector)})
                rows.append(row)
                q, reason = cut(mask, inv, xyz[j], axes)
                if q is None:
                    row['status']=reason
                    continue
                stats, boundary, ellipse, centroid = describe(q)
                row.update(stats)
                if row['status']=='ok':
                    group.append(row)
                sections.append(dict(m=row, q=boundary, e=ellipse, c=centroid, axes=axes))
            assert group, name
            values = {k:np.array([r[k] for r in group]) for k in ['edt_mm',*stats]}
            summary.append(dict(case='001', modality=mod, vessel=name, total=len(xyz), included=len(group),
                                **{'mean_'+k:v.mean() for k,v in values.items()},
                                diameter_sd_mm=values['equivalent_mm'].std(),
                                paired_mae_mm=np.abs(values['equivalent_mm']-values['edt_mm']).mean()))
            views[mod+' '+name] = dict(verts=verts, faces=faces, line=xyz, sections=sections)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT/'sections.csv',rows)
    write_csv(OUT/'summary.csv',summary)
    print(len(rows), 'points,',sum(r['status']=='ok' for r in rows),'included,',
          sum(r['status'] in ('open','hole') for r in rows),'invalid')
    return views


if __name__ == '__main__':
    from .step5_section_plot import render
    render(compute(), OUT)
