"""TopCoW TOF-MRA 分割。输入全幅 MRA 和官方 ROI，不需要人工标注。"""
from pathlib import Path
import re

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

def read_roi(path):
    fields = {}
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = np.array([int(v) for v in re.findall(r"-?\d+", value)])
    return fields["Location (Voxels)"], fields["Size (Voxels)"]



def bounds(raw, stride=1):
    """Step 1 每轴隔点采样，Step 3 使用全幅正灰度。"""
    sample = raw[::stride, ::stride, ::stride]
    positive = sample[sample > 0]
    if not positive.size:
        raise ValueError("MRA 没有正灰度")
    lo, hi = np.percentile(positive, [2, 99.7])
    if hi <= lo:
        raise ValueError("MRA 灰度窗口为空")
    return lo, hi


def normalize(data, limits):
    lo, hi = limits
    return np.clip((data-lo)/(hi-lo), 0, 1)


def box(start, size, shape, spacing, mm):
    margin = np.ceil(mm / spacing).astype(int)
    begin = np.maximum(0, start-margin)
    end = np.minimum(shape, start+size+margin)
    return begin, tuple(slice(a,b) for a,b in zip(begin,end))


def prepare(image, roi_path, baseline=False):
    """共用原图、ROI 和物理坐标，保留各支路的滤波上下文。"""
    start,size = read_roi(roi_path)
    if start.shape != (3,) or size.shape != (3,) or np.any(start<0) or np.any(size<=0) or np.any(start+size>image.shape):
        raise ValueError("ROI 超出图像范围")
    spacing = nib.affines.voxel_sizes(image.affine)
    affine = image.affine.copy()
    affine[:3,3] = nib.affines.apply_affine(image.affine,start)
    data = image.get_fdata(dtype=np.float32)
    lo,hi = bounds(data)
    begin,ext = box(start,size,data.shape,spacing,8)
    norm = normalize(data[ext], (lo,hi))
    def crop(offset, lengths):
        return tuple(slice(a,a+n) for a,n in zip(offset,lengths))
    roi = crop(start-begin,size)
    inner,small = box(start,size,data.shape,spacing,7)
    context = norm[crop(inner-begin,[s.stop-s.start for s in small])]
    info = dict(start=start.tolist(), size=size.tolist(), spacing_mm=spacing.tolist(),
                p2=float(lo), p997=float(hi))
    volumes = dict(normalized=norm[roi].astype(np.float32))
    if baseline:
        limits = bounds(data,2)
        info['step1_window'] = list(map(float,limits))
        volumes['step1_score'] = ndi.gaussian_filter(
            normalize(data[ext], limits).astype(np.float32), .15/spacing)[roi]
    smooth = ndi.gaussian_filter(norm.astype(np.float32), .65/spacing)[roi]
    return volumes, affine, info, smooth, ndi.gaussian_filter(context,.35/spacing), crop(start-inner,size)
