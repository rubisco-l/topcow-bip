"""TopCoW TOF-MRA 分割。输入全幅 MRA 和官方 ROI，不需要人工标注。"""
import numpy as np
from scipy import ndimage as ndi

from mra_common import prepare
from mra_frangi import vesselness_physical

CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def clean(mask, minimum):
    labels, _ = ndi.label(mask, CONNECTIVITY)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return sizes[labels] >= minimum


def neighborhood(mask, spacing, radius):
    if not mask.any():
        return mask
    return ndi.distance_transform_edt(~mask, sampling=spacing) <= radius


def segment(image, roi_path, baseline=False):
    volumes, affine, info, smooth, fine, crop = prepare(image,roi_path,baseline)
    spacing = np.asarray(info["spacing_mm"])
    x = volumes["normalized"]
    frangi = vesselness_physical(fine, spacing, crop)
    main = neighborhood(clean(smooth > .70, 95), spacing, .90)
    branches = neighborhood(clean(frangi > .30, 95), spacing, .60)
    initial = clean((main | branches) & (x > .50), 190)

    # 以初分割外的 ROI 体素估计背景，在初分割内重新确定血管边界。
    threshold = float(1.16 * np.percentile(x[~initial], 95))
    prediction = clean(initial & (x > threshold), 190)
    volumes.update(prediction=prediction, initial=initial, frangi=frangi)
    info.update(threshold=threshold, initial_voxels=int(initial.sum()), final_voxels=int(prediction.sum()))
    return volumes, affine, info
