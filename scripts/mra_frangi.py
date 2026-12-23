"""在物理尺度上计算三维亮管响应。"""
import numpy as np
from scipy import ndimage

SCALES_MM = [0.45, 0.70, 1.00, 1.40]


def vesselness_physical(image, spacing, crop):
    # Gaussian derivatives are in voxel units: convert Hessian entries to mm^-2,
    # then multiply by sigma^2 for scale-normalized derivatives.
    eigenvalues = []
    maximum_norm = 0.0
    for scale in SCALES_MM:
        hessian = np.empty(image.shape + (3, 3), dtype=np.float32)
        for i in range(3):
            for j in range(i, 3):
                order = np.zeros(3, dtype=int)
                order[i] += 1
                order[j] += 1
                derivative = ndimage.gaussian_filter(image, sigma=scale / spacing, order=order, mode="reflect")
                entry = derivative * scale ** 2 / (spacing[i] * spacing[j])
                hessian[..., i, j] = entry
                hessian[..., j, i] = entry
        values = np.linalg.eigvalsh(hessian[crop])
        values = np.take_along_axis(values, np.abs(values).argsort(axis=-1), axis=-1)
        maximum_norm = max(maximum_norm, float(np.sqrt((values ** 2).sum(axis=-1)).max()))
        eigenvalues.append(values)

    alpha, beta, gamma = 0.5, 0.5, maximum_norm / 2
    if gamma == 0:
        return np.zeros(image[crop].shape, dtype=np.float32)
    responses = []
    for values in eigenvalues:
        l1, l2, l3 = np.moveaxis(values, -1, 0)
        ra = np.abs(l2) / np.maximum(np.abs(l3), 1e-12)
        rb = np.abs(l1) / np.sqrt(np.maximum(np.abs(l2 * l3), 1e-24))
        norm = np.sqrt((values ** 2).sum(axis=-1))
        response = (1 - np.exp(-ra ** 2 / (2 * alpha ** 2))) * np.exp(-rb ** 2 / (2 * beta ** 2))
        response *= 1 - np.exp(-norm ** 2 / (2 * gamma ** 2))
        response[(l2 >= 0) | (l3 >= 0)] = 0  # Bright tubes have two negative transverse curvatures.
        responses.append(response.astype(np.float32))
    maximum = np.max(responses, axis=0)
    if not np.any(maximum > 0):
        return np.zeros_like(maximum)
    p995 = float(np.percentile(maximum[maximum > 0], 99.5))
    return np.clip(maximum / p995, 0, 1)
