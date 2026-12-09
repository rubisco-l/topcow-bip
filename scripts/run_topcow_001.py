"""Run the traditional CTA/MRA pilot on TopCoW 001.

Dependencies: numpy, scipy, nibabel, SimpleITK, scikit-image, matplotlib, plotly.
Run: python scripts/run_topcow_001.py
"""
import json
import time

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import skeletonize

from reconstruct_topcow_001 import DATA, ROOT, reconstruct, voxel_shift

OUT = ROOT / "results" / "topcow_001_pipeline"
SCALES_MM = (0.45, 0.70, 1.00, 1.40)
DENOISE_MM = 0.35
MIN_VOLUME_MM3 = 1.0
CT_WINDOW = (-100.0, 550.0)
SEG_NAMES = ("cta_intensity", "cta_frangi", "mra_native_frangi", "mra_registered_frangi", "fusion_frangi")
N26 = ndi.generate_binary_structure(3, 3)


def read(modality):
    stem = f"topcow_{modality}_001"
    image = nib.load(DATA / "imagesTr" / f"{stem}_0000.nii.gz")
    label = nib.load(DATA / "cow_seg_labelsTr" / f"{stem}.nii.gz")
    if image.shape != label.shape or not np.allclose(image.affine, label.affine):
        raise ValueError(f"Image and annotation grid mismatch for {stem}")
    _, sizes, locations = (DATA / "roi_loc_labelsTr" / f"{stem}.txt").read_text().splitlines()
    size = np.fromstring(sizes.split(":")[1], sep=" ", dtype=int)
    start = np.fromstring(locations.split(":")[1], sep=" ", dtype=int)
    if np.any(start < 0) or np.any(size < 1) or np.any(start + size > image.shape):
        raise ValueError(f"ROI is outside {stem}")
    raw = image.get_fdata(dtype=np.float32, caching="unchanged")
    ref = np.asarray(label.dataobj).astype(np.uint8, copy=False)
    spacing = nib.affines.voxel_sizes(image.affine)
    reference = sitk.ReadImage(str(DATA / "imagesTr" / f"{stem}_0000.nii.gz"))
    if not np.allclose(reference.GetSpacing(), spacing, atol=1e-5):
        raise ValueError(f"Reader disagrees about spacing for {stem}")
    position = nib.affines.apply_affine(image.affine, start)
    if not np.allclose(reference.TransformIndexToPhysicalPoint(start.tolist()), position * [-1,-1,1], atol=1e-4):
        raise ValueError(f"Reader disagrees about ROI origin for {stem}")
    return dict(raw=raw, ref=ref, start=start, size=size, spacing=spacing, affine=image.affine,
                sitk_ref=reference, name=modality)


def preprocess(case):
    raw, spacing = case["raw"], case["spacing"]
    # Sample nonzero MRA intensities for a robust whole-image intensity window.
    sample = raw[::2, ::2, ::2]
    bounds = CT_WINDOW if case["name"] == "ct" else tuple(np.percentile(sample[sample > 0], [2, 99.7]))
    normalized = np.clip((raw - bounds[0]) / (bounds[1] - bounds[0]), 0, 1).astype(np.float32)
    smoothed = ndi.gaussian_filter(normalized, DENOISE_MM / spacing)
    case.update(window=list(map(float, bounds)), normalized=normalized, smooth=smoothed)


def box(case, margin_mm=0):
    margin = np.ceil(margin_mm / case["spacing"]).astype(int)
    start = np.maximum(0, case["start"] - margin)
    end = np.minimum(case["raw"].shape, case["start"] + case["size"] + margin)
    return start, tuple(slice(a, b) for a, b in zip(start, end))


def to_sitk(array, reference, start=None):
    image = sitk.GetImageFromArray(array.transpose(2, 1, 0))
    image.SetSpacing(reference.GetSpacing())
    image.SetDirection(reference.GetDirection())
    point = reference.GetOrigin() if start is None else reference.TransformIndexToPhysicalPoint(start.tolist())
    image.SetOrigin(point)
    return image


def roi_center(case):
    index = case["start"] + (case["size"] - 1) / 2.0
    return case["sitk_ref"].TransformContinuousIndexToPhysicalPoint(index.tolist())


def register(ct, mr):
    """SimpleITK transforms map fixed CTA physical points to moving MRA points."""
    ct_start, ct_box = box(ct, 22)
    mr_start, mr_box = box(mr, 36)
    fixed = to_sitk(ct["smooth"][ct_box], ct["sitk_ref"], ct_start)
    moving = to_sitk(mr["smooth"][mr_box], mr["sitk_ref"], mr_start)
    initial = sitk.Euler3DTransform()
    initial.SetCenter(roi_center(ct))
    initial.SetTranslation(tuple(np.subtract(roi_center(mr), roi_center(ct))))
    rigid = sitk.Euler3DTransform(initial)
    affine = sitk.AffineTransform(3)

    def fit(transform, iterations):
        method = sitk.ImageRegistrationMethod()
        method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=40)
        method.SetMetricSamplingStrategy(method.RANDOM)
        method.SetMetricSamplingPercentage(0.16, seed=2027)
        method.SetInterpolator(sitk.sitkLinear)
        method.SetShrinkFactorsPerLevel([4, 2, 1])
        method.SetSmoothingSigmasPerLevel([2, 1, 0])
        method.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        method.SetOptimizerAsRegularStepGradientDescent(
            learningRate=2.0, minStep=0.015, numberOfIterations=iterations, gradientMagnitudeTolerance=1e-6)
        method.SetOptimizerScalesFromPhysicalShift()
        method.SetInitialTransform(transform, inPlace=True)
        method.Execute(fixed, moving)
        return {"objective_negative_mi": float(method.GetMetricValue()),
                "stop": method.GetOptimizerStopConditionDescription()}

    logs = {"rigid": fit(rigid, 85)}
    affine.SetCenter(rigid.GetCenter())
    affine.SetMatrix(rigid.GetMatrix())
    affine.SetTranslation(rigid.GetTranslation())
    logs["affine"] = fit(affine, 110)
    transforms = {"header": sitk.Transform(3, sitk.sitkIdentity), "roi_center": initial, "rigid": rigid, "affine": affine}
    for name, transform in transforms.items():
        if name != "header":
            sitk.WriteTransform(transform, str(OUT / f"registration_{name}.tfm"))
    logs["roi_center_translation_lps_mm"] = initial.GetTranslation()
    logs["rigid_parameters_radians_and_mm"] = rigid.GetParameters()
    logs["affine_linear_determinant"] = float(np.linalg.det(np.array(affine.GetMatrix()).reshape(3, 3)))
    return transforms, logs


def resample(moving, fixed, transform, label=False):
    interpolation = sitk.sitkNearestNeighbor if label else sitk.sitkLinear
    return sitk.GetArrayFromImage(sitk.Resample(moving, fixed, transform, interpolation, 0)).transpose(2, 1, 0)


def frangi(volume, spacing):
    """Bright-tube Frangi response from the scale-normalized physical Hessian."""
    score = np.zeros_like(volume)
    for scale in SCALES_MM:
        sigma = scale / spacing
        hessian = np.empty((*volume.shape, 3, 3), dtype=np.float32)
        for i in range(3):
            for j in range(i, 3):
                order = np.zeros(3, dtype=int)
                order[i] += 1
                order[j] += 1
                derivative = ndi.gaussian_filter(volume, sigma, order=order)
                hessian[..., i, j] = hessian[..., j, i] = derivative * (scale**2 / (spacing[i] * spacing[j]))
        eigenvalues = np.linalg.eigvalsh(hessian)
        eigenvalues = np.take_along_axis(eigenvalues, np.argsort(np.abs(eigenvalues), axis=-1), axis=-1)
        l1, l2, l3 = np.moveaxis(eigenvalues, -1, 0)
        eps = 1e-12
        a = np.abs(l2) / np.maximum(np.abs(l3), eps)
        b = np.abs(l1) / np.sqrt(np.maximum(np.abs(l2 * l3), eps))
        strength2 = l1**2 + l2**2 + l3**2
        gamma = 0.5 * np.sqrt(strength2.max())
        value = -np.expm1(-2 * a**2) * np.exp(-2 * b**2) * -np.expm1(-strength2 / max(2 * gamma**2, eps))
        value[(l2 >= 0) | (l3 >= 0)] = 0
        score = np.maximum(score, value)
    return score


def enhance(case):
    start, region = box(case, 10)
    response = frangi(case["smooth"][region], case["spacing"])
    positive = response[response > 0]
    p995 = float(np.percentile(positive, 99.5))
    score = np.clip(response / p995, 0, 1)
    case.update(enh_start=start, enh_score=score, enh_p995=p995)
    relative = case["start"] - start
    roi = tuple(slice(a, a + s) for a, s in zip(relative, case["size"]))
    return score[roi]


def filter_components(mask, spacing):
    components, _ = ndi.label(mask, structure=N26)
    sizes = np.bincount(components.ravel())
    keep = sizes * np.prod(spacing) >= MIN_VOLUME_MM3
    keep[0] = False
    return keep[components]


def segment(score, spacing):
    threshold = float(threshold_otsu(score))
    return filter_components(score > threshold, spacing), threshold


def dice(mask, ref):
    total = np.count_nonzero(mask) + np.count_nonzero(ref)
    return float(2 * np.count_nonzero(mask & ref) / total) if total else None


def hd95_mm(mask, ref, spacing):
    if not (mask.any() and ref.any()):
        return None
    surfaces = [volume & ~ndi.binary_erosion(volume) for volume in (mask, ref)]
    forward = ndi.distance_transform_edt(~surfaces[1], sampling=spacing)[surfaces[0]]
    reverse = ndi.distance_transform_edt(~surfaces[0], sampling=spacing)[surfaces[1]]
    return float(max(np.quantile(forward, 0.95), np.quantile(reverse, 0.95)))


def evaluate(mask, ref, spacing):
    skeleton, ref_skeleton = skeletonize(mask), skeletonize(ref)
    sensitivity = np.count_nonzero(ref_skeleton & mask) / max(1, np.count_nonzero(ref_skeleton))
    precision = np.count_nonzero(skeleton & ref) / max(1, np.count_nonzero(skeleton))
    cldice = 2 * sensitivity * precision / (sensitivity + precision) if sensitivity + precision else 0.0
    return dict(dice=dice(mask, ref), hd95_mm=hd95_mm(mask, ref, spacing), cldice=cldice,
                precision=np.count_nonzero(mask & ref) / max(1, np.count_nonzero(mask)),
                recall=np.count_nonzero(mask & ref) / max(1, np.count_nonzero(ref)),
                vessel_voxels=int(mask.sum()), reference_voxels=int(ref.sum()))


def topology(mask, spacing):
    skeleton = skeletonize(mask)
    neighborhood = N26.astype(np.uint8)
    neighborhood[1, 1, 1] = 0
    degrees = ndi.convolve(skeleton.astype(np.uint8), neighborhood, mode="constant")
    ends = skeleton & (degrees == 1)
    boundary = np.ones_like(mask)
    boundary[1:-1, 1:-1, 1:-1] = False
    masks = dict(skeleton=skeleton, ends=ends, junctions=skeleton & (degrees >= 3), boundary=boundary)
    stats = dict(components=ndi.label(mask, structure=N26)[1], skeleton_voxels=int(skeleton.sum()),
                 endpoint_voxels=int(ends.sum()), boundary_endpoint_voxels=int((ends & boundary).sum()),
                 junction_clusters=ndi.label(masks["junctions"], structure=N26)[1],
                 volume_mm3=float(mask.sum() * np.prod(spacing)))
    return masks, stats


def save_volume(name, volume, affine):
    nib.save(nib.Nifti1Image(volume, affine), OUT / f"{name}.nii.gz")


def run_region_growth():
    from plot_topcow_001 import visualize_region_growth

    metrics_path = OUT / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    score_image = nib.load(OUT / "cta_frangi_score.nii.gz")
    score = np.asarray(score_image.dataobj)
    ref = np.asarray(nib.load(OUT / "cta_roi_reference_labels.nii.gz").dataobj) > 0
    base = np.asarray(nib.load(OUT / "cta_roi_preprocessed.nii.gz").dataobj)
    spacing = score_image.header.get_zooms()
    baseline, high = segment(score, spacing)
    low = 0.70 * high
    grown = ndi.binary_propagation(score > high, mask=score > low, structure=N26)
    grown = filter_components(grown, spacing)
    metrics["region_growing"] = dict(seed_threshold=high, growth_threshold=low, **evaluate(grown, ref, spacing))
    metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    save_volume("cta_frangi_region_growing_mask", grown.astype(np.uint8), score_image.affine)
    visualize_region_growth(base, ref, baseline, grown, OUT)
    print("CTA Frangi region growing", metrics["region_growing"], flush=True)


def main():
    start_time = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    ct, mr = read("ct"), read("mr")
    for case in (ct, mr):
        preprocess(case)
    transforms, registration_log = register(ct, mr)
    print("Registration finished", registration_log, flush=True)

    fixed_start, fixed_box = box(ct)
    _, moving_box = box(mr)
    ct_affine = ct["affine"] @ voxel_shift(fixed_start)
    mr_affine = mr["affine"] @ voxel_shift(mr["start"])
    fixed = to_sitk(ct["smooth"][fixed_box], ct["sitk_ref"], fixed_start)
    moving = to_sitk(mr["smooth"], mr["sitk_ref"])
    moving_label = to_sitk(mr["ref"], mr["sitk_ref"])
    ct_ref = ct["ref"][fixed_box] > 0
    mr_ref = mr["ref"][moving_box] > 0
    registered = {}
    reg_metrics = {}
    for name, transform in transforms.items():
        resampled_ref = resample(moving_label, fixed, transform, label=True) > 0
        resampled_intensity = resample(moving, fixed, transform)
        registered[name] = (resampled_intensity, resampled_ref)
        reg_metrics[name] = dict(dice=dice(resampled_ref, ct_ref),
                                 hd95_mm=hd95_mm(resampled_ref, ct_ref, ct["spacing"]),
                                 mra_label_voxels_on_cta_roi=int(resampled_ref.sum()))
    print("Registration overlap on CTA ROI", reg_metrics, flush=True)
    cta_score = enhance(ct)
    mra_score = enhance(mr)
    score_image = to_sitk(mr["enh_score"], mr["sitk_ref"], mr["enh_start"])
    registered_score = resample(score_image, fixed, transforms["rigid"])
    fusion = 0.5 * (cta_score + registered_score)
    scores = dict(zip(SEG_NAMES, (ct["smooth"][fixed_box], cta_score, mra_score, registered_score, fusion)))
    predictions, seg_metrics = {}, {}
    for name, score in scores.items():
        native_mra = name == "mra_native_frangi"
        case, affine, ref = (mr, mr_affine, mr_ref) if native_mra else (ct, ct_affine, ct_ref)
        mask, threshold = segment(score, case["spacing"])
        predictions[name] = mask
        seg_metrics[name] = dict(threshold=threshold, **evaluate(mask, ref, case["spacing"]))
        save_volume(f"{name}_score", score.astype(np.float32), affine)
        save_volume(f"{name}_mask", mask.astype(np.uint8), affine)
    print("Segmentation metrics", seg_metrics, flush=True)

    # Use the CTA Frangi branch for the reconstruction demonstration.
    masks = dict(prediction=predictions["cta_frangi"], reference=ct_ref)
    topology_stats, geometry = {}, {}
    for name, mask in masks.items():
        measurements, counts = topology(mask, ct["spacing"])
        mesh = reconstruct(mask.astype(np.uint8), ct_affine, OUT / f"cta_{name}_surface.ply")
        save_volume(f"cta_{name}_skeleton", measurements["skeleton"].astype(np.uint8), ct_affine)
        geometry[name] = (mesh, measurements)
        topology_stats[name] = dict(**counts, vertices=len(mesh[0]), triangles=len(mesh[1]))
    save_volume("cta_roi_reference_labels", ct["ref"][fixed_box], ct_affine)
    save_volume("mra_roi_reference_labels", mr["ref"][moving_box], mr_affine)
    save_volume("mra_rigid_on_cta_roi", registered["rigid"][0], ct_affine)
    save_volume("mra_affine_on_cta_roi", registered["affine"][0], ct_affine)
    save_volume("cta_roi_preprocessed", scores["cta_intensity"], ct_affine)
    save_volume("mra_roi_preprocessed", mr["smooth"][moving_box], mr_affine)

    metrics = {"patient": "001", "parameters": {"denoise_sigma_mm": DENOISE_MM, "frangi_scales_mm": SCALES_MM,
                 "minimum_component_mm3": MIN_VOLUME_MM3, "fusion_equal_weights": [0.5, 0.5],
                 "fusion_transform": "rigid", "registration_seed": 2027},
               "modalities": {case["name"]: {"shape": case["raw"].shape, "spacing_mm": case["spacing"].tolist(),
                                            "roi_start": case["start"].tolist(), "roi_shape": case["size"].tolist(),
                                            "normalization_window": case["window"], "frangi_raw_p995": case["enh_p995"],
                                            "roi_label_coverage": float(np.count_nonzero(case["ref"][box(case)[1]]) /
                                                                        np.count_nonzero(case["ref"]))}
                              for case in (ct, mr)},
               "registration": reg_metrics, "registration_log": registration_log,
               "segmentation": seg_metrics, "topology": topology_stats}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    from plot_topcow_001 import render_results

    render_results(ct, mr, registered, scores, predictions, geometry, metrics, OUT)
    run_region_growth()
    print(f"Saved {OUT} in {time.monotonic()-start_time:.1f} seconds", flush=True)


if __name__ == "__main__":
    main()
