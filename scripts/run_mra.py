"""单例或批量处理 TopCoW 2024 MRA。"""
import argparse
import csv
from itertools import product
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

from mra_segment import CONNECTIVITY, segment


def evaluate(image, label_path, info, mask):
    from skimage.morphology import skeletonize

    label = nib.load(label_path)
    corners = list(product(*[(0, n-1) for n in image.shape]))
    offset = nib.affines.apply_affine(label.affine - image.affine, corners)
    if label.shape != image.shape or np.linalg.norm(offset, axis=1).max() >= .01:
        raise ValueError("参考标注与 MRA 不在同一网格。")
    roi = tuple(slice(a, a+n) for a, n in zip(info["start"], info["size"]))
    ref = np.asarray(label.dataobj[roi]) > 0
    tp = int((mask & ref).sum())
    fp, fn = int(mask.sum()) - tp, int(ref.sum()) - tp
    sk, gs = (skeletonize(v, method="lee") for v in (mask, ref))
    p = int((sk & ref).sum()) / max(int(sk.sum()), 1)
    r = int((gs & mask).sum()) / max(int(gs.sum()), 1)
    hd95 = None
    if mask.any() and ref.any():
        a, b = (v & ~ndi.binary_erosion(v) for v in (mask, ref))
        hd95 = max(float(np.percentile(ndi.distance_transform_edt(
            ~target, sampling=info["spacing_mm"])[source], 95))
            for source, target in [(a, b), (b, a)])
    return dict(dice=2*tp/max(2*tp+fp+fn, 1), cldice=2*p*r/(p+r) if p+r else 0,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/(tp+fn) if tp+fn else None,
                fp=fp, fn=fn, hd95_mm=hd95, reference_components=ndi.label(ref, CONNECTIVITY)[1])


def run_case(args, case):
    name = f"topcow_mr_{case}"
    image = nib.load(args.data / "imagesTr" / f"{name}_0000.nii.gz")
    volumes, affine, info = segment(image, args.data / "roi_loc_labelsTr" / f"{name}.txt", args.step1)
    mask = volumes["prediction"]
    folder = args.out / case
    folder.mkdir(parents=True, exist_ok=True)
    for key, array in volumes.items():
        if key in ("prediction","step1_score") or args.intermediate:
            dtype = np.uint8 if array.dtype == bool else np.float32
            result = nib.Nifti1Image(array.astype(dtype), affine)
            result.header.set_xyzt_units("mm")
            nib.save(result, folder / f"{key}.nii.gz")
    if args.full:
        full = np.zeros(image.shape, dtype=np.uint8)
        roi = tuple(slice(a, a+n) for a, n in zip(info["start"], info["size"]))
        full[roi] = mask
        result = nib.Nifti1Image(full, image.affine)
        result.header.set_xyzt_units("mm")
        nib.save(result, folder / "prediction_full.nii.gz")
    row = dict(case=case, threshold=info["threshold"], voxels=info["final_voxels"],
               components=ndi.label(mask, CONNECTIVITY)[1])
    if args.evaluate:
        row.update(evaluate(image, args.data / "cow_seg_labelsTr" / f"{name}.nii.gz", info, mask))
    (folder / "details.json").write_text(json.dumps({**info, **row}, indent=2), encoding="utf-8")
    print(json.dumps(row), flush=True)
    # 统一使用落盘 NIfTI 的浮点精度，使独立建图与流水线导出完全一致。
    affine = nib.load(folder / "prediction.nii.gz").affine
    if args.compare:
        from step5.mra_compare import compare_roi
        compare_roi(folder, mask, affine, info, args.data / "cow_seg_labelsTr" / f"{name}.nii.gz")
    elif args.step4:
        from step4 import reconstruct
        reconstruct(mask, affine, folder/'predicted')
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="包含 imagesTr 和 roi_loc_labelsTr 的目录")
    parser.add_argument("--cases", type=int, nargs="+", required=True, help="病例编号，空格分隔")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1]/"results/mra")
    parser.add_argument("--evaluate", action="store_true", help="使用 cow_seg_labelsTr 评价")
    parser.add_argument("--full", action="store_true", help="额外导出原图大小的掩膜")
    parser.add_argument("--intermediate", action="store_true", help="额外导出中间结果")
    parser.add_argument("--compare", action="store_true", help="同 ROI 真值与预测骨架分段对照")
    parser.add_argument("--step1", action="store_true", help="额外输出 Step 1 基线")
    parser.add_argument("--step4", action="store_true", help="导出预测拓扑图与中心线，无需真实标注")
    args = parser.parse_args()
    args.evaluate |= args.compare
    rows = [run_case(args, f"{number:03d}") for number in args.cases]
    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
