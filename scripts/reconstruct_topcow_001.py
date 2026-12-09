"""Crop the TopCoW 001 reference images and reconstruct their vessel surfaces.

Requires nibabel, numpy, scipy, scikit-image, matplotlib (3.7+) and plotly.
Run with: python scripts/reconstruct_topcow_001.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import nibabel as nib
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "TopCoW2024_sample"
OUTPUT = ROOT / "results" / "topcow_001"
CLASSES = {
    1: ("BA", "#e2a92e"), 2: ("R-PCA", "#754fbe"), 3: ("L-PCA", "#bf69c4"),
    4: ("R-ICA", "#cf534b"), 5: ("R-MCA", "#e68136"), 6: ("L-ICA", "#177fb0"),
    7: ("L-MCA", "#26a9ce"), 8: ("R-Pcom", "#a58145"), 9: ("L-Pcom", "#8f9f37"),
    10: ("Acom", "#d94683"), 11: ("R-ACA", "#198364"), 12: ("L-ACA", "#64b784"),
    15: ("3rd-A2", "#8d7c71"),
}
PALETTE = np.zeros((16, 3), dtype=np.uint8)
for label, (_, color) in CLASSES.items():
    PALETTE[label] = np.round(np.array(mcolors.to_rgb(color)) * 255)


def voxel_shift(start):
    shift = np.eye(4)
    shift[:3, 3] = start
    return shift


def save_crop(source, data, start, path):
    shift = voxel_shift(start)
    affine = source.affine @ shift
    crop = nib.Nifti1Image(data, affine, source.header.copy())
    crop.set_data_dtype(data.dtype)
    for form in ("qform", "sform"):
        matrix, code = getattr(source, f"get_{form}")(coded=True)
        if code:
            getattr(crop, f"set_{form}")(matrix @ shift, code)
    nib.save(crop, path)
    saved = nib.load(path)
    if not np.allclose(saved.affine, affine) or not np.array_equal(saved.dataobj, data):
        raise RuntimeError(f"Crop data or affine changed after writing {path}")
    return saved.affine


def save_ply(path, vertices, faces, colors):
    point_rows = np.empty(len(vertices), dtype=[("xyz", "<f4", 3), ("rgb", "u1", 3)])
    point_rows["xyz"] = vertices
    point_rows["rgb"] = colors
    face_rows = np.empty(len(faces), dtype=[("count", "u1"), ("indices", "<i4", 3)])
    face_rows["count"] = 3
    face_rows["indices"] = faces
    with path.open("wb") as stream:
        stream.write((
            "ply\nformat binary_little_endian 1.0\ncomment coordinates in RAS millimeters\n"
            f"element vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\n"
            f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
        ).encode("ascii"))
        point_rows.tofile(stream)
        face_rows.tofile(stream)


def reconstruct(labels, affine, path):
    # Use the outer surface of all vessel classes so adjacent classes share a surface.
    foreground = labels > 0
    active_labels = labels[foreground]
    if set(np.unique(active_labels)) - CLASSES.keys():
        raise ValueError(f"Unexpected reference label for {path}")
    voxel_vertices, faces, _, _ = marching_cubes(np.pad(foreground, 1), level=0.5, allow_degenerate=False)
    vertices = nib.affines.apply_affine(affine, voxel_vertices - 1)
    centers = nib.affines.apply_affine(affine, np.argwhere(foreground))
    _, closest = cKDTree(centers).query(vertices)
    # Account for the index-to-RAS handedness when applying outward winding.
    if np.linalg.det(affine[:3, :3]) > 0:
        faces = faces[:, ::-1]
    colors = PALETTE[active_labels[closest]]
    save_ply(path, vertices, faces, colors)
    return vertices, faces, colors


def process_modality(code, name):
    stem = f"topcow_{code}_001"
    image = nib.load(DATA / "imagesTr" / f"{stem}_0000.nii.gz")
    label = nib.load(DATA / "cow_seg_labelsTr" / f"{stem}.nii.gz")
    if image.shape != label.shape or not np.allclose(image.affine, label.affine):
        raise ValueError(f"Image and reference label are on different grids for {name}")
    if nib.aff2axcodes(image.affine) != ("L", "P", "S"):
        raise ValueError(f"Expected the native LPS voxel order for {name}")

    _, sizes, locations = (DATA / "roi_loc_labelsTr" / f"{stem}.txt").read_text().splitlines()
    size = np.array(sizes.split(":")[1].split(), dtype=int)
    start = np.array(locations.split(":")[1].split(), dtype=int)
    stop = start + size
    if np.any(size <= 0) or np.any(start < 0) or np.any(stop > image.shape):
        raise ValueError(f"Invalid ROI for {name}: {start}, {size}")
    region = tuple(slice(a, b) for a, b in zip(start, stop))
    image_roi = np.asarray(image.dataobj[region])
    full_label = np.asarray(label.dataobj)
    label_roi = full_label[region].copy()
    if not np.any(label_roi):
        raise ValueError(f"Empty reference label inside the ROI for {name}")
    foreground = int(np.count_nonzero(label_roi))
    total_foreground = int(np.count_nonzero(full_label))
    affine = save_crop(image, image_roi, start, OUTPUT / f"{stem}_roi.nii.gz")
    save_crop(label, label_roi, start, OUTPUT / f"{stem}_roi_labels.nii.gz")

    roi_mesh = reconstruct(label_roi, affine, OUTPUT / f"{stem}_vessels.ply")
    occupied = [np.flatnonzero(np.any(full_label, axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
    bounds = tuple(slice(indices[0], indices[-1] + 1) for indices in occupied)
    bounding_labels = full_label[bounds]
    full_affine = label.affine @ voxel_shift([section.start for section in bounds])
    full_mesh = reconstruct(bounding_labels, full_affine, OUTPUT / f"{stem}_full_vessels.ply")

    z = np.count_nonzero(label_roi, axis=(0, 1)).argmax()
    original_axial = np.asarray(image.dataobj[:, :, start[2] + z])
    print(f"{name}: original {image.shape}, ROI {tuple(size.tolist())}, start {tuple(start.tolist())}, "
          f"preserved {foreground:,}/{total_foreground:,} foreground voxels, "
          f"{len(roi_mesh[1]):,} ROI triangles and {len(full_mesh[1]):,} full-label triangles")
    return {
        "name": name, "start": start, "size": size, "spacing": image.header.get_zooms(),
        "original_axial": original_axial, "roi_axial": image_roi[:, :, z], "label_axial": label_roi[:, :, z],
        "labels": set(np.unique(bounding_labels)) - {0}, "meshes": (roi_mesh, full_mesh),
        "coverage": foreground / total_foreground,
    }


def render(cases):
    background = "#f3f5f6"
    figure = plt.figure(figsize=(15.6, 8.2), facecolor=background)
    grid = figure.add_gridspec(2, 4, left=0.117, right=0.965, top=0.80, bottom=0.14, wspace=0.16, hspace=0.18)
    figure.text(0.065, 0.958, "TopCoW 2024  /  Case 001", fontsize=23, fontweight="bold", color="#12303d", va="top")
    figure.text(0.066, 0.895, "Axial ROI and 3D surfaces reconstructed from the reference vessel labels", fontsize=12, color="#435a65")
    half_extent = np.max([np.ptp(case["meshes"][1][0], axis=0) for case in cases], axis=0) * 0.54
    titles = ("Original slice + ROI", "Crop + reference labels", "3D inside official ROI", "3D of full reference label")
    for col, title in enumerate(titles):
        position = grid[0, col].get_position(figure)
        figure.text((position.x0 + position.x1) / 2, 0.824, title, ha="center", fontsize=11,
                    fontweight="bold", color="#12303d")
    viewer = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                           subplot_titles=[case["name"] for case in cases])
    for row, case in enumerate(cases):
        original = figure.add_subplot(grid[row, 0])
        zoom = figure.add_subplot(grid[row, 1])
        vmin, vmax = np.percentile(case["roi_axial"], [2, 99.5])
        aspect = case["spacing"][1] / case["spacing"][0]
        for axis, pixels in ((original, case["original_axial"]), (zoom, case["roi_axial"])):
            axis.imshow(pixels.T, cmap="gray", origin="lower", interpolation="nearest",
                        vmin=vmin, vmax=vmax, aspect=aspect)
            axis.set_axis_off()

        x, y = case["start"][:2] - 0.5
        width, height = case["size"][:2]
        original.add_patch(Rectangle((x, y), width, height, fill=False, linewidth=1.4, edgecolor="#61e4df"))
        labels = case["label_axial"].T
        overlay = np.dstack((PALETTE[labels] / 255, 0.72 * (labels > 0)))
        zoom.imshow(overlay, origin="lower", interpolation="nearest", aspect=aspect)

        vertices = case["meshes"][1][0]
        center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
        bounds = np.column_stack((center - half_extent, center + half_extent))
        for index, (vertices, faces, colors) in enumerate(case["meshes"]):
            surface = figure.add_subplot(grid[row, index + 2], projection="3d", computed_zorder=False)
            surface.add_collection3d(Poly3DCollection(vertices[faces], facecolors=colors[faces].mean(axis=1) / 255,
                                                     linewidths=0, shade=True))
            surface.set(xlim=bounds[0], ylim=bounds[1], zlim=bounds[2],
                        box_aspect=tuple(half_extent), facecolor=background)
            surface.set_proj_type("ortho")
            surface.view_init(elev=62, azim=-75)
            surface.set_axis_off()
            if index == 0:
                surface.text2D(0.5, 0.02, f"{case['coverage']:.1%} of labeled voxels", ha="center",
                               transform=surface.transAxes, fontsize=9, color="#435a65")

            viewer.add_trace(go.Mesh3d(
                x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2], vertexcolor=colors,
                lighting={"ambient": 0.66, "diffuse": 0.7, "specular": 0.12},
                hoverinfo="skip", name=case["name"], visible=index == 0,
            ), row=1, col=row + 1)

        position = original.get_position()
        figure.text(0.066, (position.y0 + position.y1) / 2, case["name"], fontsize=14,
                    color="#12303d", fontweight="bold", va="center")
        viewer.update_scenes(
            xaxis={"title": "R (mm)", "range": bounds[0].tolist()},
            yaxis={"title": "A (mm)", "range": bounds[1].tolist()},
            zaxis={"title": "S (mm)", "range": bounds[2].tolist()},
            aspectmode="data", camera={"eye": {"x": 0.35, "y": -1.3, "z": 1.8}}, row=1, col=row + 1,
        )

    used_labels = sorted(set.union(*(case["labels"] for case in cases)))
    legend = [Patch(color=CLASSES[label][1], label=CLASSES[label][0]) for label in used_labels]
    figure.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.068), ncol=7, frameon=False, fontsize=9)
    figure.text(0.066, 0.041, "Source: Yang et al., TopCoW Challenge · Zenodo 15692630. Surfaces are shown in native physical space.",
                fontsize=8.5, color="#435a65")
    figure.savefig(OUTPUT / "preview.png", dpi=155, facecolor=background)
    plt.close(figure)

    html_legend = " ".join(f'<span style="color:{CLASSES[label][1]}">■</span> {CLASSES[label][0]}&nbsp;&nbsp;'
                           for label in used_labels)
    viewer.update_layout(
        title="TopCoW 2024 · Case 001 · Reference-label reconstruction", height=700,
        margin={"t": 135, "b": 94, "l": 20, "r": 20}, paper_bgcolor=background,
        updatemenus=[{
            "type": "buttons", "direction": "right", "x": 0.01, "xanchor": "left", "y": 1.14,
            "buttons": [
                {"label": "Official ROI", "method": "restyle", "args": [{"visible": [True, False, True, False]}]},
                {"label": "Full label", "method": "restyle", "args": [{"visible": [False, True, False, True]}]},
            ],
        }],
    )
    viewer.add_annotation(x=0.5, y=-0.06, xref="paper", yref="paper", showarrow=False, text=html_legend)
    viewer.add_annotation(x=0.5, y=-0.13, xref="paper", yref="paper", showarrow=False,
                          text='Yang et al., TopCoW Challenge · <a href="https://zenodo.org/records/15692630">Source dataset</a>')
    viewer.write_html(OUTPUT / "vessels_3d.html", include_plotlyjs=True, config={"displaylogo": False})


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    render([process_modality("ct", "CTA"), process_modality("mr", "MRA")])


if __name__ == "__main__":
    main()
