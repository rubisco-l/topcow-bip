"""Generate case 001 figures from the experiment arrays."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

INK = "#132b34"
TEAL = "#158672"
CYAN = "#53d5cc"
ORANGE = "#f6a751"
PURPLE = "#aa85da"
BG = "#f5f7f6"


def new_grid(rows, cols, size):
    fig, axes = plt.subplots(rows, cols, figsize=size, squeeze=False, facecolor=BG)
    fig.subplots_adjust(left=0.017, right=0.983, top=0.885, bottom=0.035, wspace=0.055, hspace=0.21)
    for ax in axes.flat:
        ax.set_axis_off()
    return fig, axes


def panel(ax, pixels, title, cmap="gray", limits=None, aspect=1):
    settings = {} if limits is None else dict(vmin=limits[0], vmax=limits[1])
    ax.imshow(np.swapaxes(pixels, 0, 1), cmap=cmap, origin="lower", interpolation="nearest", aspect=aspect, **settings)
    ax.set_title(title, fontsize=12.5, color=INK, weight="bold", pad=7)


def save(fig, out, name):
    fig.savefig(out / f"{name}.png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)


def visualize_input(cases, out):
    fig, axes = new_grid(1, 4, (12.8, 3.5))
    for i, (case, ref, denoised, z, region) in enumerate(cases):
        name = ("CTA", "MRA")[i]
        aspect = case["spacing"][1] / case["spacing"][0]
        x, y, start_z = case["start"]
        width, height, _ = case["size"]
        original = case["normalized"][:, :, start_z + z]
        panel(axes[0, 2*i], original, f"{name}  |  Native slice", limits=(0, 1), aspect=aspect)
        axes[0, 2*i].add_patch(Rectangle((x - 0.5, y - 0.5), width, height, fill=False, ec=CYAN, lw=1.7))
        panel(axes[0, 2*i+1], denoised[:, :, z], f"{name}  |  ROI and reference", limits=(0, 1), aspect=aspect)
        axes[0, 2*i+1].contour(ref[:, :, z].T, levels=[0.5], colors=[CYAN], linewidths=0.95, origin=None)
    save(fig, out, "01_input_roi")


def visualize_preprocessing(cases, out):
    fig, axes = new_grid(2, 4, (12.8, 6.0))
    for row, (case, _, denoised, z, region) in enumerate(cases):
        raw = case["raw"][region][:, :, z]
        normalized = case["normalized"][region][:, :, z]
        smooth = denoised[:, :, z]
        name = ("CTA", "MRA")[row]
        vmin, vmax = np.percentile(raw, [1, 99])
        panel(axes[row, 0], raw, f"{name}  |  Raw display", limits=(vmin, vmax))
        panel(axes[row, 1], normalized, "Clipped and scaled", limits=(0, 1))
        panel(axes[row, 2], smooth, "Gaussian, 0.35 mm", limits=(0, 1))
        panel(axes[row, 3], np.abs(smooth - normalized), "|Smooth − scaled|", cmap="magma", limits=(0, 0.18))
    save(fig, out, "02_preprocessing")


def visualize_registration(registered, ct_fixed, ct_ref, z, metrics, out):
    fig, axes = new_grid(2, 4, (13.1, 5.6))
    titles = {"header": "Header only", "roi_center": "ROI center", "rigid": "Rigid MI", "affine": "Affine MI"}
    grayscale = ct_fixed[:, :, z]
    for column, (name, (image, reference)) in enumerate(registered.items()):
        moving = image[:, :, z]
        rgb = np.repeat(grayscale[..., None], 3, axis=2)
        rgb = np.clip(rgb * 0.76 + moving[..., None] * np.array([0.08, 0.38, 0.40]), 0, 1)
        panel(axes[0, column], rgb, titles[name])
        label_dice = metrics["registration"][name]["dice"]
        panel(axes[1, column], grayscale, f"Reference overlap  {label_dice:.3f}", limits=(0, 1))
        axes[1, column].contour(ct_ref[:, :, z].T, levels=[0.5], colors=[ORANGE], linewidths=0.8, origin=None)
        shifted = reference[:, :, z]
        if shifted.any():
            axes[1, column].contour(shifted.T, levels=[0.5], colors=[CYAN], linewidths=0.8, origin=None)
    save(fig, out, "03_registration")


def visualize_enhancement(cases, scores, out):
    fig, axes = new_grid(2, 3, (10.4, 6.2))
    for row, (case, ref, smooth, z, _) in enumerate(cases):
        name, score_name = (("CTA", "cta_frangi"), ("MRA", "mra_native_frangi"))[row]
        vesselness = scores[score_name]
        panel(axes[row, 0], smooth[:, :, z], f"{name}  |  Before, axial", limits=(0, 1))
        panel(axes[row, 1], vesselness[:, :, z], "Frangi, same slice", cmap="magma", limits=(0, 1))
        panel(axes[row, 2], vesselness.max(axis=2), "Frangi, axial MIP", cmap="magma", limits=(0, 1))
    save(fig, out, "04_enhancement")

    fig, axes = new_grid(1, 3, (11.0, 3.55))
    for ax, (key, title) in zip(axes[0], (("cta_frangi", "CTA vesselness"), ("mra_registered_frangi", "MRA on CTA grid"),
                                        ("fusion_frangi", "Equal-weight fusion"))):
        panel(ax, scores[key].max(axis=2), title, cmap="magma", limits=(0, 1))
    save(fig, out, "05_fusion")


def visualize_segmentation(predictions, ct_ref, base, axials, metrics, out):
    fig, axes = new_grid(len(axials), 5, (14, 5.5))
    tags = [("cta_intensity", "CTA intensity"), ("cta_frangi", "CTA Frangi"),
            ("mra_registered_frangi", "MRA on CTA grid"), ("fusion_frangi", "Fusion")]
    cmap = ListedColormap(["#00000000", TEAL, ORANGE, PURPLE])
    for row, z in enumerate(axials):
        panel(axes[row, 0], base[:, :, z], f"Reference  |  ROI z={z}", limits=(0, 1))
        axes[row, 0].contour(ct_ref[:, :, z].T, levels=[0.5], colors=[CYAN], linewidths=0.8, origin=None)
        for col, (key, title) in enumerate(tags, 1):
            pred = predictions[key][:, :, z]
            ref = ct_ref[:, :, z]
            category = (pred & ref) + 2 * (pred & ~ref) + 3 * (ref & ~pred)
            dice = metrics["segmentation"][key]["dice"]
            panel(axes[row, col], base[:, :, z], title if row == 0 else f"3D ROI Dice  {dice:.3f}", limits=(0, 1))
            axes[row, col].imshow(category.T, origin="lower", interpolation="nearest", cmap=cmap, vmin=0, vmax=3, alpha=0.8)
    save(fig, out, "06_segmentation")


def visualize_region_growth(base, ref, threshold_mask, growth_mask, out):
    fig, axes = new_grid(2, 3, (9.9, 5.6))
    new_foreground = growth_mask & ~threshold_mask
    per_slice = new_foreground.sum(axis=(0, 1))
    primary = int(per_slice.argmax())
    order = np.argsort(per_slice)[::-1]
    second = next((int(z) for z in order if abs(z - primary) >= 4), int(order[1]))
    cmap = ListedColormap(["#00000000", TEAL, ORANGE, PURPLE])
    for row, z in enumerate((primary, second)):
        ref_slice = ref[:, :, z]
        panel(axes[row, 0], base[:, :, z], f"CTA reference  |  ROI z={z}", limits=(0, 1))
        axes[row, 0].contour(ref_slice.T, levels=[0.5], colors=[CYAN], linewidths=0.8, origin=None)
        for col, (mask, title) in enumerate(((threshold_mask, "Otsu only"), (growth_mask, "Otsu seeds + growth")), 1):
            predicted = mask[:, :, z]
            category = (predicted & ref_slice) + 2 * (predicted & ~ref_slice) + 3 * (~predicted & ref_slice)
            panel(axes[row, col], base[:, :, z], title, limits=(0, 1))
            axes[row, col].imshow(category.T, origin="lower", interpolation="nearest", cmap=cmap, vmin=0, vmax=3, alpha=0.8)
    save(fig, out, "09_region_growth")


def mesh_view(ax, mesh, center, ranges, color, background):
    vertices, faces, _ = mesh
    ax.add_collection3d(Poly3DCollection(vertices[faces], facecolors=color, linewidths=0, shade=True))
    bounds = np.column_stack((center - ranges, center + ranges))
    ax.set(xlim=bounds[0], ylim=bounds[1], zlim=bounds[2], box_aspect=tuple(ranges), facecolor=background)
    ax.set_proj_type("ortho")
    ax.view_init(elev=65, azim=-72)
    ax.set_axis_off()


def visualize_meshes(geometry, out):
    vertices = np.concatenate([pair[0][0] for pair in geometry.values()])
    center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
    ranges = np.maximum(1, np.ptp(vertices, axis=0)) * 0.56
    fig = plt.figure(figsize=(12, 4.0), facecolor=BG)
    grid = fig.add_gridspec(1, 3, left=0.01, right=0.99, top=0.89, bottom=0.03, wspace=0.04)
    for i, (name, (mesh, _)) in enumerate(geometry.items()):
        ax = fig.add_subplot(grid[i], projection="3d")
        mesh_view(ax, mesh, center, ranges, (TEAL, "#506783")[i], BG)
        ax.set_title(("CTA Frangi prediction", "CTA manual reference")[i], color=INK, weight="bold", fontsize=13)
    ax = fig.add_subplot(grid[2])
    markers = geometry["prediction"][1]
    projection = markers["skeleton"].any(axis=2).astype(np.uint8)
    projection[(markers["ends"] & ~markers["boundary"]).any(axis=2)] = 2
    projection[(markers["ends"] & markers["boundary"]).any(axis=2)] = 3
    projection[markers["junctions"].any(axis=2)] = 4
    colors = ListedColormap(["#172d34", "#94c0c3", ORANGE, CYAN, PURPLE])
    panel(ax, projection, "Prediction skeleton, axial", cmap=colors, limits=(0, 4))
    save(fig, out, "07_mesh_topology")

    fig = plt.figure(figsize=(6.3, 6.15), facecolor="#112b34")
    ax = fig.add_axes([0, 0.02, 1, 0.98], projection="3d")
    mesh_view(ax, geometry["reference"][0], center, ranges * 0.9, "#70d2c7", "#112b34")
    save(fig, out, "00_cover_reference")


def render_results(ct, mr, registered, scores, predictions, geometry, metrics, out):
    cases = []
    for case in (ct, mr):
        region = tuple(slice(a, a + n) for a, n in zip(case["start"], case["size"]))
        ref = case["ref"][region] > 0
        z = int(ref.sum(axis=(0, 1)).argmax())
        cases.append((case, ref, case["smooth"][region], z, region))
    _, ct_ref, base, z, _ = cases[0]
    n_slices = ct_ref.sum(axis=(0, 1))
    eligible = np.flatnonzero(n_slices >= 0.28 * n_slices.max())
    second_z = int(eligible[np.argmax(np.abs(eligible - z))])

    visualize_input(cases, out)
    visualize_preprocessing(cases, out)
    visualize_registration(registered, base, ct_ref, z, metrics, out)
    visualize_enhancement(cases, scores, out)
    visualize_segmentation(predictions, ct_ref, base, [z, second_z], metrics, out)
    visualize_meshes(geometry, out)
