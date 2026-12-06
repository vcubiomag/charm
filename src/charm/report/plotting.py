import os

import matplotlib as mpl
import nibabel as nib
import numpy as np
from scipy import ndimage

from charm.report import brainsprite_helper
from charm.resources import templates
from charm.utils import nifti
from charm.utils.morphology import erode_cross

cmaplist_final = [
    (0, 0, 0, 0),
    (30 / 255, 30 / 255, 30 / 255, 1.0),
    (255 / 255, 255 / 255, 255 / 255, 1.0),
    (104 / 255, 163 / 255, 255 / 255, 1.0),
    (255 / 255, 239 / 255, 179 / 255, 1.0),
    (255 / 255, 166 / 255, 133 / 255, 1.0),
    (255 / 255, 240 / 255, 0, 1.0),
    (255 / 255, 239 / 255, 179 / 255, 1.0),
    (255 / 255, 138 / 255, 57 / 255, 1.0),
    (0, 65 / 255, 142 / 255, 1.0),
]


cmaplist_affine = [
    (0, 0, 0, 0),
    (0, 0, 0, 0),
    (0, 0, 0, 0),
    (0, 0, 0, 0),
    (0, 0, 0, 0),
    (255 / 255, 166 / 255, 133 / 255, 1.0),
    (255 / 255, 239 / 255, 179 / 255, 1.0),
]

cmap_final = mpl.colors.LinearSegmentedColormap.from_list("final_segmentation", cmaplist_final, len(cmaplist_final))

cmap_affine = mpl.colors.LinearSegmentedColormap.from_list("template", cmaplist_affine, len(cmaplist_affine))


def _registration_overlay(T2):
    image = nifti.load(T2)
    data = image.get_fdata()
    data = (data - np.min(data)) / np.ptp(data)
    edges = ndimage.generic_gradient_magnitude(data, ndimage.sobel, mode="constant")
    edges = np.minimum(edges, np.percentile(edges, 95))
    edges /= edges.max()
    # Keep only the strongest edges: map 0.7 to 0 and the max of 1 to 0.9.
    edges = 3 * (edges - 0.7)
    edges[edges < 0] = np.nan
    return nib.Nifti1Image(np.squeeze(edges), image.affine)


def _final_overlay(labeling, labels=(1, 2, 3, 6, 9, 8, 7, 5), medfilter_size=None):
    """The outline of each label, drawn in order so that the first ones are on top."""
    tissues = nifti.load(labeling)
    tissues_buffer = np.round(np.squeeze(tissues.get_fdata()))
    if medfilter_size is not None:
        tissues_buffer = ndimage.median_filter(tissues_buffer, size=medfilter_size)
    # In the memory order of the image, which is Fortran's. Mixing orders made each step stride across memory.
    tissue_mask = np.zeros_like(tissues_buffer, dtype=bool)
    label_buffer = np.zeros_like(tissues_buffer)
    for label in labels:
        tissue_mask |= tissues_buffer == label
        label_buffer[tissue_mask & ~erode_cross(tissue_mask) & (label_buffer == 0)] = label

    return nib.Nifti1Image(np.uint16(label_buffer), tissues.affine)


def _cap_intensities(im):
    image = nifti.load(im)
    data = image.get_fdata()
    data = np.clip(data, *np.percentile(data, [1, 99]))
    return nib.Nifti1Image(np.squeeze((data - np.min(data)) / np.ptp(data)), image.affine)


def viewer(sub_files, page):
    """Fill page with a viewer of the scans and labels of the subject."""
    names = []
    imgs = []
    cmaps = []
    interpolation_order = []
    select = [0, 0]
    if os.path.exists(sub_files.reference_volume):
        imgs.append(_cap_intensities(sub_files.reference_volume))
        cmaps.append(mpl.colormaps["gray"])
        interpolation_order.append(1)
        names.append("Reference volume (T1)")

    if os.path.exists(sub_files.T2_reg):
        imgs.append(_cap_intensities(sub_files.T2_reg))
        cmaps.append(mpl.colormaps["gray"])
        interpolation_order.append(1)
        names.append("T2 volume")
        imgs.append(_registration_overlay(sub_files.T2_reg))
        cmaps.append(mpl.colormaps["inferno"])
        interpolation_order.append(1)
        names.append("T2 registration overlay")
        select[1] = len(imgs) - 1

    if os.path.exists(sub_files.template_coregistered):
        imgs.append(_final_overlay(sub_files.template_coregistered, labels=(6, 5), medfilter_size=5))
        cmaps.append(cmap_affine)
        interpolation_order.append(0)
        names.append("Coregistered template")
        select[1] = len(imgs) - 1

    if os.path.exists(sub_files.final_labels):
        imgs.append(_final_overlay(sub_files.final_labels))
        cmaps.append(cmap_final)
        interpolation_order.append(0)
        names.append("Tissue labels")
        select[1] = len(imgs) - 1

    return brainsprite_helper.viewer_html(
        imgs,
        cmaps,
        interpolation_order,
        page,
        templates.jquery,
        templates.brainsprite,
        names=names,
        select=select,
    )
