import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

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
        tissues_buffer = _median_filter(tissues_buffer, medfilter_size)
    # In the memory order of the image, which is Fortran's. Mixing orders made each step stride across memory.
    tissue_mask = np.zeros_like(tissues_buffer, dtype=bool)
    label_buffer = np.zeros_like(tissues_buffer)
    for label in labels:
        tissue_mask |= tissues_buffer == label
        label_buffer[tissue_mask & ~erode_cross(tissue_mask) & (label_buffer == 0)] = label

    return nib.Nifti1Image(np.uint16(label_buffer), tissues.affine)


def _median_filter(data, size, slab=16):
    """ndimage.median_filter of a 3D volume, in slabs along the first axis that run in parallel."""
    output = np.empty_like(data)
    half = size // 2

    def filter_slab(start):
        stop = min(start + slab, len(data))
        # With the neighbors that the slab's own voxels need. The edges of the volume are the volume's.
        low, high = max(start - half, 0), min(stop + half, len(data))
        output[start:stop] = ndimage.median_filter(data[low:high], size=size)[start - low : stop - low]

    # scipy releases the GIL
    with ThreadPoolExecutor() as executor:
        list(executor.map(filter_slab, range(0, len(data), slab)))
    return output


def _cap_intensities(im):
    image = nifti.load(im)
    data = image.get_fdata()
    data = np.clip(data, *np.percentile(data, [1, 99]))
    return nib.Nifti1Image(np.squeeze((data - np.min(data)) / np.ptp(data)), image.affine)


def viewer(sub_files, page):
    """Fill page with a viewer of the scans and labels of the subject."""
    gray, inferno = mpl.colormaps["gray"], mpl.colormaps["inferno"]
    # The name, a function making the image, the color map and the interpolation order of each layer
    layers = []
    select = [0, 0]
    if os.path.exists(sub_files.reference_volume):
        layers.append(("Reference volume (T1)", partial(_cap_intensities, sub_files.reference_volume), gray, 1))

    if os.path.exists(sub_files.T2_reg):
        layers.append(("T2 volume", partial(_cap_intensities, sub_files.T2_reg), gray, 1))
        layers.append(("T2 registration overlay", partial(_registration_overlay, sub_files.T2_reg), inferno, 1))
        select[1] = len(layers) - 1

    if os.path.exists(sub_files.template_coregistered):
        template = partial(_final_overlay, sub_files.template_coregistered, labels=(6, 5), medfilter_size=5)
        layers.append(("Coregistered template", template, cmap_affine, 0))
        select[1] = len(layers) - 1

    if os.path.exists(sub_files.final_labels):
        layers.append(("Tissue labels", partial(_final_overlay, sub_files.final_labels), cmap_final, 0))
        select[1] = len(layers) - 1

    names, makers, cmaps, interpolation_order = (list(column) for column in zip(*layers, strict=True))
    # The filters that take most of the time release the GIL
    with ThreadPoolExecutor() as executor:
        imgs = list(executor.map(lambda make: make(), makers))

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
