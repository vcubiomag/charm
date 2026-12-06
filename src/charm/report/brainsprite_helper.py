#!/usr/bin/env python3
"""
Copyright (C) 2022  Kristoffer H. Madsen, Oula Puonti

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <http://www.gnu.org/licenses/>

The included brainsprite.js uses the MIT License (MIT):

Copyright (c) 2016-2020 Pierre Bellec and the Brainsprite contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import json
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from string import Template

import nibabel as nib
import numpy as np
import scipy.ndimage as ndi
from PIL import Image


def mosaic(data):
    """Paste the sagittal slices of a 3D array into a 2D mosaic.

    If each slice is nz (height) x ny (width) pixels, the mosaic is
    (M x nz) x (N x ny) with M and N roughly equal. Slices go row by row from
    top left to bottom right, and the last row is padded with empty slices.
    """
    nx, ny, nz = data.shape
    nrows = int(np.ceil(np.sqrt(nx)))
    ncolumns = int(np.ceil(nx / nrows))

    tiles = np.zeros((nrows * nz, ncolumns * ny))
    for xx in range(nx):
        row, column = divmod(xx, ncolumns)
        tiles[row * nz : (row + 1) * nz, column * ny : (column + 1) * ny] = data[xx, :, ::-1].T
    return tiles


def _voxel_coordinates(affine, shape):
    """The world coordinates (3, n_voxels) of every voxel of a grid."""
    return affine[:3, :3] @ np.indices(shape, dtype=float).reshape(3, -1) + affine[:3, 3, None]


def resample_world_iso(nii, maxsize=256, order=1):
    """Resample nii to an isotropic grid aligned with the world axes, at most maxsize voxels along each of them."""
    corners = np.array(np.meshgrid(*[[0, n] for n in nii.shape[:3]], [1], indexing="ij")).reshape(4, -1)
    corners = (nii.affine @ corners)[:3]
    low, high = corners.min(axis=1), corners.max(axis=1)
    res = np.max((high - low) / maxsize)
    coord = np.meshgrid(*[np.arange(low[i], high[i], res) for i in range(3)], indexing="ij")
    data = resample_at_coords(nii, coord, coord[0].shape, order)
    affine = np.diag([res, res, res, 1.0])
    affine[:3, 3] = low
    return data, affine, coord


def resample_at_coords(nii, coord, output_shape, order=1):
    """Sample nii at the world coordinates coord with the given interpolation order."""
    iM = np.linalg.inv(nii.affine)
    vox_coord = iM[:3, :3] @ np.array(coord).reshape(3, -1) + iM[:3, 3][:, None]
    data = ndi.map_coordinates(nii.dataobj, vox_coord, order=order)
    return data.reshape(output_shape)


def niis_to_mosaic(niis, interpolation_order, maxsize=256):
    """Resample the volumes onto the grid of the first one and turn each into a mosaic.

    Volumes larger than maxsize voxels along any axis are resampled to an
    isotropic grid. Otherwise the grid is the first volume's, reoriented
    to RAS without resampling. Returns (mosaics, shape of the common grid, affine).
    """
    if np.max(niis[0].shape) > maxsize:
        data0, affine, coord = resample_world_iso(niis[0], order=interpolation_order[0], maxsize=maxsize)
    else:
        canonical = nib.as_closest_canonical(niis[0])
        data0, affine = np.asanyarray(canonical.dataobj), canonical.affine
        coord = _voxel_coordinates(affine, data0.shape)

    data = np.zeros((len(niis), *data0.shape))
    data[0] = data0
    for i in range(1, len(niis)):
        if np.max(niis[0].shape) <= maxsize and np.allclose(niis[0].affine, niis[i].affine):
            data[i] = np.asanyarray(nib.as_closest_canonical(niis[i]).dataobj)
        else:
            data[i] = resample_at_coords(niis[i], coord, data0.shape, order=interpolation_order[i])
    return [mosaic(d) for d in data], data0.shape, affine


def _webp_base64(im):
    buffer = BytesIO()
    # For lossless images the quality is the effort of the encoder. Higher values took longer for files no smaller.
    im.save(buffer, format="WebP", lossless=True, method=6, quality=25)
    return b64encode(buffer.getvalue()).decode("ascii")


def form_brainsprite(imgs, shape, affine, page, js_query_path, brain_sprite_path, names, select=(0, 1)):
    """Fill the viewer placeholders of page with the sprites and scripts of brainsprite."""
    slices = {"X": shape[0], "Y": shape[1], "Z": shape[2]}
    params = {
        "canvas": "3Dviewer",
        "sprite": "spriteImg",
        "overlay": {"sprite": "overlayImg", "nbSlice": slices, "opacity": 1},
        "nbSlice": slices,
        "colorBackground": "#000000",
        "colorFont": "#FFFFFF",
        "crosshair": True,
        "affine": affine.tolist(),
        "flagCoordinates": True,
        "title": None,
        "flagValue": False,
        "numSlice": {axis: n // 2 for axis, n in slices.items()},
    }

    def options(selected):
        return "".join(
            f'<option{" selected" if i == selected else ""} value="img{i}">{name}</option>\n'
            for i, name in enumerate(names)
        )

    with open(js_query_path) as f:
        jquery = f.read()
    with open(brain_sprite_path) as f:
        brainsprite = f.read()

    # The encoder releases the GIL
    with ThreadPoolExecutor() as executor:
        encoded = list(executor.map(_webp_base64, imgs))

    return Template(page).safe_substitute(
        data_base64="".join(
            f'<img id="{name}" class="hidden" src="data:image/webp;base64,{data}" alt="{name}" />\n'
            for data, name in zip(encoded, names, strict=True)
        ),
        dropdown1=options(select[0]),
        dropdown2=options(select[1]),
        params=json.dumps(params),
        js_jquery=jquery,
        js_brainsprite=brainsprite,
    )


def viewer_html(images, color_maps, interpolation_order, page, jquery, brainsprite, names, select=(0, 1)):
    """Page with a brainsprite viewer of the images, overlaid with their color maps."""
    mosaics, shape, affine = niis_to_mosaic(images, interpolation_order, maxsize=256)

    sprites = []
    for img, cmap, order in zip(mosaics, color_maps, interpolation_order, strict=True):
        values = np.uint8(img) if order == 0 else img
        sprites.append(Image.fromarray(np.uint8(cmap(values) * 255)))

    return form_brainsprite(sprites, shape, affine, page, jquery, brainsprite, names=names, select=select)
