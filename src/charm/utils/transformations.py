"""
Linear and non-linear transformations.

    Derived from the SimNIBS package.
    Please check on www.simnibs.org how to cite our work in publications.
    Copyright (C) 2020 Kristoffer H Madsen, Guilherme B Saturnino, Axel Thielscher

    This program is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program.  If not, see <http://www.gnu.org/licenses/>.
"""

import warnings
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
import scipy.ndimage

from charm.mesh.element_tags import ElementTags
from charm.utils import nifti
from charm.utils.csv_reader import read_csv_positions, write_csv_positions


def apply_affine(affine, points):
    """The (n, 3) points transformed by a 4x4 affine."""
    # Not as a matrix product. OpenBLAS runs one with this many rows on every thread, which leaves the process with
    # buffers of several times the size of the points. This costs a few milliseconds per million points instead.
    return np.einsum("ij,nj->ni", affine[:3, :3], points) + affine[:3, 3]


def volumetric_nonlinear(
    image,
    deformation,
    target_space_affine=None,
    target_dimensions=None,
    intorder=1,
    fix_boundary_zeros=True,
):
    """Apply a volumetric non-linear transformation.

    Parameters
    --------
    image: tuple
        tuple (ndarray, affine) with the data to be transformed
    deformation: tuple
        tuple (ndarray, affine) with deformation field. The deformation field is in the
        target space and specifies in each voxel the equivalent coordinates (x, y, z)
        of the original space
    target_space_affine: ndarray (Optional)
        4x4 matrix with the voxel indices to (x, y, z) coordinates in the target space.
        Default: same as the deformation field
    target_dimensions: array (Optional)
        Dimensions of volume in the final image. Default: same as the deformation field
    intorder: int (Optional)
        Order of interpolation. See the documentation for the
        scipy.ndimage.map_coordinates function. Default=1
    fix_boundary_zeros: bool (Optional)
        Whether to set the zero vectors at the boundaries of the deformation
        field to Inf, which places them outside the image (Default: True)

    Returns
    ------
    outdata: ndarray
        ndarray corresponding to the transformed image
    """
    im_data, im_affine = image
    df_data, df_affine = deformation
    if df_data.ndim > 4:
        df_data = df_data.squeeze()

    # Boundaries of deformation fields sometimes contain (0, 0, 0) vectors.
    if fix_boundary_zeros:
        df_data = _fix_boundary_zeros(df_data)

    if target_dimensions is None:
        target_dimensions = df_data.shape[:3]

    inv_im_affine = np.linalg.inv(im_affine)
    if target_space_affine is not None and not np.allclose(target_space_affine, df_affine):
        target_voxels = np.indices(target_dimensions, dtype=float).reshape(3, -1)
        to_df_voxels = np.linalg.solve(df_affine, target_space_affine)
        t = to_df_voxels[:3, :3] @ target_voxels + to_df_voxels[:3, 3, None]
        voxvals = np.array(
            [
                scipy.ndimage.map_coordinates(
                    df_data[..., i], t, output=np.float32, order=1, mode="constant", cval=np.inf
                )
                for i in range(3)
            ]
        )
    else:
        voxvals = df_data.reshape(-1, 3).T

    # Positions outside of the field are infinite, and times a zero of the affine they are nan. Infinity is always
    # outside the volume, and what map_coordinates does with nan is unclear.
    with np.errstate(invalid="ignore"):
        coords = inv_im_affine[:3, :3] @ voxvals + inv_im_affine[:3, 3, None]
    coords[np.isnan(coords)] = np.inf
    return _interpolate(im_data, coords, intorder, target_dimensions)


def _fix_boundary_zeros(df_data):
    """Set the zero vectors outside the filled nonzero region of a deformation field to Inf."""
    if df_data.ndim != 4 or df_data.shape[3] != 3:
        raise ValueError(f"A deformation field has shape (x, y, z, 3), got {df_data.shape}")

    mask_imgregion = scipy.ndimage.binary_fill_holes(~np.all(df_data == 0, axis=3))
    df_data[~mask_imgregion, :] = np.inf
    return df_data


def _interpolate(im_data, coords, intorder, outdim):
    squeeze = im_data.ndim == 3
    if squeeze:
        im_data = im_data[..., None]
    outdata = np.stack(
        [
            scipy.ndimage.map_coordinates(
                im_data[..., i], coords, output=im_data.dtype, order=intorder, mode="constant", cval=0.0
            )
            for i in range(im_data.shape[3])
        ],
        axis=-1,
    ).reshape(*outdim, im_data.shape[3])
    return outdata[..., 0] if squeeze else outdata


def nifti_transform(image, warp, ref, out=None, order=1):
    """Transform an image to the reference space using the given warp.

    Parameters
    --------
    image: tuple
        (data, affine) pair of the image
    warp: str
        Name of a nifti file where each voxel holds the coordinates (x, y, z) in the original space
    ref: str
        Name of reference file. The output will be in the same space
        as the reference (same affine transformation and same dimensions)
    out: str (optional)
        If not None, the result will be written to this file as a nifti
    order: int (optional)
        Interpolation order to be used. Default: 1

    Returns
    ------
    img: nibabel.Nifti1Image
        Nibabel image object with transformed field
    """
    im_data, im_affine = image
    im_data = np.nan_to_num(np.asarray(im_data), copy=False)
    reference_nifti = nifti.load_nifti(ref)
    warp_nifti = nifti.load(warp)
    transformed = volumetric_nonlinear(
        (im_data, im_affine),
        (np.asanyarray(warp_nifti.dataobj), warp_nifti.affine),
        target_space_affine=reference_nifti.affine,
        target_dimensions=reference_nifti.shape[:3],
        intorder=order,
    )

    img = nib.Nifti1Image(transformed, reference_nifti.affine)
    img.header.set_xyzt_units(reference_nifti.header.get_xyzt_units()[0])
    img.header.set_qform(reference_nifti.header.get_qform(), code=2)
    img.update_header()

    if transformed.dtype == np.float64:
        img.set_data_dtype(np.float32)

    if out is not None:
        nifti.save(img, out)

    return img


def coordinates_nonlinear(coordinates, deformation, intorder=1):
    """Apply a non-linear transformation to coordinates.

    Parameters
    --------
    coordinates: nx3 ndarray
        ndarray with coordinates to be transformed
    deformation: tuple
        tuple (ndarray, affine) with deformation field. The deformation field specifies
        in each voxel the coordinates (x, y, z) of the target space. This is the opposite
        transformation from the one used in the volumetric transform
    intorder: int
        Order of interpolation. See the documentation for the
        scipy.ndimage.map_coordinates function

    Returns
    ------
    coordinates_transformed: nx3 ndarray
        ndarray corresponding to the transformed coordinates. If outside the volume, will
        return the transformation of the closest coordinate inside the volume
    """
    coordinates = np.atleast_2d(coordinates)
    if coordinates.shape[1] != 3:
        raise ValueError("Input coordinates should have a nx3 format")

    df_data, df_affine = deformation
    df_data = df_data.squeeze()

    iM = np.linalg.inv(df_affine)
    t = iM[:3, :3] @ coordinates.T + iM[:3, 3, None]
    return np.stack(
        [
            scipy.ndimage.map_coordinates(df_data[..., i], t, output=np.float32, order=intorder, mode="nearest")
            for i in range(3)
        ],
        axis=1,
    )


def warp_coordinates(coordinates, mni2conf_nonl, out_name, out_geo, mesh, skin_tag=None):
    """Warp positions from MNI space to the subject scalp.

    Parameters
    ------------
    coordinates: str
        Name of the csv file with the positions in MNI space
    mni2conf_nonl: str or tuple
        Name of the non-linear MNI to subject deformation field, or its (data, affine)
    out_name: str
        Name of the output csv file
    out_geo: str
        Name of the output geo file, for visualization
    mesh: charm.mesh.msh.Msh
        Mesh with the surface to project the positions onto
    skin_tag: int
        Tag of that surface. Default: ElementTags.SCALP_TH_SURFACE
    """
    if skin_tag is None:
        skin_tag = ElementTags.SCALP_TH_SURFACE

    type_, coordinates, extra, name, extra_cols, header = read_csv_positions(coordinates)

    if isinstance(mni2conf_nonl, tuple):
        warp = mni2conf_nonl
    else:
        image = nifti.load(mni2conf_nonl)
        warp = (np.asanyarray(image.dataobj), image.affine)

    def to_scalp(points):
        return mesh.project_points_on_surface(coordinates_nonlinear(points, warp), surface_tags=skin_tag)

    transformed_coords = to_scalp(coordinates)

    # Electrodes may also carry a point that defines their orientation
    with_pos_y = [i for i, e in enumerate(extra) if e is not None]
    if with_pos_y:
        pos_y = to_scalp(np.array([extra[i] for i in with_pos_y]))
        for i, y in zip(with_pos_y, pos_y, strict=True):
            extra[i] = y

    write_csv_positions(out_name, type_, transformed_coords, name, extra, extra_cols, header)
    csv_to_geo(out_name, out_geo)


def csv_to_geo(fn_csv, fn_out):
    """Write a .geo file based on a .csv file.

    Parameters
    -------
    fn_csv: str
       name of csv file
    fn_out: str
        name of output geo file
    """
    _, coordinates, extra, name, _, _ = read_csv_positions(fn_csv)

    def join(values):
        return ", ".join(str(v) for v in values)

    lines = ['View""{']
    for c, e, n in zip(coordinates, extra, name, strict=True):
        lines.append(f"SP({join(c)}){{0}};")
        if e is not None:
            lines.append(f"SL({join(c)}, {join(e)}){{0, 0}};")
        if n is not None:
            lines.append(f'T3({join(c + [0.0, 0.0, 5.0])}, 0){{"{n}"}};')
    lines += [
        "};",
        "myView = PostProcessing.NbViews-1;",
        "View[myView].PointType=1;",
        "View[myView].PointSize=6;",
        "View[myView].LineType=1;",
        "View[myView].LineWidth=2;",
    ]

    with open(fn_out, "w") as f:
        f.write("\n".join(lines) + "\n")


def get_vox_size(affine):
    """Return the voxel sizes of an affine transformation."""
    return np.linalg.norm(affine[:3, :3], axis=0)


def crop_vol(vol, affine, mask, thickness_boundary=0):
    """Crop vol to the bounding box of mask and adjust the affine to match.

    Parameters
    ------------
    vol: 3D np.ndarray
        Volume to be cropped

    affine: 4x4 np.ndarray
        Affine transformation from the original volume to world space

    mask: 3D np.ndarray of floats
        Volume defining the bounding box

    thickness_boundary: float (optional)
        Thickness (in mm) to add to each side of the bounding box defined by the mask.
        Default: 0

    Returns
    ---------
    cropped_vol: 3D np.ndarray
        Cropped volume

    new_affine: 4x4 np.ndarray
        Affine transformation from the cropped volume to world space

    bound_box: 3x2 np.ndarray
        Bounding box used to crop the volume
    """
    # The indices of every voxel of the mask would take several times the memory of the volume
    non_zero = [np.flatnonzero(mask.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
    bound_box = np.array([(nz[0], nz[-1]) for nz in non_zero], dtype=int)

    margin = (thickness_boundary / get_vox_size(affine)).astype(int)
    bound_box[:, 0] = np.maximum(bound_box[:, 0] - margin, 0)
    bound_box[:, 1] = np.minimum(bound_box[:, 1] + margin, np.array(vol.shape[:3]) - 1)

    cropped_vol = vol[tuple(slice(low, high + 1) for low, high in bound_box)]

    new_affine = affine.copy()
    new_affine[:3, 3] += affine[:3, :3] @ bound_box[:, 0]
    return cropped_vol, new_affine, bound_box


def pad_vol(vol, affine, voxel_pad):
    """Pad vol with voxel_pad zero voxels on every side and adjust the affine to match.

    Parameters
    ------------
    vol: 3D np.ndarray
        Volume to be padded

    affine: 4x4 np.ndarray
        Affine transformation from the original volume to world space

    voxel_pad: int
        The number of voxels the volume will be padded with all around

    Returns
    ---------
    padded_vol: 3D np.ndarray
        Padded volume

    new_affine: 4x4 np.ndarray
        Affine transformation from the padded volume to world space
    """
    padded_vol = np.pad(vol, voxel_pad)
    new_affine = np.copy(affine)
    new_affine[:3, 3] = affine[:3, :3] @ np.full(3, -voxel_pad) + affine[:3, 3]
    return padded_vol, new_affine


def resample_vol(vol, affine, target_res, order=1, mode="nearest"):
    """Change the resolution of the volume.

    Parameters
    -------------
    vol: 3D np.ndarray
        Volume to have the resolution changed

    affine: 4x4 np.ndarray
        Affine transformation from the original volume to world space

    target_res: 3x1 ndarray
        Target resolution

    order: int (optional)
        Interpolation order. Default: 1
        see: https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.affine_transform.html#scipy.ndimage.affine_transform

    mode: str (optional)
        How to handle boundaries. Default: 'nearest'
        see https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.affine_transform.html#scipy.ndimage.affine_transform

    Returns
    ------------
    resampled: 3D np.ndarray
        Resampled volume

    new_affine: 4x4 np.ndarray
        Affine transformation from the resampled volume to world space

    original_res: 3x1 ndarray
        Resolution of the ORIGINAL image (before resampling)
    """
    original_res = get_vox_size(affine)

    transform = np.ravel(target_res) / original_res
    new_affine = affine.astype(float)
    new_affine[:3, :3] *= transform
    # Keep the outer corner of the volume in place by solving
    # R*(-0.5, -0.5, -0.5) + t  = R'*(-0.5, -0.5, -0.5) + t'
    corner = np.full(3, -0.5)
    new_affine[:3, 3] += affine[:3, :3] @ corner - new_affine[:3, :3] @ corner
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        resampled = parallel_affine_transform(
            vol,
            transform,
            # the voxel coordinates define the center of the voxels
            (transform - 1) / 2.0,
            (vol.shape / transform).astype(int),
            order=order,
            mode=mode,
        )

    return resampled, new_affine, original_res


def parallel_affine_transform(data, matrix, offset, output_shape, **kwargs):
    """scipy.ndimage.affine_transform of a 3D volume into a new array, in slabs along the first axis that run in
    parallel. The matrix is 3x3, or the diagonal of one."""
    matrix = np.asarray(matrix, dtype=float)
    first_column = matrix[:, 0] if matrix.ndim == 2 else np.array([matrix[0], 0.0, 0.0])
    output_shape = tuple(int(n) for n in output_shape)
    output = np.empty(output_shape, dtype=data.dtype)

    def transform_slab(start):
        stop = min(start + 16, output_shape[0])
        scipy.ndimage.affine_transform(
            data,
            matrix,
            offset=offset + start * first_column,
            output_shape=(stop - start, *output_shape[1:]),
            output=output[start:stop],
            **kwargs,
        )

    # scipy releases the GIL, and each output voxel depends on its own coordinates only
    with ThreadPoolExecutor() as executor:
        list(executor.map(transform_slab, range(0, output_shape[0], 16)))
    return output
