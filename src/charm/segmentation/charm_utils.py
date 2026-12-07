import os
import shutil
import tempfile

import cortech
import nibabel as nib
import numpy as np
import numpy.typing as npt
from scipy import ndimage
from scipy.ndimage import gaussian_filter, label

from charm.logging import logger
from charm.segmentation import gems, segmentation_utils
from charm.segmentation._sanlm import sanlm
from charm.segmentation.affine import AffineRegistration, InitializationOptions
from charm.segmentation.io import read_shared_gmm_parameters
from charm.segmentation.samseg import (
    ModelSpecification,
    OptimizationOptions,
    ResolutionLevel,
    Samseg,
)
from charm.subject import SubjectFiles
from charm.surface.brain_surface import mask_from_surface
from charm.utils import nifti
from charm.utils._thickness import calc_thickness
from charm.utils.morphology import (
    dilate_cross,
    dilate_cube,
    erode_cross,
    erode_cube,
    fill_holes,
    open_cross,
    open_cube,
)
from charm.utils.transformations import parallel_affine_transform, resample_vol


def register_atlas_to_input_affine(
    T1,
    template_file_name,
    affine_mesh_collection_name,
    mesh_level1,
    mesh_level2,
    save_path,
    template_coregistered_name,
    init_atlas_settings,
    neck_tissues,
    noneck,
    init_transform=None,
    world_to_world_transform_matrix=None,
    scaling_center=(0.0, -100.0, 0.0),
    k_values=(20.0, 10.0, 5.0),
):
    scales = init_atlas_settings["affine_scales"]
    horizontal_shifts = init_atlas_settings["affine_horizontal_shifts"]
    vertical_shifts = init_atlas_settings["affine_vertical_shifts"]
    neck_search_bounds = init_atlas_settings["neck_search_bounds"]
    ds_factor = init_atlas_settings["downsampling_factor_affine"]

    affine = AffineRegistration(T1, affine_mesh_collection_name, template_file_name)

    options = InitializationOptions(
        pitch_angles=np.deg2rad(init_atlas_settings["affine_rotations"]).tolist(),
        scales=scales,
        scaling_center=scaling_center,
        horizontal_table_shifts=horizontal_shifts,
        vertical_table_shifts=vertical_shifts,
    )

    (
        image_to_image_transform,
        world_to_world_transform,
        optimization_summary,
    ) = affine.register(
        world_to_world=world_to_world_transform_matrix,
        init_transform=init_transform,
        options=options,
        target_downsampled_voxel_spacing=ds_factor,
        noneck=noneck,
        ks=k_values,
    )

    affine.save_results(
        T1,
        template_file_name,
        save_path,
        template_coregistered_name,
        image_to_image_transform,
        world_to_world_transform,
    )
    if world_to_world_transform_matrix is None:
        logger.info("Template registration summary.")
        logger.info(
            f"Number of Iterations: {optimization_summary['numberOfIterations']:d}, "
            f"Cost: {optimization_summary['cost']:f}"
        )

    if not noneck:
        logger.info("Adjusting neck.")
        adjusted = affine.adjust_neck(
            T1,
            template_coregistered_name,
            mesh_level1,
            mesh_level2,
            neck_search_bounds,
            neck_tissues,
            downsampling_target=2.0,
        )
        if adjusted:
            logger.info("Neck adjustment done.")
            return
    else:
        logger.info("No neck, copying meshes over.")

    directory = os.path.dirname(template_coregistered_name)
    shutil.copy(mesh_level1, os.path.join(directory, "atlas_level1.h5"))
    shutil.copy(mesh_level2, os.path.join(directory, "atlas_level2.h5"))


def denoise_input_and_save(input_name, output_name):
    image = nifti.load(input_name)
    # Some images have an extra unit dimension
    denoised = sanlm(image.get_fdata().squeeze(), 3, 1)
    nifti.save(nib.Nifti1Image(denoised, image.affine), output_name)


def init_atlas_affine(t1_scan, mni_template, affine_settings):
    registerer = gems.KvlAffineRegistration(
        affine_settings["translation_scale"],
        affine_settings["max_iter"],
        affine_settings["num_histogram_bins"],
        affine_settings["shrink_factors"],
        affine_settings["bg_value"],
        affine_settings["smoothing_factors"],
        affine_settings["center_of_mass"],
        affine_settings["samp_factor"],
    )
    registerer.read_images(str(t1_scan), str(mni_template))
    registerer.initialize_transform()
    registerer.register()
    trans_mat = registerer.get_transformation_matrix()
    logger.info(trans_mat)
    # ITK returns the matrix mapping the fixed image to the moving image
    return np.linalg.inv(trans_mat)


def estimate_parameters(
    path_to_segment_folder,
    template_coregistered_name,
    path_to_atlas_folder,
    input_images,
    segment_settings,
    gmm_parameters,
    levels=None,
    parameter_filename=None,
):
    if levels is None:
        ds_targets = segment_settings["downsampling_targets"]
        levels = [
            ResolutionLevel(os.path.join(path_to_segment_folder, name), target)
            for name, target in zip(("atlas_level1.h5", "atlas_level2.h5"), ds_targets)
        ]

    specification = ModelSpecification.from_atlas(
        path_to_atlas_folder,
        atlas_file_name=levels[-1].atlas_file_name,
        bias_field_smoothing_kernel_size=segment_settings["bias_kernel_width"],
        brain_masking_smoothing_sigma=segment_settings["background_mask_sigma"],
        brain_masking_threshold=segment_settings["background_mask_threshold"],
        k=segment_settings["mesh_stiffness"],
        use_diagonal_covariances=segment_settings["diagonal_covariances"],
        shared_gmm_parameters=read_shared_gmm_parameters(gmm_parameters),
    )

    logger.info("Starting segmentation.")
    samseg = Samseg(
        input_images,
        path_to_segment_folder,
        template_coregistered_name,
        specification,
        OptimizationOptions(levels),
    )
    samseg.preprocess()
    samseg.fit_model()

    for level, item in enumerate(samseg.optimization_summary):
        logger.info(f"atlasRegistrationLevel{level:d} {item['numberOfIterations']:d} {item['perVoxelCost']:f}")

    return samseg.fitted_model(parameter_filename)


def _upsample(image_name, upsampled_name, segmentation_input_name, form_codes):
    image = nifti.load(image_name)
    resampled, affine, _ = resample_vol(image.get_fdata(caching="unchanged"), image.affine, 0.5, order=1)
    nifti.save(nib.Nifti1Image(resampled.astype(np.float32), affine), segmentation_input_name)

    upsampled = nib.Nifti1Image(resampled, affine)
    set_forms(upsampled, affine, form_codes)
    upsampled.set_data_dtype(np.int16)
    nifti.save(upsampled, upsampled_name)
    return affine


def set_forms(image, affine, form_codes):
    qform_code, sform_code = form_codes
    image.set_qform(affine, qform_code)
    image.set_sform(affine, sform_code)


def post_process_segmentation(
    bias_corrected_image_names,
    upsampled_image_names,
    form_codes,
    tissue_settings,
    csf_factor,
    model,
    transformed_template_name,
    affine_atlas,
    before_morpho_name,
    upper_mask,
    debug=False,
):
    """Writes the upsampled images, and returns the cleaned upsampled tissues and their affine."""
    logger.info("Upsampling bias corrected images.")
    # segment_upsampled reads from files, which needn't be compressed for it
    with tempfile.TemporaryDirectory() as temporary_directory:
        segmentation_inputs = []
        for number, names in enumerate(zip(bias_corrected_image_names, upsampled_image_names)):
            segmentation_inputs.append(os.path.join(temporary_directory, f"upsampled_{number}.nii"))
            affine = _upsample(*names, segmentation_inputs[-1], form_codes)
            if number == 0:
                affine_upsampled = affine
        upsampled_tissues, upper_part = segmentation_utils.segment_upsampled(
            segmentation_inputs,
            tissue_settings,
            model,
            transformed_template_name,
            affine_atlas,
            csf_factor,
        )

    if debug:
        nifti.save(nib.Nifti1Image(upsampled_tissues, affine_upsampled), before_morpho_name)

    upper_part_im = nib.Nifti1Image(upper_part.astype(np.int16), affine_upsampled)
    upper_part_im.set_data_dtype(np.int16)
    nifti.save(upper_part_im, upper_mask)
    del upper_part_im

    upsampled_tissues = _morphological_operations(upsampled_tissues, upper_part, tissue_settings["simnibs_tissues"])
    return upsampled_tissues, affine_upsampled


def _open_components(mask, se, vol_limit, iterations=1):
    """An opening with the full structuring element, which also drops the components of the eroded mask that have at
    most vol_limit voxels. se is the connectivity of the components."""
    return dilate_cube(_components_larger_than(erode_cube(mask, iterations), se, vol_limit), iterations)


def _clean_brain(label_img, tissues, unass, se, se_n):
    brain = (label_img == tissues["WM"]) | (label_img == tissues["GM"])
    unass |= brain ^ dilate_cube(_components_larger_than(erode_cross(brain), se, 10))

    csf = label_img == tissues["CSF"]
    brain_csf = brain | csf
    unass |= csf & ~_open_components(brain_csf, se_n, 80)
    return brain_csf


def _get_skull(label_img, brain_csf, tissues, se_n):
    bone = (label_img == tissues["Compact_bone"]) | (label_img == tissues["Spongy_bone"])
    veins = label_img == tissues["Blood"]
    air_pockets = label_img == tissues["Air_pockets"]
    scalp = label_img == tissues["Scalp"]
    muscle = label_img == tissues["Muscle"]
    eyes = label_img == tissues["Eyes"]

    # Use scalp to clean out noisy skull bits within the scalp
    skull_outer = _open_components(fill_holes(brain_csf | bone | veins | air_pockets), se_n, 50, 2)
    skull_inner = _open_components(fill_holes(bone | scalp | air_pockets | muscle | eyes), se_n, 50, 2)

    dil = bone & skull_outer & skull_inner
    return bone, skull_outer, dil


def _clean_soft_tissues(label_img, unass, skull_outer, tissues, se_n):
    veins = label_img == tissues["Blood"]
    unass |= veins ^ _open_components(veins, se_n, 10)
    eyes = label_img == tissues["Eyes"]
    unass |= eyes ^ _open_components(eyes, se_n, 10)
    muscle = label_img == tissues["Muscle"]
    unass |= muscle ^ open_cube(muscle)

    scalp = label_img == tissues["Scalp"]
    # As in SimNIBS, which passes the number of components to keep, one, as the volume limit
    unass |= scalp & ~_open_components(scalp | skull_outer | eyes | muscle, se_n, 1, 2)


def _ensure_csf(label_img, tissues, upper_part, num_iter1=1, num_iter2=6):
    brain_gm = label_img == tissues["GM"]
    C_BONE = label_img == tissues["Compact_bone"]
    S_BONE = label_img == tissues["Spongy_bone"]
    U_SKIN = (label_img == tissues["Scalp"]) & upper_part

    brain_dilated = dilate_cube(brain_gm, num_iter1)
    overlap = brain_dilated & (C_BONE | S_BONE | U_SKIN)
    label_img[overlap] = tissues["CSF"]

    S_BONE = label_img == tissues["Spongy_bone"]

    CSF_brain = brain_gm | (label_img == tissues["CSF"])
    CSF_brain_dilated = dilate_cube(CSF_brain, num_iter1)
    spongy_csf = CSF_brain_dilated & S_BONE
    upper_part = erode_cube(upper_part, num_iter2)
    skin_csf = CSF_brain_dilated & (label_img == tissues["Scalp"]) & upper_part
    label_img[spongy_csf] = tissues["Compact_bone"]
    label_img[skin_csf] = tissues["Compact_bone"]


def _ensure_skull(label_img, tissues, num_iter=1):
    C_BONE = label_img == tissues["Compact_bone"]
    S_BONE = label_img == tissues["Spongy_bone"]
    bone = C_BONE | S_BONE
    label_img[bone & ~erode_cube(bone, num_iter)] = tissues["Compact_bone"]
    label_img[label_img == tissues["Air_pockets"]] = 0


def _morphological_operations(label_img, upper_part, simnibs_tissues):
    """Smooth the labeling and remove noise, ensure a CSF layer between GM and skull, and make the outer bone layer
    compact bone."""
    # Only the head changes. The steps look at most 6 voxels away, when _ensure_csf erodes upper_part, so the bounding
    # box of the head with a wider margin gives the same result, for a third less work.
    margin = 7
    nonzero = [np.flatnonzero(np.any(label_img, axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
    head = tuple(slice(max(n[0] - margin, 0), n[-1] + margin + 1) for n in nonzero)
    label_img[head] = _clean_up_tissues(
        label_img[head].copy(order="F"), upper_part[head].copy(order="F"), simnibs_tissues
    )
    return label_img


def _clean_up_tissues(label_img, upper_part, simnibs_tissues):
    se = ndimage.generate_binary_structure(3, 3)
    se_n = ndimage.generate_binary_structure(3, 1)
    tissues = {**simnibs_tissues, "BG": 0}
    unass = np.zeros_like(label_img, dtype=bool)
    brain_csf = _clean_brain(label_img, tissues, unass, se, se_n)
    bone, skull_outer, dil = _get_skull(label_img, brain_csf, tissues, se_n)
    # Protect thin areas that would be removed by erosion
    bone_thickness = calc_thickness(dil)

    dil |= bone & (bone_thickness < 3.5) & (bone_thickness > 0)
    del bone_thickness

    unass |= dil ^ bone
    del bone, dil

    logger.info("Cleaning tissues")
    _clean_soft_tissues(label_img, unass, skull_outer, tissues, se_n)

    logger.info("Labeling unassigned voxels")
    # The labeling is uint16, so code the unassigned voxels as 2**16 - 2
    label_unassign = 65534
    label_img[unass] = label_unassign
    label_img = label_unassigned_elements(label_img, label_unassign, [*tissues.values(), label_unassign])

    logger.info("Ensuring CSF between gray matter and skull/blood")
    _ensure_csf(label_img, tissues, upper_part)

    logger.info("Ensuring that the outer skull is compact bone")
    _ensure_skull(label_img, tissues)

    return label_img


def generate_gaussian_kernel(i, ndim, sigma=1, zero_center=False):
    """Generate a gaussian kernel of size `i` in `ndim` dimensions."""
    if i % 2 == 0:
        raise ValueError("Window size must be odd")
    center = ndim * (i // 2,)
    kernel = np.zeros(ndim * (i,), dtype=np.float32)
    kernel[center] = 1
    kernel = gaussian_filter(kernel, sigma)
    kernel /= kernel[center]
    if zero_center:
        kernel[center] = 0
    return kernel


def label_unassigned_elements(label_arr, label_unassign, labels=None, window_size=3, ignore_labels=None) -> np.ndarray:
    """Label unassigned elements in `label_arr`. For each unassigned element,
    find its neighbors within a certain `window_size`, weigh these according
    to their euclidean distance (Gaussian kernel) and assign the label with the
    highest weight.

    PARAMETERS
    ----------
    label_arr : ndarray
        The array
    label_unassign : int
        The label of the unassigned elements.
    labels : array-like | None
        The labels in `label_arr`. If None (default), will be inferred from the
        array using `np.unique`.
    window_size : int
        The size of the neighborhood around each element to consider when
        relabeling.
    ignore_labels : array-like | None
        Do not use these labels when labeling unassigned elements.

    RETURNS
    -------
    labeling : ndarray
        The relabeled array.
    """

    # Finding the indices of the unassigned voxels is slow with fortran ordered
    # arrays
    labeling = label_arr.T if label_arr.flags["F_CONTIGUOUS"] else label_arr

    pad_width = window_size // 2
    kernel = generate_gaussian_kernel(window_size, labeling.ndim, zero_center=True)
    window = kernel.shape
    kernel = kernel.ravel()

    labels = np.unique(labeling) if labels is None else np.unique(labels)
    labels = labels.astype(labeling.dtype)
    n_labels = labels.size
    if label_unassign not in labels:
        raise ValueError("`label_unassign` is not in the provided `labels`")
    if ignore_labels is not None and not np.isin(ignore_labels, labels).all():
        raise ValueError("`ignore_labels` has labels that are not in `labels`")
    ignore_labels = [*([] if ignore_labels is None else ignore_labels), label_unassign]

    # Map the labels to a contiguous range (e.g. [0, 1, 2, 3], not [0, 1, 10, 15])
    is_continuous_labels = labels[-1] - labels[0] + 1 == n_labels
    if is_continuous_labels:
        continuous_labels = labels
        mapped_ignore_labels = np.array(ignore_labels)
        labeling = labeling.copy()  # ensure that we do not modify the input
    else:
        continuous_labels = np.arange(n_labels)
        mapper = np.zeros(labels[-1] + 1, dtype=labeling.dtype)
        mapper[labels] = continuous_labels
        labeling = mapper[labeling]
        mapped_ignore_labels = mapper[ignore_labels]

    is_unassign = np.nonzero(labeling == mapped_ignore_labels[-1])
    while (n_unassign := is_unassign[0].size) > 0:
        labeling_view = np.lib.stride_tricks.sliding_window_view(np.pad(labeling, pad_width, "symmetric"), window)
        unassign_window = labeling_view[is_unassign].reshape(-1, kernel.size)

        # The sum of the kernel over the neighbors with each label
        n_rows = continuous_labels[-1] + 1
        offsets = continuous_labels[0]
        weights = (
            np.bincount(
                (unassign_window.astype(np.int64) - offsets).ravel()
                + np.repeat(np.arange(n_unassign) * (n_rows - offsets), kernel.size),
                np.tile(kernel, n_unassign),
                minlength=n_unassign * (n_rows - offsets),
            )
            .reshape(n_unassign, n_rows - offsets)
            .T
        )
        weights[np.isin(continuous_labels, mapped_ignore_labels)] = 0

        # Ties go to the lowest label. This is arbitrary, but it is what argmax does.
        new_label = continuous_labels[weights.argmax(0)]
        valid = weights.sum(0) > 0
        invalid = ~valid

        labeling[tuple(i[valid] for i in is_unassign)] = new_label[valid]
        is_unassign = tuple(i[invalid] for i in is_unassign)

        if is_unassign[0].size == n_unassign:
            logger.warning(
                "Some elements could not be labeled (probably because they are surrounded by labels in `ignore_labels`)"
            )
            break

    if not is_continuous_labels:
        labeling = labels[labeling]
    return labeling.T if label_arr.flags["F_CONTIGUOUS"] else labeling


def _components_larger_than(vol, se, vol_limit):
    """The connected components of a binary volume that have more than vol_limit voxels, as a mask. se is the
    structuring element that defines their connectivity."""
    # Labeling and indexing are several times faster in C order. Components are the same in the transpose of the
    # volume and the structuring element.
    transposed = vol.flags["F_CONTIGUOUS"] and not vol.flags["C_CONTIGUOUS"]
    if transposed:
        vol, se = vol.T, np.transpose(se)
    vol_lbl = label(vol, se)[0]
    region_size = np.bincount(vol_lbl.ravel())
    region_size[0] = 0  # disregard background (label=0)
    retained = (region_size > vol_limit)[vol_lbl]
    return retained.T if transposed else retained


def register_t1_t2(fixed_image, moving_image, output_image):
    registerer = gems.KvlRigidRegistration()
    registerer.read_images(fixed_image, moving_image)
    registerer.initialize_transform()
    registerer.register()
    registerer.write_out_result(output_image)

    # ITK writes a header of its own. The image is saved again with the affine of the fixed image, as the other
    # images of the subject are.
    registered = nifti.load(output_image).get_fdata(dtype=np.float32)
    nifti.save(nib.Nifti1Image(registered, nifti.load(fixed_image).affine), output_image)


def read_freesurfer_lut(filename):
    value, name, r, g, b, a = np.loadtxt(filename, dtype=str, unpack=True)
    return value.astype(int), name, np.stack((r, g, b, a), axis=1).astype(int)


def update_labeling_from_cortical_surfaces(
    m2m: SubjectFiles,
    protect: dict[str, list],
    tissue_mapping: dict[str, int],
):
    """Relabel the tissue labeling using the estimated white and pial surfaces. For example, gray matter outside the
    pial surface becomes CSF. Subcortical structures and the cerebellum are protected from relabeling.

    Parameters
    ----------
    m2m : SubjectFiles
        SubjectFiles object of the subject directory.
    protect : dict
        The following keys are required (as strings)
            gm_to_csf
                Tissues to protect when relabeling gray matter outside pial
                surface to CSF
            wm_to_gm
                Tissues to protect when relabeling white matter outside white
                matter surface to gray matter.
            gm_to_wm
                Tissues to protect when relabeling gray matter inside white
                matter surface to white matter.
            csf_to_gm
                Tissues to protect when relabeling CSF inside pial surface to
                gray matter.
    tissue_mapping : dict
        The mapping of SimNIBS tissue names to numbers.
    """

    sm_label_img = nifti.load(m2m.tissue_labeling_upsampled)
    # In C order, like the surface masks and the resampled labeling. Mixing orders doubled the time of the relabeling.
    sm_label_data = np.ascontiguousarray(np.asanyarray(sm_label_img.dataobj))

    # The full SAMSEG labeling decides which regions to protect. Its labels are stored as floats, and np.isin is
    # several times faster on integers.
    fs_label_img = nifti.load(m2m.labeling)
    to_labeling = np.linalg.inv(fs_label_img.affine) @ sm_label_img.affine
    fs_label_data = parallel_affine_transform(
        np.asanyarray(fs_label_img.dataobj), to_labeling[:3, :3], to_labeling[:3, 3], sm_label_img.shape, order=0
    ).astype(np.uint16)

    white_surf_mask = mask_from_surface(*_load_cortical_surface(m2m, "white"), sm_label_img.affine, sm_label_img.shape)
    pial_surf_mask = mask_from_surface(*_load_cortical_surface(m2m, "pial"), sm_label_img.affine, sm_label_img.shape)

    sm_label_data = relabel_from_surface_masks(
        sm_label_data,
        fs_label_data,
        white_surf_mask,
        pial_surf_mask,
        protect,
        tissue_mapping,
    )

    sm_label_img_updated = nib.Nifti1Image(sm_label_data, sm_label_img.affine)
    nifti.save(sm_label_img_updated, m2m.tissue_labeling_upsampled)


def _load_cortical_surface(m2m: SubjectFiles, name: str):
    """The vertices in scanner RAS and the faces of a surface, with both hemispheres joined."""
    vertices, faces, n_vertices = [], [], 0
    for hemi in m2m.hemispheres:
        # Only the arrays are read, and checking the topology takes a second
        surface = cortech.Surface.from_file(m2m.get_surface(hemi, name), check_topology=False)
        vertices.append(surface.to_scanner_ras())
        faces.append(surface.faces + n_vertices)
        n_vertices += surface.n_vertices
    return np.concatenate(vertices), np.concatenate(faces)


def relabel_from_surface_masks(
    label_image: npt.NDArray,
    protect_labeling: npt.NDArray,
    white_surf_mask: npt.NDArray,
    pial_surf_mask: npt.NDArray,
    protect: dict[str, list[int]],
    tissue_mapping: dict[str, int],
):
    """The behavior of this function for WM and GM in bone, skin etc. is not
    well defined.

    Parameters
    ----------
    label_image
        Label image to be corrected.
    protect_labeling
        Label image from which areas to be "protected" are derived.
    white_surf_mask:
        Mask where all voxels inside the white matter surface is True.
    pial_surf_mask:
        Mask where all voxels inside the gray matter surface (also incl. those
        inside the white_surf_mask) is True.
    protect:
        Mapping of tissues to protect (labels refer to those in
        `protect_labeling`).
    tissue_mapping:
        Mapping of tissue names to tissue labels where the labels refer to
        those in `label_image`.

    Returns
    -------
    The corrected labeling image.
    """

    white_surf_mask = open_cross(white_surf_mask)

    wm_extra_mask = dilate_cross(np.isin(protect_labeling, protect["wm_to_gm"]), 2)

    pial_surf_mask = open_cross(pial_surf_mask)

    gm_extra_mask = dilate_cross(np.isin(protect_labeling, protect["gm_to_csf"]), 2)

    # Subcortical structures must not become WM
    wm_ignore_mask = dilate_cross(np.isin(protect_labeling, protect["gm_to_wm"]), 2)

    # Leave CSF and blood next to bone alone to keep a layer of CSF
    bone = np.isin(label_image, (tissue_mapping["Compact_bone"], tissue_mapping["Spongy_bone"]))
    dilated_bone = dilate_cube(bone)
    csf_blood_mask_shrunk = np.isin(label_image, (tissue_mapping["CSF"], tissue_mapping["Blood"])) & ~dilated_bone
    csf_ignore_mask = np.isin(protect_labeling, protect["csf_to_gm"])

    # The order of these steps matters

    # GM (inside WM surface but not subcortical) to WM
    replace = (label_image == tissue_mapping["GM"]) & white_surf_mask & ~wm_ignore_mask
    label_image[replace] = tissue_mapping["WM"]
    # CSF/blood (inside WM surface but not subcortical nor ventricles) to WM
    replace = csf_blood_mask_shrunk & white_surf_mask & ~csf_ignore_mask & ~wm_ignore_mask
    label_image[replace] = tissue_mapping["WM"]
    # WM (outside WM surface but not cerebellar WM, brainstem etc.) to GM
    replace = (label_image == tissue_mapping["WM"]) & ~(white_surf_mask | wm_extra_mask)
    label_image[replace] = tissue_mapping["GM"]

    # CSF/blood (inside GM surface but not inside WM surface nor ventricles) to GM
    replace = csf_blood_mask_shrunk & pial_surf_mask & ~white_surf_mask & ~csf_ignore_mask
    label_image[replace] = tissue_mapping["GM"]
    # GM (outside GM surface but not subcortical, cerebellar GM etc.) to CSF
    replace = (label_image == tissue_mapping["GM"]) & ~(pial_surf_mask | gm_extra_mask)
    label_image[replace] = tissue_mapping["CSF"]

    return label_image
