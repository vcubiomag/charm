import contextlib
import itertools
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import numpy.typing as npt
from threadpoolctl import threadpool_limits

from charm import __version__
from charm.logging import (
    console_logging_enabled,
    log_to_file,
    log_uncaught_exceptions,
    logger,
    stage_initializer,
)
from charm.mesh.element_tags import ElementTags
from charm.mesh.io import write_gifti_surface, write_msh
from charm.mesh.meshing import create_mesh
from charm.mesh.msh import ElementData
from charm.report import html_writer
from charm.resources import config_file, templates
from charm.segmentation import charm_utils, gems, segmentation_utils
from charm.settings import read_ini
from charm.subject import HEMISPHERES, SubjectFiles
from charm.surface.worker import spherical_registration
from charm.utils import _thickness, nifti, transformations
from charm.utils.parallel import BackgroundTasks, WorkerProcess
from charm.utils.timing import format_time


@dataclass
class _Atlas:
    template_name: str
    settings: dict
    path: Path
    level1: str
    level2: str
    affine_name: str
    gmm_parameters: str


def run(
    subject_dir: str,
    T1=None,
    T2=None,
    registerT2=False,
    initatlas=False,
    segment=False,
    create_surfaces=False,
    mesh_image=False,
    usesettings=None,
    noneck=False,
    init_transform=None,
    use_transform=None,
    force_qform=False,
    force_sform=False,
    options_str=None,
    debug=False,
):
    """Run the charm pipeline.

    Parameters
    ----------
    subject_dir : str
        Output directory.
    T1 : str
        T1-weighted image.
    T2 : str
        T2-weighted image.
    registerT2 : bool
        Register the T2 to the T1.
    initatlas : bool
        Register the atlas affinely to the input images.
    segment : bool
        Run the volume segmentation.
    create_surfaces : bool
        Create the cortical surfaces and update the label image.
    mesh_image : bool
        Run the tetrahedral meshing.
    usesettings : str
        Settings file to use instead of the packaged charm.ini.
    noneck : bool
        The scans don't include the neck.
    init_transform : path-like
        Space-delimited text file with a 4x4 matrix that takes the MNI template
        to subject space. Initializes the affine registration.
    use_transform : path-like
        Like init_transform, but used instead of the affine registration.
    force_qform, force_sform : bool
        Overwrite the sform with the qform, or the reverse.
    options_str : str
        Command line options to record in the log.
    debug : bool
        Write the results of intermediate steps.
    """
    if force_qform and force_sform:
        raise ValueError("Can't force both q- and s-forms, please use only one of the flags.")

    os.makedirs(subject_dir, exist_ok=True)
    sub_files = SubjectFiles(subpath=str(subject_dir))

    with log_to_file(sub_files.charm_log), log_uncaught_exceptions(), threadpool_limits(_BLAS_THREADS, user_api="blas"):
        start = time.perf_counter()
        logger.info(f"charm version {__version__}")
        logger.info(f"charm run started: {time.asctime()}")
        logger.debug(f"options: {options_str}")

        settings = _read_settings_and_copy(usesettings, sub_files.settings)
        logger.debug(settings)

        if init_transform:
            init_transform = _read_transform(init_transform)
        if use_transform:
            use_transform = _read_transform(use_transform)

        registrations = None
        try:
            # The stages before the mesh run in processes of their own, as the mesh takes the most memory and whatever
            # they leave behind comes on top
            num_threads = settings["general"]["threads"]
            if isinstance(num_threads, int) and num_threads > 0:
                logger.info(f"Using {num_threads} threads, instead of all available.")
            else:
                num_threads = 0
            _set_number_of_threads(num_threads)

            with _stage_worker(sub_files, num_threads, create_surfaces) as surface_worker:
                with _stage_worker(sub_files, num_threads, initatlas or segment) as segmentation_worker:
                    _prepare_inputs(sub_files, T1, T2, registerT2, force_qform, force_sform)

                    os.makedirs(sub_files.segmentation_folder, exist_ok=True)

                    atlas = _setup_atlas(settings["samseg"], sub_files.T2_reg, usesettings)

                    estimated_surfaces = None
                    if segmentation_worker is not None:
                        segmentation_worker.run(
                            _prepare_segmentation,
                            sub_files,
                            settings,
                            atlas,
                            noneck,
                            init_transform,
                            use_transform,
                            initatlas,
                        )
                        # TopoFit needs only the scan and the affine registration, so the surfaces are estimated
                        # alongside the segmentation
                        if surface_worker is not None:
                            estimated_surfaces = surface_worker.submit(
                                _estimate_surfaces, sub_files, settings["surfaces"]
                            )
                        if segment:
                            segmentation_worker.run(_segment, sub_files, settings, atlas, debug)
                if surface_worker is not None:
                    registrations = _create_surfaces(surface_worker, sub_files, settings, atlas, estimated_surfaces)
            if mesh_image:
                _create_mesh(sub_files, settings, debug)
        except BaseException:
            if registrations is not None:
                registrations.cancel()
            raise
        if registrations is not None:
            registrations.wait()
            logger.info("Spherical registrations done")

        logger.info("Creating report")
        html_writer.write_report(sub_files)

        logger.info(f"charm run finished: {time.asctime()}")
        logger.info(f"Total running time: {format_time(time.perf_counter() - start)}")


# OpenBLAS's idle threads spin, which slowed gems and the single-threaded NumPy code between the products by up to 40%,
# and the products gain nothing from more threads. With one thread OpenBLAS takes another code path, which rounds
# differently and changes the segmentation.
_BLAS_THREADS = 2


def _set_number_of_threads(num_threads):
    """Limit gems and TBB, which the thickness and the meshing run on, to num_threads threads if it isn't zero."""
    if num_threads:
        gems.set_number_of_threads(num_threads)
        _thickness.set_number_of_threads(num_threads)


@contextlib.contextmanager
def _stage_worker(sub_files, num_threads, is_needed):
    if not is_needed:
        yield None
        return
    initargs = (sub_files.charm_log, console_logging_enabled(), num_threads)
    with WorkerProcess(_preload, _stage_initializer, initargs) as worker:
        yield worker


def _stage_initializer(log_file, console, num_threads):
    stage_initializer(log_file, console)
    # Unpickling this function imports this module, which loads NumPy's and SciPy's OpenBLAS for the limit to apply to
    threadpool_limits(_BLAS_THREADS, user_api="blas")
    _set_number_of_threads(num_threads)


def _preload():
    # Unpickling this function imports this module. Torch takes a while on top.
    import charm.surface.estimation  # noqa: F401


def _prepare_segmentation(sub_files, settings, atlas, noneck, init_transform, use_transform, initatlas):
    # Only the atlas registration and the segmentation read the denoised scans
    if settings["preprocess"]["denoise"]:
        logger.info("Denoising the T1 input and saving.")
        charm_utils.denoise_input_and_save(sub_files.reference_volume, sub_files.T1_denoised)
        if os.path.exists(sub_files.T2_reg):
            logger.info("Denoising the registered T2 and saving.")
            charm_utils.denoise_input_and_save(sub_files.T2_reg, sub_files.T2_reg_denoised)

    if initatlas:
        _register_atlas(sub_files, settings, atlas, noneck, init_transform, use_transform)


def _prepare_inputs(sub_files, T1, T2, registerT2, force_qform, force_sform):
    if T1:
        image = _load_input(T1, force_qform, force_sform)
        image.set_data_dtype(np.float32)
        nifti.save(image, sub_files.reference_volume)
    if T2:
        image = _load_input(T2, force_qform, force_sform)
        if registerT2:
            # T2_reg doubles as the temporary file of the T2 with fixed q- and s-forms
            nifti.save(image, sub_files.T2_reg)
            charm_utils.register_t1_t2(sub_files.reference_volume, sub_files.T2_reg, sub_files.T2_reg)
        else:
            image.set_data_dtype(np.float32)
            nifti.save(image, sub_files.T2_reg)


def _register_atlas(
    sub_files,
    settings,
    atlas,
    noneck,
    init_transform,
    use_transform,
):
    samseg_settings = settings["samseg"]
    do_denoise = settings["preprocess"]["denoise"]

    logger.info("Starting affine registration and neck correction.")
    inputT1 = sub_files.T1_denoised if do_denoise else sub_files.reference_volume

    if use_transform is not None:
        logger.info("Using world-to-world transform provided by user.")
        trans_mat = use_transform
    else:
        logger.info("Estimating affine MNI to RAS transformation")
        init_type = samseg_settings["init_type"].lower()
        match init_type:
            case "atlas":
                logger.info("Using method: atlas")
                trans_mat = None
            case "mni":
                mni_template = templates.mni_volume
                mni_settings = settings["initmni"]
                logger.info("Using method: initmni")
                trans_mat = charm_utils.init_atlas_affine(inputT1, mni_template, mni_settings)
            case "trega":
                # Imported here because it loads torch.
                from charm.surface import estimation

                logger.info("Using method: TREGA")
                # Too small a model to gain anything from a GPU
                trans_mat = estimation.estimate_mni152_to_ras_affine([sub_files], device="cpu")[0]
                trans_mat = _RAS2LPS_transform(trans_mat)
            case _:
                logger.info(f"Invalid initialization '{init_type}'. Defaulting to 'atlas'")
                trans_mat = None

    charm_utils.register_atlas_to_input_affine(
        inputT1,
        atlas.template_name,
        atlas.affine_name,
        atlas.level1,
        atlas.level2,
        sub_files.segmentation_folder,
        sub_files.template_coregistered,
        settings["initatlas"],
        atlas.settings["neck_optimization"]["neck_tissues"],
        noneck,
        world_to_world_transform_matrix=trans_mat,
        init_transform=init_transform,
    )


def _segment(sub_files, settings, atlas, debug):
    do_denoise = settings["preprocess"]["denoise"]

    input_images = [sub_files.T1_denoised if do_denoise else sub_files.reference_volume]
    if os.path.exists(sub_files.T2_reg):
        input_images.append(sub_files.T2_reg_denoised if do_denoise else sub_files.T2_reg)

    segment_settings = settings["segment"]
    logger.info("Estimating parameters.")
    segment_parameters_and_inputs = charm_utils.estimate_parameters(
        sub_files.segmentation_folder,
        sub_files.template_coregistered,
        atlas.path,
        input_images,
        segment_settings,
        atlas.gmm_parameters,
        parameter_filename=os.path.join(sub_files.segmentation_folder, "parameters.p") if debug else None,
    )

    # The upsampled segmentation needs the bias corrected scans and the
    # segmentation on disk first.

    bias_corrected_image_names = [sub_files.T1_bias_corrected]
    if len(input_images) > 1:
        bias_corrected_image_names.append(sub_files.T2_bias_corrected)

    logger.info("Writing out normalized images and labelings.")
    os.makedirs(sub_files.surface_folder, exist_ok=True)

    tissue_settings = atlas.settings["conductivity_mapping"]
    csf_factor = segment_settings["csf_factor"]
    segmentation_utils.write_bias_corrected_images_and_segmentation(
        bias_corrected_image_names,
        sub_files.labeling,
        segment_parameters_and_inputs,
        tissue_settings,
        csf_factor,
        sub_files.template_coregistered,
    )

    fn_LUT = sub_files.labeling.rsplit(".", 2)[0] + "_LUT.txt"
    shutil.copyfile(templates.labeling_LUT, fn_LUT)

    logger.info("Writing out MNI warps.")
    os.makedirs(sub_files.mni_transf_folder, exist_ok=True)
    segmentation_utils.save_warp_field(
        atlas.template_name,
        sub_files.mni2conf_nonl,
        sub_files.conf2mni_nonl,
        segment_parameters_and_inputs,
    )

    # The upsampled segmentation only needs the parameters
    segment_parameters_and_inputs.image_buffers = None
    segment_parameters_and_inputs.bias_fields = None

    logger.info("Post-processing segmentation")
    os.makedirs(sub_files.label_prep_folder, exist_ok=True)

    reference = nifti.load_nifti(sub_files.reference_volume)
    form_codes = (reference.get_qform(coded=True)[1], reference.get_sform(coded=True)[1])
    cleaned_upsampled_tissues, affine_upsampled = charm_utils.post_process_segmentation(
        bias_corrected_image_names,
        (sub_files.T1_upsampled, sub_files.T2_upsampled),
        form_codes,
        tissue_settings,
        csf_factor,
        segment_parameters_and_inputs,
        sub_files.template_coregistered,
        atlas.affine_name,
        sub_files.tissue_labeling_before_morpho,
        sub_files.upper_mask,
        debug=debug,
    )

    upsampled_tissues = nib.Nifti1Image(cleaned_upsampled_tissues, affine_upsampled)
    charm_utils.set_forms(upsampled_tissues, affine_upsampled, form_codes)
    nifti.save(upsampled_tissues, sub_files.tissue_labeling_upsampled)

    fn_LUT = sub_files.tissue_labeling_upsampled.rsplit(".", 2)[0] + "_LUT.txt"
    shutil.copyfile(templates.final_tissues_LUT, fn_LUT)


def _create_surfaces(worker, sub_files, settings, atlas, estimated_surfaces=None):
    """Finish the surfaces, estimating them first unless estimated_surfaces is the future of that."""
    logger.info("Starting surface creation")
    start = time.perf_counter()

    surface_settings = settings["surfaces"]
    tissue_map_simnibs = atlas.settings["conductivity_mapping"]["simnibs_tissues"]

    if estimated_surfaces is None:
        worker.run(_estimate_surfaces, sub_files, surface_settings)
    else:
        estimated_surfaces.result()

    # Each hemisphere is independent, so they run side by side. Nothing but the report comes after them, so they also
    # run alongside the rest of the pipeline.
    logger.info("Generating spherical registrations")
    n_workers = surface_settings["spherical_registration_process_pool"]
    registrations = BackgroundTasks(
        n_workers,
        spherical_registration,
        itertools.product([sub_files], HEMISPHERES, [min(n_workers, len(HEMISPHERES))]),
        initializer=stage_initializer,
        initargs=(sub_files.charm_log, console_logging_enabled()),
    )

    if surface_settings["update_segmentation_from_surfaces"]:
        logger.info("Updating the segmentation using the cortical surfaces")

        worker.run(
            charm_utils.update_labeling_from_cortical_surfaces,
            sub_files,
            _fs_lut_labels_to_fs_lut_values(surface_settings["update_segmentation_protect"]),
            tissue_map_simnibs,
        )

    logger.info(f"Surface creation : {format_time(time.perf_counter() - start)}")
    return registrations


def _estimate_surfaces(sub_files, surface_settings):
    logger.info("Estimating cortical surfaces")
    os.makedirs(sub_files.surface_folder, exist_ok=True)

    from charm.surface import estimation

    cortex, curv = estimation.cortical_surface_estimation(
        [sub_files],
        surface_settings["topofit_contrast"],
        surface_settings["topofit_resolution"],
        surface_settings["topofit_device"],
    )
    # Only one subject.
    cortex = cortex[0]
    curv = curv[0]

    logger.info("Estimating the central gray matter surface")

    def central_surface(hemi):
        return hemi.estimate_layers(
            surface_settings["central_surface_method"],
            surface_settings["central_surface_fraction"],
            curv=_smoothed_mean_curvature(hemi),
            return_surface=True,
        )

    with ThreadPoolExecutor() as executor:
        # The hemispheres are independent, and NumPy releases the GIL in the SVDs that take most of the time
        central = dict(zip((hemi.name for hemi in cortex), executor.map(central_surface, cortex), strict=True))

        surfaces = [(hemi.white, "white", hemi.name) for hemi in cortex]
        surfaces += [(hemi.pial, "pial", hemi.name) for hemi in cortex]
        surfaces += [(surface, "central", hemi) for hemi, surface in central.items()]
        # Compression takes most of the time of writing, and zlib releases the GIL
        list(executor.map(lambda args: _write_gifti(*args, sub_files), surfaces))
    _write_vertex_data_as_curv(curv, sub_files)


def _create_mesh(sub_files, settings, debug):
    logger.info("Starting mesh")
    label_image = nifti.load(sub_files.tissue_labeling_upsampled)
    label_buffer = np.round(np.asanyarray(label_image.dataobj)).astype(np.uint16)  # meshing requires uint16
    label_affine = label_image.affine
    # Cropping reduces memory use.
    label_buffer, label_affine, _ = transformations.crop_vol(
        label_buffer, label_affine, label_buffer > 0, thickness_boundary=5
    )
    # The crop is a view, which keeps all of the volume
    label_buffer = label_buffer.copy(order="F")

    mesh_settings = settings["mesh"]
    skin_tag = mesh_settings["skin_tag"] or None
    logger.info(f"Using skin tag: {skin_tag}")

    # Not bound to a name, for create_mesh to release it after padding it
    labels = [label_buffer]
    del label_buffer
    final_mesh = create_mesh(
        labels.pop(),
        label_affine,
        elem_sizes=mesh_settings["elem_sizes"],
        smooth_size_field=mesh_settings["smooth_size_field"],
        skin_facet_size=mesh_settings["skin_facet_size"] or None,
        facet_distances=mesh_settings["facet_distances"],
        optimize=mesh_settings["optimize"],
        remove_spikes=mesh_settings["remove_spikes"],
        skin_tag=skin_tag,
        hierarchy=mesh_settings["hierarchy"] or None,
        apply_cream=mesh_settings["apply_cream"],
        smooth_steps=mesh_settings["smooth_steps"],
        skin_care=mesh_settings["skin_care"],
        mmg_noinsert=mesh_settings["mmg_noinsert"],
        debug=debug,
        debug_path=sub_files.subpath,
    )
    logger.info("Relabeling internal air boundaries")
    final_mesh = final_mesh.relabel_internal_air()

    logger.info("Writing mesh")
    write_msh(final_mesh, sub_files.fnamehead)

    logger.info("Transforming EEG positions")
    idx = final_mesh.elm.get_triangles(skin_tag)
    mesh = final_mesh.crop_mesh(elements=final_mesh.elm.elm_number[idx])

    os.makedirs(sub_files.eeg_cap_folder, exist_ok=True)
    warp_image = nifti.load(sub_files.mni2conf_nonl)
    warp = (np.asanyarray(warp_image.dataobj), warp_image.affine)
    for cap in sorted(templates.eeg_montage_dir.glob("*.csv")):
        out = os.path.join(sub_files.eeg_cap_folder, cap.stem)
        transformations.warp_coordinates(
            str(cap),
            warp,
            out_name=out + ".csv",
            out_geo=out + ".geo",
            mesh=mesh,
            skin_tag=skin_tag,
        )

    logger.info("Write label image from mesh")
    mesh = final_mesh.crop_mesh(elm_type=4)
    ElementData(mesh.elm.tag1.astype(np.uint16), mesh=mesh).to_deformed_grid(
        sub_files.mni2conf_nonl,
        templates.mni_volume,
        out=sub_files.final_labels_MNI,
        out_original=sub_files.final_labels,
        order=0,
        reference_original=sub_files.reference_volume,
    )

    fn_LUT = sub_files.final_labels.rsplit(".", 2)[0] + "_LUT.txt"
    shutil.copyfile(templates.final_tissues_LUT, fn_LUT)


def _read_settings_and_copy(usesettings, fn_settingslog):
    fn_settings = config_file("charm.ini") if usesettings is None else usesettings
    settings = read_ini(fn_settings)
    with contextlib.suppress(shutil.SameFileError):
        shutil.copyfile(fn_settings, fn_settingslog)
    return settings


def _load_input(filename, force_qform, force_sform):
    image = _check_q_and_s_form(nifti.load_nifti(filename), force_qform, force_sform)
    # Squeeze after the form check so the affine is correct
    if 1 in image.shape:
        image = nib.Nifti1Image(np.squeeze(image.get_fdata()), image.affine)
    return image


def _check_q_and_s_form(scan, force_qform=False, force_sform=False):
    if scan.get_qform(coded=True)[1] == 0 and not force_sform:
        raise ValueError(
            "The qform_code is 0. Please check the header of the input scan. You can use the sform instead by running "
            "charm with the --forcesform option."
        )
    if np.allclose(scan.get_qform(), scan.get_sform(), rtol=1e-5, atol=1e-6):
        return scan

    if force_qform:
        qform, qcode = scan.get_qform(coded=True)
        scan.set_sform(qform, code=qcode)
    elif force_sform:
        sform, scode = scan.get_sform(coded=True)
        if scode == 0:
            raise ValueError(
                "The sform_code is 0, but you are forcing it. Please fix the sform_code or use the qform instead."
            )
        # set_qform silently strips shears, so the sform is set from the resulting qform to keep both consistent
        scan.set_qform(sform, code=scode)
        scan.set_sform(*scan.get_qform(coded=True))
    else:
        raise ValueError(
            "The qform and sform matrices do not match. Please run charm with the --forceqform (preferred) or "
            "--forcesform option"
        )
    return scan


def _setup_atlas(samseg_settings, T2_reg, usesettings):
    atlas_name = samseg_settings["atlas_name"]
    logger.info(f"Using {atlas_name} as charm atlas.")
    atlas_path = templates.atlas_path(atlas_name)
    atlas_settings = read_ini(os.path.join(atlas_path, atlas_name + ".ini"))
    atlas_settings_names = atlas_settings["names"]
    template_name = os.path.join(atlas_path, atlas_settings_names["template_name"])
    atlas_affine_name = os.path.join(atlas_path, atlas_settings_names["affine_atlas"])
    atlas_level1 = os.path.join(atlas_path, atlas_settings_names["atlas_level1"])
    atlas_level2 = os.path.join(atlas_path, atlas_settings_names["atlas_level2"])
    custom_gmm_parameters = samseg_settings["gmm_parameter_file"]

    if not usesettings or not custom_gmm_parameters:
        if os.path.exists(T2_reg):
            gmm_parameters = os.path.join(atlas_path, atlas_settings_names["gaussian_parameters_t2"])
        else:
            gmm_parameters = os.path.join(atlas_path, atlas_settings_names["gaussian_parameters_t1"])
    else:
        settings_dir = os.path.dirname(usesettings)
        gmm_parameters = os.path.join(settings_dir, custom_gmm_parameters)
        if not os.path.exists(gmm_parameters):
            raise FileNotFoundError(f"Could not find gmm parameter file: {gmm_parameters}")

    return _Atlas(
        template_name,
        atlas_settings,
        atlas_path,
        atlas_level1,
        atlas_level2,
        atlas_affine_name,
        gmm_parameters,
    )


def _RAS2LPS_transform(t: npt.NDArray):
    # ITK uses LPS internally.
    RAS2LPS = np.diag([-1, -1, 1, 1])
    return RAS2LPS @ t @ RAS2LPS


def _read_transform(transform_file):
    transform = np.loadtxt(transform_file)
    if transform.shape != (4, 4):
        raise ValueError(f"{transform_file} should hold a 4x4 matrix, got shape {transform.shape}")
    return _RAS2LPS_transform(transform)


def _fs_lut_labels_to_fs_lut_values(labels_dict: dict[str, list[str]]):
    values, labels, _ = charm_utils.read_freesurfer_lut(templates.labeling_LUT)
    mapper = dict(zip(labels, values, strict=True))
    return {k: [mapper[i] for i in v] for k, v in labels_dict.items()}


def _smoothed_mean_curvature(hemi, n_iter: int = 10):
    # Surface.curvature(smooth_iter=...) cannot be used: cortech 0.1 passes the
    # curvature as the step size of smooth_laplacian and raises a ValueError.
    # TopoFit surfaces are closed, so there are no border edges to protect, and finding them takes a second.
    return 0.5 * sum(
        surface.smooth_laplacian(array=surface.curvature().H, n_iter=n_iter, protect_border_edges=False)
        for surface in (hemi.white, hemi.pial)
    )


def _write_gifti(surface, name, hemi, sub_files):
    tag = ElementTags.from_surface_file_name(name, hemi)
    write_gifti_surface(surface, sub_files.get_surface(hemi, name), element_tag=tag)


def _write_vertex_data_as_curv(curv, sub_files):
    for h, v in curv.items():
        for s, vv in v.items():
            for n, vd in vv.items():
                nib.freesurfer.write_morph_data(Path(sub_files.surface_folder) / f"{h}.{s}.{n}", vd)
