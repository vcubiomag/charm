"""Cortical surface estimation with the brainnet models.

Importing this module loads torch, so it is kept apart from
charm.surface.brain_surface, which the meshing path needs.
"""

import brainnet
import brainnet.helpers
import cortech
import numpy as np
import numpy.typing as npt
import scipy.io
import torch

from charm.subject import SubjectFiles

MNI305_to_MNI152 = brainnet.datasets.MNI305_to_MNI152.numpy()


def _load_mni_transform(filename):
    # worldToWorldTransformMatrix is mni to subject space
    return scipy.io.loadmat(filename)["worldToWorldTransformMatrix"]


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve "auto" to a GPU when there is one, since it runs these models an order of magnitude faster."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def estimate_mni152_to_ras_affine(m2m_dirs: list[SubjectFiles], device: str | torch.device = "auto"):
    """The affine transformation from MNI152 to the scanner RAS space of each subject, estimated with TREGA."""
    dataset = brainnet.datasets.ImageDataset([m2m.reference_volume for m2m in m2m_dirs], conform=True)
    step = brainnet.helpers.trega.PredictionStep.from_pretrained(device=resolve_device(device))
    return [MNI305_to_MNI152 @ step(None, batch)["brain"].squeeze(0).cpu().numpy() for batch in dataset]


def _to_surface(s):
    s.to("cpu")
    # TopoFit deforms its template mesh, so the faces are the template's, which are manifold. Checking takes a second.
    return cortech.Surface(s.vertices.squeeze(0).numpy(), s.topology.faces.numpy(), check_topology=False)


def _to_hemisphere(hemi, surfaces):
    return cortech.Hemisphere(hemi, **{k: _to_surface(v) for k, v in surfaces.items()})


def _vertex_values(values: torch.Tensor) -> np.ndarray:
    # Vector data is reduced to its length
    values = values.squeeze(0).cpu().numpy()
    return np.linalg.norm(values, axis=1) if values.ndim == 2 else values


def _extract_vertex_data(y_pred: dict[str, dict[str, brainnet.Surface]]):
    return {
        hemi: {
            surface_name: {name: _vertex_values(values) for name, values in surface.vertex_data.items()}
            for surface_name, surface in surfaces.items()
        }
        for hemi, surfaces in y_pred.items()
    }


def cortical_surface_estimation(
    m2m_dirs: list[SubjectFiles],
    contrast: str = "T1w",
    resolution: str = "1mm",
    device: str | torch.device = "auto",
) -> tuple[list[cortech.Cortex], list[dict[str, dict[str, npt.NDArray]]]]:
    """Estimate the white and pial surfaces of each subject with TopoFit.

    Parameters
    ----------
    m2m_dirs: list[SubjectFiles]
    contrast: str
        The contrast the model was trained on (synth or t1w).
    resolution: str
        The resolution the model was trained on (1mm or random).
    device: str or torch.device
        See resolve_device.

    Returns
    -------
    One cortech.Cortex per subject, and per subject the vertex data as
    {hemi: {surface: {name: array}}}.
    """
    contrast = contrast.lower()
    resolution = resolution.lower()
    device = resolve_device(device)

    dataset = brainnet.datasets.TopoFitDataset(
        [m2m.reference_volume for m2m in m2m_dirs],
        conform=True,
        mni_transforms=[m2m.coregistration_matrices for m2m in m2m_dirs],
        mni_direction="mni2sub",
        mni_space="mni152",
        mni_transform_loader=_load_mni_transform,
    )
    step = brainnet.helpers.topofit.PredictionStep.from_pretrained(contrast, resolution, device)

    predictions = []
    vertex_data = []
    for batch in dataset:
        y_pred = step(None, batch)
        y_pred = step.model.swap_output_levels(y_pred)  # {hemi: surf: ...}
        cortex = cortech.Cortex(**{h: _to_hemisphere(h, surfs) for h, surfs in y_pred.items()})
        predictions.append(cortex)
        vertex_data.append(_extract_vertex_data(y_pred))
    return predictions, vertex_data
