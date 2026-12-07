import numpy as np
import pytest
import tetmorph
from conftest import TESTDATA

from charm.mesh import meshing
from charm.mesh.io import read_msh


@pytest.fixture
def sphere3():
    return read_msh(str(TESTDATA / "sphere3.msh")).crop_mesh(elm_type=[2, 4])


@pytest.fixture
def cap():
    # Covers sphere3, whose outermost surface has a radius of 95
    affine = np.diag([10.0, 10.0, 10.0, 1.0])
    affine[:3, 3] = -100
    return np.full((21, 21, 21), 13.0, dtype=np.float32), affine


def _tissue_volumes(m):
    volumes = m.elements_volumes_and_areas().value
    tets = m.elm.elm_type == 4
    return {int(t): volumes[tets & (m.elm.tag1 == t)].sum() for t in np.unique(m.elm.tag1[tets])}


def _worst_quality(m):
    """The lowest volume of a tetrahedron relative to a regular one with the same RMS edge length."""
    corners = m.nodes.node_coord[m.elm.node_number_list[m.elm.elm_type == 4] - 1]
    edges = corners[:, [0, 0, 0, 1, 1, 2]] - corners[:, [1, 2, 3, 2, 3, 3]]
    rms_edge = np.sqrt((edges**2).sum(2).mean(1))
    volumes = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6
    return (6 * np.sqrt(2) * volumes / rms_edge**3).min()


def _triangle_positions(m):
    tris = m.elm.node_number_list[m.elm.elm_type == 2, :3]
    return m.nodes.node_coord[tris - 1]


def test_remeshing_preserves_surfaces_and_tissue_volumes(sphere3, cap):
    tri_tags_before = sphere3.elm.tag1[sphere3.elm.elm_type == 2].copy()
    tris_before = _triangle_positions(sphere3)
    volumes_before = _tissue_volumes(sphere3)

    m = meshing._improve_mesh(sphere3, *cap)

    assert np.array_equal(m.elm.tag1[m.elm.elm_type == 2], tri_tags_before)
    assert np.array_equal(_triangle_positions(m), tris_before)
    volumes = _tissue_volumes(m)
    assert volumes.keys() == volumes_before.keys()
    for tag, volume in volumes.items():
        assert np.isclose(volume, volumes_before[tag], rtol=1e-6)
    assert np.array_equal(m.elm.tag1, m.elm.tag2)
    assert np.all(m.elm.node_number_list[m.elm.elm_type == 2, 3] == -1)
    assert m.elm.node_number_list[m.elm.elm_type == 4].min() >= 1
    assert np.all(m.elements_volumes_and_areas().value > 0)


def test_noinsert_does_not_add_nodes(sphere3, cap):
    n_nodes = len(np.unique(sphere3.elm.node_number_list[sphere3.elm.elm_type == 4]))
    m = meshing._improve_mesh(sphere3, *cap, noinsert=True)
    assert m.nodes.nr == n_nodes


def test_a_smaller_cap_gives_more_tetrahedra(sphere3, cap):
    field, affine = cap
    n_tets = lambda scale: len(meshing._improve_mesh(sphere3, scale * field, affine).elm.tetrahedra)
    assert n_tets(0.5) > 2 * n_tets(1.0)


def test_smoothing_moves_the_surfaces_and_keeps_the_tetrahedra_valid(sphere3, cap):
    tri_tags_before = np.sort(sphere3.elm.tag1[sphere3.elm.elm_type == 2])
    surface_nodes = lambda m: np.unique(m.elm.node_number_list[m.elm.elm_type == 2, :3])
    n_surface = len(surface_nodes(sphere3))
    volume_before = sum(_tissue_volumes(sphere3).values())

    m = meshing._improve_mesh(sphere3, *cap, smooth_steps=5, skin_care=10, skin_tag=1005)

    assert np.array_equal(np.sort(m.elm.tag1[m.elm.elm_type == 2]), tri_tags_before)
    assert len(surface_nodes(m)) == n_surface
    tets = m.elm.elm_type == 4
    assert np.all(m.elements_volumes_and_areas().value[tets] > 0)
    assert np.isclose(sum(_tissue_volumes(m).values()), volume_before, rtol=0.02)
    assert _worst_quality(m) > 0.05


def test_remeshing_does_not_depend_on_the_number_of_threads(sphere3):
    is_tet, is_tri = sphere3.elm.elm_type == 4, sphere3.elm.elm_type == 2
    arrays = (
        sphere3.nodes.node_coord,
        sphere3.elm.node_number_list[is_tet] - 1,
        sphere3.elm.tag1[is_tet],
        sphere3.elm.node_number_list[is_tri, :3] - 1,
        sphere3.elm.tag1[is_tri],
    )

    def run(threads):
        mesh = tetmorph.Mesh(*arrays, threads=threads)
        mesh.remesh(10.0)
        mesh.smooth_surfaces(3)
        mesh.remesh(10.0)
        return mesh.arrays()

    for one, three in zip(run(1), run(3)):
        assert np.array_equal(one, three)


def test_mismatched_tags_are_rejected():
    nodes = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    tets = np.array([[0, 1, 2, 3]])
    with pytest.raises(ValueError, match="tags"):
        tetmorph.Mesh(nodes, tets, np.array([1, 2]), np.zeros((0, 3), dtype=int), np.zeros(0, dtype=int))
