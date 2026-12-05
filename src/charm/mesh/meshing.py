import itertools
import os
import time
from dataclasses import dataclass

import nibabel as nib
import numpy as np
import scipy.ndimage
import scipy.sparse
import scipy.sparse.csgraph

from charm.logging import logger
from charm.mesh import cgal
from charm.mesh._mmg3d import remesh
from charm.mesh.element_tags import ElementTags
from charm.mesh.io import write_msh
from charm.mesh.msh import (
    Elements,
    Msh,
    Nodes,
    element_grid_coordinates,
    node_adjacency,
    node_to_elements,
)
from charm.utils import nifti, transformations
from charm.utils._thickness import calc_thickness
from charm.utils.memory import trim_heap
from charm.utils.morphology import dilate_cross, dilate_cube
from charm.utils.timing import format_time
from charm.utils.transformations import get_vox_size


class MeshingError(ValueError):
    pass


@dataclass(frozen=True)
class _IndexedField:
    """A field with few different values, as an index into them for every voxel"""

    values: np.ndarray
    indices: np.ndarray

    @property
    def shape(self):
        return self.indices.shape


def _index_field(field):
    """`field` as an _IndexedField, or as it is if it has too many different values for that"""
    values = np.unique(field[::8, ::8, ::8])
    codes = np.arange(len(values))
    indices = np.empty(field.shape, dtype=np.uint16, order="F")
    for start in range(0, field.shape[2], 16):
        slab = field[:, :, start : start + 16]
        position = np.minimum(np.searchsorted(values, slab), len(values) - 1)
        is_new = values[position] != slab
        if is_new.any():
            new = np.unique(slab[is_new])
            if len(values) + len(new) > np.iinfo(np.uint16).max + 1:
                return field
            codes = np.concatenate([codes, np.arange(len(values), len(values) + len(new))])
            values = np.concatenate([values, new])
            order = np.argsort(values)
            values, codes = values[order], codes[order]
            position = np.searchsorted(values, slab)
        indices[:, :, start : start + 16] = codes[position]
    table = np.empty(len(values), dtype=np.float32)
    table[codes] = values
    if len(values) <= np.iinfo(np.uint8).max + 1:
        indices = indices.astype(np.uint8, order="F")
    return _IndexedField(table, indices)


def _mesh_image(
    image,
    voxel_dims,
    facet_angle,
    facet_size,
    facet_distance,
    cell_radius_edge_ratio,
    cell_size,
    do_perturb,
    do_exude,
    do_lloyd,
    relative_error_bound,
    with_triangles,
):
    mesher = cgal.mesh_image_sizing_field if isinstance(cell_size, np.ndarray) else cgal.mesh_image
    table = {}
    if isinstance(facet_distance, _IndexedField):
        table["facet_distance_table"] = facet_distance.values
        facet_distance = facet_distance.indices
    nodes, tetrahedra, tetrahedra_tags, triangles, triangle_tags = mesher(
        np.asfortranarray(image),
        voxel_dims,
        facet_angle,
        facet_size,
        facet_distance,
        cell_radius_edge_ratio,
        cell_size,
        do_perturb,
        do_exude,
        do_lloyd,
        relative_error_bound=relative_error_bound,
        with_triangles=with_triangles,
        **table,
    )
    if len(tetrahedra) == 0:
        raise MeshingError("There was an error while meshing the image")

    elements = Elements(triangles=triangles if len(triangles) else None, tetrahedra=tetrahedra)
    elements.tag1 = np.concatenate((triangle_tags, tetrahedra_tags))
    elements.tag2 = elements.tag1.copy()
    return Msh(Nodes(nodes), elements)


def _decompose_affine(affine):
    """Decompose an affine transformation into A = RZS, with R a rotation, Z a
    scaling and S a shearing matrix
    """
    if np.isclose(np.linalg.det(affine), 0):
        raise ValueError("Affine matrix is singular!")
    rot, z = np.linalg.qr(affine[:3, :3])
    scaling = np.diagonal(z)
    rot *= np.sign(scaling)
    z *= np.sign(scaling)[:, None]
    scaling = np.abs(scaling)
    shearing = np.diag(1 / scaling).dot(z)
    return rot, scaling, shearing


def image2mesh(
    image,
    affine,
    facet_angle=30,
    facet_size=None,
    facet_distance=None,
    cell_radius_edge_ratio=3,
    cell_size=None,
    do_perturb=False,
    do_exude=False,
    do_lloyd=False,
    relative_error_bound=1e-10,
    with_triangles=True,
):
    """Creates a tetrahedral mesh from a labeled 3D image with CGAL

    Parameters
    ------------
    image: ndarray
        Labeled 3D image of type uint8 or uint16

    affine: 4x4 ndarray
        Affine transformation from voxel space to world space. It must decompose into
        R*Z, with R a rotation and Z a diagonal scaling matrix (no shearing).

    facet_angle: float (optional)
        Lower bound for the angle (in degrees) of surface facets. When boundary surfaces
        are smooth, meshing is guaranteed to terminate if this is at most 30 degrees.
        Default: 30

    facet_size: float or ndarray with the shape of image (optional)
        Upper bound for the radii of the surface Delaunay balls, which circumscribe a
        surface facet and are centered on the surface patch.
        Default: minimum voxel size (very low!)

    facet_distance: float or ndarray with the shape of image (optional)
        Upper bound for the distance between the circumcenter of a surface facet and the
        center of its surface Delaunay ball. This controls the approximation error of the
        surfaces. Default: minimum voxel size

    cell_radius_edge_ratio: float (optional)
        Upper bound for the ratio between the circumradius of a tetrahedron and its
        shortest edge. It does not filter slivers. Delaunay refinement is guaranteed to
        terminate for values above 2. Default: 3

    cell_size: float or ndarray with the shape of image (optional)
        Upper bound for the circumradii of the tetrahedra.
        Default: minimum voxel size (very low!)

    do_perturb: bool
        Apply sliver perturbation in CGAL after meshing (default = False).
    do_exude: bool
        Apply exudation in CGAL after meshing (default = False).
    do_lloyd: bool
        Apply Lloyd optimization in CGAL after meshing (default = False).
    relative_error_bound: float
        How close to a label boundary a surface vertex has to be, relative to the
        diagonal of the image. Every halving takes one more label evaluation per
        surface point. Default: 1e-10
    with_triangles: bool
        Whether to add the triangles between different labels, each once with the
        lower of the two labels, or the only one on the outside (default = True).

    Returns
    ----------
    msh: charm.mesh.msh.Msh
        Mesh structure, with the labels of the image as tags

    References
    -----------
    https://doc.cgal.org/latest/Mesh_3/index.html
    """
    if image.dtype not in [np.uint8, np.uint16]:
        raise MeshingError("Image must be of type uint8 or uint16")

    rot, voxel_dims, shearing = _decompose_affine(affine)

    if not np.allclose(shearing, np.eye(3), atol=1.0e-5):
        raise ValueError("Affine matrix has a shearing component")

    if facet_size is None:
        facet_size = min(voxel_dims)

    if facet_distance is None:
        facet_distance = min(voxel_dims)

    if cell_size is None:
        cell_size = min(voxel_dims)

    sizes = (cell_size, facet_size, facet_distance)
    is_field = (np.ndarray, _IndexedField)
    if any(isinstance(size, is_field) for size in sizes):
        for size in sizes:
            if isinstance(size, is_field) and size.shape != image.shape:
                raise ValueError(f"A sizing field has shape {size.shape}, but the image has shape {image.shape}")
        cell_size, facet_size, facet_distance = (
            size
            if isinstance(size, _IndexedField)
            else np.asarray(size, dtype=np.float32, order="F")
            if isinstance(size, np.ndarray)
            else np.full(image.shape, size, dtype=np.float32, order="F")
            for size in sizes
        )

    mesh = _mesh_image(
        image,
        voxel_dims,
        facet_angle,
        facet_size,
        facet_distance,
        cell_radius_edge_ratio,
        cell_size,
        do_perturb,
        do_exude,
        do_lloyd,
        relative_error_bound,
        with_triangles,
    )
    mesh.nodes.node_coord = rot.dot(mesh.nodes.node_coord.T).T
    mesh.nodes.node_coord += affine[:3, 3]
    # A reflection flips the orientation of the tetrahedra
    if np.linalg.det(rot) < 0:
        mesh.elm.node_number_list = mesh.elm.node_number_list[:, [1, 0, 2, 3]]
    return mesh


def _sizing_field_from_thickness(label, thickness, elem_sizes):
    """Calculates a sizing field from thickness,
    with the option to define label-wise sizing rules"""
    slope = elem_sizes["standard"]["slope"]
    ranges = elem_sizes["standard"]["range"]
    if ranges[0] > ranges[1]:
        raise ValueError("Ranges value should be in format (min, max)")
    field = np.clip(np.array(slope * thickness, dtype=np.float32, order="F"), *ranges)

    for tissue, sizes in elem_sizes.items():
        if tissue == "standard":
            continue
        slope = sizes["slope"]
        ranges = sizes["range"]
        if ranges[0] > ranges[1]:
            raise ValueError("Ranges value should be in format (min, max)")
        idx = label == int(tissue)
        field[idx] = np.clip(slope * thickness[idx], *ranges)
    return field


class _NeighborLabels:
    """The labels of tetrahedra, the label of the neighbor across each of their faces (-1 where there is none), the
    number of those that differ, and given the faces of the tetrahedra, which faces lie between different labels. All
    of them stay up to date through relabel. Despiking looks at the neighbors of every tetrahedron after each
    relabeling, which changes the labels of only a few."""

    def __init__(self, tag, adj_tets, tet_faces=None):
        self.tag = tag
        self.adj_tets = adj_tets
        self.tet_faces = tet_faces
        self.adj_labels = np.append(tag, -1)[adj_tets]
        adj_diff = self.adj_labels != tag[:, None]
        self.n_differ = _count_per_row(adj_diff)
        self.is_surface = None
        if tet_faces is not None:
            # A face is between different labels as seen from either of its tetrahedra
            self.is_surface = np.zeros(tet_faces.max() + 1, dtype=bool)
            self.is_surface[tet_faces[adj_diff]] = True

    def relabel(self, tets, labels):
        """Gives the tetrahedra the labels, in place."""
        self.tag[tets] = labels
        neighbors = self.adj_tets[tets]
        has_neighbor = neighbors != -1
        pair_tets = np.broadcast_to(np.asarray(tets)[:, None], neighbors.shape)[has_neighbor]
        neighbors = neighbors[has_neighbor]
        # Two tetrahedra share at most one face, so each appears once among the neighbors of the other
        pair_faces = np.argmax(self.adj_tets[neighbors] == pair_tets[:, None], axis=1)
        self.adj_labels[neighbors, pair_faces] = self.tag[pair_tets]
        changed = np.concatenate((tets, neighbors))
        adj_diff = self.differ(changed)
        self.n_differ[changed] = _count_per_row(adj_diff)
        if self.is_surface is not None:
            self.is_surface[self.tet_faces[changed]] = adj_diff

    def differ(self, tets):
        """Whether the neighbor across each face of each of the tetrahedra has another label."""
        return self.adj_labels[tets] != self.tag[tets, None]


def _count_per_row(mask):
    """The number of True values in each row of a boolean array with a few columns."""
    # NumPy reduces along short rows much more slowly than it adds whole columns
    counts = mask[:, 0].astype(np.int8)
    for column in mask.T[1:]:
        counts += column
    return counts


def _row_modes(rows):
    """The most frequent value of each row, the lowest of them for a tie, and how often it occurs."""
    rows = np.sort(rows, axis=1)
    counts = (rows[:, :, None] == rows[:, None, :]).sum(axis=2)
    first = counts.argmax(axis=1)
    index = np.arange(len(rows))
    return rows[index, first], counts[index, first]


def _face_node_diff(faces, idx_surface_tri, nodes, nr_nodes):
    """The face_node_diff of _get_surfaces at the nodes, which depends only on the surface triangles around them."""
    is_node = np.zeros(nr_nodes, dtype=bool)
    is_node[nodes] = True
    surface = faces[idx_surface_tri]
    triangle, corner = np.nonzero(is_node[surface])
    node = surface[triangle, corner].astype(np.int64)
    others = surface[triangle[:, None], (corner[:, None] + [1, 2]) % 3]
    nfaces = np.bincount(node, minlength=nr_nodes)
    # np.unique hashes integers, which is many times slower than sorting this many distinct ones
    pairs = np.sort(node[:, None] * nr_nodes + others, axis=None)
    distinct = pairs[np.concatenate(([True], pairs[1:] != pairs[:-1]))] if len(pairs) else pairs
    nneighb = np.bincount(distinct // nr_nodes, minlength=nr_nodes)
    return (nfaces - nneighb)[nodes]


def _get_surfaces(faces, labels, nr_nodes):
    """Reconstructs the surfaces between tets of different labels

    Parameters
    ----------
    faces:
        n_facesx3 ndarray of triangle nodes
    labels:
        _NeighborLabels of the tets
    nr_nodes:
        total number of nodes

    Returns
    -------
    idx_surface_tri:
        ndarray of surface triangles (indices into the faces array)
    face_node_diff:
        nr_nodesx1 ndarray indicating difference between number of surface
        faces connected to a node and number of neigbhor surface nodes
    nneighb:
        nr_nodesx1 ndarray indicating number of neigbhor surface nodes
    conn_nodes:
        connectivity matrix of surface nodes (boolean csr sparse matrix,
        nr_nodes x nr_nodes)
    """
    idx_surface_tri = np.flatnonzero(labels.is_surface)
    conn_nodes = node_adjacency(faces[idx_surface_tri], nr_nodes)
    nneighb = conn_nodes.getnnz(axis=1)
    nfaces = np.bincount(faces[idx_surface_tri].reshape(-1), minlength=nr_nodes)
    # face_node_diff > 0 indicates a more complex surface topology (T-junction, ...)
    face_node_diff = nfaces - nneighb

    return idx_surface_tri, face_node_diff, nneighb, conn_nodes


def _get_elm_and_new_tag(labels, nr_diff):
    """Get all tets with nr_diff (2, 3 or 4) neighboring tets of different
    labels, and the new label from those neighbors

    Parameters
    ----------
    labels:
        _NeighborLabels of the tets
    nr_diff:
        required number of neighbors with different labels (2, 3 or 4)

    Returns
    -------
    idx_elm:
        ndarray of selected tets
    new_tag:
        new tag based on the neighbor labels
    adj_diff:
        boolean ndarray indicating which neighbors of each selected tet have a different label

    Notes
    -------
    * nr_diff == 4: the most frequent neighbor label is selected
    * nr_diff == 3: only tets are returned where at least 2 neighbors
                    have the same label; the most frequent neighbor label is
                    returned
    * nr_diff == 2: only tets are returned where the two neighbors
                    have the same label
    """
    idx_elm = np.flatnonzero(labels.n_differ == nr_diff)
    adj_diff = labels.differ(idx_elm)
    adj_labels = labels.adj_labels[idx_elm][adj_diff].reshape((-1, nr_diff))

    if nr_diff == 4:
        new_tag = _row_modes(adj_labels)[0]
        return idx_elm, new_tag, adj_diff
    if nr_diff == 3:
        new_tag, n_occ = _row_modes(adj_labels)
        idx_relabel = n_occ > 1
    elif nr_diff == 2:
        idx_relabel = np.diff(adj_labels).flatten() == 0
        new_tag = adj_labels[:, 0]
    else:
        raise ValueError("nr_diff has to be 2,3 or 4")
    return idx_elm[idx_relabel], new_tag[idx_relabel], adj_diff[idx_relabel]


def _get_test_nodes(
    faces,
    tet_faces,
    adj_tets,
    labels,
    idx_surface_tri,
    face_node_diff,
    nneighb,
    node_coord,
    node_number_list,
    fast_track=False,
):
    """Surface nodes that might be spikes and need testing

    Parameters
    ----------
    faces:
        n_facesx3 ndarray of triangle nodes
    tet_faces:
        n_tetsx4 ndarray of tet faces (indices into the faces array)
    adj_tets:
        n_tetx4 ndarray of tet neighbors (-1 in case of "air")
    labels:
        _NeighborLabels of the tets
    idx_surface_tri:
        ndarray of surface triangles (indices into the faces array)
    face_node_diff:
        nr_nodesx1 ndarray indicating difference between number of surface
        faces connected to a node and number of neigbhor surface nodes
    nneighb:
        nr_nodesx1 ndarray indicating number of neigbhor surface nodes
    node_coord:
        n_nodesx3 ndarray of node positions
    node_number_list:
            n_tetx4 ndarray of node indices
    fast_track: bool (standard: False)
            when set to True, only nodes connected to three different
            regions are detected as putative spike nodes. This leads
            to far less nodes that need to be tested, making the next
            steps faster. However, spikes, e.g. in GM sulci will then
            not be detected.

    Returns
    -------
    idx_test_nodes :
        ndarray of selected candidate nodes

    Notes
    -------
    * uses heuristics to lower the number of candidate nodes
      while not losing too many real spike nodes
    * required as _get_spikes_from_conn_matrix is rather slow
    """
    idx_test_nodes = np.zeros(len(nneighb), dtype=bool)

    if not fast_track:
        idx_elm, _, adj_diff = _get_elm_and_new_tag(labels, 3)
        # The node shared by the three tet faces facing the different neighbor tets
        faces_elm = tet_faces[idx_elm][adj_diff].reshape((-1, 3))
        idx_node = _row_modes(faces[faces_elm].reshape((-1, 9)))[0]
        if len(idx_node) > 0:
            idx_test_nodes[idx_node] = True

        idx_elm, _, adj_diff = _get_elm_and_new_tag(labels, 2)
        # The 2 nodes shared by the two tet faces facing the different neighbor tets
        faces_elm = tet_faces[idx_elm][adj_diff].reshape((-1, 2))
        idx_node = np.sort(faces[faces_elm].reshape((-1, 6)))
        idx_node = idx_node[:, :5][np.diff(idx_node) == 0]
        if len(idx_node) > 0:
            idx_test_nodes[idx_node] = True

        # The steps above add too many nodes, so exclude nodes with low surface
        # curvature even though a few true spikes get lost
        m_surf = Msh()
        m_surf.nodes.node_coord = node_coord
        m_surf.elm.add_triangles(faces[idx_surface_tri, :] + 1, np.ones(len(idx_surface_tri), dtype=int))
        idx_test_nodes *= np.abs(m_surf.gaussian_curvature()) > 0.1

    # Add nodes in tets of three different regions, not counting air tets
    tag = labels.tag
    not_air = tag != -1
    tags = np.unique(tag[not_air])
    has_label = np.zeros((len(nneighb), len(tags)), dtype=bool)
    has_label[node_number_list[not_air] - 1, np.searchsorted(tags, tag[not_air])[:, None]] = True
    idx_test_nodes += _count_per_row(has_label) == 3

    # A spike node needs at least 6 neighbor nodes
    idx_test_nodes *= nneighb > 5
    # Exclude more complex surface geometries (e.g. T-junctions)
    idx_test_nodes *= face_node_diff == 0
    # Exclude nodes on outer faces
    idx_test_nodes[faces[tet_faces[adj_tets == -1]]] = False

    return idx_test_nodes


def _get_spikes_from_conn_matrix(conn_nodes, idx_test_nodes):
    """Test which nodes in idx_test_nodes are spike nodes

    Parameters
    ----------
    conn_nodes: boolean sparse matrix (nr_nodes x nr_nodes)
        node connectivity matrix
    idx_test_nodes: ndarray
        mask of the candidate nodes

    Returns
    -------
    ndarray of spike node indices

    Notes
    ------
    * nodes belonging to more complex surface configurations
     (i.e. face_node_diff > 0) must not be candidate nodes
    """
    C = conn_nodes.tocsr()
    C.sum_duplicates()
    n_nodes = C.shape[0]
    idx_test_nodes = np.flatnonzero(idx_test_nodes)

    # The neighbors of all test nodes side by side, with `rows` the test node and `neighbors` the neighbor
    neighbors_of_test = C[idx_test_nodes]
    rows = np.repeat(np.arange(len(idx_test_nodes)), neighbors_of_test.getnnz(axis=1))
    neighbors = neighbors_of_test.indices
    keys = rows.astype(np.int64) * n_nodes + neighbors

    # The edges between neighbors of the same test node, as positions in those arrays
    n_candidates = np.diff(C.indptr)[neighbors]
    source = np.repeat(np.arange(len(neighbors)), n_candidates)
    starts = np.repeat(C.indptr[neighbors], n_candidates)
    offsets = np.arange(n_candidates.sum()) - np.repeat(np.cumsum(n_candidates) - n_candidates, n_candidates)
    query = rows[source].astype(np.int64) * n_nodes + C.indices[starts + offsets]
    target = np.searchsorted(keys, query)
    target[target == len(keys)] = 0
    is_edge = keys[target] == query
    source = source[is_edge]
    target = target[is_edge]

    # Almost always all the neighbors have two neighbors themselves, which makes them a set of rings:
    # a spike if there is more than one. Connected components of all of them at once tell that.
    degree = np.bincount(source, minlength=len(neighbors))
    is_ring = np.bincount(rows[degree != 2], minlength=len(idx_test_nodes)) == 0
    _n_labels, labels = scipy.sparse.csgraph.connected_components(
        scipy.sparse.coo_matrix(
            (np.ones(source.size, dtype=bool), (source, target)),
            shape=(len(neighbors), len(neighbors)),
        ),
        directed=False,
    )
    _, first_of_component = np.unique(labels, return_index=True)
    n_components = np.bincount(rows[first_of_component], minlength=len(idx_test_nodes))
    is_spike = is_ring & (n_components > 1)

    # The connectivity of the neighbors of each of the other test nodes, from the edges between them
    first_neighbor = neighbors_of_test.indptr
    first_edge = np.searchsorted(source, first_neighbor)
    for k in np.flatnonzero(~is_ring):
        connectivity = np.zeros((first_neighbor[k + 1] - first_neighbor[k],) * 2, dtype=bool)
        edges = slice(first_edge[k], first_edge[k + 1])
        connectivity[source[edges] - first_neighbor[k], target[edges] - first_neighbor[k]] = True
        is_spike[k] = _neighbors_are_disconnected(connectivity)

    return idx_test_nodes[is_spike]


def _neighbors_are_disconnected(c):
    """Test on the boolean connectivity matrix of the neighbors of a node with
    a topology more complex than a ring of them, whether they are not all connected."""
    # Resolve topologies where some nodes have more than 2 neighbors. A node with more than 2
    # neighbors, at least two of which have exactly 2, is cut from the nodes without exactly 2.
    nnz = c.sum(axis=0)
    while np.any(nnz > 2):
        idx_2 = nnz == 2
        idx_two2neighb = np.flatnonzero((c.astype(int) @ idx_2 > 1) & ~idx_2)
        if len(idx_two2neighb) == 0:
            break
        idx_not2 = np.flatnonzero(~idx_2)
        c[np.ix_(idx_two2neighb, idx_not2)] = False
        c[np.ix_(idx_not2, idx_two2neighb)] = False
        previous_nnz = nnz
        nnz = c.sum(axis=0)
        if np.array_equal(nnz, previous_nnz):
            break

    reached = c[:, 0].copy()
    n_nodes = len(reached)
    for _ in range(n_nodes // 2 - 1):
        reached |= c @ reached
    return n_nodes != reached.sum()


def _get_new_tag_for_spikes(idx_spike_nodes, adj_tets, elm, tag, node_nr):
    """Resolve spikes by relabeling some of the tetrahedra of each spike node.

    The tetrahedra of a spike node are sorted into groups that share faces
    and have the same label. The smallest group takes the label of the group
    it shares faces with.

    Parameters
    ----------
    idx_spike_nodes : ndarray
        indices of the spike nodes
    adj_tets:
        n_tetx4 ndarray of tet neighbors (-1 in case of "air")
    elm:
        n_tetx4 ndarray of node indices
    tag:
        n_tetx1 ndarray of tet labels
    node_nr:
        total number of nodes

    Returns
    -------
    tag:
        updated n_tetx1 ndarray of tet labels
    spike_data: list of tuples of the form
        (idx_spikenode (1-based), idx_spike_tets, tag_old, tag_new)

    Notes
    ------
    * elm must contain only tetrahedra
    """
    # Restrict to the tets around spike nodes for speed
    idx = np.zeros(node_nr, dtype=bool)
    idx[idx_spike_nodes] = True
    elm = np.copy(elm) - 1

    map_new_old = np.where(np.any(idx[elm], axis=1))[0]
    map_old_new = -1 * np.ones(len(elm), dtype=int)
    map_old_new[map_new_old] = np.arange(len(map_new_old))

    elm = elm[map_new_old]
    tag_spk = tag[map_new_old]
    adj_tets_spk = map_old_new[adj_tets[map_new_old]]

    tag_buff = -1 * np.ones_like(tag_spk)
    idx_spike_tets = np.empty(0, dtype=int)
    spike_data = []
    ptr, node_tets = node_to_elements(elm, node_nr)
    for idx_node in idx_spike_nodes:
        idx_all_tets = node_tets[ptr[idx_node] : ptr[idx_node + 1]]
        idx_tets = np.copy(idx_all_tets)

        len_idx_spike_tets = 1000000
        while len(idx_tets) > 0:
            idx_group = [idx_tets[0]]
            tag_group = tag_spk[idx_group[0]]
            len_idx_group = 0
            while len(idx_group) > len_idx_group:
                len_idx_group = len(idx_group)
                idx_group = np.append(idx_group, adj_tets_spk[idx_group].flatten())
                idx_group = idx_group[(idx_group != -1) * (tag_spk[idx_group] == tag_group)]
                idx_group = np.intersect1d(idx_group, idx_tets)
            if len_idx_group < len_idx_spike_tets:
                idx_spike_tets = idx_group
                len_idx_spike_tets = len_idx_group
            idx_tets = np.setdiff1d(idx_tets, idx_group)

        idx_neigh = np.intersect1d(adj_tets_spk[idx_spike_tets], idx_all_tets)
        idx_neigh = np.setdiff1d(idx_neigh, idx_spike_tets)
        tag_neigh = tag_spk[idx_neigh]
        if np.any(np.diff(tag_neigh)):
            logger.warning(f"ambiguous new tag for node {idx_node}")
        tag_buff[idx_spike_tets] = tag_neigh[0]

        spike_data.append(
            (
                idx_node + 1,
                map_new_old[idx_spike_tets],
                tag_spk[idx_spike_tets[0]],
                tag_neigh[0],
            )
        )

    new_tag = -1 * np.ones_like(tag)
    new_tag[map_new_old] = tag_buff
    tag = np.copy(tag)
    tag[new_tag != -1] = new_tag[new_tag != -1]
    return tag, spike_data


def _get_candidates_for_splitting(sp_dat, node_number_list, idx_surf_nodes):
    """
    Determines all spikes that might be suited for splitting. The basic idea is
    that a spike can be split if there is a second node to which all tets of the
    spike are also connected. Then, the spike can be split by adding a new node
    in the middle of the line between the orignal spike node and the second node.

    Parameters
    ----------
    sp_dat : list of tuples of the form
        (idx_spikenode (1-based), idx_spike_tets, tag_old, tag_new)
    node_number_list :
        n_tetx4 ndarray of node indices
    idx_surf_nodes : boolean ndarray
        True for nodes at region boundaries

    Returns
    -------
    splittest : list of tuples of the form
        (idx_spikenode (1-based), idx_2nd_node, tag_old, tag_new)
    sp2_spike_tets : nx2 ndarray
        tet indices of spikes having 2 tets
        (see _combine_small_spikes for further information)
    sp2_unique_nodes : nx2 ndarray
        for the spikes with 2 tets, the nodes in only one of the two tets
    """
    splittest = []
    sp2_spike_tets = np.empty((0, 2), dtype="int32")
    sp2_unique_nodes = np.empty((0, 2), dtype="int32")

    for sp in sp_dat:
        idx_sp_node = sp[0]
        idx_sp_tets = sp[1]
        old_tag = sp[2]
        new_tag = sp[3]

        if len(idx_sp_tets) < 2:
            logger.info(" _get_candidates_for_splitting: spike with one tetrahedron should not occur at this stage")

        elif len(idx_sp_tets) == 2:
            un, cn = np.unique(node_number_list[idx_sp_tets], return_counts=True)
            idx = np.where(cn == 1)[0]
            if len(idx) == 2:
                sp2_unique_nodes = np.append(sp2_unique_nodes, un[idx].reshape((1, 2)), axis=0)
                sp2_spike_tets = np.append(sp2_spike_tets, idx_sp_tets.reshape((1, 2)), axis=0)
            else:
                logger.info(" _get_candidates_for_splitting: weird spike with two tets")
        else:
            # Look for a 2nd node to which all tets of the spike are connected
            un, cn = np.unique(node_number_list[idx_sp_tets], return_counts=True)
            idx = np.where((un != idx_sp_node) * (cn == len(idx_sp_tets)))[0]
            if len(idx) == 0:
                # Otherwise pick the one non-surface node, if there is exactly one
                idx2 = np.where(~idx_surf_nodes[un - 1])[0]
                if len(idx2) == 1:
                    splittest.append((idx_sp_node, un[idx2[0]], old_tag, new_tag))
                    # The tets of the spike not connected to the 2nd node are not
                    # tested and get the standard new tag
            elif len(idx) == 1:
                splittest.append((idx_sp_node, un[idx[0]], old_tag, new_tag))
            else:
                logger.info(" _get_candidates_for_splitting: weird spike with two fully connected 2nd nodes")

    return splittest, sp2_spike_tets, sp2_unique_nodes


def _select_splits_from_candidates(splittest, node_number_list, node_coord, tag_org):
    """
    Determines the spikes that will be split from the candidates.
    The spikes have to fulfill two criteria:
        * All tets connected to both the spike node and the 2nd node have to
          have the same tag.
        * When projected on the line between the spike node and the 2nd node,
          all other nodes of these tets have to fall approx. in the middle of
          the line.

    Parameters
    ----------
    splittest : list of tuples of the form
        (idx_spikenode (1-based), idx_2nd_node, tag_old, tag_new)
    node_number_list :
        n_tetx4 ndarray of node indices
    node_coord :
        n_nodesx3 ndarray of node positions.
    tag_org :
        n_tetx1 ndarray of tet labels BEFORE any spike removal

    Returns
    -------
    splitlist : list of tuples of the form
        (idx_spikenode (1-based), idx_2nd_node, tag_old, tag_new)
    """
    splitlist = []
    ptr, node_tets = node_to_elements(
        node_number_list - 1,
        len(node_coord),
        np.array([sp[:2] for sp in splittest], dtype=int).reshape(-1) - 1,
    )
    for sp in splittest:
        idx_n1 = sp[0]
        idx_n2 = sp[1]
        idx_orgtets = np.intersect1d(
            node_tets[ptr[idx_n1 - 1] : ptr[idx_n1]],
            node_tets[ptr[idx_n2 - 1] : ptr[idx_n2]],
            assume_unique=True,
        )
        if len(idx_orgtets) == 0:
            raise ValueError(
                "The two nodes are not connected! This happens sporadically. Running the meshing again (charm subID --mesh) should solve the problem."
            )

        if np.max(tag_org[idx_orgtets]) != np.min(tag_org[idx_orgtets]):
            # Happens when the 2nd node is in the "ring" of surface nodes around the first node
            continue

        un = np.unique(node_number_list[idx_orgtets])
        idx_others = un[(un != idx_n1) * (un != idx_n2)]

        v1 = node_coord[idx_n1 - 1, :] - node_coord[idx_n2 - 1, :]
        v2 = node_coord[idx_n1 - 1, :] - node_coord[idx_others - 1, :]
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2, axis=1)
        cosalpha = np.sum(v1 * v2, axis=1) / (norm_v1 * norm_v2)

        if np.all(np.abs(cosalpha - 0.5) < 0.3):  # 0.3 is a magic number determined during initial testing
            splitlist.append(sp)

    return splitlist


def _combine_small_spikes(sp2_unique_nodes, sp2_spike_tets, adj_tets, node_number_list, tag_org, nr_nodes):
    """
    At thin interfaces, two spikes with each 2 tets can be directly next to each other.
    The function combines them to a common spike with 4 tets and returns them as list
    of spikes for splitting.

    Parameters
    ----------
    sp2_unique_nodes : nx2 ndarray
        for the spikes with 2 tets, the nodes in only one of the two tets
    sp2_spike_tets : nx2 ndarray
        tet indices of spikes having 2 tets
    adj_tets :
        n_tetx4 ndarray of tet neighbors (-1 in case of "air")
    node_number_list :
        n_tetx4 ndarray of node indices
    tag_org :
        n_tetx1 ndarray of tet labels BEFORE any spike removal
    nr_nodes :
        total number of nodes

    Returns
    -------
    splitlist : list of tuples of the form
        (idx_spikenode (1-based), idx_2nd_node, tag_old, tag_new)
    """
    sp2_unique_nodes = np.sort(np.copy(sp2_unique_nodes), axis=1)
    un, cn = np.unique(sp2_unique_nodes, axis=0, return_counts=True)
    un = un[cn > 1]

    splitlist = []
    for i in un:
        idx_spikes = np.where(np.all(i == sp2_unique_nodes, axis=1))[0]
        un2, cn2 = np.unique(node_number_list[sp2_spike_tets[idx_spikes]], return_counts=True)
        idx_sp_nodes = un2[cn2 == 4]

        if len(idx_sp_nodes) == 2:
            _, sp_dat_hlp = _get_new_tag_for_spikes(idx_sp_nodes - 1, adj_tets, node_number_list, tag_org, nr_nodes)
            splitlist.append((idx_sp_nodes[0], idx_sp_nodes[1], sp_dat_hlp[1][3], sp_dat_hlp[0][3]))

    return splitlist


def _split_spikes(m, splitlist):
    """Splits the spikes in the splitlist and updates the tags, in place

    Parameters
    ----------
    m : charm.mesh.msh.Msh
    splitlist : list of tuples of the form
        (idx_spikenode (1-based), idx_2nd_node, tag_old, tag_new)

    Returns
    -------
    idx_splittets :
        indices of the split tets (for visualization and debugging)
    """
    splitlist = np.array(splitlist)
    if len(splitlist) > 0:
        splitlist[:, :2] = np.sort(splitlist[:, :2], axis=1)
        idx = np.unique(splitlist[:, :2], return_index=True, axis=0)[1]
        splitlist = splitlist[idx]

    splits = m.split_tets_along_lines(splitlist[:, :2]) if len(splitlist) > 0 else []
    for (idx_tets1, idx_tets2), (_, _, old_tag, new_tag) in zip(splits, splitlist):
        m.elm.tag1[idx_tets1 - 1] = new_tag
        m.elm.tag1[idx_tets2 - 1] = old_tag

    m.elm.tag2[:] = m.elm.tag1
    return np.concatenate([tets for split in splits for tets in split]) if splits else np.empty(0, dtype="int32")


def _likeliest_tags(vol, coords, tags, chunk_size=1 << 18):
    """The tag with the highest probability at each of the (3, n) voxel coordinates, the lowest of them for a tie, or 0
    without any. The probability of a tag is the linear interpolation of vol == tag."""
    # Interpolating with scipy.ndimage.map_coordinates would need a copy of the volume for every tag
    last = np.array(vol.shape)[:, None] - 1
    best_tag = np.zeros(coords.shape[1], dtype=tags.dtype)
    for start in range(0, coords.shape[1], chunk_size):
        chunk = coords[:, start : start + chunk_size]
        is_inside = ((chunk >= 0) & (chunk <= last)).all(axis=0)
        chunk = np.where(is_inside, chunk, 0.0)
        lower = np.floor(chunk).astype(np.intp)
        upper = np.minimum(lower + 1, last)
        fraction = chunk - lower
        corners = []
        for corner in itertools.product((False, True), repeat=3):
            labels = vol[tuple(np.where(is_upper, upper[a], lower[a]) for a, is_upper in enumerate(corner))]
            weights = [fraction[a] if is_upper else 1.0 - fraction[a] for a, is_upper in enumerate(corner)]
            corners.append((labels, weights[0] * weights[1] * weights[2] * is_inside))

        best = np.zeros(chunk.shape[1], dtype=tags.dtype)
        best_p = np.zeros(chunk.shape[1], dtype=np.float32)
        for tag in tags:
            p = np.zeros(chunk.shape[1])
            for labels, weight in corners:
                p += weight * (labels == tag)
            p = p.astype(np.float32)
            is_better = p > best_p
            best[is_better] = tag
            best_p[is_better] = p[is_better]
        best_tag[start : start + chunk_size] = best
    return best_tag


def update_tag_from_label_img(m, adj_tets, vol, affine, label_GM=None, label_CSF=None):
    """Relabels tetrahedra that both
        * more likely belong to another label, based on the label image
        * have more than one face to a neighbor with a different label

    Parameters
    ----------
    m: charm.mesh.msh.Msh
    adj_tets:
        n_tetx4 ndarray of tet neighbors (-1 in case of "air")
    vol : 3d ndarray
        label image
    affine : 4x4 ndarray
        affine transformation from voxel indices to world mm coordinates
    label_GM : int, optional
        label used for GM tets. The default is None.
    label_CSF : int, optional
        label used for CSF tets. The default is None.

    Returns
    -------
    m:
        mesh with updated m.elm.tag1 and m.elm.tag2

    Notes
    ------
    * The mesh must contain only tetrahedra
    * done repeatedly until no tets are relabeled anymore (max 20 times)
    * when labels for GM and CSF are given, CSF is not relabeled to GM (avoids
      a few GM spikes)
    * updates tag1 and tag2 of m.elm
    """
    tags = np.unique(m.elm.tag1)
    # Only tets with more than one neighbor of another label get relabeled, so their likeliest labels are looked up as
    # they become such candidates
    best_tag = np.zeros_like(m.elm.tag1)
    looked_up = np.zeros(m.elm.nr, dtype=bool)

    m.elm.tag2 = np.copy(m.elm.tag1)
    labels = _NeighborLabels(m.elm.tag1, adj_tets)
    for _ in range(20):
        nr_diff_pre = labels.n_differ.copy()
        candidates = nr_diff_pre > 1
        new = np.flatnonzero(candidates & ~looked_up)
        if len(new):
            best_tag[new] = _likeliest_tags(vol, element_grid_coordinates(m, vol.shape, affine, new), tags)
            looked_up[new] = True
        idx_relabel = candidates & (best_tag != m.elm.tag1)
        if label_GM is not None:
            idx_relabel[(m.elm.get_tags(label_CSF)) & (best_tag == label_GM)] = False
        relabel = np.flatnonzero(idx_relabel)
        labels.relabel(relabel, best_tag[relabel])

        # Undo the relabeling of tets that got more "spiky"
        undo = relabel[labels.n_differ[relabel] > nr_diff_pre[relabel]]
        labels.relabel(undo, m.elm.tag2[undo])
        if len(relabel) == len(undo):
            break

    # Tets relabeled to 0 get their original label back
    idx_relabel = m.elm.get_tags(0)
    m.elm.tag1[idx_relabel] = m.elm.tag2[idx_relabel]
    logger.info(f"   Relabeled {np.sum(m.elm.tag1 != m.elm.tag2)} tets")
    m.elm.tag2[:] = m.elm.tag1
    return m


def update_tag_from_tet_neighbors(m, faces, tet_faces, adj_tets, nr_iter=12):
    """Relabels tetrahedra that have
        * 4 neighbors all with a different label
        * 3 neighbors with a different label, 2 of which share a label (e.g. a
          tet with label 2 surrounded by 2, 3, 4, 4 is relabeled to 4)
        * 2 neighbors with the same different label, where a simple surface
          analysis indicates a surface defect

    This is repeated nr_iter times. Most tetrahedra that get relabeled
    repeatedly are blocked from further relabeling. Full convergence is not
    guaranteed.

    Parameters
    ----------
    m: charm.mesh.msh.Msh
    faces:
        n_facesx3 ndarray of triangle nodes
    tet_faces:
        n_tetsx4 ndarray of tet faces (indices into the faces array)
    adj_tets:
        n_tetx4 ndarray of tet neighbors (-1 in case of "air")
    nr_iter: int, optional
        number of iterations. The default is 12.

    Returns
    -------
    m:
        mesh with updated m.elm.tag1 and m.elm.tag2

    Notes
    ------
    * The mesh must contain only tetrahedra
    * updates tag1 and tag2 of m.elm
    """
    tag = np.copy(m.elm.tag1)
    labels = _NeighborLabels(tag, adj_tets, tet_faces)
    tag_buffer = np.copy(m.elm.tag1)
    relabeling_allowed = np.ones_like(m.elm.tag1, dtype=bool)
    for i in range(nr_iter):
        # Only the tets relabeled in an iteration can differ from the tags of the one before
        just_relabelled = []
        for k in (4, 3):
            idx_elm, new_tag, _ = _get_elm_and_new_tag(labels, k)
            labels.relabel(idx_elm, new_tag)
            just_relabelled.append(idx_elm)
        just_relabelled = np.unique(np.concatenate(just_relabelled))

        idx_elm, new_tag, adj_diff = _get_elm_and_new_tag(labels, 2)
        # Exclude tets at the outer surface and those blocked from relabeling
        idx = new_tag > -1
        idx &= relabeling_allowed[idx_elm]
        idx_elm = idx_elm[idx]
        new_tag = new_tag[idx]
        # The 2 nodes shared by the two tet faces facing the different neighbor tets
        faces_elm = tet_faces[idx_elm][adj_diff[idx]].reshape((-1, 2))
        facenodes_elm = np.sort(faces[faces_elm].reshape((-1, 6)))
        facenodes_elm = facenodes_elm[:, :5][np.diff(facenodes_elm) == 0].reshape((-1, 2))
        # The two different neighbors have the same label, so face_node_diff > 0 reveals
        # a surface defect rather than a T-junction
        idx_surface_tri = np.flatnonzero(labels.is_surface)
        idx = np.max(_face_node_diff(faces, idx_surface_tri, facenodes_elm, m.nodes.nr), axis=1) > 0
        labels.relabel(idx_elm[idx], new_tag[idx])
        touched = np.union1d(just_relabelled, idx_elm[idx])

        if i > 2:
            # Stop flip-flopping between the original and a second label
            back = touched[(tag[touched] == m.elm.tag1[touched]) & (tag[touched] != tag_buffer[touched])]
            relabeling_allowed[back] = False
            # Keep the relabeling of tets with two different neighbors from giving them 3 or 4 again
            relabeling_allowed[just_relabelled[tag[just_relabelled] == tag_buffer[just_relabelled]]] = False
        logger.info(f"     It. {i}: relabeled {np.count_nonzero(tag[touched] != tag_buffer[touched])} tets")
        tag_buffer[touched] = tag[touched]

    logger.info(f"   Relabeled {np.sum(m.elm.tag1 != tag)} tets")
    m.elm.tag1 = tag
    m.elm.tag2[:] = m.elm.tag1
    return m


def update_tag_from_surface(m, faces, tet_faces, adj_tets, do_splits=False, fast_track=False):
    """Relabels tetrahedra in localized spikes, found by analysis of the
    surface topology

    Parameters
    ----------
    m: charm.mesh.msh.Msh
    faces:
        n_facesx3 ndarray of triangle nodes
    tet_faces:
        n_tetsx4 ndarray of tet faces (indices into the faces array)
    adj_tets:
        n_tetx4 ndarray of tet neighbors (-1 in case of "air")
    do_splits: bool
        whether to split spikes that reach deep into two regions
        (standard: False)
    fast_track: bool
        whether to test only nodes connected to three different regions.
        This leads to far less nodes that need to be tested. However,
        spikes, e.g. in GM sulci will then not be removed.
        (standard: False)

    Returns
    -------
    m:
        mesh with updated m.elm.tag1 and m.elm.tag2

    Notes
    ------
    * The mesh must contain only tetrahedra
    * updates tag1 and tag2 of m.elm
    * for do_splits=True: variables faces, tet_faces, adj_tets will
      be outdated after the call, as the function adds new tetrahedra
    """
    labels = _NeighborLabels(m.elm.tag1, adj_tets, tet_faces)
    idx_surface_tri, face_node_diff, nneighb, conn_nodes = _get_surfaces(faces, labels, m.nodes.nr)

    idx_test_nodes = _get_test_nodes(
        faces,
        tet_faces,
        adj_tets,
        labels,
        idx_surface_tri,
        face_node_diff,
        nneighb,
        m.nodes[:],
        m.elm.node_number_list,
        fast_track=fast_track,
    )

    logger.info(f"     Testing {np.sum(idx_test_nodes)} nodes (matrix: {conn_nodes.shape}, {conn_nodes.nnz} entries)")
    idx_spike_nodes = _get_spikes_from_conn_matrix(conn_nodes, idx_test_nodes)

    tag_buff = m.elm.tag1
    m.elm.tag1, sp_dat = _get_new_tag_for_spikes(idx_spike_nodes, adj_tets, m.elm[:], m.elm.tag1, m.nodes.nr)
    logger.info(f"   Relabeled {np.sum(m.elm.tag1 != m.elm.tag2)} tets")
    m.elm.tag2[:] = m.elm.tag1

    if do_splits:
        idx_surf_nodes = conn_nodes.getnnz(axis=0) > 0
        splittest, sp2_tets, sp2_uniquenodes = _get_candidates_for_splitting(
            sp_dat, m.elm.node_number_list, idx_surf_nodes
        )
        splitlist = _select_splits_from_candidates(splittest, m.elm.node_number_list, m.nodes.node_coord, tag_buff)

        # At thin interfaces, two spikes of 2 tets each can be next to each other.
        # They are combined into one spike of 4 tets to split.
        splitlist += _combine_small_spikes(
            sp2_uniquenodes,
            sp2_tets,
            adj_tets,
            m.elm.node_number_list,
            tag_buff,
            m.nodes.nr,
        )

        n_tet_pre = m.elm.nr
        _split_spikes(m, splitlist)
        logger.info(f"   Split {m.elm.nr - n_tet_pre} tets")
        m.elm.tag2 = m.elm.tag1.copy()

    return m


def _remove_spikes(m, label_img, affine, label_GM=2, label_CSF=3):
    """Runs the three spike removal steps

    Parameters
    ----------
    m : charm.mesh.msh.Msh
        mesh from cgal, has to be without surfaces!
    label_img: 3D np.ndarray in uint8 format
        Labeled image from segmentation
    affine: 4x4 np.ndarray
        Affine transformation from voxel coordinates to world coordinates
    label_GM : int, optional
        label for GM volume. The default is 2.
    label_CSF : int, optional
        label for CSF volume. The default is 3.

    Returns
    -------
    msh: charm.mesh.msh.Msh
        Mesh structure
    """
    logger.info("Removing Spikes")
    logger.info(" Step 1: Update tags from label image")
    faces, tet_faces, adj_tets = m.elm.tet_faces_and_neighbors()
    tag_buff = m.elm.tag1.copy()
    m = update_tag_from_label_img(m, adj_tets, label_img, affine, label_GM=label_GM, label_CSF=label_CSF)

    logger.info(" Step 2: Update tags from tet neighbors")
    m = update_tag_from_tet_neighbors(m, faces, tet_faces, adj_tets)

    logger.info(" Step 3: Resolve remaining localized spikes ")
    m = update_tag_from_surface(m, faces, tet_faces, adj_tets, do_splits=True)

    logger.info(
        f"Done Removing Spikes: Total number of relabeled tets: {np.sum(m.elm.tag1[: len(tag_buff)] != tag_buff)}; "
        f"Number of split tets: {len(m.elm.tag1) - len(tag_buff)}"
    )

    return m.crop_mesh(elements=np.flatnonzero(m.elm.tag1 != -1) + 1)


def _warn_dropped_labels(m, label_img):
    """Warn about labels of the image without tetrahedra, as CGAL drops regions it never reaches"""
    counts = np.zeros(int(label_img.max()) + 1, dtype=np.int64)
    # In slabs, as bincount takes a copy of its input as intp
    for start in range(0, label_img.shape[2], 16):
        counts += np.bincount(label_img[:, :, start : start + 16].ravel(order="K"), minlength=len(counts))
    dropped = np.setdiff1d(np.flatnonzero(counts[1:]) + 1, m.elm.tag1)
    if len(dropped):
        logger.warning(f"Label(s) {dropped.tolist()} dropped during meshing")


def _relabel_microtets(m, el_max=0.0001):
    """CGAL can create spurious groups of microscopic tetrahedra at region
    boundaries. Relabeling each group to its most common tag moves the
    boundary away, so that mmg fixes them even with -nosurf.

    Parameters
    ----------
    m : charm.mesh.msh.Msh
        Mesh structure.
    el_max : float, optional
        maximal edge length. Tetrahedra will be relabeled
        when all edges are shorter than el_max.
        The default is 0.0001.

    Returns
    -------
    m : charm.mesh.msh.Msh
        Mesh structure.
    """
    M = m.nodes.node_coord[m.elm.node_number_list - 1]
    # the tets with all edges short have all nodes within el_max along each axis
    near = np.flatnonzero((np.ptp(M, axis=1) < el_max).all(axis=1))
    M = M[near]
    E = M[:, [0, 0, 0, 1, 1, 2]] - M[:, [1, 2, 3, 2, 3, 3]]
    idx = near[np.max(np.linalg.norm(E, axis=2), axis=1) < el_max]

    if len(idx) == 0:
        return m

    idx_c = m.elm.connected_components(idx + 1)

    for i in idx_c:
        logger.debug(f"Relabeling group of {len(i)} micro-tets")
        m.elm.tag1[i - 1] = np.argmax(np.bincount(m.elm.tag1[i - 1]))
    m.elm.tag2[:] = m.elm.tag1
    return m


def _morton_code(points):
    """Position of each point along a Z-order curve over its bounding box."""

    def spread_bits(v):
        v = (v | (v << 16)) & 0x030000FF
        v = (v | (v << 8)) & 0x0300F00F
        v = (v | (v << 4)) & 0x030C30C3
        return (v | (v << 2)) & 0x09249249

    low = points.min(axis=0)
    cells = (points - low) / (points.max(axis=0) - low).max() * (2**10 - 1)
    x, y, z = cells.astype(np.int64).T
    return spread_bits(x) | (spread_bits(y) << 1) | (spread_bits(z) << 2)


def _spatially_ordered(nodes, tetrahedra, tetrahedra_tags, triangles):
    # CGAL's concurrent meshing leaves neighbors scattered in memory, and mmg
    # visits elements through their neighbors. Sorting more than halves its run
    # time on a 4M tetrahedra head mesh, ahead of mmg's own Scotch renumbering.
    node_order = np.argsort(_morton_code(nodes), kind="stable")
    new_number = np.empty(len(node_order), dtype=tetrahedra.dtype)
    new_number[node_order] = np.arange(1, len(node_order) + 1)

    nodes = nodes[node_order]
    tetrahedra = new_number[tetrahedra - 1]
    tet_order = np.argsort(_morton_code(nodes[tetrahedra - 1].mean(1)), kind="stable")
    return (
        nodes,
        tetrahedra[tet_order],
        tetrahedra_tags[tet_order],
        new_number[triangles - 1],
    )


def _run_mmg(m, repeats=2, mmg_noinsert=True):
    """Improve mesh quality using mmg3d.

    Parameters
    ----------
    m : charm.mesh.msh.Msh
        Mesh structure, with triangles and tetrahedra.
    repeats : int
        Number of mmg runs.
    mmg_noinsert : bool
        Do not insert additional points.

    Returns
    -------
    m : charm.mesh.msh.Msh
        Mesh structure.
    """
    logger.info("Improving Mesh Quality")

    for i in range(repeats):
        is_tri = m.elm.elm_type == 2
        is_tet = m.elm.elm_type == 4
        nodes, tets, tet_tags, tris = _spatially_ordered(
            m.nodes.node_coord.astype(np.float64),
            m.elm.node_number_list[is_tet].astype(np.int32),
            m.elm.tag1[is_tet].astype(np.int32),
            m.elm.node_number_list[is_tri, :3].astype(np.int32),
        )
        nodes, tets, tet_tags, tris, tri_tags = remesh(
            np.ascontiguousarray(nodes),
            np.ascontiguousarray(tets),
            np.ascontiguousarray(tet_tags),
            np.ascontiguousarray(tris),
            np.ascontiguousarray(m.elm.tag1[is_tri], dtype=np.int32),
            noinsert=mmg_noinsert,
            hsiz=None if mmg_noinsert else 100.0,
            hmin=None if mmg_noinsert else 1.3,
        )
        elements = Elements(triangles=tris, tetrahedra=tets)
        elements.tag1 = np.concatenate((tri_tags, tet_tags)).astype(elements.tag1.dtype)
        elements.tag2 = elements.tag1.copy()
        m = Msh(Nodes(nodes), elements)

        logger.info(f"Tetraedras after remeshing run {i + 1}: {len(m.elm.tetrahedra)}")

    return m


def create_mesh(
    label_img,
    affine,
    elem_sizes=None,
    smooth_size_field=2,
    skin_facet_size=2.0,
    facet_distances=None,
    optimize=False,
    remove_spikes=True,
    skin_tag=1005,
    hierarchy=None,
    apply_cream=True,
    smooth_steps=5,
    skin_care=20,
    mmg_noinsert=False,
    debug=False,
    debug_path="",
):
    """Create a mesh from a labeled image.

    The maximum element sizes (CGAL facet_size and cell_size) are controlled
    by elem_sizes:
        size = clip(slope * thickness, *range)
    where "thickness" is the local tissue thickness and "range" is the size
    range of the label in elem_sizes, or the "standard" one. The CGAL
    facet_distance is calculated the same way from facet_distances. This lets
    the meshing adjust sizes to local needs.

    Parameters
    ----------
    label_img: 3D np.ndarray in uint8 or uint16 format
        Labeled image from segmentation
    affine: 4x4 np.ndarray
        Affine transformation from voxel coordinates to world coordinates
    elem_sizes: dictionary (optional)
        Lists the relationship between thickness and elem_sizes.
        Label-specific relationships can be added if needed, e.g. for label 2:
            {"standard": {"range": [1, 5], "slope": 1.0},
                    "2": {"range": [1, 2], "slope": 0.7}}
        "range" determines the minimum and maximum values for element sizes.
        "slope" determines relationship between thickness and element sizes.
        Note: Label indices are used as keys, and need to be provided as string
        Default: {"standard": {"range": [1, 5], "slope": 1.0}}
    smooth_size_field: int (optional)
        Defines the size of a triangular kernel to smooth the size field. A bit
        of smoothing helps to remove the effect of a few outliers in the
        thickness estimates on the size field. Set to 0 to disable.
        The kernel size is 2*smooth_size_field+1 in voxels. Default:  2
    skin_facet_size: float (optional)
        Maximum size for the triangles of the outermost surface. If set to None,
        the elements of the outermost surface will be scaled the same way as
        the other surfaces. Default:  2.0
    facet_distances: dictionary (optional)
        Relationship between thickness and facet_distance. For small
        facet_distance values, the meshing will follow the label boundaries
        in the original image more strictly. This also means more elements.
        Label-specific relationships can be added if needed.
        "range": Minimum and maximum values for facet_distance
        "slope": Steepness of relationship between thickness and facet_distance.
        Default: {"standard": {"range": [0.1, 3], "slope": 0.5}}
    optimize: bool (optional)
        Whether to apply sliver perturbation, exudation, and lloyd optimization
        to the mesh with CGAL. Default: False
    remove_spikes: bool (optional)
        Whether to remove spikes to create smoother meshes. Default: True
    skin_tag: float (optional)
        1) Restrict effects of skin_facet_size to the outer boundary of the
           region with label skin_tag-1000 (i.e. 5 for 1005)
        2) Add outer surface to mesh using given tag. Set to None to disable.
        NOTE: This surface will replace any other surface with the same tag.
        Default: 1005
    hierarchy: list of ints or None (optional)
        Tags in order of priority for the label of the triangles between two
        regions. Default: (1, 2, 9, 3, 4, 8, 7, 6, 11, 10, 12, 5), i.e. WM (1)
        has highest priority, GM (2) comes next, etc.
    apply_cream: bool (optional)
        Whether to apply a cream layer around the head, which removes spikes on its outside
    smooth_steps: int (optional)
        Number of smoothing steps applied to the final mesh surfaces. Default: 5
    skin_care: int (optional)
        Number of additional smoothing steps applied to the skin. Default: 20
    mmg_noinsert : bool, optional, default: False
        Keep MMG from inserting points, so the number of elements does not grow (not recommended).
    debug : bool, optional, default: False
        Whether to save intermediate mesh results
    debug_path : string, optional, default: ""
        The path to use to save the debug output

    Returns
    -------
    msh: charm.mesh.msh.Msh
        Mesh structure
    """
    if hierarchy is None:
        hierarchy = (1, 2, 9, 3, 4, 8, 7, 6, 11, 10, 12, 5)
    if elem_sizes is None:
        elem_sizes = {"standard": {"range": [1, 5], "slope": 1.0}}
    if facet_distances is None:
        facet_distances = {"standard": {"range": [0.1, 3], "slope": 0.5}}
    if "standard" not in elem_sizes:
        raise ValueError('elem_sizes needs a "standard" entry')
    if "standard" not in facet_distances:
        raise ValueError('facet_distances needs a "standard" entry')

    if label_img.dtype not in [np.uint8, np.uint16]:
        raise MeshingError("Image must be of type uint8 or uint16")

    label_img = label_img.astype(np.uint16, copy=False)

    if apply_cream:
        label_img, affine = transformations.pad_vol(label_img, affine, 30)

    logger.info("Calculating tissue thickness")
    start = time.perf_counter()
    thickness = calc_thickness(label_img)
    thickness[thickness < 0.5] = 100  # background
    voxel_size = get_vox_size(affine)
    if not np.allclose(np.diff(voxel_size), 0):
        logger.warning("Anisotropic image, meshing may contain extra artifacts")
    thickness *= np.average(voxel_size)

    logger.info("Calculating sizing fields")
    size_field = _sizing_field_from_thickness(label_img, thickness, elem_sizes)
    distance_field = _sizing_field_from_thickness(label_img, thickness, facet_distances)
    del thickness

    if apply_cream:
        logger.info("Applying cream mask")
        apply_cream_layer(label_img, size_field, distance_field, 20)

    # Smoothing reduces the effect of outliers in the thickness map, which show up as
    # localized small thickness values at some of the tissue boundaries
    if smooth_size_field:
        size_field **= 1 / 3  # compress high values to preserve edges better
        kernel = smooth_size_field + 1 - np.abs(np.arange(-smooth_size_field, smooth_size_field + 1, 1))
        kernel = kernel / np.sum(kernel)
        # Left to allocate its output, scipy changes it to C order, which CGAL's bindings would copy back
        smoothed = np.empty_like(size_field)
        for i in range(3):
            scipy.ndimage.convolve1d(size_field, kernel, axis=i, output=smoothed, mode="constant", cval=0.0, origin=0)
            size_field, smoothed = smoothed, size_field
        del smoothed
        size_field **= 3

    # Limit the triangle size of the outer surface so that electrode meshing works
    if skin_facet_size is not None:
        head = (label_img > 0) & (label_img != ElementTags.CREAM)
        boundary = head & dilate_cube(~head)
        if skin_tag is not None:
            # Only the boundary of label skin_tag-1000, to save tetrahedra
            is_skin = label_img == skin_tag - ElementTags.TH_SURFACE_START
            boundary = dilate_cube(boundary & is_skin) & is_skin
            del is_skin
        else:
            boundary = dilate_cube(boundary)
        size_field[boundary] = skin_facet_size
        size_field[label_img == ElementTags.CREAM] = skin_facet_size
        del head, boundary

    logger.info(f"Time to prepare meshing: {format_time(time.perf_counter() - start)}")

    if debug:
        tmp_nii = nib.Nifti1Image(size_field, affine)
        nifti.save(tmp_nii, os.path.join(debug_path, "size_field.nii.gz"))
        tmp_nii = nib.Nifti1Image(distance_field, affine)
        nifti.save(tmp_nii, os.path.join(debug_path, "distance_field.nii.gz"))
        tmp_nii = nib.Nifti1Image(label_img, affine)
        nifti.save(tmp_nii, os.path.join(debug_path, "label_img.nii.gz"))
        del tmp_nii

    # Few different values, as they come from the thickness, and the field stays allocated through the meshing
    distance_field = _index_field(distance_field)
    trim_heap()
    start = time.perf_counter()
    m = image2mesh(
        label_img,
        affine,
        facet_size=size_field,
        facet_distance=distance_field,
        cell_size=size_field,
        do_perturb=optimize,
        do_exude=optimize,
        do_lloyd=optimize,
        # The surfaces are reconstructed later
        with_triangles=False,
    )

    del size_field
    del distance_field

    logger.info(f"Time to mesh: {format_time(time.perf_counter() - start)}")

    start = time.perf_counter()
    _warn_dropped_labels(m, label_img)
    m = _relabel_microtets(m)

    if debug:
        write_msh(m, os.path.join(debug_path, "before_despike.msh"))

    if remove_spikes:
        m = _remove_spikes(m, label_img, affine, label_GM=2, label_CSF=3)
    del label_img

    if apply_cream:
        logger.info("Remove cream mask")
        tags_keep = np.setdiff1d(np.unique(m.elm.tag1), ElementTags.CREAM)
        m = m.crop_mesh(tags=tags_keep)

    idx = m.elm.connected_components()
    m = m.crop_mesh(elements=max(idx, key=np.size))

    logger.info("Reconstructing Surfaces")
    m.fix_th_node_ordering()
    m.reconstruct_unique_surface(hierarchy=hierarchy, add_outer_as=skin_tag)

    if debug:
        write_msh(m, os.path.join(debug_path, "before_smooth.msh"))

    trim_heap()
    m = _run_mmg(m, 1, mmg_noinsert)

    if smooth_steps > 0:
        logger.info("Smoothing Mesh Surfaces")
        m.smooth_surfaces(smooth_steps, step_size=0.3, max_gamma=10)

    if skin_care > 0:
        logger.info("Extra Skin Care")
        m.smooth_surfaces(skin_care, step_size=0.3, tags=skin_tag, max_gamma=10)

    if debug:
        write_msh(m, os.path.join(debug_path, "before_mmg.msh"))

    m = _run_mmg(m, 2, mmg_noinsert)

    logger.info(f"Time to post-process mesh: {format_time(time.perf_counter() - start)}")
    return m


def apply_cream_layer(label_img, size_field, distance_field, cream_thickness):
    # Each layer only depends on the one before it, so only those voxels need looking at. A voxel on the
    # image boundary is its own neighbor outside of the image, as in grey_dilation's reflective boundary.
    shape = np.array(label_img.shape)
    layer = np.nonzero(dilate_cross(label_img > 0) & (label_img == 0))
    for _ in range(cream_thickness):
        coords = np.array(layer)
        if coords.shape[1] == 0:
            break
        neighbors = np.repeat(coords[:, None], 6, axis=1)
        for axis in range(3):
            neighbors[axis, 2 * axis] = np.maximum(coords[axis] - 1, 0)
            neighbors[axis, 2 * axis + 1] = np.minimum(coords[axis] + 1, shape[axis] - 1)
        neighbor_labels = label_img[tuple(neighbors)]
        is_assigned = neighbor_labels > 0

        for field in (size_field, distance_field):
            values = np.where(is_assigned, field[tuple(neighbors)], -1)
            field[layer] = values.max(axis=0)
        label_img[layer] = ElementTags.CREAM

        # The next layer is what's still background around this one
        is_next = ~is_assigned
        candidates = neighbors[:, is_next]
        candidates = candidates[:, label_img[tuple(candidates)] == 0]
        layer = np.unravel_index(
            np.unique(np.ravel_multi_index(tuple(candidates), label_img.shape)),
            label_img.shape,
        )
