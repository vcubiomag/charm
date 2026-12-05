#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/tuple.h>

namespace nb = nanobind;

namespace {

// long is 32 bits on Windows
using Index = std::ptrdiff_t;

template <typename T>
using Matrix = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
template <typename T>
using Vector = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <typename T>
T *Allocate(size_t count) {
    auto *data = static_cast<T *>(std::calloc(count, sizeof(T)));
    if (!data) {
        throw std::bad_alloc();
    }
    return data;
}

// An array of memory from Allocate, which it frees. C contiguous without strides, given in elements.
template <typename T>
nb::ndarray<nb::numpy, T> OwnedArray(T *data, std::vector<size_t> shape, const std::int64_t *strides = nullptr) {
    nb::capsule owner(data, [](void *d) noexcept { std::free(d); });
    return nb::ndarray<nb::numpy, T>(data, shape.size(), shape.data(), owner, strides);
}

struct Free {
    void operator()(void *data) const noexcept { std::free(data); }
};

// Memory from Allocate until an OwnedArray takes it over
template <typename T>
using Buffer = std::unique_ptr<T[], Free>;

// The field at the voxels inside each tetrahedron, linearly interpolated from its nodes if the field is per node and
// constant if it's per tetrahedron. Voxels in more than one tetrahedron take the value of the last.
nb::ndarray<nb::numpy, double> InterpGrid(const Vector<std::int64_t> &numberOfVoxels, const Matrix<double> &field,
                                          const Matrix<double> &nodes, const Matrix<std::int64_t> &tetrahedra) {
    if (numberOfVoxels.shape(0) != 3 || nodes.shape(1) != 3 || tetrahedra.shape(1) != 4) {
        throw nb::value_error("expected 3 voxel counts, 3D nodes and 4 nodes per tetrahedron");
    }
    const std::array<Index, 3> size{numberOfVoxels(0), numberOfVoxels(1), numberOfVoxels(2)};
    const Index components = field.shape(1);
    const bool isNodeData = field.shape(0) == nodes.shape(0);
    const Index numberOfTetrahedra = tetrahedra.shape(0);
    double *image = Allocate<double>(size[0] * size[1] * size[2] * components);
    {
        nb::gil_scoped_release release;
        constexpr double eps = 1e-5;
        for (Index t = 0; t < numberOfTetrahedra; t++) {
            std::array<const double *, 4> p;
            for (int i = 0; i < 4; i++) {
                p[i] = nodes.data() + 3 * tetrahedra(t, i);
            }
            std::array<Index, 3> low, high;
            bool inside = true;
            for (int a = 0; a < 3; a++) {
                const double lowest = std::min({p[0][a], p[1][a], p[2][a], p[3][a]});
                const double highest = std::max({p[0][a], p[1][a], p[2][a], p[3][a]});
                // Rounds half to even, as numpy's rint
                low[a] = std::lrint(lowest);
                high[a] = std::lrint(highest);
                inside &= low[a] <= size[a] && high[a] >= 0;
                low[a] = std::max(low[a], Index{0});
                high[a] = std::min(high[a], size[a] - 1);
            }
            if (!inside) {
                continue;
            }

            // Barycentric coordinates of the first three nodes are the inverse of the matrix of edges from the fourth
            // node applied to the offset from it
            double m[3][3];
            for (int r = 0; r < 3; r++) {
                for (int c = 0; c < 3; c++) {
                    m[r][c] = p[c][r] - p[3][r];
                }
            }
            const double determinant = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
                                       m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
                                       m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
            if (determinant == 0.0) {
                continue;
            }
            const double inverse[3][3] = {
                {(m[1][1] * m[2][2] - m[1][2] * m[2][1]) / determinant, (m[0][2] * m[2][1] - m[0][1] * m[2][2]) / determinant,
                 (m[0][1] * m[1][2] - m[0][2] * m[1][1]) / determinant},
                {(m[1][2] * m[2][0] - m[1][0] * m[2][2]) / determinant, (m[0][0] * m[2][2] - m[0][2] * m[2][0]) / determinant,
                 (m[0][2] * m[1][0] - m[0][0] * m[1][2]) / determinant},
                {(m[1][0] * m[2][1] - m[1][1] * m[2][0]) / determinant, (m[0][1] * m[2][0] - m[0][0] * m[2][1]) / determinant,
                 (m[0][0] * m[1][1] - m[0][1] * m[1][0]) / determinant},
            };

            for (Index x = low[0]; x <= high[0]; x++) {
                const double xc = x - p[3][0];
                for (Index y = low[1]; y <= high[1]; y++) {
                    const double yc = y - p[3][1];
                    for (Index z = low[2]; z <= high[2]; z++) {
                        const double zc = z - p[3][2];
                        double b[4];
                        b[0] = inverse[0][0] * xc + inverse[0][1] * yc + inverse[0][2] * zc;
                        if (!(b[0] > -eps && b[0] < 1.0 + eps)) {
                            continue;
                        }
                        b[1] = inverse[1][0] * xc + inverse[1][1] * yc + inverse[1][2] * zc;
                        if (!(b[1] > -eps && b[0] + b[1] < 1.0 + eps)) {
                            continue;
                        }
                        b[2] = inverse[2][0] * xc + inverse[2][1] * yc + inverse[2][2] * zc;
                        b[3] = 1.0 - b[0] - b[1] - b[2];
                        if (!(b[2] > -eps && b[3] > -eps)) {
                            continue;
                        }
                        double *voxel = image + ((x * size[1] + y) * size[2] + z) * components;
                        for (Index k = 0; k < components; k++) {
                            if (isNodeData) {
                                voxel[k] = 0.0;
                                for (int i = 0; i < 4; i++) {
                                    voxel[k] += b[i] * field(tetrahedra(t, i), k);
                                }
                            } else {
                                voxel[k] = field(t, k);
                            }
                        }
                    }
                }
            }
        }
    }
    return OwnedArray(image, {size_t(size[0]), size_t(size[1]), size_t(size[2]), size_t(components)});
}

// One step of moving each surface node towards the mean of its neighbors, in place. Every node moves from where all of
// them were before the step.
void GaussSmoothSimple(const Vector<std::uint64_t> &surfaceNodes,
                       nb::ndarray<double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> nodesPosition,
                       const Vector<std::uint64_t> &adjacencyIndices, const Vector<std::uint64_t> &adjacencyPointers,
                       double factor) {
    double *position = nodesPosition.data();
    const std::uint64_t *indices = adjacencyIndices.data();
    const std::uint64_t *pointers = adjacencyPointers.data();
    nb::gil_scoped_release release;
    const std::vector<double> before(position, position + nodesPosition.size());
    for (size_t i = 0; i < surfaceNodes.shape(0); i++) {
        const std::uint64_t n = surfaceNodes(i);
        double mean[3] = {0.0, 0.0, 0.0};
        for (std::uint64_t j = pointers[n]; j < pointers[n + 1]; j++) {
            for (int k = 0; k < 3; k++) {
                mean[k] += before[3 * indices[j] + k];
            }
        }
        const double count = double(pointers[n + 1] - pointers[n]);
        for (int k = 0; k < 3; k++) {
            position[3 * n + k] += factor * (mean[k] / count - before[3 * n + k]);
        }
    }
}

nb::ndarray<nb::numpy, double> TetrahedraGamma(const nb::ndarray<const double, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu> &nodes,
                                               const nb::ndarray<const std::int32_t, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu> &tetrahedra) {
    const size_t n = tetrahedra.shape(0);
    double *gamma = Allocate<double>(n);
    {
        nb::gil_scoped_release release;
        const double *coordinates = nodes.data();
        for (size_t i = 0; i < n; i++) {
            const double *p0 = coordinates + 3 * (tetrahedra(i, 0) - 1);
            const double *p1 = coordinates + 3 * (tetrahedra(i, 1) - 1);
            const double *p2 = coordinates + 3 * (tetrahedra(i, 2) - 1);
            const double *p3 = coordinates + 3 * (tetrahedra(i, 3) - 1);
            const double ax = p1[0] - p0[0], ay = p1[1] - p0[1], az = p1[2] - p0[2];
            const double bx = p2[0] - p0[0], by = p2[1] - p0[1], bz = p2[2] - p0[2];
            const double cx = p3[0] - p0[0], cy = p3[1] - p0[1], cz = p3[2] - p0[2];
            const double volume = (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx)) / 6.0;
            if (volume < 0) {
                gamma[i] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            const double squared = ax * ax + ay * ay + az * az + bx * bx + by * by + bz * bz + cx * cx + cy * cy + cz * cz +
                                   (bx - ax) * (bx - ax) + (by - ay) * (by - ay) + (bz - az) * (bz - az) + (cx - ax) * (cx - ax) +
                                   (cy - ay) * (cy - ay) + (cz - az) * (cz - az) + (cx - bx) * (cx - bx) + (cy - by) * (cy - by) +
                                   (cz - bz) * (cz - bz);
            const double rms = std::sqrt(squared / 6.0);
            gamma[i] = rms * rms * rms / volume;
        }
    }
    return OwnedArray(gamma, {n});
}

// Matches up the faces of tetrahedra, numbering the distinct ones in the lexicographic order of their sorted nodes. The
// faces of a tetrahedron are in the order (0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3). Returns the distinct face of each
// face of each tetrahedron, the neighbor across it (-1 for none), and for each distinct face its nodes as its first
// tetrahedron has them, its nodes sorted, and its tetrahedra (the second -1 for none).
template <typename T>
std::tuple<nb::ndarray<nb::numpy, std::int64_t>, nb::ndarray<nb::numpy, std::int64_t>, nb::ndarray<nb::numpy, T>,
           nb::ndarray<nb::numpy, T>, nb::ndarray<nb::numpy, std::int64_t>>
TetrahedraFaces(const nb::ndarray<const T, nb::shape<-1, 4>, nb::c_contig, nb::device::cpu> &tetrahedra) {
    constexpr int kLocal[4][3] = {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}};
    const size_t count = tetrahedra.shape(0);
    const size_t positions = 4 * count;
    Buffer<std::int64_t> faceAt(Allocate<std::int64_t>(positions)), neighbors(Allocate<std::int64_t>(positions));
    Buffer<std::int64_t> faceTetrahedra;
    Buffer<T> faces, sortedFaces;
    size_t distinct = 0;
    {
        nb::gil_scoped_release release;
        const T *nodes = tetrahedra.data();
        const auto sortedFace = [&](size_t p) {
            const T *tetrahedron = nodes + p / 4 * 4;
            const T a = tetrahedron[kLocal[p % 4][0]], b = tetrahedron[kLocal[p % 4][1]], c = tetrahedron[kLocal[p % 4][2]];
            const T low = std::min({a, b, c}), high = std::max({a, b, c});
            return std::array<T, 3>{low, T(std::int64_t(a) + b + c - low - high), high};
        };

        struct Entry {
            std::array<T, 3> face;
            size_t position;
            bool operator<(const Entry &other) const {
                return std::tie(face, position) < std::tie(other.face, other.position);
            }
        };
        // A counting sort by the lowest node, then a sort of each bucket, puts the entries in the order a sort of all
        // of them would, in a fraction of the time
        const T highest = positions ? *std::max_element(nodes, nodes + positions) : T{0};
        std::vector<size_t> start(size_t(highest) + 2, 0);
        for (size_t p = 0; p < positions; p++) {
            start[size_t(sortedFace(p)[0]) + 1]++;
        }
        std::partial_sum(start.begin(), start.end(), start.begin());
        // Left uninitialized, as every entry is written
        const std::unique_ptr<Entry[]> entries(new Entry[positions]);
        std::vector<size_t> next(start.begin(), start.end() - 1);
        for (size_t p = 0; p < positions; p++) {
            const auto face = sortedFace(p);
            entries[next[size_t(face[0])]++] = {face, p};
        }
        for (size_t lowest = 0; lowest + 1 < start.size(); lowest++) {
            std::sort(entries.get() + start[lowest], entries.get() + start[lowest + 1]);
        }

        const auto startsFace = [&](size_t i) { return i == 0 || entries[i].face != entries[i - 1].face; };
        for (size_t i = 0; i < positions; i++) {
            distinct += startsFace(i);
            if (i >= 2 && entries[i].face == entries[i - 2].face) {
                throw std::invalid_argument("a face is in more than two tetrahedra");
            }
        }
        faceTetrahedra.reset(Allocate<std::int64_t>(2 * distinct));
        faces.reset(Allocate<T>(3 * distinct));
        sortedFaces.reset(Allocate<T>(3 * distinct));

        std::int64_t face = -1;
        for (size_t i = 0; i < positions; i++) {
            const size_t p = entries[i].position;
            const auto tetrahedron = std::int64_t(p / 4);
            if (startsFace(i)) {
                face++;
                const bool shared = i + 1 < positions && !startsFace(i + 1);
                const std::int64_t other = shared ? std::int64_t(entries[i + 1].position / 4) : -1;
                faceTetrahedra[2 * face] = tetrahedron;
                faceTetrahedra[2 * face + 1] = other;
                neighbors[p] = other;
                for (int k = 0; k < 3; k++) {
                    faces[3 * face + k] = nodes[p / 4 * 4 + size_t(kLocal[p % 4][k])];
                    sortedFaces[3 * face + k] = entries[i].face[k];
                }
            } else {
                neighbors[p] = std::int64_t(entries[i - 1].position / 4);
            }
            faceAt[p] = face;
        }
    }
    return {OwnedArray(faceAt.release(), {count, 4}), OwnedArray(neighbors.release(), {count, 4}),
            OwnedArray(faces.release(), {distinct, 3}), OwnedArray(sortedFaces.release(), {distinct, 3}),
            OwnedArray(faceTetrahedra.release(), {distinct, 2})};
}

template <typename T>
using Volume = nb::ndarray<T, nb::ndim<3>, nb::device::cpu>;

// The index of the value of each voxel among the distinct values, in ascending order
template <typename Code>
Buffer<Code> Encode(const std::vector<float> &values, const float *field, size_t count) {
    Buffer<Code> indices(Allocate<Code>(count));
    for (size_t i = 0; i < count; i++) {
        // Neighboring voxels mostly have the same value, whose index is known already
        indices[i] = i > 0 && field[i] == field[i - 1]
                         ? indices[i - 1]
                         : Code(std::lower_bound(values.begin(), values.end(), field[i]) - values.begin());
    }
    return indices;
}

// The distinct values of a contiguous float32 field in ascending order, and the index of the value of each voxel among
// them, in the memory layout of the field. The indices are uint8 for at most 256 values and uint16 for at most 65536.
// None for more values.
nb::object IndexField(const nb::ndarray<const float, nb::ndim<3>, nb::device::cpu> &field) {
    const size_t count = field.size();
    const Index nx = Index(field.shape(0)), ny = Index(field.shape(1)), nz = Index(field.shape(2));
    const bool fortran = field.stride(0) == 1 && field.stride(1) == nx && field.stride(2) == nx * ny;
    const bool c = field.stride(2) == 1 && field.stride(1) == nz && field.stride(0) == ny * nz;
    if (!fortran && !c) {
        throw nb::value_error("the field needs to be contiguous");
    }
    constexpr size_t kMostValues = 65536;
    const float *data = field.data();
    std::vector<float> values;
    Buffer<std::uint8_t> indices8;
    Buffer<std::uint16_t> indices16;
    {
        nb::gil_scoped_release release;
        std::unordered_set<float> found;
        for (size_t i = 0; i < count && found.size() <= kMostValues; i++) {
            // Neighboring voxels mostly have the same value
            if (i == 0 || data[i] != data[i - 1]) {
                found.insert(data[i]);
            }
        }
        if (found.size() <= kMostValues) {
            values.assign(found.begin(), found.end());
            std::sort(values.begin(), values.end());
            if (values.size() <= 256) {
                indices8 = Encode<std::uint8_t>(values, data, count);
            } else {
                indices16 = Encode<std::uint16_t>(values, data, count);
            }
        }
    }
    if (values.empty() && count > 0) {
        return nb::none();
    }
    Buffer<float> table(Allocate<float>(values.size()));
    std::copy(values.begin(), values.end(), table.get());
    const std::vector<size_t> shape{field.shape(0), field.shape(1), field.shape(2)};
    const std::int64_t strides[3] = {field.stride(0), field.stride(1), field.stride(2)};
    nb::object indices = indices8 ? nb::cast(OwnedArray(indices8.release(), shape, strides))
                                  : nb::cast(OwnedArray(indices16.release(), shape, strides));
    return nb::make_tuple(OwnedArray(table.release(), {values.size()}), indices);
}

// Surrounds the labeled voxels with layers of `cream`, in place. Each layer is the unlabeled 6-neighbors of the one
// before, and takes in each field the largest value among its 6-neighbors in the layer before, the first among the
// labeled voxels.
void CreamLayers(Volume<std::uint16_t> labels, Volume<float> size, Volume<float> distance, int thickness,
                 std::uint16_t cream) {
    using Voxel = std::array<Index, 3>;
    Voxel shape, labelStride, sizeStride, distanceStride;
    for (int a = 0; a < 3; a++) {
        shape[a] = labels.shape(a);
        labelStride[a] = labels.stride(a);
        sizeStride[a] = size.stride(a);
        distanceStride[a] = distance.stride(a);
        if (size.shape(a) != labels.shape(a) || distance.shape(a) != labels.shape(a)) {
            throw nb::value_error("the labels and the fields need the same shape");
        }
    }
    const auto at = [](auto *data, const Voxel &stride, const Voxel &v) -> auto & {
        return data[v[0] * stride[0] + v[1] * stride[1] + v[2] * stride[2]];
    };
    std::uint16_t *labelData = labels.data();
    float *sizes = size.data();
    float *distances = distance.data();
    const auto label = [&](const Voxel &v) -> std::uint16_t & { return at(labelData, labelStride, v); };
    nb::gil_scoped_release release;

    const auto forEachNeighbor = [&](const Voxel &v, auto &&visit) {
        for (int a = 0; a < 3; a++) {
            for (const Index step : {Index{-1}, Index{1}}) {
                Voxel u = v;
                u[a] += step;
                if (u[a] >= 0 && u[a] < shape[a]) {
                    visit(u);
                }
            }
        }
    };
    std::vector<bool> queued(size_t(shape[0] * shape[1] * shape[2]));
    const auto index = [&](const Voxel &v) { return size_t(v[0] + shape[0] * (v[1] + shape[1] * v[2])); };

    // Visited in the memory order of the labels, with the axis of the smallest stride innermost
    std::array<int, 3> axes{0, 1, 2};
    std::sort(axes.begin(), axes.end(),
              [&](int a, int b) { return std::abs(labelStride[a]) > std::abs(labelStride[b]); });
    std::vector<Voxel> layer, next;
    Voxel v;
    for (v[axes[0]] = 0; v[axes[0]] < shape[axes[0]]; v[axes[0]]++) {
        for (v[axes[1]] = 0; v[axes[1]] < shape[axes[1]]; v[axes[1]]++) {
            for (v[axes[2]] = 0; v[axes[2]] < shape[axes[2]]; v[axes[2]]++) {
                if (label(v) != 0) {
                    continue;
                }
                bool touchesLabels = false;
                forEachNeighbor(v, [&](const Voxel &u) { touchesLabels |= label(u) > 0; });
                if (touchesLabels) {
                    queued[index(v)] = true;
                    layer.push_back(v);
                }
            }
        }
    }

    for (int k = 0; k < thickness && !layer.empty(); k++) {
        // The other voxels of the layer are still unlabeled, so each depends only on the layers before
        for (const Voxel &voxel : layer) {
            float largestSize = -1, largestDistance = -1;
            forEachNeighbor(voxel, [&](const Voxel &u) {
                if (label(u) > 0) {
                    largestSize = std::max(largestSize, at(sizes, sizeStride, u));
                    largestDistance = std::max(largestDistance, at(distances, distanceStride, u));
                }
            });
            at(sizes, sizeStride, voxel) = largestSize;
            at(distances, distanceStride, voxel) = largestDistance;
        }
        for (const Voxel &v : layer) {
            label(v) = cream;
        }
        next.clear();
        for (const Voxel &v : layer) {
            forEachNeighbor(v, [&](const Voxel &u) {
                if (label(u) == 0 && !queued[index(u)]) {
                    queued[index(u)] = true;
                    next.push_back(u);
                }
            });
        }
        std::swap(layer, next);
    }
}

} // namespace

NB_MODULE(_kernels, m) {
    m.def("interp_grid", &InterpGrid, nb::arg("n_voxels"), nb::arg("field"), nb::arg("nodes"), nb::arg("tetrahedra"),
          "A field on the nodes or tetrahedra of a mesh, sampled at the voxels of a grid of the given size");
    m.def("gauss_smooth_simple", &GaussSmoothSimple, nb::arg("surf_nodes"), nb::arg("nodes_pos").noconvert(),
          nb::arg("adj_indices"), nb::arg("adj_indptr"), nb::arg("factor"), "One step of Gaussian smoothing of the given nodes, in place");
    m.def("tetrahedra_gamma", &TetrahedraGamma, nb::arg("nodes"), nb::arg("tetrahedra"),
          "The root mean square edge length cubed over the volume of each tetrahedron given by its one-based nodes, "
          "nan if the volume is negative");
    m.def("tetrahedra_faces", &TetrahedraFaces<std::int32_t>, nb::arg("tetrahedra"));
    m.def("tetrahedra_faces", &TetrahedraFaces<std::int64_t>, nb::arg("tetrahedra"),
          "The faces of tetrahedra matched up, the distinct ones numbered in the lexicographic order of their sorted "
          "nodes, with the faces of a tetrahedron in the order (0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3). Returns the "
          "distinct face of each face of each tetrahedron, the neighbor across it (-1 for none), and for each distinct "
          "face its nodes as its first tetrahedron has them, its nodes sorted, and its tetrahedra (the second -1 for "
          "none).");
    m.def("index_field", &IndexField, nb::arg("field"),
          "The distinct values of a contiguous float32 field in ascending order, and the index of the value of each "
          "voxel among them in the memory layout of the field, as uint8 for at most 256 values and uint16 for at most "
          "65536. None for more values.");
    m.def("cream_layers", &CreamLayers, nb::arg("labels").noconvert(), nb::arg("size").noconvert(),
          nb::arg("distance").noconvert(), nb::arg("thickness"), nb::arg("cream"),
          "Surrounds the labeled voxels with layers of the cream label, in place. Each layer is the unlabeled "
          "6-neighbors of the one before, and takes in each field the largest value among its 6-neighbors in the layer "
          "before.");
}
