#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/tuple.h>

#include "cgal.h"

namespace nb = nanobind;

namespace {

using Field = nb::ndarray<nb::ro, nb::ndim<3>, nb::f_contig, nb::device::cpu>;
using Table = nb::ndarray<const float, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

SizeField ToSizeField(const Field &field, const std::optional<Table> &table) {
    if (!table && field.dtype() == nb::dtype<float>()) {
        return {static_cast<const float *>(field.data()), nullptr, nullptr};
    }
    if (table && field.dtype() == nb::dtype<std::uint8_t>()) {
        return {table->data(), static_cast<const std::uint8_t *>(field.data()), nullptr};
    }
    if (table && field.dtype() == nb::dtype<std::uint16_t>()) {
        return {table->data(), nullptr, static_cast<const std::uint16_t *>(field.data())};
    }
    throw nb::type_error("a sizing field has to be float32 without a table, or uint8 or uint16 with one");
}

template <typename T>
using Points = nb::ndarray<const T, nb::shape<-1, 3>, nb::c_contig, nb::device::cpu>;

template <typename T>
using Labels = nb::ndarray<const T, nb::ndim<3>, nb::f_contig, nb::device::cpu>;
using VoxelDims = std::array<double, 3>;

template <typename T>
LabelImage ToLabelImage(const Labels<T> &labels, const VoxelDims &voxelDims) {
    return {labels.data(), {labels.shape(0), labels.shape(1), labels.shape(2)}, {voxelDims[0], voxelDims[1], voxelDims[2]}, sizeof(T)};
}

template <typename T, typename... Shape>
nb::ndarray<nb::numpy, T> ToNumpy(std::vector<T> &&data, Shape... shape) {
    auto *owner = new std::vector<T>(std::move(data));
    nb::capsule deleter(owner, [](void *p) noexcept { delete static_cast<std::vector<T> *>(p); });
    const size_t dims[] = {static_cast<size_t>(shape)...};
    return nb::ndarray<nb::numpy, T>(owner->data(), sizeof...(shape), dims, deleter);
}

using Mesh = std::tuple<nb::ndarray<nb::numpy, double>, nb::ndarray<nb::numpy, std::int32_t>, nb::ndarray<nb::numpy, std::int32_t>,
                        nb::ndarray<nb::numpy, std::int32_t>, nb::ndarray<nb::numpy, std::int32_t>>;

Mesh ToNumpy(TetMesh &&mesh) {
    const size_t nodes = mesh.nodes.size() / 3;
    const size_t tetrahedra = mesh.tetrahedra_labels.size();
    const size_t triangles = mesh.triangle_labels.size();
    return {ToNumpy(std::move(mesh.nodes), nodes, 3), ToNumpy(std::move(mesh.tetrahedra), tetrahedra, 4),
            ToNumpy(std::move(mesh.tetrahedra_labels), tetrahedra), ToNumpy(std::move(mesh.triangles), triangles, 3),
            ToNumpy(std::move(mesh.triangle_labels), triangles)};
}

template <typename T>
Mesh MeshImage(const Labels<T> &labels, const VoxelDims &voxelDims, float facetAngle, float facetSize, float facetDistance,
               float cellRadiusEdgeRatio, float cellSize, bool doPerturb, bool doExude, bool doLloyd, double relativeErrorBound,
               bool withTriangles) {
    const MeshOptions options{relativeErrorBound, doPerturb, doExude, doLloyd, withTriangles};
    TetMesh mesh;
    {
        nb::gil_scoped_release release;
        mesh = mesh_image(ToLabelImage(labels, voxelDims), facetAngle, facetSize, facetDistance, cellRadiusEdgeRatio, cellSize, options);
    }
    return ToNumpy(std::move(mesh));
}

template <typename T>
Mesh MeshImageSizingField(const Labels<T> &labels, const VoxelDims &voxelDims, float facetAngle, const Field &facetSize,
                          const Field &facetDistance, float cellRadiusEdgeRatio, const Field &cellSize, bool doPerturb, bool doExude,
                          bool doLloyd, const std::optional<Table> &facetDistanceTable, double relativeErrorBound, bool withTriangles) {
    const SizeField facetSizeField = ToSizeField(facetSize, std::nullopt);
    const SizeField facetDistanceField = ToSizeField(facetDistance, facetDistanceTable);
    const SizeField cellSizeField = ToSizeField(cellSize, std::nullopt);
    const MeshOptions options{relativeErrorBound, doPerturb, doExude, doLloyd, withTriangles};
    TetMesh mesh;
    {
        nb::gil_scoped_release release;
        mesh = mesh_image_sizing_field(ToLabelImage(labels, voxelDims), facetAngle, facetSizeField, facetDistanceField,
                                       cellRadiusEdgeRatio, cellSizeField, options);
    }
    return ToNumpy(std::move(mesh));
}

template <typename Output, typename Input>
nb::ndarray<nb::numpy, Output> ToRows(const std::vector<Input> &values, size_t columns) {
    auto *data = new Output[values.size()];
    std::copy(values.begin(), values.end(), data);
    nb::capsule owner(data, [](void *d) noexcept { delete[] static_cast<Output *>(d); });
    const size_t shape[2] = {values.size() / columns, columns};
    return nb::ndarray<nb::numpy, Output>(data, 2, shape, owner);
}

std::tuple<nb::ndarray<nb::numpy, std::int64_t>, nb::ndarray<nb::numpy, double>> SegmentTriangleIntersection(const Points<float> &vertices, const Points<std::int32_t> &faces,
                                      const Points<float> &segmentStart, const Points<float> &segmentEnd) {
    if (segmentStart.shape(0) != segmentEnd.shape(0)) {
        throw nb::value_error("segment_start and segment_end must have the same number of points");
    }
    std::pair<std::vector<int>, std::vector<float>> intersections;
    {
        nb::gil_scoped_release release;
        intersections = segment_triangle_intersection(vertices.data(), int(vertices.shape(0)), faces.data(), int(faces.shape(0)),
                                                      segmentStart.data(), segmentEnd.data(), int(segmentStart.shape(0)));
    }
    return {ToRows<std::int64_t>(intersections.first, 2), ToRows<double>(intersections.second, 3)};
}

constexpr const char *kMeshImageDoc =
    "Tetrahedral mesh of a labeled image, as its nodes, the 1-based nodes of its tetrahedra and their labels, and the "
    "triangles between different labels and the lower of the two labels, or the only one on the outside. The triangles "
    "are empty without with_triangles.";

// The arrays have to be Fortran ordered already, as nanobind would copy them without noconvert
template <typename T>
void DefineMeshers(nb::module_ &m) {
    m.def("mesh_image", &MeshImage<T>, nb::arg("labels").noconvert(), nb::arg("voxel_dims"), nb::arg("facet_angle"),
          nb::arg("facet_size"), nb::arg("facet_distance"), nb::arg("cell_radius_edge_ratio"), nb::arg("cell_size"),
          nb::arg("do_perturb") = false, nb::arg("do_exude") = false, nb::arg("do_lloyd") = false,
          nb::arg("relative_error_bound") = 1e-10, nb::arg("with_triangles") = true, kMeshImageDoc);
    m.def("mesh_image_sizing_field", &MeshImageSizingField<T>, nb::arg("labels").noconvert(), nb::arg("voxel_dims"),
          nb::arg("facet_angle"), nb::arg("facet_size"), nb::arg("facet_distance"), nb::arg("cell_radius_edge_ratio"),
          nb::arg("cell_size"), nb::arg("do_perturb") = false, nb::arg("do_exude") = false, nb::arg("do_lloyd") = false,
          nb::arg("facet_distance_table") = nb::none(), nb::arg("relative_error_bound") = 1e-10,
          nb::arg("with_triangles") = true,
          "As mesh_image, with sizes and distances given per voxel. The facet distances may be indices into a table.");
}

} // namespace

NB_MODULE(_cgal, m) {
    DefineMeshers<std::uint8_t>(m);
    DefineMeshers<std::uint16_t>(m);
    m.def("segment_triangle_intersection", &SegmentTriangleIntersection, nb::arg("vertices"), nb::arg("faces"),
          nb::arg("segment_start"), nb::arg("segment_end"),
          "The segment and triangle of each intersection between line segments and a triangle mesh, and its position");
}
