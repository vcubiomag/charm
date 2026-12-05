#pragma once

#include <cstdint>
#include <memory>
#include <vector>
#include "kvlAtlasMesh.h"
#include "kvlVoxelSelection.h"
#include "pyKvlMixture.h"
#include "pyKvlNumpy.h"
#include "pyKvlTransform.h"

class KvlMesh {
public:
    explicit KvlMesh(std::shared_ptr<kvl::AtlasMesh> mesh) : mesh(std::move(mesh)) {}

    NumpyArray<double> GetPointSet() const;
    void SetPointSet(const RowMatrix &points);
    NumpyArray<double> GetAlphas() const;
    void SetAlphas(const RowMatrix &alphas);
    void Scale(const std::vector<double> &scaling);
    NumpyArray<uint16_t> RasterizeMesh(const std::vector<size_t> &size, int classNumber);
    KvlSparsePriors RasterizePriors(const kvl::VoxelSelection &voxels) const;
    NumpyArray<uint16_t> Segment(const kvl::VoxelSelection &voxels, const RowMatrix &data, const RowMatrix &means,
                                 const RowTensor &inverseCholeskys, const RowVector &logScales,
                                 const std::vector<int> &numberOfGaussiansPerClass, const RowMatrix &classFractions,
                                 const std::vector<double> &structureFactors, const std::vector<uint16_t> &labels) const;
    template <typename TValue>
    NumpyArray<TValue> RasterizeValues(std::vector<size_t> size, const nb::ndarray<const TValue, nb::c_contig> &values) const;
    KvlMesh GetSubmesh(const nb::ndarray<bool, nb::ndim<1>, nb::c_contig> &mask) const;

    std::shared_ptr<kvl::AtlasMesh> mesh;
};

// A mesh as read from an atlas file, whose reference mesh shares its state
class KvlMeshCollection {
public:
    void Assign(const nb::ndarray<const double, nb::ndim<2>, nb::c_contig> &positions,
                const nb::ndarray<const uint32_t, nb::ndim<2>, nb::c_contig> &tetrahedra,
                const nb::ndarray<const float, nb::ndim<2>, nb::c_contig> &alphas,
                const nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig> &canMove, double k);
    nb::tuple Contents() const;
    double GetK() const;
    void SetK(double k);
    KvlMesh GetReferenceMesh() const;
    void Transform(const KvlTransform &transform);

private:
    kvl::AtlasMesh &Mesh() const;

    std::shared_ptr<kvl::AtlasMesh> mesh;
};
