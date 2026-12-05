#include "pyKvlMesh.h"

#include <algorithm>
#include <stdexcept>
#include "kvlAtlasMeshDrawer.h"
#include "kvlSegmentation.h"

namespace {

kvl::ImageSize ToImageSize(const std::vector<size_t> &size) {
    if (size.size() != 3) {
        throw std::invalid_argument("the image shape must have 3 dimensions");
    }
    return {static_cast<long>(size[0]), static_cast<long>(size[1]), static_cast<long>(size[2])};
}

// Writes a row of probabilities as 16 bit priors
void WriteRow(uint16_t *voxels, long count, double value, double step) {
    for (long i = 0; i < count; i++) {
        const double probability = std::clamp(value + i * step, 0.0, 1.0);
        voxels[i] = static_cast<uint16_t>(probability * 65535 + .5);
    }
}

} // namespace

NumpyArray<double> KvlMesh::GetPointSet() const {
    const auto positions = mesh->GetPositions();
    auto array = MakeArray<double>({mesh->GetNumberOfNodes(), 3});
    std::ranges::copy(positions, array.data());
    return array;
}

void KvlMesh::SetPointSet(const RowMatrix &points) {
    if (points.shape(0) != mesh->GetNumberOfNodes() || points.shape(1) != 3) {
        throw std::invalid_argument("the points must have 3 coordinates for each node of the mesh");
    }
    std::copy_n(points.data(), points.size(), mesh->GetPositions().begin());
}

NumpyArray<double> KvlMesh::GetAlphas() const {
    const auto alphas = mesh->GetAlphas();
    auto array = MakeArray<double>({mesh->GetNumberOfNodes(), mesh->GetNumberOfClasses()});
    std::ranges::copy(alphas, array.data());
    return array;
}

void KvlMesh::SetAlphas(const RowMatrix &alphas) {
    if (alphas.shape(0) != mesh->GetNumberOfNodes()) {
        throw std::invalid_argument("the alphas must have a row for each node of the mesh");
    }
    mesh->SetAlphas(std::vector<float>(alphas.data(), alphas.data() + alphas.size()), alphas.shape(1));
}

void KvlMesh::Scale(const std::vector<double> &scaling) {
    if (scaling.size() == 1) {
        mesh->Scale({scaling[0], scaling[0], scaling[0]});
    } else if (scaling.size() == 3) {
        mesh->Scale({scaling[0], scaling[1], scaling[2]});
    } else {
        throw std::invalid_argument("the scaling must have 1 or 3 factors");
    }
}

NumpyArray<uint16_t> KvlMesh::RasterizeMesh(const std::vector<size_t> &size, int classNumber) {
    const kvl::ImageSize imageSize = ToImageSize(size);
    const size_t numberOfVoxels = size[0] * size[1] * size[2];
    const size_t numberOfClasses = mesh->GetNumberOfClasses();
    if (classNumber >= static_cast<int>(numberOfClasses)) {
        throw std::invalid_argument("the mesh has no class " + std::to_string(classNumber));
    }

    if (classNumber < 0) {
        auto priors = MakeArray<uint16_t>({size[0], size[1], size[2], numberOfClasses}, 'F');
        kvl::DrawAlphas(*mesh, mesh->GetPositions(), imageSize, [&](size_t channel, long voxel, long count, double value, double step) {
            WriteRow(priors.data() + channel * numberOfVoxels + voxel, count, value, step);
        });
        return priors;
    }

    // Parts not overlaid by the mesh are considered to be background, which is class 0
    auto prior = MakeArray<uint16_t>({size[0], size[1], size[2]}, 'F');
    const bool isBackground = classNumber == 0;
    if (isBackground) {
        std::fill_n(prior.data(), numberOfVoxels, uint16_t(65535));
    }
    const auto alphas = mesh->GetAlphas();
    const auto &table = mesh->GetTable();
    kvl::DrawMesh<float>(*mesh, mesh->GetPositions(), imageSize,
        [&](size_t t, auto &channels) {
            std::array<float, 4> values;
            for (int vertex = 0; vertex < 4; vertex++) {
                values[vertex] = alphas[table.m_Vertices[t][vertex] * numberOfClasses + classNumber];
            }
            if (isBackground || std::ranges::any_of(values, [](float value) { return value != 0; })) {
                channels.push_back({0, values});
            }
        },
        [&](size_t, long voxel, long count, double value, double step) { WriteRow(prior.data() + voxel, count, value, step); });
    return prior;
}

KvlSparsePriors KvlMesh::RasterizePriors(const kvl::VoxelSelection &voxels) const {
    return KvlSparsePriors(kvl::RasterizePriors(*mesh, voxels));
}

NumpyArray<uint16_t> KvlMesh::Segment(const kvl::VoxelSelection &voxels, const RowMatrix &data, const RowMatrix &means,
                                      const RowTensor &inverseCholeskys, const RowVector &logScales,
                                      const std::vector<int> &numberOfGaussiansPerClass, const RowMatrix &classFractions,
                                      const std::vector<double> &structureFactors, const std::vector<uint16_t> &labels) const {
    const kvl::GaussianMixtureModel model = MakeMixtureModel(means, inverseCholeskys, logScales, numberOfGaussiansPerClass);
    if (data.shape(0) != voxels.GetNumberOfVoxels() || data.shape(1) != model.m_NumberOfContrasts) {
        throw std::invalid_argument("the data must have a row for each selected voxel and a column for each contrast");
    }
    if (classFractions.shape(0) != model.GetNumberOfClasses() || classFractions.shape(1) != mesh->GetNumberOfClasses()) {
        throw std::invalid_argument("the class fractions must be classes x structures");
    }
    const auto &size = voxels.GetSize();
    auto image = MakeArray<uint16_t>({size_t(size[0]), size_t(size[1]), size_t(size[2])}, 'F');
    kvl::Segment(*mesh, voxels, data.data(), model, classFractions.data(), structureFactors, labels, image.data());
    return image;
}

template <typename TValue>
NumpyArray<TValue> KvlMesh::RasterizeValues(std::vector<size_t> size, const nb::ndarray<const TValue, nb::c_contig> &values) const {
    const size_t numberOfFrames = (values.ndim() > 1) ? values.shape(1) : 1;
    if (values.shape(0) != mesh->GetNumberOfNodes() || values.ndim() > 2) {
        throw std::invalid_argument("the values must have a row for each node of the mesh");
    }
    const kvl::ImageSize imageSize = ToImageSize(size);
    const size_t numberOfVoxels = size[0] * size[1] * size[2];
    if (numberOfFrames > 1) {
        size.push_back(numberOfFrames);
    }
    auto image = MakeArray<TValue>(size, 'F');
    const auto &table = mesh->GetTable();
    const TValue *nodeValues = values.data();
    kvl::DrawMesh<TValue>(*mesh, mesh->GetPositions(), imageSize,
        [&](size_t t, auto &channels) {
            for (size_t frame = 0; frame < numberOfFrames; frame++) {
                std::array<TValue, 4> frameValues;
                for (int vertex = 0; vertex < 4; vertex++) {
                    frameValues[vertex] = nodeValues[table.m_Vertices[t][vertex] * numberOfFrames + frame];
                }
                channels.push_back({frame, frameValues});
            }
        },
        [&](size_t frame, long voxel, long count, double value, double step) {
            TValue *row = image.data() + frame * numberOfVoxels + voxel;
            for (long i = 0; i < count; i++) {
                row[i] = static_cast<TValue>(value + i * step);
            }
        });
    return image;
}

template NumpyArray<float> KvlMesh::RasterizeValues<float>(std::vector<size_t>, const nb::ndarray<const float, nb::c_contig> &) const;
template NumpyArray<double> KvlMesh::RasterizeValues<double>(std::vector<size_t>, const nb::ndarray<const double, nb::c_contig> &) const;

KvlMesh KvlMesh::GetSubmesh(const nb::ndarray<bool, nb::ndim<1>, nb::c_contig> &mask) const {
    return KvlMesh(std::make_shared<kvl::AtlasMesh>(mesh->GetSubmesh(std::span<bool>(mask.data(), mask.shape(0)))));
}

void KvlMeshCollection::Assign(const nb::ndarray<const double, nb::ndim<2>, nb::c_contig> &positions,
                               const nb::ndarray<const uint32_t, nb::ndim<2>, nb::c_contig> &tetrahedra,
                               const nb::ndarray<const float, nb::ndim<2>, nb::c_contig> &alphas,
                               const nb::ndarray<const uint8_t, nb::ndim<2>, nb::c_contig> &canMove, double k) {
    const size_t numberOfNodes = positions.shape(0);
    if (positions.shape(1) != 3 || tetrahedra.shape(1) != 4 || canMove.shape(1) != 3 || alphas.shape(0) != numberOfNodes ||
        canMove.shape(0) != numberOfNodes) {
        throw std::invalid_argument(
            "expected positions and can_move with 3 columns, tetrahedra with 4, and one row per node for positions, alphas and can_move");
    }
    std::vector<kvl::Tetrahedron> cells(tetrahedra.shape(0));
    for (size_t t = 0; t < cells.size(); t++) {
        std::copy_n(tetrahedra.data() + 4 * t, 4, cells[t].begin());
    }
    mesh = std::make_shared<kvl::AtlasMesh>(std::vector<double>(positions.data(), positions.data() + positions.size()), std::move(cells),
                                            std::vector<float>(alphas.data(), alphas.data() + alphas.size()), alphas.shape(1),
                                            std::vector<uint8_t>(canMove.data(), canMove.data() + canMove.size()), k);
}

kvl::AtlasMesh &KvlMeshCollection::Mesh() const {
    if (!mesh) {
        throw std::runtime_error("the mesh collection has nothing assigned to it");
    }
    return *mesh;
}

nb::tuple KvlMeshCollection::Contents() const {
    const kvl::AtlasMesh &atlas = Mesh();
    const size_t numberOfNodes = atlas.GetNumberOfNodes();
    const auto tetrahedra = atlas.GetTetrahedra();
    auto positionsArray = MakeArray<double>({numberOfNodes, 3});
    auto tetrahedraArray = MakeArray<uint32_t>({tetrahedra.size(), 4});
    auto alphasArray = MakeArray<float>({numberOfNodes, atlas.GetNumberOfClasses()});
    auto canMoveArray = MakeArray<uint8_t>({numberOfNodes, 3});
    std::ranges::copy(atlas.GetPositions(), positionsArray.data());
    for (size_t t = 0; t < tetrahedra.size(); t++) {
        std::ranges::copy(tetrahedra[t], tetrahedraArray.data() + 4 * t);
    }
    std::ranges::copy(atlas.GetAlphas(), alphasArray.data());
    std::ranges::copy(atlas.GetCanMove(), canMoveArray.data());
    return nb::make_tuple(positionsArray, tetrahedraArray, alphasArray, canMoveArray, atlas.GetK());
}

double KvlMeshCollection::GetK() const {
    return Mesh().GetK();
}

void KvlMeshCollection::SetK(double k) {
    Mesh().SetK(k);
}

KvlMesh KvlMeshCollection::GetReferenceMesh() const {
    Mesh();
    return KvlMesh(mesh);
}

void KvlMeshCollection::Transform(const KvlTransform &transform) {
    Mesh().Transform(*transform.m_transform);
}
