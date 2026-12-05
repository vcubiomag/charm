#pragma once

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "kvlAtlasMeshToIntensityImageCostAndGradientCalculator.h"
#include "kvlAtlasMeshToPointSetCostAndGradientCalculator.h"
#include "kvlMutualInformationCostAndGradientCalculator.h"
#include "pyKvlImage.h"
#include "pyKvlMesh.h"

using LikelihoodMatrix = nb::ndarray<const float, nb::ndim<2>, nb::c_contig>;

class KvlCostAndGradientCalculator {
    // The calculator reads these without owning them
    LikelihoodMatrix likelihoods;
    nb::object voxelSelection;

public:
    std::shared_ptr<kvl::AtlasMeshPositionCostAndGradientCalculator> calculator;

    KvlCostAndGradientCalculator(const std::string &typeName, const std::vector<KvlImage *> &images, const std::string &boundaryCondition,
                                 const KvlTransform *transform, const LikelihoodMatrix &likelihoods, const nb::object &voxelSelection,
                                 const RowMatrix &targetPoints)
        : likelihoods(likelihoods), voxelSelection(voxelSelection) {
        using BoundaryCondition = kvl::AtlasMeshPositionCostAndGradientCalculator::BoundaryCondition;
        BoundaryCondition condition;
        if (boundaryCondition == "Sliding") {
            condition = BoundaryCondition::Sliding;
        } else if (boundaryCondition == "Affine") {
            condition = BoundaryCondition::Affine;
        } else {
            throw std::invalid_argument("boundary condition " + boundaryCondition + " not supported");
        }

        if (typeName == "AtlasMeshToIntensityImage") {
            if (!likelihoods.is_valid() || voxelSelection.is_none()) {
                throw std::invalid_argument("AtlasMeshToIntensityImage requires likelihoods and voxel_selection");
            }
            calculator = std::make_shared<kvl::AtlasMeshToIntensityImageCostAndGradientCalculator>(
                condition, std::span(likelihoods.data(), likelihoods.size()), likelihoods.shape(1),
                nb::cast<const kvl::VoxelSelection &>(voxelSelection));
        } else if (typeName == "MutualInformation") {
            if (images.empty()) {
                throw std::invalid_argument("MutualInformation requires an image");
            }
            const ImageType *image = images[0]->m_image;
            const auto size = image->GetBufferedRegion().GetSize();
            calculator = std::make_shared<kvl::MutualInformationCostAndGradientCalculator>(
                condition, std::span(image->GetBufferPointer(), image->GetBufferedRegion().GetNumberOfPixels()),
                kvl::ImageSize{long(size[0]), long(size[1]), long(size[2])});
        } else if (typeName == "PointSet") {
            if (!targetPoints.is_valid()) {
                throw std::invalid_argument("PointSet requires target_points");
            }
            calculator = std::make_shared<kvl::AtlasMeshToPointSetCostAndGradientCalculator>(
                condition, std::vector<double>(targetPoints.data(), targetPoints.data() + targetPoints.size()));
        } else {
            throw std::invalid_argument("calculator type " + typeName + " not supported");
        }

        if (transform) {
            calculator->SetMeshToImageTransform(*transform->m_transform);
        }
    }

    std::pair<double, NumpyArray<double>> EvaluateMeshPosition(const KvlMesh &mesh) {
        auto gradient = MakeArray<double>({mesh.mesh->GetNumberOfNodes(), 3});
        const double cost = calculator->Evaluate(*mesh.mesh, mesh.mesh->GetPositions(), std::span(gradient.data(), gradient.size()));
        return {cost, gradient};
    }
};
