#pragma once

#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>
#include "kvlGaussianMixture.h"
#include "pyKvlNumpy.h"

inline kvl::GaussianMixtureModel MakeMixtureModel(const RowMatrix &means, const RowTensor &inverseCholeskys, const RowVector &logScales,
                                                  const std::vector<int> &numberOfGaussiansPerClass) {
    const size_t numberOfGaussians = means.shape(0);
    const size_t numberOfContrasts = means.shape(1);
    std::vector<size_t> classOffsets(numberOfGaussiansPerClass.size() + 1, 0);
    std::partial_sum(numberOfGaussiansPerClass.begin(), numberOfGaussiansPerClass.end(), classOffsets.begin() + 1);
    if (classOffsets.back() != numberOfGaussians || logScales.shape(0) != numberOfGaussians || inverseCholeskys.shape(0) != numberOfGaussians ||
        inverseCholeskys.shape(1) != numberOfContrasts || inverseCholeskys.shape(2) != numberOfContrasts) {
        throw std::invalid_argument("the means, inverse Choleskys and log scales must be of the same Gaussians, as many as there are per class");
    }
    return {numberOfContrasts, std::move(classOffsets), {means.data(), means.size()}, {inverseCholeskys.data(), inverseCholeskys.size()},
            {logScales.data(), logScales.size()}};
}

template <typename T>
NumpyArray<T> VectorToNumpy(const std::vector<T> &values, size_t rows) {
    auto array = MakeArray<T>({rows, values.size() / rows});
    std::ranges::copy(values, array.data());
    return array;
}

// The class priors of the modeled voxels, along with the posteriors of the last E-step that kept them
class KvlSparsePriors {
    kvl::SparsePriors priors;
    kvl::SparsePosteriors posteriors;

    void CheckData(const RowMatrix &data, size_t numberOfContrasts) const {
        if (data.shape(0) != priors.GetNumberOfVoxels() || data.shape(1) != numberOfContrasts) {
            throw std::invalid_argument("the data must have a row for each voxel and a column for each contrast");
        }
    }

public:
    explicit KvlSparsePriors(kvl::SparsePriors &&priors) : priors(std::move(priors)) {}

    std::pair<double, NumpyArray<double>> ComputePosteriors(const RowMatrix &data, const RowMatrix &means, const RowTensor &inverseCholeskys,
                                                            const RowVector &logScales, const std::vector<int> &numberOfGaussiansPerClass,
                                                            bool keepPosteriors) {
        const auto model = MakeMixtureModel(means, inverseCholeskys, logScales, numberOfGaussiansPerClass);
        CheckData(data, model.m_NumberOfContrasts);
        auto [minLogLikelihood, statistics] = kvl::ComputePosteriors(data.data(), priors, model, keepPosteriors ? &posteriors : nullptr);
        return {minLogLikelihood, VectorToNumpy(statistics, model.GetNumberOfGaussians())};
    }

    NumpyArray<double> ComputeClassStatistics(const RowMatrix &data, size_t numberOfClasses) const {
        CheckData(data, data.shape(1));
        return VectorToNumpy(kvl::ComputeClassStatistics(data.data(), priors, data.shape(1), numberOfClasses), numberOfClasses);
    }

    NumpyArray<float> ComputeBiasFieldTerms(const RowMatrix &maskedImages, const RowMatrix &pairWeights, const RowMatrix &weightedMeans,
                                            const std::vector<int> &firstContrasts, const std::vector<int> &secondContrasts) const {
        const size_t numberOfContrasts = maskedImages.shape(1);
        const size_t numberOfPairs = firstContrasts.size();
        CheckData(maskedImages, numberOfContrasts);
        if (posteriors.m_Values.empty()) {
            throw std::logic_error("compute_posteriors must keep the posteriors first");
        }
        const size_t numberOfGaussians = posteriors.m_ClassOffsets.back();
        if (secondContrasts.size() != numberOfPairs || pairWeights.shape(0) != numberOfGaussians || pairWeights.shape(1) != numberOfPairs ||
            weightedMeans.shape(0) != numberOfGaussians || weightedMeans.shape(1) != numberOfContrasts) {
            throw std::invalid_argument("the pair weights and weighted means must have a row for each Gaussian and a column for each pair or contrast");
        }
        auto terms = MakeArray<float>({priors.GetNumberOfVoxels(), numberOfPairs + numberOfContrasts});
        kvl::ComputeBiasFieldTerms(priors, posteriors, maskedImages.data(), numberOfContrasts, pairWeights.data(), weightedMeans.data(),
                                   firstContrasts, secondContrasts, terms.data());
        return terms;
    }
};

using VoxelOffsets = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig>;

// Writes a column of a ( voxels x columns ) matrix to the voxels of an F-ordered volume
inline void ScatterToVolume(const nb::ndarray<const float, nb::ndim<2>, nb::c_contig> &values, size_t column, const VoxelOffsets &voxels,
                            const nb::ndarray<double, nb::ndim<3>, nb::f_contig> &volume) {
    const size_t numberOfColumns = values.shape(1);
    const float *source = values.data() + column;
    const std::int64_t *offsets = voxels.data();
    double *destination = volume.data();
    kvl::ParallelForBlocks(voxels.shape(0), kvl::detail::blockSize, [&](size_t first, size_t last) {
        for (size_t i = first; i < last; i++) {
            destination[offsets[i]] = source[i * numberOfColumns];
        }
    });
}

// Computes a column of data as the same column of images minus a bias field at the voxels. The field is given by its basis
// functions along the first image axis ( n0 x M ) and its coefficients for those for each row of the image ( n2 x n1 x M ).
// All of the voxels are off the same few numbers, so this doesn't need to compute the whole volume of the bias field.
inline void SubtractBiasField(const RowMatrix &images, size_t column, const RowTensor &rowCoefficients, const RowMatrix &basisFunctions,
                              const VoxelOffsets &voxels, const nb::ndarray<double, nb::ndim<2>, nb::c_contig> &data) {
    const size_t numberOfColumns = images.shape(1);
    const double *source = images.data() + column;
    double *destination = data.data() + column;
    const std::int64_t *offsets = voxels.data();
    const double *coefficients = rowCoefficients.data();
    const double *basis = basisFunctions.data();
    const size_t n0 = basisFunctions.shape(0);
    const size_t M = basisFunctions.shape(1);
    kvl::ParallelForBlocks(voxels.shape(0), kvl::detail::blockSize, [&](size_t first, size_t last) {
        for (size_t i = first; i < last; i++) {
            const size_t offset = offsets[i];
            const double *rowValues = coefficients + (offset / n0) * M;
            const double *basisValues = basis + (offset % n0) * M;
            double field = 0.0;
            for (size_t m = 0; m < M; m++) {
                field += rowValues[m] * basisValues[m];
            }
            destination[i * numberOfColumns] = source[i * numberOfColumns] - field;
        }
    });
}

inline void ComputeClassLikelihoods(const RowMatrix &data, const RowMatrix &means, const RowTensor &inverseCholeskys, const RowVector &logScales,
                                    const std::vector<int> &numberOfGaussiansPerClass, const nb::ndarray<float, nb::ndim<2>, nb::c_contig> &likelihoods) {
    const auto model = MakeMixtureModel(means, inverseCholeskys, logScales, numberOfGaussiansPerClass);
    if (data.shape(1) != model.m_NumberOfContrasts || likelihoods.shape(0) != data.shape(0) || likelihoods.shape(1) != model.GetNumberOfClasses()) {
        throw std::invalid_argument("the likelihoods must be voxels x classes, and the data voxels x contrasts");
    }
    kvl::ComputeClassLikelihoods(data.data(), data.shape(0), model, likelihoods.data());
}
