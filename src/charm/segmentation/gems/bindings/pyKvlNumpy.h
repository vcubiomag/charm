#pragma once

#include <algorithm>
#include <cstdlib>
#include <functional>
#include <new>
#include <numeric>
#include <vector>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include "itkMatrixOffsetTransformBase.h"

namespace nb = nanobind;

template<class T>
using NumpyArray = nb::ndarray<nb::numpy, T>;

// Image buffers are copied voxel by voxel in ITK's memory order, so they have to be F-contiguous.
// They are not restricted to three dimensions because callers also pass (x, y, z, 1) buffers.
using ImageBuffer = nb::ndarray<const float, nb::f_contig>;
using RowVector = nb::ndarray<const double, nb::ndim<1>, nb::c_contig>;
using RowMatrix = nb::ndarray<const double, nb::ndim<2>, nb::c_contig>;
using RowTensor = nb::ndarray<const double, nb::ndim<3>, nb::c_contig>;

// A numpy array of zeros, which the operating system only allocates as they're written, so that the untouched parts of
// large images take no memory
template<class T>
NumpyArray<T> MakeArray(const std::vector<size_t> &shape, char order = 'C') {
    const size_t count = std::reduce(shape.begin(), shape.end(), size_t(1), std::multiplies<>());
    auto *data = static_cast<T *>(std::calloc(std::max<size_t>(count, 1), sizeof(T)));
    if (!data) {
        throw std::bad_alloc();
    }
    nb::capsule owner(data, [](void *pointer) noexcept { std::free(pointer); });
    return NumpyArray<T>(data, shape.size(), shape.data(), owner, nullptr, nb::dtype<T>(), nb::device::cpu::value, 0, order);
}

// The 4x4 homogeneous matrix of a transform
inline NumpyArray<double> TransformToNumpy(const itk::MatrixOffsetTransformBase<double, 3, 3> &transform) {
    auto array = MakeArray<double>({4, 4});
    double *data = array.data();
    for (int row = 0; row < 3; row++) {
        for (int column = 0; column < 3; column++) {
            data[row * 4 + column] = transform.GetMatrix()(row, column);
        }
        data[row * 4 + 3] = transform.GetOffset()[row];
    }
    data[15] = 1.0;
    return array;
}
