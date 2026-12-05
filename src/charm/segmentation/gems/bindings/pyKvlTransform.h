#pragma once

#include "itkAffineTransform.h"
#include "pyKvlNumpy.h"

using TransformType = itk::AffineTransform<double, 3>;
using TransformPointer = TransformType::Pointer;

class KvlTransform {
public:
    TransformPointer m_transform;

    explicit KvlTransform(TransformPointer transform) : m_transform(std::move(transform)) {}

    explicit KvlTransform(const nb::ndarray<const double, nb::shape<4, 4>> &matrix) : m_transform(TransformType::New()) {
        TransformType::MatrixType linear;
        TransformType::OutputVectorType offset;
        for (int row = 0; row < 3; row++) {
            for (int column = 0; column < 3; column++) {
                linear(row, column) = matrix(row, column);
            }
            offset[row] = matrix(row, 3);
        }
        m_transform->SetMatrix(linear);
        m_transform->SetOffset(offset);
    }

    NumpyArray<double> AsNumpyArray() const {
        return TransformToNumpy(*m_transform);
    }
};
