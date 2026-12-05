#pragma once

#include <map>
#include <stdexcept>
#include <string>
#include "kvlAtlasMeshDeformationLBFGSOptimizer.h"
#include "pyKvlCalculator.h"
#include "pyKvlMesh.h"

class KvlOptimizer {
    kvl::AtlasMeshDeformationLBFGSOptimizer optimizer;
    // Keeps alive the arrays the calculator reads
    nb::object calculatorObject;

public:
    KvlOptimizer(const KvlMesh &mesh, const KvlCostAndGradientCalculator &calculator, const std::map<std::string, double> &arguments)
        : optimizer(mesh.mesh, calculator.calculator), calculatorObject(nb::find(&calculator)) {
        for (const auto &[name, value] : arguments) {
            if (name == "MaximalDeformationStopCriterion") {
                optimizer.SetMaximalDeformationStopCriterion(value);
            } else if (name == "MaximumNumberOfIterations") {
                optimizer.SetMaximumNumberOfIterations(static_cast<int>(value));
            } else if (name == "LineSearchMaximalDeformationIntervalStopCriterion") {
                optimizer.SetLineSearchMaximalDeformationIntervalStopCriterion(value);
            } else if (name == "BFGS-MaximumMemoryLength") {
                optimizer.SetMaximumMemoryLength(static_cast<size_t>(value));
            } else {
                throw std::invalid_argument("optimizer option " + name + " not understood");
            }
        }
    }

    std::pair<double, double> StepOptimizer() {
        const double maximalDeformation = optimizer.Step();
        return {optimizer.GetCost(), maximalDeformation};
    }

    void UpdateCalculator(const KvlCostAndGradientCalculator &calculator) {
        optimizer.SetCalculator(calculator.calculator);
        calculatorObject = nb::find(&calculator);
    }

    void UpdateMesh(const KvlMesh &mesh) {
        optimizer.SetMesh(mesh.mesh);
    }
};
