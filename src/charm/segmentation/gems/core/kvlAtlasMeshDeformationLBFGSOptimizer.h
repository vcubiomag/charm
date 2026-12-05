#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

#include "kvlAtlasMesh.h"
#include "kvlAtlasMeshPositionCostAndGradientCalculator.h"
#include "kvlCacheLineAllocator.h"

namespace kvl
{

/**
 * Optimizes the node positions of a mesh for the cost of a calculator with L-BFGS, following "Numerical Optimization" by
 * Nocedal and Wright (Springer, 1999): Chapter 3 for the line search and Chapter 9 for L-BFGS.
 */
class AtlasMeshDeformationLBFGSOptimizer
{
public:
  AtlasMeshDeformationLBFGSOptimizer( std::shared_ptr< AtlasMesh > mesh,
                                      std::shared_ptr< AtlasMeshPositionCostAndGradientCalculator > calculator );

  // Continues from the positions of mesh, with the iteration count and the history of the previous mesh
  void SetMesh( std::shared_ptr< AtlasMesh > mesh );

  // Continues from the positions of the mesh with the history so far, counting iterations from zero again
  void SetCalculator( std::shared_ptr< AtlasMeshPositionCostAndGradientCalculator > calculator );

  void SetMaximumNumberOfIterations( int maximumNumberOfIterations )
  {
    m_MaximumNumberOfIterations = maximumNumberOfIterations;
  }

  void SetMaximalDeformationStopCriterion( double maximalDeformationStopCriterion )
  {
    m_MaximalDeformationStopCriterion = maximalDeformationStopCriterion;
  }

  void SetLineSearchMaximalDeformationIntervalStopCriterion( double lineSearchMaximalDeformationIntervalStopCriterion )
  {
    m_LineSearchMaximalDeformationIntervalStopCriterion = lineSearchMaximalDeformationIntervalStopCriterion;
  }

  void SetMaximumMemoryLength( std::size_t maximumMemoryLength )
  {
    m_MaximumMemoryLength = maximumMemoryLength;
  }

  // Moves the nodes of the mesh by one iteration, and returns the largest distance a node moved, or zero once the
  // optimization has stopped
  double Step();

  double GetCost() const
  {
    return m_Cost;
  }

private:
  // Vectors with 3 values per node, which threads write block by block
  using Vector = ThreadBuffer< double >;

  double Evaluate( const Vector& position, Vector& gradient );

  // Returns the largest distance a node moved, or nothing if the search direction isn't a descent direction, which
  // happens when the gradient is zero
  std::optional< double > Iterate();

  Vector ComputeSearchDirection( double gamma ) const;

  // Moves to a step length along direction that satisfies the strong Wolfe conditions, and returns that step length
  std::optional< double > LineSearch( const Vector& direction, double startAlpha, double c1, double c2 );

  std::shared_ptr< AtlasMesh >  m_Mesh;
  std::shared_ptr< AtlasMeshPositionCostAndGradientCalculator >  m_Calculator;

  int  m_IterationNumber = 0;
  int  m_MaximumNumberOfIterations = 1000;
  double  m_MaximalDeformationStopCriterion = 0.05;

  // Measured in voxels
  double  m_StartDistance = 1.0;
  double  m_LineSearchMaximalDeformationLimit = 50.0;
  double  m_LineSearchMaximalDeformationIntervalStopCriterion = 0.05;

  bool  m_Initialized = false;
  Vector  m_Position;
  double  m_Cost = 0.0;
  Vector  m_Gradient;

  Vector  m_OldGradient;
  Vector  m_OldSearchDirection;
  double  m_AlphaUsedLastTime = 0.0;

  // Most recent first, with the inner products between all of them: elements ( i, j ) are s_i' * y_j and y_i' * y_j
  std::size_t  m_MaximumMemoryLength = 12;
  std::vector< Vector >  m_Ss;
  std::vector< Vector >  m_Ys;
  std::vector< std::vector< double > >  m_SYs;
  std::vector< std::vector< double > >  m_YYs;
};

} // end namespace kvl
