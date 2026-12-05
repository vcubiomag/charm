#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include "kvlAtlasMesh.h"
#include "kvlCacheLineAllocator.h"
#include "kvlMixtureContribution.h"
#include "vnl/vnl_matrix.h"
#include "vnl/vnl_matrix_fixed.h"

namespace kvl
{

/**
 * Evaluates a cost of the node positions of a mesh, and its gradient: the deformation prior of each tetrahedron, plus a
 * data term that subclasses add.
 *
 * The costs of the tetrahedra are summed in blocks of the table, and their gradients go to slots of their own that are
 * summed per node in table order. This makes the rounding of the results, and so the outcome of the optimizers driven by
 * them, independent of the number of threads and of how the tetrahedra were scheduled over them.
 */
class AtlasMeshPositionCostAndGradientCalculator
{
public:
  // Sliding boundary conditions let a node move only along the image axes its canMove flags allow, and affine ones
  // restrict the mesh to affine deformations
  enum class BoundaryCondition { Sliding, Affine };

  explicit AtlasMeshPositionCostAndGradientCalculator( BoundaryCondition boundaryCondition );
  virtual ~AtlasMeshPositionCostAndGradientCalculator() = default;
  AtlasMeshPositionCostAndGradientCalculator( const AtlasMeshPositionCostAndGradientCalculator& ) = delete;
  AtlasMeshPositionCostAndGradientCalculator& operator=( const AtlasMeshPositionCostAndGradientCalculator& ) = delete;

  // The image axes of sliding boundary conditions, which are those of the mesh without a transform
  void SetMeshToImageTransform( const AffineTransform& meshToImageTransform );

  // Returns the cost of the mesh with its nodes at positions and writes its gradient, both nodes x 3. If a tetrahedron
  // has folded, the cost is the largest double and the gradient zero.
  virtual double Evaluate( const AtlasMesh& mesh, std::span< const double > positions, std::span< double > gradient );

protected:
  using Vertices = std::array< Point, 4 >;

  // The gradient of the contribution of one tetrahedron, indexed by vertex and axis
  struct TetrahedronGradient
  {
    double  m_Values[ 4 ][ 3 ];
  };

  struct TetrahedronContribution
  {
    double  m_Cost;
    TetrahedronGradient  m_Gradient;
  };

  virtual void AddDataContribution( const TetrahedronAlphas& alphas, std::size_t tetrahedron, const Vertices& vertices,
                                    TetrahedronContribution& contribution ) const
  {
  }

  // Adds the terms that don't come from tetrahedra to the gradient, and returns their cost
  virtual double AddNodeTerms( std::span< const double > positions, std::span< double > gradient ) const
  {
    return 0.0;
  }

  // The data term of a tetrahedron that for each voxel is a mixture of per-class values, as AddMixtureContribution
  // describes, with the classes and alphas of the mesh
  template< bool TAddCost, typename TGetValues >
  static void AddMixtureContribution( const TetrahedronAlphas& alphas, std::size_t tetrahedron, const Vertices& vertices,
                                      const VoxelSelection& voxels, TGetValues&& getValues, std::size_t classStride,
                                      double gradientScale, TetrahedronContribution& contribution )
  {
    const std::uint32_t  firstAlpha = alphas.m_Offsets[ tetrahedron ];
    kvl::AddMixtureContribution< TAddCost >( TetrahedronRasterizer( vertices[ 0 ], vertices[ 1 ], vertices[ 2 ], vertices[ 3 ], voxels.GetSize() ),
                                             voxels, alphas.m_Classes.data() + firstAlpha, alphas.m_Alphas.data() + firstAlpha,
                                             alphas.m_Offsets[ tetrahedron + 1 ] - firstAlpha,
                                             std::forward< TGetValues >( getValues ), classStride, gradientScale,
                                             contribution.m_Cost, contribution.m_Gradient.m_Values );
  }

private:
  void ImposeSlidingBoundaryConditions( const AtlasMesh& mesh, std::span< double > gradient ) const;
  void ImposeAffineBoundaryConditions( std::span< const double > positions, std::span< double > gradient );

  BoundaryCondition  m_BoundaryCondition;
  std::array< vnl_matrix_fixed< double, 3, 3 >, 8 >  m_SlidingBoundaryCorrectionMatrices;
  vnl_matrix< double >  m_AffineBasis;
  ThreadBuffer< TetrahedronGradient >  m_Gradients;
};

} // end namespace kvl
