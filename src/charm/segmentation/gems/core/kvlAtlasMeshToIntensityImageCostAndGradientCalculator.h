#pragma once

#include <cstddef>
#include <span>

#include "kvlAtlasMeshPositionCostAndGradientCalculator.h"
#include "kvlVoxelSelection.h"

namespace kvl
{

// The minus log-likelihood of the voxels of a selection, each a mixture of P( intensity | class ) with the interpolated
// alphas as the weights
class AtlasMeshToIntensityImageCostAndGradientCalculator: public AtlasMeshPositionCostAndGradientCalculator
{
public:
  // likelihoods holds P( intensity | class ) as ( voxels of the selection x classes ). The caller keeps both alive.
  AtlasMeshToIntensityImageCostAndGradientCalculator( BoundaryCondition boundaryCondition, std::span< const float > likelihoods,
                                                      std::size_t numberOfClasses, const VoxelSelection& voxels );

  double Evaluate( const AtlasMesh& mesh, std::span< const double > positions, std::span< double > gradient ) override;

protected:
  void AddDataContribution( const TetrahedronAlphas& alphas, std::size_t tetrahedron, const Vertices& vertices,
                            TetrahedronContribution& contribution ) const override;

private:
  std::span< const float >  m_Likelihoods;
  std::size_t  m_NumberOfClasses;
  const VoxelSelection&  m_Voxels;
};

} // end namespace kvl
