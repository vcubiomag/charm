#include "kvlAtlasMeshToIntensityImageCostAndGradientCalculator.h"

#include <stdexcept>

namespace kvl
{

AtlasMeshToIntensityImageCostAndGradientCalculator
::AtlasMeshToIntensityImageCostAndGradientCalculator( BoundaryCondition boundaryCondition, std::span< const float > likelihoods,
                                                      std::size_t numberOfClasses, const VoxelSelection& voxels )
  : AtlasMeshPositionCostAndGradientCalculator( boundaryCondition ), m_Likelihoods( likelihoods ),
    m_NumberOfClasses( numberOfClasses ), m_Voxels( voxels )
{
  if ( likelihoods.size() != voxels.GetNumberOfVoxels() * numberOfClasses )
    {
    throw std::invalid_argument( "the likelihoods must have a row for each voxel of the selection" );
    }
}

double
AtlasMeshToIntensityImageCostAndGradientCalculator
::Evaluate( const AtlasMesh& mesh, std::span< const double > positions, std::span< double > gradient )
{
  if ( mesh.GetNumberOfClasses() != m_NumberOfClasses )
    {
    throw std::invalid_argument( "the likelihoods must have a column for each class of the mesh" );
    }
  return AtlasMeshPositionCostAndGradientCalculator::Evaluate( mesh, positions, gradient );
}

void
AtlasMeshToIntensityImageCostAndGradientCalculator
::AddDataContribution( const TetrahedronAlphas& alphas, std::size_t tetrahedron, const Vertices& vertices,
                       TetrahedronContribution& contribution ) const
{
  AddMixtureContribution< true >( alphas, tetrahedron, vertices, m_Voxels,
                                  [ this ]( std::uint32_t row ) { return m_Likelihoods.data() + row * m_NumberOfClasses; },
                                  1, 1.0, contribution );
}

} // end namespace kvl
