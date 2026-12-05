#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "kvlAtlasMeshPositionCostAndGradientCalculator.h"
#include "kvlVoxelSelection.h"

namespace kvl
{

/**
 * Probabilistic-atlas-based mutual information in the flavor of D'Agostino (MICCAI 2004), with two tricks taken from
 * John Ashburner's spm_maff8.m in SPM12:
 *
 *   1. The class-conditional distributions are estimated iteratively with EM. Standard partial volume interpolation
 *      (PVI) implementations of mutual information (cf. Maes, TMI 1997) do only a single iteration of this.
 *
 *   2. The gradients are approximate. They ignore the effect of the registration position on the class-conditional
 *      distributions, on which voxels fall in the region the histogram is computed over, and on the non-smooth
 *      entering and leaving of such voxels, which is what PVI was originally meant to address.
 *
 * The priors are rasterized once per evaluation, and the EM iterations run on the resulting flat array.
 */
class MutualInformationCostAndGradientCalculator: public AtlasMeshPositionCostAndGradientCalculator
{
public:
  // intensities is an F-ordered image
  MutualInformationCostAndGradientCalculator( BoundaryCondition boundaryCondition, std::span< const float > intensities,
                                              const ImageSize& size );

  double Evaluate( const AtlasMesh& mesh, std::span< const double > positions, std::span< double > gradient ) override;

protected:
  void AddDataContribution( const TetrahedronAlphas& alphas, std::size_t tetrahedron, const Vertices& vertices,
                            TetrahedronContribution& contribution ) const override;

private:
  static constexpr int  m_NumberOfBins = 64;

  // The voxels with intensities inside of the robust range, which the flat arrays below are indexed by
  VoxelSelection  m_Voxels;
  std::vector< std::uint8_t >  m_Bins;

  std::vector< float >  m_Priors;
  std::vector< double >  m_ConditionalIntensityDistributions;
  double  m_NumberOfVoxels = 0.0;
};

} // end namespace kvl
