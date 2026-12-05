#pragma once

#include <cstdint>
#include <span>

#include "kvlAtlasMesh.h"
#include "kvlGaussianMixture.h"
#include "kvlVoxelSelection.h"

namespace kvl
{

// The priors of the classes of the mesh at the selected voxels, interpolated from the alphas at its nodes
SparsePriors RasterizePriors( const AtlasMesh& mesh, const VoxelSelection& voxels );

/**
 * Labels every voxel of the image that the mesh covers with labels[ s ], with s the structure ( class of the mesh ) of
 * highest posterior. Voxels that aren't selected are labeled from their priors alone. The likelihood of a structure is
 * a mixture of the classes of the model, with the weights of structure s in column s of classFractions ( classes x
 * structures ), and is scaled by structureFactors[ s ]. Labels are written to the F-ordered image of the selection.
 */
void Segment( const AtlasMesh& mesh, const VoxelSelection& voxels, const double* data, const GaussianMixtureModel& model,
              const double* classFractions, std::span< const double > structureFactors,
              std::span< const std::uint16_t > labels, std::uint16_t* image );

} // end namespace kvl
