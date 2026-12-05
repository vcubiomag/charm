#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "kvlParallel.h"

namespace kvl
{

// The class priors of a set of voxels. Atlases are sparse, with only a few classes possible in any voxel.
struct SparsePriors
{
  std::vector< std::uint32_t >  m_Offsets; // Per voxel, with the number of entries appended
  std::vector< std::uint8_t >  m_Classes;
  std::vector< float >  m_Values;

  std::size_t GetNumberOfVoxels() const
  {
    return m_Offsets.size() - 1;
  }
};

// The Gaussians of a mixture model, prepared for evaluation at many voxels. All arrays are row-major.
struct GaussianMixtureModel
{
  std::size_t  m_NumberOfContrasts;
  std::vector< std::size_t >  m_ClassOffsets; // First Gaussian of each class, with the number of Gaussians appended
  std::span< const double >  m_Means; // Gaussians x contrasts
  std::span< const double >  m_InverseCholeskys; // Gaussians x contrasts x contrasts, lower triangular
  std::span< const double >  m_LogScales; // Gaussians

  std::size_t GetNumberOfClasses() const
  {
    return m_ClassOffsets.size() - 1;
  }

  std::size_t GetNumberOfGaussians() const
  {
    return m_ClassOffsets.back();
  }
};

// The posteriors of the Gaussians of the classes of each entry of a SparsePriors, in that order
struct SparsePosteriors
{
  std::vector< std::size_t >  m_ClassOffsets; // Those of the model they were computed with
  std::vector< std::uint32_t >  m_Offsets; // Per voxel, with the number of posteriors appended
  std::vector< float >  m_Values;
};

// The running sum of a weight, of the weight times the intensities, and of the weight times the products of
// intensities, in the order of the upper triangle of contrast pairs.
inline std::size_t GetNumberOfStatistics( std::size_t numberOfContrasts )
{
  return 1 + numberOfContrasts + numberOfContrasts * ( numberOfContrasts + 1 ) / 2;
}

namespace detail
{

constexpr std::size_t  blockSize = 1 << 12;

// Calls body with the number of contrasts as a compile time constant if it's small enough to have been specialized for,
// which lets the compiler unroll all loops over contrasts. Otherwise that constant is 0.
template< typename TBody >
void DispatchOnContrasts( std::size_t numberOfContrasts, TBody&& body )
{
  switch ( numberOfContrasts )
    {
    case 1:
      body( std::integral_constant< int, 1 >{} );
      break;
    case 2:
      body( std::integral_constant< int, 2 >{} );
      break;
    case 3:
      body( std::integral_constant< int, 3 >{} );
      break;
    default:
      body( std::integral_constant< int, 0 >{} );
    }
}

template< int TContrasts >
double LogDensity( const double* intensities, const GaussianMixtureModel& model, std::size_t gaussian )
{
  const int  contrasts = TContrasts ? TContrasts : static_cast< int >( model.m_NumberOfContrasts );
  const double*  mean = model.m_Means.data() + gaussian * contrasts;
  const double*  inverseCholesky = model.m_InverseCholeskys.data() + gaussian * contrasts * contrasts;
  double  squaredDistance = 0.0;
  for ( int row = 0; row < contrasts; row++ )
    {
    double  whitened = 0.0;
    for ( int column = 0; column <= row; column++ )
      {
      whitened += inverseCholesky[ row * contrasts + column ] * ( intensities[ column ] - mean[ column ] );
      }
    squaredDistance += whitened * whitened;
    }
  return model.m_LogScales[ gaussian ] - 0.5 * squaredDistance;
}

// Adds a voxel to the statistics of the group ( Gaussian or class ) it's added to
template< int TContrasts >
void AccumulateStatistics( double* statistics, double weight, const double* intensities, std::size_t numberOfContrasts )
{
  const int  contrasts = TContrasts ? TContrasts : static_cast< int >( numberOfContrasts );
  int  position = 0;
  statistics[ position++ ] += weight;
  for ( int contrast = 0; contrast < contrasts; contrast++ )
    {
    statistics[ position++ ] += weight * intensities[ contrast ];
    }
  for ( int first = 0; first < contrasts; first++ )
    {
    for ( int second = first; second < contrasts; second++ )
      {
      statistics[ position++ ] += weight * intensities[ first ] * intensities[ second ];
      }
    }
}

} // end namespace detail

// E-step. Computes the posterior of each Gaussian at each voxel, and returns the minus log-likelihood along with the
// sufficient statistics of each Gaussian ( Gaussians x statistics ). The posteriors are kept in posteriors unless it's
// null. A class with a zero prior in a voxel has a zero posterior there, so none of its Gaussians need to be evaluated:
// that's most of them.
inline std::pair< double, std::vector< double > >
ComputePosteriors( const double* data, const SparsePriors& priors, const GaussianMixtureModel& model, SparsePosteriors* posteriors )
{
  const std::size_t  numberOfVoxels = priors.GetNumberOfVoxels();
  const std::size_t  numberOfContrasts = model.m_NumberOfContrasts;
  const std::size_t  numberOfGaussians = model.GetNumberOfGaussians();
  const std::size_t  numberOfStatistics = GetNumberOfStatistics( numberOfContrasts );
  const std::size_t  numberOfValues = numberOfGaussians * numberOfStatistics + 1;

  // The layout of the posteriors only depends on the priors and the number of Gaussians per class
  if ( posteriors && posteriors->m_ClassOffsets != model.m_ClassOffsets )
    {
    posteriors->m_ClassOffsets = model.m_ClassOffsets;
    posteriors->m_Offsets.assign( numberOfVoxels + 1, 0 );
    for ( std::size_t voxel = 0; voxel < numberOfVoxels; voxel++ )
      {
      std::uint32_t  count = 0;
      for ( std::uint32_t entry = priors.m_Offsets[ voxel ]; entry < priors.m_Offsets[ voxel + 1 ]; entry++ )
        {
        const std::size_t  classNumber = priors.m_Classes[ entry ];
        count += static_cast< std::uint32_t >( model.m_ClassOffsets[ classNumber + 1 ] - model.m_ClassOffsets[ classNumber ] );
        }
      posteriors->m_Offsets[ voxel + 1 ] = posteriors->m_Offsets[ voxel ] + count;
      }
    posteriors->m_Values.resize( posteriors->m_Offsets.back() );
    }

  std::vector< double >  statistics;
  detail::DispatchOnContrasts( numberOfContrasts,
    [ & ]( auto contrastsConstant )
      {
      constexpr int  contrasts = decltype( contrastsConstant )::value;
      statistics = ParallelSum( numberOfVoxels, detail::blockSize, numberOfValues,
        [ & ]( std::size_t first, std::size_t last, std::span< double > blockStatistics )
          {
          ThreadBuffer< double >  densities( numberOfGaussians );
          double  logLikelihood = 0.0;
          for ( std::size_t voxel = first; voxel < last; voxel++ )
            {
            const double*  intensities = data + voxel * numberOfContrasts;
            std::size_t  numberOfDensities = 0;
            double  normalizer = std::numeric_limits< double >::epsilon();
            for ( std::uint32_t entry = priors.m_Offsets[ voxel ]; entry < priors.m_Offsets[ voxel + 1 ]; entry++ )
              {
              const std::size_t  classNumber = priors.m_Classes[ entry ];
              for ( std::size_t gaussian = model.m_ClassOffsets[ classNumber ]; gaussian < model.m_ClassOffsets[ classNumber + 1 ]; gaussian++ )
                {
                const double  density = std::exp( detail::LogDensity< contrasts >( intensities, model, gaussian ) ) * priors.m_Values[ entry ];
                densities[ numberOfDensities++ ] = density;
                normalizer += density;
                }
              }
            logLikelihood += std::log( normalizer );

            const double  inverseNormalizer = 1.0 / normalizer;
            float*  voxelPosteriors = posteriors ? posteriors->m_Values.data() + posteriors->m_Offsets[ voxel ] : nullptr;
            std::size_t  position = 0;
            for ( std::uint32_t entry = priors.m_Offsets[ voxel ]; entry < priors.m_Offsets[ voxel + 1 ]; entry++ )
              {
              const std::size_t  classNumber = priors.m_Classes[ entry ];
              for ( std::size_t gaussian = model.m_ClassOffsets[ classNumber ]; gaussian < model.m_ClassOffsets[ classNumber + 1 ]; gaussian++ )
                {
                const double  posterior = densities[ position ] * inverseNormalizer;
                detail::AccumulateStatistics< contrasts >( blockStatistics.data() + gaussian * numberOfStatistics, posterior,
                                                           intensities, numberOfContrasts );
                if ( voxelPosteriors )
                  {
                  voxelPosteriors[ position ] = static_cast< float >( posterior );
                  }
                position++;
                }
              }
            }
          blockStatistics.back() = logLikelihood;
          } );
      } );

  const double  minLogLikelihood = -statistics.back();
  statistics.pop_back();
  return { minLogLikelihood, std::move( statistics ) };
}

// The sufficient statistics of each class ( classes x statistics ), with the priors as the weights
inline std::vector< double > ComputeClassStatistics( const double* data, const SparsePriors& priors, std::size_t numberOfContrasts, std::size_t numberOfClasses )
{
  const std::size_t  numberOfStatistics = GetNumberOfStatistics( numberOfContrasts );
  std::vector< double >  statistics;
  detail::DispatchOnContrasts( numberOfContrasts,
    [ & ]( auto contrastsConstant )
      {
      constexpr int  contrasts = decltype( contrastsConstant )::value;
      statistics = ParallelSum( priors.GetNumberOfVoxels(), detail::blockSize, numberOfClasses * numberOfStatistics,
        [ & ]( std::size_t first, std::size_t last, std::span< double > blockStatistics )
          {
          for ( std::size_t voxel = first; voxel < last; voxel++ )
            {
            for ( std::uint32_t entry = priors.m_Offsets[ voxel ]; entry < priors.m_Offsets[ voxel + 1 ]; entry++ )
              {
              detail::AccumulateStatistics< contrasts >( blockStatistics.data() + priors.m_Classes[ entry ] * numberOfStatistics,
                                                         priors.m_Values[ entry ], data + voxel * numberOfContrasts, numberOfContrasts );
              }
            }
          } );
      } );
  return statistics;
}

// Evaluates P( data | class ) for all classes at all voxels ( voxels x classes )
inline void ComputeClassLikelihoods( const double* data, std::size_t numberOfVoxels, const GaussianMixtureModel& model, float* likelihoods )
{
  const std::size_t  numberOfContrasts = model.m_NumberOfContrasts;
  const std::size_t  numberOfClasses = model.GetNumberOfClasses();
  detail::DispatchOnContrasts( numberOfContrasts,
    [ & ]( auto contrastsConstant )
      {
      constexpr int  contrasts = decltype( contrastsConstant )::value;
      ParallelForBlocks( numberOfVoxels, detail::blockSize,
        [ & ]( std::size_t first, std::size_t last )
          {
          for ( std::size_t voxel = first; voxel < last; voxel++ )
            {
            const double*  intensities = data + voxel * numberOfContrasts;
            for ( std::size_t classNumber = 0; classNumber < numberOfClasses; classNumber++ )
              {
              double  likelihood = 0.0;
              for ( std::size_t gaussian = model.m_ClassOffsets[ classNumber ]; gaussian < model.m_ClassOffsets[ classNumber + 1 ]; gaussian++ )
                {
                likelihood += std::exp( detail::LogDensity< contrasts >( intensities, model, gaussian ) );
                }
              likelihoods[ voxel * numberOfClasses + classNumber ] = static_cast< float >( likelihood );
              }
            }
          } );
      } );
}

// For the bias field fit, from the posteriors of the last E-step: per voxel, the sums over Gaussians of the posterior
// times pairWeights ( Gaussians x contrast pairs ), followed by the right-hand sides of the contrasts. weightedMeans is
// Gaussians x contrasts, and the pairs are those of firstContrasts and secondContrasts.
inline void ComputeBiasFieldTerms( const SparsePriors& priors, const SparsePosteriors& posteriors, const double* images,
                                   std::size_t numberOfContrasts, const double* pairWeights, const double* weightedMeans,
                                   std::span< const int > firstContrasts, std::span< const int > secondContrasts, float* terms )
{
  detail::DispatchOnContrasts( numberOfContrasts,
    [ & ]( auto contrastsConstant )
      {
      constexpr int  specializedContrasts = decltype( contrastsConstant )::value;
      const std::size_t  contrasts = specializedContrasts ? specializedContrasts : numberOfContrasts;
      const std::size_t  pairs = specializedContrasts ? specializedContrasts * ( specializedContrasts + 1 ) / 2 : firstContrasts.size();
      ParallelForBlocks( priors.GetNumberOfVoxels(), detail::blockSize,
        [ & ]( std::size_t first, std::size_t last )
          {
          ThreadBuffer< double >  weights( pairs );
          ThreadBuffer< double >  rightHandSides( contrasts );
          for ( std::size_t voxel = first; voxel < last; voxel++ )
            {
            std::ranges::fill( weights, 0.0 );
            std::ranges::fill( rightHandSides, 0.0 );
            std::uint32_t  position = posteriors.m_Offsets[ voxel ];
            for ( std::uint32_t entry = priors.m_Offsets[ voxel ]; entry < priors.m_Offsets[ voxel + 1 ]; entry++ )
              {
              const std::size_t  classNumber = priors.m_Classes[ entry ];
              for ( std::size_t gaussian = posteriors.m_ClassOffsets[ classNumber ]; gaussian < posteriors.m_ClassOffsets[ classNumber + 1 ]; gaussian++ )
                {
                const double  posterior = posteriors.m_Values[ position++ ];
                for ( std::size_t pair = 0; pair < pairs; pair++ )
                  {
                  weights[ pair ] += posterior * pairWeights[ gaussian * pairs + pair ];
                  }
                for ( std::size_t contrast = 0; contrast < contrasts; contrast++ )
                  {
                  rightHandSides[ contrast ] -= posterior * weightedMeans[ gaussian * contrasts + contrast ];
                  }
                }
              }

            const double*  intensities = images + voxel * contrasts;
            float*  row = terms + voxel * ( pairs + contrasts );
            for ( std::size_t pair = 0; pair < pairs; pair++ )
              {
              const int  first = firstContrasts[ pair ];
              const int  second = secondContrasts[ pair ];
              rightHandSides[ first ] += weights[ pair ] * intensities[ second ];
              if ( first != second )
                {
                rightHandSides[ second ] += weights[ pair ] * intensities[ first ];
                }
              row[ pair ] = static_cast< float >( weights[ pair ] );
              }
            for ( std::size_t contrast = 0; contrast < contrasts; contrast++ )
              {
              row[ pairs + contrast ] = static_cast< float >( rightHandSides[ contrast ] );
              }
            }
          } );
      } );
}

} // end namespace kvl
