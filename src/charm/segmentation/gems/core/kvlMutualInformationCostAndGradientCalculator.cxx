#include "kvlMutualInformationCostAndGradientCalculator.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "itkMath.h"
#include "kvlAtlasMeshDrawer.h"
#include "kvlParallel.h"

namespace kvl
{

namespace
{

// The intensities between which 99.9% of the voxels lie
std::pair< double, double > ComputeRobustRange( std::span< const float > intensities )
{
  const auto  [ lowest, highest ] = std::ranges::minmax_element( intensities );
  constexpr int  numberOfBins = 4000;
  const double  slope = static_cast< double >( numberOfBins - 1 ) / ( static_cast< double >( *highest ) - *lowest );
  const double  offset = *lowest;

  std::vector< std::size_t >  histogram( numberOfBins, 0 );
  for ( const float intensity : intensities )
    {
    histogram[ itk::Math::Round< int >( slope * ( intensity - offset ) ) ]++;
    }

  int  robustMinBin = numberOfBins - 1;
  int  robustMaxBin = numberOfBins - 1;
  std::size_t  cumulative = 0;
  bool  foundMin = false;
  for ( int bin = 0; bin < numberOfBins; bin++ )
    {
    cumulative += histogram[ bin ];
    const double  fraction = static_cast< double >( cumulative ) / intensities.size();
    if ( !foundMin && fraction > 0.0005 )
      {
      robustMinBin = bin;
      foundMin = true;
      }
    if ( fraction > 0.9995 )
      {
      robustMaxBin = bin;
      break;
      }
    }
  return { robustMinBin / slope + offset, robustMaxBin / slope + offset };
}

} // end anonymous namespace

MutualInformationCostAndGradientCalculator
::MutualInformationCostAndGradientCalculator( BoundaryCondition boundaryCondition, std::span< const float > intensities,
                                              const ImageSize& size )
  : AtlasMeshPositionCostAndGradientCalculator( boundaryCondition )
{
  if ( intensities.size() != static_cast< std::size_t >( size[ 0 ] ) * size[ 1 ] * size[ 2 ] )
    {
    throw std::invalid_argument( "the image doesn't have the given size" );
    }

  const auto  [ robustMin, robustMax ] = ComputeRobustRange( intensities );
  const double  slope = static_cast< double >( m_NumberOfBins - 1 ) / ( robustMax - robustMin );
  std::vector< std::uint32_t >  selected;
  for ( std::size_t voxel = 0; voxel < intensities.size(); voxel++ )
    {
    if ( intensities[ voxel ] >= robustMin && intensities[ voxel ] <= robustMax )
      {
      selected.push_back( static_cast< std::uint32_t >( voxel ) );
      m_Bins.push_back( static_cast< std::uint8_t >( itk::Math::Round< int >( slope * ( intensities[ voxel ] - robustMin ) ) ) );
      }
    }
  m_Voxels = VoxelSelection( size, selected.data(), selected.size() );
}

double
MutualInformationCostAndGradientCalculator
::Evaluate( const AtlasMesh& mesh, std::span< const double > positions, std::span< double > gradient )
{
  const std::size_t  numberOfClasses = mesh.GetNumberOfClasses();
  const std::size_t  numberOfRows = m_Bins.size();
  m_Priors.assign( numberOfRows * numberOfClasses, 0.0f );
  DrawAlphas( mesh, positions, m_Voxels.GetSize(),
    [ & ]( std::size_t classNumber, long voxel, long count, double value, double step )
      {
      m_Voxels.ForEachInRow( voxel, count,
        [ & ]( long i, std::uint32_t row )
          {
          m_Priors[ row * numberOfClasses + classNumber ] = static_cast< float >( value + i * step );
          } );
      } );

  // EM estimate of the class-conditional intensity histograms, with the minus log-likelihood after the histograms
  const std::size_t  histogramSize = numberOfClasses * m_NumberOfBins;
  std::vector< double >  histogram;
  m_ConditionalIntensityDistributions.assign( histogramSize, 1.0 / m_NumberOfBins );
  double  minLogLikelihood = std::numeric_limits< double >::max();
  for ( int iterationNumber = 0; iterationNumber < 10; iterationNumber++ )
    {
    histogram = ParallelSum( numberOfRows, 1 << 14, histogramSize + 1,
      [ & ]( std::size_t first, std::size_t last, std::span< double > sums )
        {
        ThreadBuffer< double >  posterior( numberOfClasses );
        for ( std::size_t row = first; row < last; row++ )
          {
          const int  bin = m_Bins[ row ];
          const float*  priors = m_Priors.data() + row * numberOfClasses;
          double  denominator = 1e-15;
          double  weightToDistribute = 1e-15;
          for ( std::size_t classNumber = 0; classNumber < numberOfClasses; classNumber++ )
            {
            posterior[ classNumber ] = m_ConditionalIntensityDistributions[ classNumber * m_NumberOfBins + bin ] * priors[ classNumber ];
            denominator += posterior[ classNumber ];
            weightToDistribute += priors[ classNumber ];
            }
          sums.back() -= weightToDistribute * std::log( denominator );
          const double  scale = weightToDistribute / denominator;
          for ( std::size_t classNumber = 0; classNumber < numberOfClasses; classNumber++ )
            {
            sums[ classNumber * m_NumberOfBins + bin ] += scale * posterior[ classNumber ];
            }
          }
        } );
    const double  currentMinLogLikelihood = histogram.back();
    histogram.pop_back();

    m_NumberOfVoxels = 0.0;
    for ( std::size_t classNumber = 0; classNumber < numberOfClasses; classNumber++ )
      {
      const auto  classHistogram = std::span( histogram ).subspan( classNumber * m_NumberOfBins, m_NumberOfBins );
      const double  numberOfVoxelsInThisClass = std::accumulate( classHistogram.begin(), classHistogram.end(), 1e-15 );
      std::ranges::transform( classHistogram, m_ConditionalIntensityDistributions.begin() + classNumber * m_NumberOfBins,
                              [ & ]( double count ) { return count / numberOfVoxelsInThisClass; } );
      m_NumberOfVoxels += numberOfVoxelsInThisClass;
      }

    const double  changeInCostPerVoxel = ( minLogLikelihood - currentMinLogLikelihood ) / m_NumberOfVoxels;
    minLogLikelihood = currentMinLogLikelihood;
    if ( changeInCostPerVoxel < 1e-3 )
      {
      break;
      }
    }

  // The rasterization only gives the approximate gradients. The data cost is the mutual information computed below.
  const double  cost = AtlasMeshPositionCostAndGradientCalculator::Evaluate( mesh, positions, gradient );
  if ( cost == std::numeric_limits< double >::max() )
    {
    return cost;
    }

  double  negativeMutualInformation = 0.0;
  std::vector< double >  marginalIntensityDistribution( m_NumberOfBins, 0.0 );
  for ( std::size_t classNumber = 0; classNumber < numberOfClasses; classNumber++ )
    {
    double  marginalProbabilityOfClass = 0.0;
    for ( int binNumber = 0; binNumber < m_NumberOfBins; binNumber++ )
      {
      const double  jointProbability = histogram[ classNumber * m_NumberOfBins + binNumber ] / m_NumberOfVoxels + 1e-15;
      negativeMutualInformation -= jointProbability * std::log( jointProbability );
      marginalProbabilityOfClass += jointProbability;
      marginalIntensityDistribution[ binNumber ] += jointProbability;
      }
    negativeMutualInformation += marginalProbabilityOfClass * std::log( marginalProbabilityOfClass );
    }
  for ( const double marginalProbabilityOfIntensity : marginalIntensityDistribution )
    {
    negativeMutualInformation += marginalProbabilityOfIntensity * std::log( marginalProbabilityOfIntensity );
    }
  return cost + negativeMutualInformation;
}

void
MutualInformationCostAndGradientCalculator
::AddDataContribution( const TetrahedronAlphas& alphas, std::size_t tetrahedron, const Vertices& vertices,
                       TetrahedronContribution& contribution ) const
{
  AddMixtureContribution< false >( alphas, tetrahedron, vertices, m_Voxels,
                                   [ this ]( std::uint32_t row ) { return m_ConditionalIntensityDistributions.data() + m_Bins[ row ]; },
                                   m_NumberOfBins, 1.0 / m_NumberOfVoxels, contribution );
}

} // end namespace kvl
