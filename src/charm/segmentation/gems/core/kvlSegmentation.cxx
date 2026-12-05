#include "kvlSegmentation.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

#include "kvlParallel.h"
#include "kvlTetrahedronRasterizer.h"

namespace kvl
{

namespace
{

TetrahedronRasterizer MakeRasterizer( std::span< const double > positions, const Tetrahedron& vertices, const ImageSize& size )
{
  return TetrahedronRasterizer( NodeAt( positions, vertices[ 0 ] ), NodeAt( positions, vertices[ 1 ] ),
                                NodeAt( positions, vertices[ 2 ] ), NodeAt( positions, vertices[ 3 ] ), size );
}

double Interpolate( const std::array< float, 4 >& values, const double* pi )
{
  return std::clamp( values[ 0 ] * pi[ 0 ] + values[ 1 ] * pi[ 1 ] + values[ 2 ] * pi[ 2 ] + values[ 3 ] * pi[ 3 ], 0.0, 1.0 );
}

} // end anonymous namespace

SparsePriors RasterizePriors( const AtlasMesh& mesh, const VoxelSelection& voxels )
{
  if ( mesh.GetNumberOfClasses() > 256 )
    {
    throw std::invalid_argument( "sparse priors support at most 256 classes" );
    }

  // Calls body( t, row, pi ) for the selected voxels of every tetrahedron, with pi their barycentric coordinates
  const TetrahedronTable&  table = mesh.GetTable();
  const TetrahedronAlphas&  alphas = mesh.GetTetrahedronAlphas();
  const ImageSize&  size = voxels.GetSize();
  const auto  forEachVoxel =
    [ & ]( auto&& body )
      {
      ParallelForBlocks( table.Size(), 256,
        [ & ]( std::size_t first, std::size_t last )
          {
          for ( std::size_t t = first; t < last; t++ )
            {
            MakeRasterizer( mesh.GetPositions(), table.m_Vertices[ t ], size ).ForEachRow( size,
              [ & ]( long x, long y, long z, long count, const double* pi, const double* piStep )
                {
                voxels.ForEachInRow( x + size[ 0 ] * ( y + size[ 1 ] * z ), count,
                  [ & ]( long i, std::uint32_t row )
                    {
                    const double  voxelPi[ 4 ] = { pi[ 0 ] + i * piStep[ 0 ], pi[ 1 ] + i * piStep[ 1 ], pi[ 2 ] + i * piStep[ 2 ], pi[ 3 ] + i * piStep[ 3 ] };
                    body( t, row, voxelPi );
                    } );
                } );
            }
          } );
      };

  // Each voxel is drawn from exactly one tetrahedron, which has the same classes for all of its voxels
  const std::size_t  numberOfVoxels = voxels.GetNumberOfVoxels();
  SparsePriors  priors;
  priors.m_Offsets.assign( numberOfVoxels + 1, 0 );
  forEachVoxel(
    [ & ]( std::size_t t, std::uint32_t row, const double* )
      {
      priors.m_Offsets[ row + 1 ] = alphas.m_Offsets[ t + 1 ] - alphas.m_Offsets[ t ];
      } );
  std::uint64_t  total = 0;
  for ( std::size_t row = 1; row <= numberOfVoxels; row++ )
    {
    total += priors.m_Offsets[ row ];
    if ( total > std::numeric_limits< std::uint32_t >::max() )
      {
      throw std::length_error( "too many sparse prior entries" );
      }
    priors.m_Offsets[ row ] = static_cast< std::uint32_t >( total );
    }
  priors.m_Classes.resize( total );
  priors.m_Values.resize( total );

  forEachVoxel(
    [ & ]( std::size_t t, std::uint32_t row, const double* pi )
      {
      std::uint32_t  entry = priors.m_Offsets[ row ];
      for ( std::uint32_t a = alphas.m_Offsets[ t ]; a < alphas.m_Offsets[ t + 1 ]; a++, entry++ )
        {
        priors.m_Classes[ entry ] = static_cast< std::uint8_t >( alphas.m_Classes[ a ] );
        priors.m_Values[ entry ] = static_cast< float >( Interpolate( alphas.m_Alphas[ a ], pi ) );
        }
      } );
  return priors;
}

void Segment( const AtlasMesh& mesh, const VoxelSelection& voxels, const double* data, const GaussianMixtureModel& model,
              const double* classFractions, std::span< const double > structureFactors,
              std::span< const std::uint16_t > labels, std::uint16_t* image )
{
  const std::size_t  numberOfContrasts = model.m_NumberOfContrasts;
  const std::size_t  numberOfClasses = model.GetNumberOfClasses();
  const std::size_t  numberOfStructures = mesh.GetNumberOfClasses();
  if ( labels.size() != numberOfStructures || structureFactors.size() != numberOfStructures )
    {
    throw std::invalid_argument( "there must be a label and a factor for each structure of the mesh" );
    }

  // The classes that make up each structure, with their fractions
  constexpr double  minimumFraction = 1e-10;
  std::vector< std::uint32_t >  structureOffsets( numberOfStructures + 1, 0 );
  std::vector< std::uint16_t >  structureClasses;
  std::vector< double >  structureFractions;
  for ( std::size_t structure = 0; structure < numberOfStructures; structure++ )
    {
    for ( std::size_t classNumber = 0; classNumber < numberOfClasses; classNumber++ )
      {
      const double  fraction = classFractions[ classNumber * numberOfStructures + structure ];
      if ( fraction > minimumFraction )
        {
        structureClasses.push_back( static_cast< std::uint16_t >( classNumber ) );
        structureFractions.push_back( fraction );
        }
      }
    structureOffsets[ structure + 1 ] = static_cast< std::uint32_t >( structureClasses.size() );
    }

  const ImageSize&  size = voxels.GetSize();
  std::fill_n( image, static_cast< std::size_t >( size[ 0 ] ) * size[ 1 ] * size[ 2 ], labels[ 0 ] );

  // Each voxel is drawn from exactly one tetrahedron, in which only a few of the structures are possible, so only their
  // classes need their Gaussians evaluated
  const TetrahedronTable&  table = mesh.GetTable();
  const TetrahedronAlphas&  alphas = mesh.GetTetrahedronAlphas();
  detail::DispatchOnContrasts( numberOfContrasts,
    [ & ]( auto contrastsConstant )
      {
      constexpr int  contrasts = decltype( contrastsConstant )::value;
      ParallelForBlocks( table.Size(), 256,
        [ & ]( std::size_t first, std::size_t last )
          {
          thread_local VoxelList  coordinates;
          ThreadBuffer< std::int32_t >  classPositions( numberOfClasses, -1 );
          ThreadBuffer< std::uint16_t >  tetrahedronClasses;
          ThreadBuffer< double >  classLikelihoods;
          for ( std::size_t t = first; t < last; t++ )
            {
            const TetrahedronRasterizer  rasterizer = MakeRasterizer( mesh.GetPositions(), table.m_Vertices[ t ], size );
            const std::size_t  count = rasterizer.CollectVoxels( size, coordinates );
            if ( count == 0 )
              {
              continue;
              }

            const std::uint32_t  firstAlpha = alphas.m_Offsets[ t ];
            const std::uint32_t  lastAlpha = alphas.m_Offsets[ t + 1 ];
            tetrahedronClasses.clear();
            for ( std::uint32_t a = firstAlpha; a < lastAlpha; a++ )
              {
              const std::size_t  structure = alphas.m_Classes[ a ];
              for ( std::uint32_t entry = structureOffsets[ structure ]; entry < structureOffsets[ structure + 1 ]; entry++ )
                {
                const std::size_t  classNumber = structureClasses[ entry ];
                if ( classPositions[ classNumber ] < 0 )
                  {
                  classPositions[ classNumber ] = static_cast< std::int32_t >( tetrahedronClasses.size() );
                  tetrahedronClasses.push_back( static_cast< std::uint16_t >( classNumber ) );
                  }
                }
              }
            classLikelihoods.resize( tetrahedronClasses.size() );

            for ( std::size_t i = 0; i < count; i++ )
              {
              const std::size_t  offset = coordinates.m_X[ i ] + size[ 0 ] * ( coordinates.m_Y[ i ] + size[ 1 ] * static_cast< std::size_t >( coordinates.m_Z[ i ] ) );
              const std::int64_t  row = voxels.GetRow( offset );
              if ( row >= 0 )
                {
                const double*  intensities = data + row * numberOfContrasts;
                for ( std::size_t position = 0; position < tetrahedronClasses.size(); position++ )
                  {
                  const std::size_t  classNumber = tetrahedronClasses[ position ];
                  double  likelihood = 0.0;
                  for ( std::size_t gaussian = model.m_ClassOffsets[ classNumber ]; gaussian < model.m_ClassOffsets[ classNumber + 1 ]; gaussian++ )
                    {
                    likelihood += std::exp( detail::LogDensity< contrasts >( intensities, model, gaussian ) );
                    }
                  classLikelihoods[ position ] = likelihood;
                  }
                }

              double  pi[ 4 ];
              rasterizer.GetBarycentricCoordinates( coordinates.m_X[ i ], coordinates.m_Y[ i ], coordinates.m_Z[ i ], pi );
              double  highest = 0.0;
              std::uint16_t  label = labels[ 0 ];
              for ( std::uint32_t a = firstAlpha; a < lastAlpha; a++ )
                {
                const std::size_t  structure = alphas.m_Classes[ a ];
                double  value = Interpolate( alphas.m_Alphas[ a ], pi );
                if ( row >= 0 )
                  {
                  double  structureLikelihood = 0.0;
                  for ( std::uint32_t entry = structureOffsets[ structure ]; entry < structureOffsets[ structure + 1 ]; entry++ )
                    {
                    structureLikelihood += structureFractions[ entry ] * classLikelihoods[ classPositions[ structureClasses[ entry ] ] ];
                    }
                  value *= structureLikelihood * structureFactors[ structure ];
                  }
                if ( value > highest )
                  {
                  highest = value;
                  label = labels[ structure ];
                  }
                }
              image[ offset ] = label;
              }

            for ( const std::uint16_t classNumber : tetrahedronClasses )
              {
              classPositions[ classNumber ] = -1;
              }
            }
          } );
      } );
}

} // end namespace kvl
