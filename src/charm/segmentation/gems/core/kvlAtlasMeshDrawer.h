#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "kvlAtlasMesh.h"
#include "kvlParallel.h"
#include "kvlTetrahedronRasterizer.h"

namespace kvl
{

// A channel of a tetrahedron: the values to interpolate between its vertices
template< typename TValue >
struct DrawnChannel
{
  std::size_t  m_Channel;
  std::array< TValue, 4 >  m_Values;
};

// Interpolates values given at the mesh nodes over all voxels the mesh covers at positions. For each tetrahedron of the
// table, getChannels( t, channels ) fills in the channels to draw, and write( channel, voxel, count, value, step ) gets one
// row of one channel, with voxel the F-order offset of the first voxel and value + i * step the value of voxel + i.
template< typename TValue, typename TGetChannels, typename TWrite >
void DrawMesh( const AtlasMesh& mesh, std::span< const double > positions, const ImageSize& size, TGetChannels&& getChannels,
               TWrite&& write )
{
  const TetrahedronTable&  table = mesh.GetTable();
  const std::ptrdiff_t  sliceSize = size[ 0 ] * size[ 1 ];
  ParallelForBlocks( table.Size(), 1024,
    [ & ]( std::size_t first, std::size_t last )
      {
      ThreadBuffer< DrawnChannel< TValue > >  channels;
      for ( std::size_t t = first; t < last; t++ )
        {
        channels.clear();
        getChannels( t, channels );
        if ( channels.empty() )
          {
          continue;
          }

        const Tetrahedron&  vertices = table.m_Vertices[ t ];
        const TetrahedronRasterizer  rasterizer( NodeAt( positions, vertices[ 0 ] ), NodeAt( positions, vertices[ 1 ] ),
                                                 NodeAt( positions, vertices[ 2 ] ), NodeAt( positions, vertices[ 3 ] ), size );
        rasterizer.ForEachRow( size,
          [ & ]( std::ptrdiff_t x, std::ptrdiff_t y, std::ptrdiff_t z, std::ptrdiff_t count, const double* pi, const double* piStep )
            {
            const std::ptrdiff_t  voxel = x + y * size[ 0 ] + z * sliceSize;
            for ( const auto& [ channel, values ] : channels )
              {
              double  value = 0.0;
              double  step = 0.0;
              for ( int vertex = 0; vertex < 4; vertex++ )
                {
                value += values[ vertex ] * pi[ vertex ];
                step += values[ vertex ] * piStep[ vertex ];
                }
              write( channel, voxel, count, value, step );
              }
            } );
        }
      } );
}

// Draws the alpha of every class that is non-zero around a tetrahedron, with the class number as the channel
template< typename TWrite >
void DrawAlphas( const AtlasMesh& mesh, std::span< const double > positions, const ImageSize& size, TWrite&& write )
{
  const TetrahedronAlphas&  alphas = mesh.GetTetrahedronAlphas();
  DrawMesh< float >( mesh, positions, size,
    [ & ]( std::size_t t, auto& channels )
      {
      for ( std::uint32_t a = alphas.m_Offsets[ t ]; a < alphas.m_Offsets[ t + 1 ]; a++ )
        {
        channels.push_back( { alphas.m_Classes[ a ], alphas.m_Alphas[ a ] } );
        }
      },
    std::forward< TWrite >( write ) );
}

} // end namespace kvl
