#include "kvlAtlasMesh.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "vnl/vnl_det.h"
#include "vnl/vnl_inverse.h"
#include "vnl/vnl_matrix_fixed.h"

namespace kvl
{

namespace
{

std::uint32_t SpreadBits( std::uint32_t value )
{
  value = ( value | ( value << 16 ) ) & 0x030000ff;
  value = ( value | ( value << 8 ) ) & 0x0300f00f;
  value = ( value | ( value << 4 ) ) & 0x030c30c3;
  value = ( value | ( value << 2 ) ) & 0x09249249;
  return value;
}

// With the columns of E the edges from p0 to the other vertices, rows 1 to 3 of Z are inv( E ), and the columns of Z sum
// to zero
ReferenceTetrahedron ComputeReference( std::span< const double > positions, const Tetrahedron& tetrahedron )
{
  const auto  origin = NodeAt( positions, tetrahedron[ 0 ] );
  vnl_matrix_fixed< double, 3, 3 >  edges;
  for ( int vertex = 1; vertex < 4; vertex++ )
    {
    const auto  position = NodeAt( positions, tetrahedron[ vertex ] );
    for ( int axis = 0; axis < 3; axis++ )
      {
      edges( axis, vertex - 1 ) = position[ axis ] - origin[ axis ];
      }
    }
  const vnl_matrix_fixed< double, 3, 3 >  inverse = vnl_inverse( edges );

  ReferenceTetrahedron  reference;
  reference.m_Volume = std::abs( vnl_det( edges ) ) / 6;
  for ( int column = 0; column < 3; column++ )
    {
    reference.m_Z[ 0 ][ column ] = -( inverse( 0, column ) + inverse( 1, column ) + inverse( 2, column ) );
    for ( int vertex = 1; vertex < 4; vertex++ )
      {
      reference.m_Z[ vertex ][ column ] = inverse( vertex - 1, column );
      }
    }
  return reference;
}

} // end anonymous namespace

AtlasMesh
::AtlasMesh( std::vector< double > positions, std::vector< Tetrahedron > tetrahedra, std::vector< float > alphas,
             std::size_t numberOfClasses, std::vector< std::uint8_t > canMove, double k )
  : m_Positions( std::move( positions ) ), m_ReferencePositions( m_Positions ), m_Tetrahedra( std::move( tetrahedra ) ),
    m_CanMove( std::move( canMove ) ), m_K( k )
{
  const std::size_t  numberOfNodes = this->GetNumberOfNodes();
  if ( m_Positions.size() != 3 * numberOfNodes || m_CanMove.size() != 3 * numberOfNodes )
    {
    throw std::invalid_argument( "positions and canMove must have 3 values per node" );
    }
  if ( numberOfNodes > std::numeric_limits< std::uint32_t >::max() )
    {
    throw std::invalid_argument( "too many nodes" );
    }
  for ( const Tetrahedron& tetrahedron : m_Tetrahedra )
    {
    if ( std::ranges::any_of( tetrahedron, [ & ]( std::uint32_t node ) { return node >= numberOfNodes; } ) )
      {
      throw std::invalid_argument( "a tetrahedron refers to a node that doesn't exist" );
      }
    }

  this->SetAlphas( std::move( alphas ), numberOfClasses );
}

const TetrahedronTable&
AtlasMesh
::GetTable() const
{
  if ( !m_Table )
    {
    m_Table = this->BuildTable();
    }
  return *m_Table;
}

std::span< const ReferenceTetrahedron >
AtlasMesh
::GetReferences() const
{
  if ( !m_References )
    {
    m_References = this->ComputeReferences();
    }
  return *m_References;
}

const TetrahedronAlphas&
AtlasMesh
::GetTetrahedronAlphas() const
{
  if ( !m_TetrahedronAlphas )
    {
    m_TetrahedronAlphas = this->ComputeTetrahedronAlphas();
    }
  return *m_TetrahedronAlphas;
}

void
AtlasMesh
::SetAlphas( std::vector< float > alphas, std::size_t numberOfClasses )
{
  if ( numberOfClasses == 0 || numberOfClasses > std::numeric_limits< std::uint16_t >::max() + std::size_t( 1 ) ||
       alphas.size() != this->GetNumberOfNodes() * numberOfClasses )
    {
    throw std::invalid_argument( "alphas must have one row per node and between 1 and 65536 classes" );
    }
  m_Alphas = std::move( alphas );
  m_NumberOfClasses = numberOfClasses;
  m_TetrahedronAlphas.reset();
}

void
AtlasMesh
::Transform( const AffineTransform& transform )
{
  for ( std::size_t node = 0; node < this->GetNumberOfNodes(); node++ )
    {
    double*  position = m_Positions.data() + 3 * node;
    const AffineTransform::OutputPointType  mapped = transform.TransformPoint( AffineTransform::InputPointType( position ) );
    std::copy_n( mapped.GetDataPointer(), 3, position );
    }
  m_ReferencePositions = m_Positions;
  m_References.reset();
}

void
AtlasMesh
::Scale( const std::array< double, 3 >& factors )
{
  for ( std::vector< double >* positions : { &m_Positions, &m_ReferencePositions } )
    {
    for ( std::size_t index = 0; index < positions->size(); index++ )
      {
      ( *positions )[ index ] *= factors[ index % 3 ];
      }
    }
  m_References.reset();
}

AtlasMesh
AtlasMesh
::GetSubmesh( std::span< bool > mask ) const
{
  const std::size_t  numberOfNodes = this->GetNumberOfNodes();
  if ( mask.size() != numberOfNodes )
    {
    throw std::invalid_argument( "the mask must have one entry per node" );
    }

  const std::vector< bool >  isMobile( mask.begin(), mask.end() );
  std::vector< Tetrahedron >  tetrahedra;
  for ( const Tetrahedron& tetrahedron : m_Tetrahedra )
    {
    if ( std::ranges::any_of( tetrahedron, [ & ]( std::uint32_t node ) { return isMobile[ node ]; } ) )
      {
      tetrahedra.push_back( tetrahedron );
      for ( const std::uint32_t node : tetrahedron )
        {
        mask[ node ] = true;
        }
      }
    }

  std::vector< std::uint32_t >  newIds( numberOfNodes );
  std::vector< double >  positions;
  std::vector< double >  referencePositions;
  std::vector< float >  alphas;
  std::vector< std::uint8_t >  canMove;
  std::uint32_t  numberOfSubmeshNodes = 0;
  for ( std::size_t node = 0; node < numberOfNodes; node++ )
    {
    if ( !mask[ node ] )
      {
      continue;
      }
    newIds[ node ] = numberOfSubmeshNodes++;
    positions.insert( positions.end(), m_Positions.begin() + 3 * node, m_Positions.begin() + 3 * node + 3 );
    referencePositions.insert( referencePositions.end(), m_ReferencePositions.begin() + 3 * node,
                               m_ReferencePositions.begin() + 3 * node + 3 );
    alphas.insert( alphas.end(), m_Alphas.begin() + node * m_NumberOfClasses, m_Alphas.begin() + ( node + 1 ) * m_NumberOfClasses );
    for ( int axis = 0; axis < 3; axis++ )
      {
      canMove.push_back( isMobile[ node ] && m_CanMove[ 3 * node + axis ] );
      }
    }
  for ( Tetrahedron& tetrahedron : tetrahedra )
    {
    for ( std::uint32_t& node : tetrahedron )
      {
      node = newIds[ node ];
      }
    }

  AtlasMesh  submesh( std::move( positions ), std::move( tetrahedra ), std::move( alphas ), m_NumberOfClasses,
                      std::move( canMove ), m_K );
  submesh.m_ReferencePositions = std::move( referencePositions );
  return submesh;
}

TetrahedronTable
AtlasMesh
::BuildTable() const
{
  // Morton order of the centers, with each axis of the bounding box of the nodes quantized to 10 bits
  const std::size_t  numberOfNodes = this->GetNumberOfNodes();
  std::array< double, 3 >  lowest;
  std::array< double, 3 >  scale;
  for ( int axis = 0; axis < 3; axis++ )
    {
    double  low = std::numeric_limits< double >::max();
    double  high = std::numeric_limits< double >::lowest();
    for ( std::size_t node = 0; node < numberOfNodes; node++ )
      {
      low = std::min( low, m_Positions[ 3 * node + axis ] );
      high = std::max( high, m_Positions[ 3 * node + axis ] );
      }
    lowest[ axis ] = low;
    scale[ axis ] = 1023.0 / std::max( high - low, 1e-9 );
    }

  std::vector< std::pair< std::uint32_t, std::uint32_t > >  keys( m_Tetrahedra.size() );
  for ( std::uint32_t t = 0; t < keys.size(); t++ )
    {
    std::uint32_t  key = 0;
    for ( int axis = 0; axis < 3; axis++ )
      {
      double  center = 0.0;
      for ( const std::uint32_t node : m_Tetrahedra[ t ] )
        {
        center += m_Positions[ 3 * node + axis ];
        }
      key |= SpreadBits( static_cast< std::uint32_t >( ( center / 4 - lowest[ axis ] ) * scale[ axis ] ) ) << axis;
      }
    keys[ t ] = { key, t };
    }
  std::ranges::sort( keys );

  TetrahedronTable  table;
  table.m_Vertices.resize( keys.size() );
  for ( std::size_t t = 0; t < keys.size(); t++ )
    {
    table.m_Vertices[ t ] = m_Tetrahedra[ keys[ t ].second ];
    std::ranges::sort( table.m_Vertices[ t ] );
    }

  table.m_NodeOffsets.assign( numberOfNodes + 1, 0 );
  for ( const Tetrahedron& vertices : table.m_Vertices )
    {
    for ( const std::uint32_t node : vertices )
      {
      table.m_NodeOffsets[ node + 1 ]++;
      }
    }
  std::partial_sum( table.m_NodeOffsets.begin(), table.m_NodeOffsets.end(), table.m_NodeOffsets.begin() );
  table.m_NodeVertices.resize( table.m_NodeOffsets.back() );
  std::vector< std::uint32_t >  next( table.m_NodeOffsets.begin(), table.m_NodeOffsets.end() - 1 );
  for ( std::uint32_t t = 0; t < table.Size(); t++ )
    {
    for ( std::uint32_t vertex = 0; vertex < 4; vertex++ )
      {
      table.m_NodeVertices[ next[ table.m_Vertices[ t ][ vertex ] ]++ ] = t * 4 + vertex;
      }
    }
  return table;
}

std::vector< ReferenceTetrahedron >
AtlasMesh
::ComputeReferences() const
{
  const TetrahedronTable&  table = this->GetTable();
  std::vector< ReferenceTetrahedron >  references( table.Size() );
  for ( std::size_t t = 0; t < table.Size(); t++ )
    {
    references[ t ] = ComputeReference( m_ReferencePositions, table.m_Vertices[ t ] );
    }
  return references;
}

TetrahedronAlphas
AtlasMesh
::ComputeTetrahedronAlphas() const
{
  // Merging the sparse classes of the vertices is much cheaper than testing every class of every tetrahedron
  const std::size_t  numberOfNodes = this->GetNumberOfNodes();
  std::vector< std::uint32_t >  nodeOffsets( numberOfNodes + 1, 0 );
  std::vector< std::uint16_t >  nodeClasses;
  for ( std::size_t node = 0; node < numberOfNodes; node++ )
    {
    for ( std::size_t classNumber = 0; classNumber < m_NumberOfClasses; classNumber++ )
      {
      if ( m_Alphas[ node * m_NumberOfClasses + classNumber ] != 0 )
        {
        nodeClasses.push_back( static_cast< std::uint16_t >( classNumber ) );
        }
      }
    nodeOffsets[ node + 1 ] = static_cast< std::uint32_t >( nodeClasses.size() );
    }

  TetrahedronAlphas  result;
  result.m_Offsets.assign( 1, 0 );
  std::vector< std::uint16_t >  merged;
  for ( const Tetrahedron& vertices : this->GetTable().m_Vertices )
    {
    merged.clear();
    for ( const std::uint32_t node : vertices )
      {
      merged.insert( merged.end(), nodeClasses.begin() + nodeOffsets[ node ], nodeClasses.begin() + nodeOffsets[ node + 1 ] );
      }
    std::ranges::sort( merged );
    merged.erase( std::ranges::unique( merged ).begin(), merged.end() );
    for ( const std::uint16_t classNumber : merged )
      {
      result.m_Classes.push_back( classNumber );
      std::array< float, 4 >&  alphas = result.m_Alphas.emplace_back();
      for ( int vertex = 0; vertex < 4; vertex++ )
        {
        alphas[ vertex ] = m_Alphas[ vertices[ vertex ] * m_NumberOfClasses + classNumber ];
        }
      }
    result.m_Offsets.push_back( static_cast< std::uint32_t >( result.m_Classes.size() ) );
    }
  return result;
}

} // end namespace kvl
