#include "kvlAtlasMeshPositionCostAndGradientCalculator.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "kvlParallel.h"
#include "vnl/vnl_inverse.h"

namespace kvl
{

namespace
{

// Adds Ashburner's prior cost for the deformation of a tetrahedron from its reference position, with stiffness k, and its
// derivatives in each of the vertices. Returns false if the tetrahedron has folded.
bool AddPriorContribution( const std::array< Point, 4 >& vertices, const ReferenceTetrahedron& reference, double k, double& cost,
                           double gradient[ 4 ][ 3 ] )
{
  // J = Y * Z, with Y = [ p0 p1 p2 p3; 1 1 1 1 ]
  double  m[ 3 ][ 3 ];
  for ( int row = 0; row < 3; row++ )
    {
    for ( int column = 0; column < 3; column++ )
      {
      m[ row ][ column ] = 0.0;
      for ( int vertex = 0; vertex < 4; vertex++ )
        {
        m[ row ][ column ] += reference.m_Z[ vertex ][ column ] * vertices[ vertex ][ row ];
        }
      }
    }

  // K = inv( J ) * det( J ), whose elements are also the derivatives of det( J ) with respect to J
  const double  k11 = m[1][1]*m[2][2] - m[1][2]*m[2][1];
  const double  k12 = m[0][2]*m[2][1] - m[0][1]*m[2][2];
  const double  k13 = m[0][1]*m[1][2] - m[1][1]*m[0][2];
  const double  k21 = m[1][2]*m[2][0] - m[1][0]*m[2][2];
  const double  k22 = m[0][0]*m[2][2] - m[0][2]*m[2][0];
  const double  k23 = m[0][2]*m[1][0] - m[0][0]*m[1][2];
  const double  k31 = m[1][0]*m[2][1] - m[2][0]*m[1][1];
  const double  k32 = m[0][1]*m[2][0] - m[0][0]*m[2][1];
  const double  k33 = m[0][0]*m[1][1] - m[0][1]*m[1][0];

  const double  detJ = m[0][0] * k11 + m[0][1] * k21 + m[0][2] * k31;
  if ( detJ <= 0 )
    {
    return false;
    }

  // The affine registration runs with zero stiffness, where all it needs from the prior is the check above
  const double  referenceVolumeTimesK = k * reference.m_Volume;
  if ( referenceVolumeTimesK == 0 )
    {
    return true;
    }

  // Trace of J' * J, which is the sum of the squared singular values of J
  double  sumOfSquaresOfSingularValuesOfJ = 0.0;
  for ( int row = 0; row < 3; row++ )
    {
    for ( int column = 0; column < 3; column++ )
      {
      sumOfSquaresOfSingularValuesOfJ += m[ row ][ column ] * m[ row ][ column ];
      }
    }

  // Trace of inv( J )' * inv( J ), which is the sum of the squared reciprocals of the singular values of J
  const double  traceOfKTransposeTimesK = k11*k11 + k12*k12 + k13*k13 + k21*k21 + k22*k22 + k23*k23 + k31*k31 + k32*k32 + k33*k33;
  const double  sumOfSquaresOfReciprocalsOfSingularValuesOfJ = traceOfKTransposeTimesK / ( detJ * detJ );

  const double  shape = sumOfSquaresOfSingularValuesOfJ + sumOfSquaresOfReciprocalsOfSingularValuesOfJ - 6;
  cost += referenceVolumeTimesK * ( 1 + detJ ) * shape;

  const double  tmp1 = referenceVolumeTimesK * shape;
  const double  tmp2 = 2 * referenceVolumeTimesK * ( 1 + detJ );
  const double  tmp3 = detJ * detJ * detJ;

  const double  ddetJ[ 3 ][ 3 ] = { { k11, k21, k31 }, { k12, k22, k32 }, { k13, k23, k33 } };
  const double  dtrace[ 3 ][ 3 ] =
    { {  k22*m[2][2] - k23*m[1][2] - k32*m[2][1] + k33*m[1][1],
        -k12*m[2][2] + k13*m[1][2] + k32*m[2][0] - k33*m[1][0],
         k12*m[2][1] - k13*m[1][1] - k22*m[2][0] + k23*m[1][0] },
      { -k21*m[2][2] + k23*m[0][2] + k31*m[2][1] - k33*m[0][1],
         k11*m[2][2] - k13*m[0][2] - k31*m[2][0] + k33*m[0][0],
        -k11*m[2][1] + k13*m[0][1] + k21*m[2][0] - k23*m[0][0] },
      {  k21*m[1][2] - k22*m[0][2] - k31*m[1][1] + k32*m[0][1],
        -k11*m[1][2] + k12*m[0][2] + k31*m[1][0] - k32*m[0][0],
         k11*m[1][1] - k12*m[0][1] - k21*m[1][0] + k22*m[0][0] } };

  for ( int row = 0; row < 3; row++ )
    {
    double  dcost[ 3 ];
    for ( int column = 0; column < 3; column++ )
      {
      dcost[ column ] = tmp1 * ddetJ[ row ][ column ]
                        + tmp2 * ( m[ row ][ column ] + ( dtrace[ row ][ column ] * detJ - traceOfKTransposeTimesK * ddetJ[ row ][ column ] ) / tmp3 );
      }
    for ( int vertex = 0; vertex < 4; vertex++ )
      {
      for ( int column = 0; column < 3; column++ )
        {
        gradient[ vertex ][ row ] += dcost[ column ] * reference.m_Z[ vertex ][ column ];
        }
      }
    }

  return true;
}

} // end anonymous namespace

AtlasMeshPositionCostAndGradientCalculator
::AtlasMeshPositionCostAndGradientCalculator( BoundaryCondition boundaryCondition )
  : m_BoundaryCondition( boundaryCondition )
{
  this->SetMeshToImageTransform( *AffineTransform::New() );
}

void
AtlasMeshPositionCostAndGradientCalculator
::SetMeshToImageTransform( const AffineTransform& meshToImageTransform )
{
  // Sliding boundary conditions project the gradient of a node onto the image axes it can move along. The 8 combinations
  // of axes are indexed by canMoveX * 4 + canMoveY * 2 + canMoveZ. The projection is C * inv( C' * C ) * C', with C the
  // columns of the transform's 3x3 matrix for the axes that can move.
  const auto&  matrix = meshToImageTransform.GetMatrix();
  m_SlidingBoundaryCorrectionMatrices[ 0 ].fill( 0.0 );
  m_SlidingBoundaryCorrectionMatrices[ 7 ].set_identity();
  for ( int index = 1; index < 7; index++ )
    {
    vnl_matrix< double >  C( 3, ( index & 1 ) + ( ( index >> 1 ) & 1 ) + ( ( index >> 2 ) & 1 ) );
    int  column = 0;
    for ( int axis = 0; axis < 3; axis++ )
      {
      if ( index & ( 4 >> axis ) )
        {
        for ( int row = 0; row < 3; row++ )
          {
          C( row, column ) = matrix( row, axis );
          }
        column++;
        }
      }
    m_SlidingBoundaryCorrectionMatrices[ index ] = C * vnl_inverse( C.transpose() * C ) * C.transpose();
    }
}

double
AtlasMeshPositionCostAndGradientCalculator
::Evaluate( const AtlasMesh& mesh, std::span< const double > positions, std::span< double > gradient )
{
  const std::size_t  numberOfNodes = mesh.GetNumberOfNodes();
  if ( positions.size() != 3 * numberOfNodes || gradient.size() != 3 * numberOfNodes )
    {
    throw std::invalid_argument( "positions and gradient must have 3 values per node of the mesh" );
    }

  const TetrahedronTable&  table = mesh.GetTable();
  const auto  references = mesh.GetReferences();
  const TetrahedronAlphas&  alphas = mesh.GetTetrahedronAlphas();
  std::atomic< bool >  folded{ false };
  m_Gradients.resize( table.Size() );
  double  cost = ParallelSum( table.Size(), 64, 1,
    [ & ]( std::size_t first, std::size_t last, std::span< double > blockCost )
      {
      for ( std::size_t t = first; t < last && !folded.load( std::memory_order_relaxed ); t++ )
        {
        const Tetrahedron&  ids = table.m_Vertices[ t ];
        const Vertices  vertices{ NodeAt( positions, ids[ 0 ] ), NodeAt( positions, ids[ 1 ] ),
                                  NodeAt( positions, ids[ 2 ] ), NodeAt( positions, ids[ 3 ] ) };
        TetrahedronContribution  contribution{};
        if ( !AddPriorContribution( vertices, references[ t ], mesh.GetK(), contribution.m_Cost, contribution.m_Gradient.m_Values ) )
          {
          folded.store( true, std::memory_order_relaxed );
          return;
          }
        this->AddDataContribution( alphas, t, vertices, contribution );
        blockCost[ 0 ] += contribution.m_Cost;
        m_Gradients[ t ] = contribution.m_Gradient;
        }
      } ).front();
  if ( folded || !std::isfinite( cost ) )
    {
    std::ranges::fill( gradient, 0.0 );
    return std::numeric_limits< double >::max();
    }

  // The sum per node has a fixed order, whichever thread computes it
  ParallelForBlocks( numberOfNodes, 1 << 10,
    [ & ]( std::size_t first, std::size_t last )
      {
      for ( std::size_t node = first; node < last; node++ )
        {
        double  nodeGradient[ 3 ] = {};
        for ( std::uint32_t entry = table.m_NodeOffsets[ node ]; entry < table.m_NodeOffsets[ node + 1 ]; entry++ )
          {
          const std::uint32_t  tetrahedronAndVertex = table.m_NodeVertices[ entry ];
          const double*  contribution = m_Gradients[ tetrahedronAndVertex / 4 ].m_Values[ tetrahedronAndVertex % 4 ];
          for ( int axis = 0; axis < 3; axis++ )
            {
            nodeGradient[ axis ] += contribution[ axis ];
            }
          }
        std::ranges::copy( nodeGradient, gradient.begin() + 3 * node );
        }
      } );

  cost += this->AddNodeTerms( positions, gradient );

  if ( m_BoundaryCondition == BoundaryCondition::Sliding )
    {
    this->ImposeSlidingBoundaryConditions( mesh, gradient );
    }
  else
    {
    this->ImposeAffineBoundaryConditions( positions, gradient );
    }
  return cost;
}

void
AtlasMeshPositionCostAndGradientCalculator
::ImposeSlidingBoundaryConditions( const AtlasMesh& mesh, std::span< double > gradient ) const
{
  const auto  canMove = mesh.GetCanMove();
  for ( std::size_t node = 0; node < mesh.GetNumberOfNodes(); node++ )
    {
    const int  index = ( canMove[ 3 * node ] ? 4 : 0 ) + ( canMove[ 3 * node + 1 ] ? 2 : 0 ) + ( canMove[ 3 * node + 2 ] ? 1 : 0 );

    // Index 7 is the identity matrix, and also the vast majority of nodes
    if ( index < 7 )
      {
      const auto&  correction = m_SlidingBoundaryCorrectionMatrices[ index ];
      double* const  nodeGradient = gradient.data() + 3 * node;
      const double  original[ 3 ] = { nodeGradient[ 0 ], nodeGradient[ 1 ], nodeGradient[ 2 ] };
      for ( int row = 0; row < 3; row++ )
        {
        nodeGradient[ row ] = correction( row, 0 ) * original[ 0 ] + correction( row, 1 ) * original[ 1 ] + correction( row, 2 ) * original[ 2 ];
        }
      }
    }
}

void
AtlasMeshPositionCostAndGradientCalculator
::ImposeAffineBoundaryConditions( std::span< const double > positions, std::span< double > gradient )
{
  // Project the gradient onto the affine deformations of the mesh. With X the ( nodes x 4 ) matrix with rows
  // ( 1 x1 x2 x3 ) and G the ( nodes x 3 ) gradient, that is X * inv( X' * X ) * X' * G. The positions are those of
  // the first call, which assumes that the mesh is still undeformed then. Gram-Schmidt turns X into an orthonormal
  // basis Z of the same subspace, so the projection is Z * Z' * G with no matrix to invert.
  const std::size_t  numberOfNodes = positions.size() / 3;
  if ( m_AffineBasis.empty() )
    {
    m_AffineBasis.set_size( numberOfNodes, 4 );
    for ( std::size_t node = 0; node < numberOfNodes; node++ )
      {
      m_AffineBasis( node, 0 ) = 1.0;
      for ( int axis = 0; axis < 3; axis++ )
        {
        m_AffineBasis( node, axis + 1 ) = positions[ 3 * node + axis ];
        }
      }

    m_AffineBasis.set_column( 0, m_AffineBasis.get_column( 0 ).normalize() );
    for ( unsigned int columnNumber = 1; columnNumber < 4; columnNumber++ )
      {
      vnl_vector< double >  column = m_AffineBasis.get_column( columnNumber );
      for ( unsigned int previousColumnNumber = 0; previousColumnNumber < columnNumber; previousColumnNumber++ )
        {
        const vnl_vector< double >  previous = m_AffineBasis.get_column( previousColumnNumber );
        column -= inner_product( column, previous ) * previous;
        }
      m_AffineBasis.set_column( columnNumber, column.normalize() );
      }
    }

  double  projection[ 4 ][ 3 ] = {};
  for ( std::size_t node = 0; node < numberOfNodes; node++ )
    {
    for ( int column = 0; column < 4; column++ )
      {
      for ( int axis = 0; axis < 3; axis++ )
        {
        projection[ column ][ axis ] += m_AffineBasis( node, column ) * gradient[ 3 * node + axis ];
        }
      }
    }
  for ( std::size_t node = 0; node < numberOfNodes; node++ )
    {
    const double*  basis = m_AffineBasis[ node ];
    for ( int axis = 0; axis < 3; axis++ )
      {
      gradient[ 3 * node + axis ] = basis[ 0 ] * projection[ 0 ][ axis ] + basis[ 1 ] * projection[ 1 ][ axis ]
                                    + basis[ 2 ] * projection[ 2 ][ axis ] + basis[ 3 ] * projection[ 3 ][ axis ];
      }
    }
}

} // end namespace kvl
