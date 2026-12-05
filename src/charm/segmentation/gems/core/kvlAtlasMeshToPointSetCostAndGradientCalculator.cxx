#include "kvlAtlasMeshToPointSetCostAndGradientCalculator.h"

#include <stdexcept>

namespace kvl
{

double
AtlasMeshToPointSetCostAndGradientCalculator
::AddNodeTerms( std::span< const double > positions, std::span< double > gradient ) const
{
  if ( m_Targets.size() != positions.size() )
    {
    throw std::invalid_argument( "there must be a target point for each node of the mesh" );
    }

  double  cost = 0.0;
  for ( std::size_t index = 0; index < m_Targets.size(); index++ )
    {
    if ( m_Targets[ index ] != 0 )
      {
      const double  distance = positions[ index ] - m_Targets[ index ];
      cost += 0.5 * distance * distance;
      gradient[ index ] += distance;
      }
    }
  return cost;
}

} // end namespace kvl
