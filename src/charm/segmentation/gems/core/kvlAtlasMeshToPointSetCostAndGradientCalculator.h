#pragma once

#include <span>
#include <vector>

#include "kvlAtlasMeshPositionCostAndGradientCalculator.h"

namespace kvl
{

// Half the squared distance of each node to its target position, along each axis on which the target isn't zero, which
// marks it as missing
class AtlasMeshToPointSetCostAndGradientCalculator: public AtlasMeshPositionCostAndGradientCalculator
{
public:
  // targets is nodes x 3
  AtlasMeshToPointSetCostAndGradientCalculator( BoundaryCondition boundaryCondition, std::vector< double > targets )
    : AtlasMeshPositionCostAndGradientCalculator( boundaryCondition ), m_Targets( std::move( targets ) )
  {
  }

protected:
  double AddNodeTerms( std::span< const double > positions, std::span< double > gradient ) const override;

private:
  std::vector< double >  m_Targets;
};

} // end namespace kvl
