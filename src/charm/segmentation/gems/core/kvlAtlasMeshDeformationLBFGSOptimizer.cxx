#include "kvlAtlasMeshDeformationLBFGSOptimizer.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

#include "kvlParallel.h"

namespace kvl
{

namespace
{

using Vector = ThreadBuffer< double >;

constexpr std::size_t  blockSize = 1 << 12;

double Dot( const Vector& a, const Vector& b )
{
  return std::inner_product( a.begin(), a.end(), b.begin(), 0.0 );
}

// The largest length of the 3-vector of a node
double MaximalDeformation( const Vector& deformation )
{
  double  maximalSquaredLength = 0.0;
  for ( std::size_t node = 0; node < deformation.size() / 3; node++ )
    {
    const auto  vector = NodeAt( deformation, node );
    maximalSquaredLength = std::max( maximalSquaredLength, vector[ 0 ] * vector[ 0 ] + vector[ 1 ] * vector[ 1 ] + vector[ 2 ] * vector[ 2 ] );
    }
  return std::sqrt( maximalSquaredLength );
}

// The inner products of vector with each of others, in one pass over the memory
std::vector< double > ComputeInnerProducts( const Vector& vector, const std::vector< const Vector* >& others )
{
  return ParallelSum( vector.size(), blockSize, others.size(),
    [ & ]( std::size_t first, std::size_t last, std::span< double > products )
      {
      for ( std::size_t i = 0; i < others.size(); i++ )
        {
        products[ i ] = std::inner_product( vector.begin() + first, vector.begin() + last, others[ i ]->begin() + first, 0.0 );
        }
      } );
}

// One evaluated point along the search direction
struct LineSearchPoint
{
  double  m_Alpha;
  double  m_Cost;
  double  m_DirectionalDerivative;
  Vector  m_Gradient;
};

} // end anonymous namespace

AtlasMeshDeformationLBFGSOptimizer
::AtlasMeshDeformationLBFGSOptimizer( std::shared_ptr< AtlasMesh > mesh,
                                      std::shared_ptr< AtlasMeshPositionCostAndGradientCalculator > calculator )
  : m_Mesh( std::move( mesh ) ), m_Calculator( std::move( calculator ) )
{
}

void
AtlasMeshDeformationLBFGSOptimizer
::SetMesh( std::shared_ptr< AtlasMesh > mesh )
{
  m_Mesh = std::move( mesh );
  m_Initialized = false;
}

void
AtlasMeshDeformationLBFGSOptimizer
::SetCalculator( std::shared_ptr< AtlasMeshPositionCostAndGradientCalculator > calculator )
{
  m_Calculator = std::move( calculator );
  m_Initialized = false;
  m_IterationNumber = 0;
}

double
AtlasMeshDeformationLBFGSOptimizer
::Evaluate( const Vector& position, Vector& gradient )
{
  gradient.resize( position.size() );
  return m_Calculator->Evaluate( *m_Mesh, position, gradient );
}

double
AtlasMeshDeformationLBFGSOptimizer
::Step()
{
  if ( m_IterationNumber >= m_MaximumNumberOfIterations )
    {
    return 0.0;
    }

  if ( !m_Initialized )
    {
    const auto  positions = m_Mesh->GetPositions();
    m_Position.assign( positions.begin(), positions.end() );
    m_Cost = this->Evaluate( m_Position, m_Gradient );
    m_Initialized = true;
    }

  const std::optional< double >  maximalDeformation = this->Iterate();
  if ( !maximalDeformation )
    {
    return 0.0;
    }
  std::ranges::copy( m_Position, m_Mesh->GetPositions().begin() );

  if ( *maximalDeformation <= m_MaximalDeformationStopCriterion && ( m_IterationNumber > 0 || *maximalDeformation == 0.0 ) )
    {
    return 0.0;
    }
  m_IterationNumber++;
  return *maximalDeformation;
}

std::optional< double >
AtlasMeshDeformationLBFGSOptimizer
::Iterate()
{
  // The search direction is -H * gradient, with H the L-BFGS approximation of the inverse Hessian built from
  // H_0 = gamma * I and the stored differences in position and gradient
  double  gamma = 0.0;
  if ( m_OldSearchDirection.empty() )
    {
    // With no history the direction is -gamma * gradient, and the line search starts at alpha = 1, so the first try
    // moves the farthest node by m_StartDistance
    gamma = m_StartDistance / MaximalDeformation( m_Gradient );
    }
  else
    {
    // s = x - xOld = alphaUsed * pOld, scaled in place since the old search direction isn't needed anymore
    Vector  s = std::move( m_OldSearchDirection );
    for ( double& value : s )
      {
      value *= m_AlphaUsedLastTime;
      }
    Vector  y( m_Gradient.size() );
    std::ranges::transform( m_Gradient, m_OldGradient, y.begin(), std::minus<>() );

    const double  inverseRho = Dot( s, y );
    if ( inverseRho > 1e-10 )
      {
      m_Ss.insert( m_Ss.begin(), std::move( s ) );
      m_Ys.insert( m_Ys.begin(), std::move( y ) );
      if ( m_Ss.size() > m_MaximumMemoryLength )
        {
        m_Ss.pop_back();
        m_Ys.pop_back();
        }

      // Only the inner products with the new entries need computing
      const std::size_t  memoryLength = m_Ss.size();
      std::vector< const Vector* >  allYs;
      std::vector< const Vector* >  allSs;
      for ( std::size_t i = 0; i < memoryLength; i++ )
        {
        allYs.push_back( &m_Ys[ i ] );
        allSs.push_back( &m_Ss[ i ] );
        }
      const std::vector< double >  newYProducts = ComputeInnerProducts( m_Ys.front(), allYs );
      const std::vector< double >  newSProducts = ComputeInnerProducts( m_Ss.front(), allYs );
      const std::vector< double >  newYWithSs = ComputeInnerProducts( m_Ys.front(), allSs );

      const auto  grow =
        [ & ]( std::vector< std::vector< double > >& matrix, const std::vector< double >& newRow, const std::vector< double >& newColumn )
          {
          std::vector< std::vector< double > >  grown( memoryLength, std::vector< double >( memoryLength ) );
          for ( std::size_t i = 0; i < memoryLength; i++ )
            {
            grown[ 0 ][ i ] = newRow[ i ];
            grown[ i ][ 0 ] = newColumn[ i ];
            }
          for ( std::size_t i = 1; i < memoryLength; i++ )
            {
            for ( std::size_t j = 1; j < memoryLength; j++ )
              {
              grown[ i ][ j ] = matrix[ i - 1 ][ j - 1 ];
              }
            }
          matrix = std::move( grown );
          };
      grow( m_SYs, newSProducts, newYWithSs );
      grow( m_YYs, newYProducts, newYProducts );

      // gamma = ( s' * y ) / ( y' * y );
      gamma = inverseRho / newYProducts[ 0 ];
      }
    }

  Vector  searchDirection = this->ComputeSearchDirection( gamma );

  // BFGS requires a start of 1.0 for its proof of convergence properties
  constexpr double  startAlpha = 1.0;
  constexpr double  c1 = 1e-4;
  constexpr double  c2 = 0.9;
  m_OldGradient = m_Gradient;
  const std::optional< double >  alphaUsed = this->LineSearch( searchDirection, startAlpha, c1, c2 );
  m_OldSearchDirection = std::move( searchDirection );
  if ( !alphaUsed )
    {
    return std::nullopt;
    }
  m_AlphaUsedLastTime = *alphaUsed;
  return *alphaUsed * MaximalDeformation( m_OldSearchDirection );
}

AtlasMeshDeformationLBFGSOptimizer::Vector
AtlasMeshDeformationLBFGSOptimizer
::ComputeSearchDirection( double gamma ) const
{
  // The classic two-loop recursion does
  //
  //    q = gradient
  //    for i = 0 ... m-1:      alpha_i = ( s_i' * q ) / ( s_i' * y_i );   q = q - alpha_i * y_i
  //    r = gamma * q
  //    for i = m-1 ... 0:      beta_i = ( y_i' * r ) / ( s_i' * y_i );    r = r + s_i * ( alpha_i - beta_i )
  //
  // That is 4m operations over the whole deformation, each too small to run in parallel on its own, whereas this is by
  // far the largest serial part of the optimization. But every inner product in there expands into inner products of the
  // gradient with s_i and y_i, which are one pass over the memory, and inner products between the s_i and y_i, which don't
  // change from one iteration to the next. All the rest is arithmetic on these numbers, with r in the end a linear
  // combination of the gradient and the s_i and y_i: another single pass.
  const std::size_t  memoryLength = m_Ss.size();
  std::vector< const Vector* >  history;
  for ( const Vector& s : m_Ss )
    {
    history.push_back( &s );
    }
  for ( const Vector& y : m_Ys )
    {
    history.push_back( &y );
    }
  const std::vector< double >  gradientProducts = ComputeInnerProducts( m_Gradient, history );

  std::vector< double >  alphas( memoryLength );
  for ( std::size_t i = 0; i < memoryLength; i++ )
    {
    double  sTimesQ = gradientProducts[ i ];
    for ( std::size_t j = 0; j < i; j++ )
      {
      sTimesQ -= alphas[ j ] * m_SYs[ i ][ j ];
      }
    alphas[ i ] = sTimesQ / m_SYs[ i ][ i ];
    }

  // The final coefficients of y_i in r, and of s_i
  std::vector< double >  yCoefficients( memoryLength );
  std::vector< double >  sCoefficients( memoryLength );
  for ( std::size_t i = 0; i < memoryLength; i++ )
    {
    yCoefficients[ i ] = -gamma * alphas[ i ];
    }
  for ( std::size_t i = memoryLength; i-- > 0; )
    {
    double  yTimesR = gamma * gradientProducts[ memoryLength + i ];
    for ( std::size_t j = 0; j < memoryLength; j++ )
      {
      yTimesR += yCoefficients[ j ] * m_YYs[ i ][ j ];
      }
    for ( std::size_t j = i + 1; j < memoryLength; j++ )
      {
      yTimesR += sCoefficients[ j ] * m_SYs[ j ][ i ];
      }
    sCoefficients[ i ] = alphas[ i ] - yTimesR / m_SYs[ i ][ i ];
    }

  // Direction is -r
  Vector  direction( m_Gradient.size() );
  ParallelForBlocks( direction.size(), blockSize,
    [ & ]( std::size_t first, std::size_t last )
      {
      for ( std::size_t k = first; k < last; k++ )
        {
        direction[ k ] = -gamma * m_Gradient[ k ];
        }
      for ( std::size_t i = 0; i < memoryLength; i++ )
        {
        const Vector&  s = m_Ss[ i ];
        const Vector&  y = m_Ys[ i ];
        const double  sCoefficient = -sCoefficients[ i ];
        const double  yCoefficient = -yCoefficients[ i ];
        for ( std::size_t k = first; k < last; k++ )
          {
          direction[ k ] += sCoefficient * s[ k ] + yCoefficient * y[ k ];
          }
        }
      } );
  return direction;
}

std::optional< double >
AtlasMeshDeformationLBFGSOptimizer
::LineSearch( const Vector& direction, double startAlpha, double c1, double c2 )
{
  const double  initialDirectionalDerivative = Dot( m_Gradient, direction );
  if ( initialDirectionalDerivative >= 0 )
    {
    return std::nullopt;
    }

  Vector  position( m_Position.size() );
  const auto  evaluate =
    [ & ]( double alpha )
      {
      for ( std::size_t i = 0; i < position.size(); i++ )
        {
        position[ i ] = m_Position[ i ] + alpha * direction[ i ];
        }
      LineSearchPoint  point{ alpha, 0.0, 0.0, {} };
      point.m_Cost = this->Evaluate( position, point.m_Gradient );
      point.m_DirectionalDerivative = Dot( point.m_Gradient, direction );
      return point;
      };

  const double  startCost = m_Cost;
  const auto  finish =
    [ & ]( LineSearchPoint& point )
      {
      for ( std::size_t i = 0; i < m_Position.size(); i++ )
        {
        m_Position[ i ] += point.m_Alpha * direction[ i ];
        }
      m_Cost = point.m_Cost;
      m_Gradient = std::move( point.m_Gradient );
      return point.m_Alpha;
      };

  const auto  isSufficientlyFlat =
    [ & ]( const LineSearchPoint& point )
      {
      return std::abs( point.m_DirectionalDerivative ) <= -c2 * initialDirectionalDerivative;
      };

  const double  maximalDeformationOfSearchDirection = MaximalDeformation( direction );
  const double  alphaMax = m_LineSearchMaximalDeformationLimit / maximalDeformationOfSearchDirection;
  double  alpha = std::min( startAlpha, alphaMax );

  LineSearchPoint  previous{ 0.0, startCost, initialDirectionalDerivative, m_Gradient };
  LineSearchPoint  low{};
  LineSearchPoint  high{};
  bool  bracketed = false;
  constexpr int  maximumOfBracketingIterations = 10;
  for ( int bracketingIterationNumber = 0; bracketingIterationNumber < maximumOfBracketingIterations; bracketingIterationNumber++ )
    {
    LineSearchPoint  current = evaluate( alpha );

    // A point that is too costly or has a positive slope brackets a minimum, so zooming can start. A point that meets
    // both Wolfe conditions is accepted right away. Any other point means the minimum may lie farther out.
    if ( current.m_Cost > startCost + c1 * alpha * initialDirectionalDerivative ||
         ( current.m_Cost >= previous.m_Cost && bracketingIterationNumber > 0 ) )
      {
      low = std::move( previous );
      high = std::move( current );
      bracketed = true;
      break;
      }

    if ( isSufficientlyFlat( current ) )
      {
      return finish( current );
      }

    if ( current.m_DirectionalDerivative > 0 )
      {
      low = std::move( current );
      high = std::move( previous );
      bracketed = true;
      break;
      }

    if ( alpha >= alphaMax )
      {
      previous = std::move( current );
      break;
      }

    // Expand to the minimum of a fitted cubic if it has one, but by enough to reach alphaMax within
    // maximumOfBracketingIterations, and never beyond alphaMax
    const double  allowableRangeMin = std::exp( std::log( alpha ) + ( std::log( alphaMax ) - std::log( alpha ) ) /
                                                ( maximumOfBracketingIterations - bracketingIterationNumber ) );
    const double  d1 = previous.m_DirectionalDerivative + current.m_DirectionalDerivative -
                       3 * ( previous.m_Cost - current.m_Cost ) / ( previous.m_Alpha - alpha );
    const double  d2Square = d1 * d1 - previous.m_DirectionalDerivative * current.m_DirectionalDerivative;
    double  newAlpha = allowableRangeMin;
    if ( d2Square > 0 )
      {
      const double  d2 = std::sqrt( d2Square );
      newAlpha = alpha - ( alpha - previous.m_Alpha ) * ( current.m_DirectionalDerivative + d2 - d1 ) /
                         ( current.m_DirectionalDerivative - previous.m_DirectionalDerivative + 2 * d2 );
      newAlpha = std::min( std::max( newAlpha, allowableRangeMin ), alphaMax );
      }

    previous = std::move( current );
    alpha = newAlpha;
    }

  if ( !bracketed )
    {
    // No point was bad enough to bracket a minimum or good enough to accept, so take the last one
    return finish( previous );
    }

  while ( true )
    {
    // Use the minimum of the fitted cubic if it has one, otherwise bisect
    const LineSearchPoint&  left = ( high.m_Alpha > low.m_Alpha ) ? low : high;
    const LineSearchPoint&  right = ( high.m_Alpha > low.m_Alpha ) ? high : low;

    const double  d1 = left.m_DirectionalDerivative + right.m_DirectionalDerivative -
                       3 * ( left.m_Cost - right.m_Cost ) / ( left.m_Alpha - right.m_Alpha );
    const double  d2Square = d1 * d1 - left.m_DirectionalDerivative * right.m_DirectionalDerivative;
    if ( d2Square < 0 || high.m_Cost == std::numeric_limits< double >::max() )
      {
      alpha = ( left.m_Alpha + right.m_Alpha ) / 2;
      }
    else
      {
      const double  d2 = std::sqrt( d2Square );
      alpha = right.m_Alpha - ( right.m_Alpha - left.m_Alpha ) * ( right.m_DirectionalDerivative + d2 - d1 ) /
                              ( right.m_DirectionalDerivative - left.m_DirectionalDerivative + 2 * d2 );
      }

    // Staying away from the ends shrinks the interval by at least 10% per iteration
    const double  margin = 0.1 * ( right.m_Alpha - left.m_Alpha );
    alpha = std::min( std::max( alpha, left.m_Alpha + margin ), right.m_Alpha - margin );

    LineSearchPoint  current = evaluate( alpha );

    if ( current.m_Cost > startCost + c1 * alpha * initialDirectionalDerivative || current.m_Cost >= low.m_Cost )
      {
      high = std::move( current );
      }
    else
      {
      if ( isSufficientlyFlat( current ) )
        {
        return finish( current );
        }

      if ( current.m_DirectionalDerivative * ( high.m_Alpha - low.m_Alpha ) >= 0 )
        {
        high = std::move( low );
        }
      low = std::move( current );
      }

    if ( std::abs( high.m_Alpha - low.m_Alpha ) * maximalDeformationOfSearchDirection < m_LineSearchMaximalDeformationIntervalStopCriterion )
      {
      return finish( low );
      }
    }
}

} // end namespace kvl
