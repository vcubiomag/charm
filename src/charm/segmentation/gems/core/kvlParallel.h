#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <span>
#include <vector>

#include "itkMultiThreaderBase.h"
#include "kvlCacheLineAllocator.h"

namespace kvl
{

// Calls body( index ) for every index in [ 0, count ), with the workers pulling indices from a shared counter, on as many
// threads as ITK is configured to use. ITK itself splits a range statically over its work units, which leaves every core
// waiting for the slowest one on hybrid CPUs. Its default of four work units per thread would balance that too, but
// queues them through a mutex for every dispatch, and the optimizers dispatch thousands of times per second.
template< typename TBody >
void ParallelFor( std::size_t count, TBody&& body )
{
  const std::size_t  numberOfWorkers = std::min< std::size_t >( itk::MultiThreaderBase::GetGlobalDefaultNumberOfThreads(), count );
  if ( numberOfWorkers <= 1 )
    {
    for ( std::size_t index = 0; index < count; ++index )
      {
      body( index );
      }
    return;
    }

  // Every worker writes the counter, so it gets a cache line of its own. Anything else in its line, like the state of the
  // caller's loop on the same stack, would be reloaded from another core after every index.
  struct alignas( cacheLineSize ) Counter
  {
    std::atomic< std::size_t >  m_Next{ 0 };
  };
  Counter  counter;

  const auto  threader = itk::MultiThreaderBase::New();
  threader->SetNumberOfWorkUnits( static_cast< itk::ThreadIdType >( numberOfWorkers ) );
  threader->ParallelizeArray(
    0, numberOfWorkers,
    [ & ]( itk::SizeValueType )
      {
      for ( std::size_t index = counter.m_Next.fetch_add( 1, std::memory_order_relaxed ); index < count;
            index = counter.m_Next.fetch_add( 1, std::memory_order_relaxed ) )
        {
        body( index );
        }
      },
    nullptr );
}

// Splits [ 0, count ) into blocks of at most blockSize and calls body( first, last ) for each in parallel
template< typename TBody >
void ParallelForBlocks( std::size_t count, std::size_t blockSize, TBody&& body )
{
  ParallelFor( ( count + blockSize - 1 ) / blockSize,
               [ & ]( std::size_t block )
                 {
                 body( block * blockSize, std::min( count, ( block + 1 ) * blockSize ) );
                 } );
}

// Sums what body( first, last, sums ) adds to numberOfValues zeros for each block of [ 0, count ). The blocks are summed
// in order, so that the rounding of the result doesn't depend on the number of threads.
template< typename TBody >
std::vector< double > ParallelSum( std::size_t count, std::size_t blockSize, std::size_t numberOfValues, TBody&& body )
{
  // Each block's sums start on a cache line of their own, since threads write them throughout their blocks
  constexpr std::size_t  valuesPerLine = cacheLineSize / sizeof( double );
  const std::size_t  numberOfBlocks = ( count + blockSize - 1 ) / blockSize;
  const std::size_t  stride = ( numberOfValues + valuesPerLine - 1 ) / valuesPerLine * valuesPerLine;
  ThreadBuffer< double >  blockSums( numberOfBlocks * stride, 0.0 );
  ParallelFor( numberOfBlocks,
               [ & ]( std::size_t block )
                 {
                 body( block * blockSize, std::min( count, ( block + 1 ) * blockSize ),
                       std::span< double >( blockSums ).subspan( block * stride, numberOfValues ) );
                 } );

  std::vector< double >  sums( numberOfValues, 0.0 );
  for ( std::size_t block = 0; block < numberOfBlocks; block++ )
    {
    for ( std::size_t value = 0; value < numberOfValues; value++ )
      {
      sums[ value ] += blockSums[ block * stride + value ];
      }
    }
  return sums;
}

} // end namespace kvl
