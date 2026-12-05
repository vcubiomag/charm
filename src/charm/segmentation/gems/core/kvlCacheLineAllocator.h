#pragma once

#include <cstddef>
#include <new>
#include <vector>

namespace kvl
{

constexpr std::size_t  cacheLineSize = 64;

// Allocates whole cache lines. Memory that threads keep writing in a parallel loop, such as scratch space and running sums,
// comes from it, since anything sharing a cache line with it, like data that other threads read, would be moved between
// cores on every write.
template< typename T >
struct CacheLineAllocator
{
  using value_type = T;

  CacheLineAllocator() = default;

  template< typename U >
  CacheLineAllocator( const CacheLineAllocator< U >& )
  {
  }

  T* allocate( std::size_t count )
  {
    const std::size_t  size = ( count * sizeof( T ) + cacheLineSize - 1 ) / cacheLineSize * cacheLineSize;
    return static_cast< T* >( ::operator new( size, std::align_val_t( cacheLineSize ) ) );
  }

  void deallocate( T* pointer, std::size_t )
  {
    ::operator delete( pointer, std::align_val_t( cacheLineSize ) );
  }

  friend bool operator==( const CacheLineAllocator&, const CacheLineAllocator& ) = default;
};

// Memory that threads keep writing in a parallel loop
template< typename T >
using ThreadBuffer = std::vector< T, CacheLineAllocator< T > >;

} // end namespace kvl
