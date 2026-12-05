#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "itkAffineTransform.h"

namespace kvl
{

using Point = std::array< double, 3 >;
using Tetrahedron = std::array< std::uint32_t, 4 >;
using AffineTransform = itk::AffineTransform< double, 3 >;

// Positions, gradients and the other vectors with three values per node are stored as nodes x 3, row-major, which is
// what both the linear algebra of the optimizer and numpy work with. A copy of a node's values, rather than a view,
// tells the compiler that writes elsewhere can't change them.
inline Point NodeAt( std::span< const double > values, std::size_t node )
{
  return { values[ 3 * node ], values[ 3 * node + 1 ], values[ 3 * node + 2 ] };
}

// A tetrahedron in its reference position, which the deformation prior compares against: its volume, and the first
// three columns of Z = inv( [ p0 p1 p2 p3; 1 1 1 1 ] ), with a row for each vertex
struct ReferenceTetrahedron
{
  double  m_Volume;
  std::array< std::array< double, 3 >, 4 >  m_Z;
};

/**
 * The tetrahedra of a mesh as flat arrays, which is what the rasterization loops work on. Vertices are in ascending node
 * id order, as TetrahedronRasterizer requires, and tetrahedra are in Morton order so that consecutive ones touch nearby
 * memory in images and gradients.
 */
struct TetrahedronTable
{
  std::vector< Tetrahedron >  m_Vertices;

  // For each node, the vertices of tetrahedra it is, as tetrahedron * 4 + vertex
  std::vector< std::uint32_t >  m_NodeOffsets;
  std::vector< std::uint32_t >  m_NodeVertices;

  std::size_t Size() const
  {
    return m_Vertices.size();
  }
};

// For each tetrahedron of the table, the classes with a non-zero alpha in any of its vertices, with those alphas per
// vertex. Atlases are sparse: only a few of the classes are non-zero around any tetrahedron.
struct TetrahedronAlphas
{
  std::vector< std::uint32_t >  m_Offsets;
  std::vector< std::uint16_t >  m_Classes;
  std::vector< std::array< float, 4 > >  m_Alphas;
};

/**
 * A probabilistic atlas: a tetrahedral mesh with the prior probabilities of the classes ( alphas ) at its nodes, and a
 * prior on its deformation with stiffness K. That prior compares the tetrahedra with their reference position, which is
 * where the mesh was created, transformed or scaled. All per-node arrays are row-major.
 */
class AtlasMesh
{
public:
  // positions and canMove are nodes x 3, and alphas nodes x classes
  AtlasMesh( std::vector< double > positions, std::vector< Tetrahedron > tetrahedra, std::vector< float > alphas,
             std::size_t numberOfClasses, std::vector< std::uint8_t > canMove, double k );

  std::size_t GetNumberOfNodes() const
  {
    return m_Positions.size() / 3;
  }

  std::size_t GetNumberOfClasses() const
  {
    return m_NumberOfClasses;
  }

  std::span< double > GetPositions()
  {
    return m_Positions;
  }

  std::span< const double > GetPositions() const
  {
    return m_Positions;
  }

  std::span< const float > GetAlphas() const
  {
    return m_Alphas;
  }

  void SetAlphas( std::vector< float > alphas, std::size_t numberOfClasses );

  std::span< const std::uint8_t > GetCanMove() const
  {
    return m_CanMove;
  }

  // The tetrahedra as given, as opposed to the table
  std::span< const Tetrahedron > GetTetrahedra() const
  {
    return m_Tetrahedra;
  }

  // The table and the data per tetrahedron in its order are built on first use and again after changes, since meshes are
  // often changed several times before they're rasterized. That makes a first call unsafe in several threads at once.
  const TetrahedronTable& GetTable() const;
  std::span< const ReferenceTetrahedron > GetReferences() const;
  const TetrahedronAlphas& GetTetrahedronAlphas() const;

  double GetK() const
  {
    return m_K;
  }

  void SetK( double k )
  {
    m_K = k;
  }

  // Maps the positions, which become the reference position
  void Transform( const AffineTransform& transform );

  // Scales the positions and the reference position along each axis
  void Scale( const std::array< double, 3 >& factors );

  // The tetrahedra with a vertex in the mask. Their other vertices are part of the submesh too, but immobile since not all
  // of their tetrahedra are, and get added to the mask.
  AtlasMesh GetSubmesh( std::span< bool > mask ) const;

private:
  TetrahedronTable BuildTable() const;
  std::vector< ReferenceTetrahedron > ComputeReferences() const;
  TetrahedronAlphas ComputeTetrahedronAlphas() const;

  std::vector< double >  m_Positions;
  std::vector< double >  m_ReferencePositions;
  std::vector< Tetrahedron >  m_Tetrahedra;
  std::vector< float >  m_Alphas;
  std::size_t  m_NumberOfClasses = 0;
  std::vector< std::uint8_t >  m_CanMove;
  double  m_K = 0;

  mutable std::optional< TetrahedronTable >  m_Table;
  mutable std::optional< std::vector< ReferenceTetrahedron > >  m_References;
  mutable std::optional< TetrahedronAlphas >  m_TetrahedronAlphas;
};

} // end namespace kvl
