#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>

#include <CGAL/AABB_tree.h>
#include <CGAL/AABB_traits_3.h>
#include <CGAL/AABB_triangle_primitive_3.h>

#include <iterator>
#include <variant>
#include <vector>

#include "cgal.h"

namespace {

using K = CGAL::Exact_predicates_inexact_constructions_kernel;
using Point = K::Point_3;
using Segment = K::Segment_3;
using Triangle = K::Triangle_3;
using Triangles = std::vector<Triangle>;
using Primitive = CGAL::AABB_triangle_primitive_3<K, Triangles::const_iterator>;
using Traits = CGAL::AABB_traits_3<K, Primitive>;
using Tree = CGAL::AABB_tree<Traits>;
using Segment_intersection = Tree::Intersection_and_primitive_id<Segment>::Type;

} // namespace

std::pair<std::vector<int>, std::vector<float>> segment_triangle_intersection(
        const float* vertices, int, const int* tris, int n_faces,
        const float* segment_start, const float* segment_end, int n_segments)
{
  const auto point = [](const float* p) { return Point(p[0], p[1], p[2]); };

  // A Surface_mesh would refuse non-manifold and degenerate faces, and number the faces after them differently
  Triangles triangles;
  std::vector<int> face_of_triangle;
  triangles.reserve(n_faces);
  face_of_triangle.reserve(n_faces);
  for (int i = 0; i < n_faces; ++i) {
    const Triangle triangle(point(vertices + 3 * tris[3 * i]), point(vertices + 3 * tris[3 * i + 1]),
                            point(vertices + 3 * tris[3 * i + 2]));
    if (triangle.is_degenerate()) continue;
    triangles.push_back(triangle);
    face_of_triangle.push_back(i);
  }
  const Tree tree(triangles.cbegin(), triangles.cend());

  std::pair<std::vector<int>, std::vector<float>> result;
  auto& [indices, positions] = result;
  std::vector<Segment_intersection> intersections;
  for (int i = 0; i < n_segments; ++i) {
    const Segment segment(point(segment_start + 3 * i), point(segment_end + 3 * i));
    intersections.clear();
    tree.all_intersections(segment, std::back_inserter(intersections));
    for (const auto& [object, id] : intersections) {
      const Point* p = std::get_if<Point>(&object);
      const Point& position = p ? *p : std::get<Segment>(object).source();
      indices.push_back(i);
      indices.push_back(face_of_triangle[id - triangles.cbegin()]);
      positions.insert(positions.end(), {float(position.x()), float(position.y()), float(position.z())});
    }
  }
  return result;
}
