#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

// A Fortran ordered image of unsigned integers of word_size bytes, in memory of the caller
struct LabelImage {
  const void *data;
  std::size_t shape[3];
  double voxel_dims[3];
  std::size_t word_size;
};

// A size for each voxel, as the values themselves or, if there are few different ones, as indices into them
struct SizeField {
  const float *values;
  const std::uint8_t *indices8;
  const std::uint16_t *indices16;

  float operator[](std::size_t voxel) const {
    if (indices8) return values[indices8[voxel]];
    if (indices16) return values[indices16[voxel]];
    return values[voxel];
  }
};

struct MeshOptions {
  double relative_error_bound;
  bool do_perturb;
  bool do_exude;
  bool do_lloyd;
  bool with_triangles;
};

// Node numbers are 1-based and labels are those of the image. The triangles are the facets between different labels,
// once each, with the lower of the two labels, or the only one on the outside of the mesh.
struct TetMesh {
  std::vector<double> nodes;
  std::vector<std::int32_t> tetrahedra;
  std::vector<std::int32_t> tetrahedra_labels;
  std::vector<std::int32_t> triangles;
  std::vector<std::int32_t> triangle_labels;
};

TetMesh mesh_image(const LabelImage &labels, float facet_angle, float facet_size, float facet_distance,
                   float cell_radius_edge_ratio, float cell_size, const MeshOptions &options);

// The sizing fields are Fortran ordered images on the grid of the input image
TetMesh mesh_image_sizing_field(const LabelImage &labels, float facet_angle, const SizeField &facet_size,
                                const SizeField &facet_distance, float cell_radius_edge_ratio,
                                const SizeField &cell_size, const MeshOptions &options);

// For each intersection, the segment and triangle as consecutive entries of the first vector, and its position as
// three entries of the second
std::pair<std::vector<int>, std::vector<float>> segment_triangle_intersection(const float *vertices, int n_vertices,
                                                                              const int *tris, int n_faces,
                                                                              const float *segment_start,
                                                                              const float *segment_end, int n_segments);
