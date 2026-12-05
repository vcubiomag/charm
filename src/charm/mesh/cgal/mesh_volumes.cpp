#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Mesh_triangulation_3.h>
#include <CGAL/Mesh_complex_3_in_triangulation_3.h>
#include <CGAL/Mesh_criteria_3.h>
#include <CGAL/Labeled_mesh_domain_3.h>
#include <CGAL/make_mesh_3.h>
#include <CGAL/Image_3.h>

#include <CGAL/Random.h>
#include "tbb/parallel_sort.h"
#include "tbb/task_arena.h"
#include "tbb/task_group.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <thread>
#include <utility>
#include <vector>

#include "cgal.h"

namespace {

using K = CGAL::Exact_predicates_inexact_constructions_kernel;
using FT = K::FT;
using Point = K::Point_3;
using Domain = CGAL::Labeled_mesh_domain_3<K>;

namespace params = CGAL::parameters;

// CGAL reads the labels in place rather than from a file, which would keep a copy of the image through the meshing
CGAL::Image_3 wrap_image(const LabelImage &labels) {
  CGAL::_image *im = CGAL::_initImage();
  im->xdim = labels.shape[0];
  im->ydim = labels.shape[1];
  im->zdim = labels.shape[2];
  im->vx = labels.voxel_dims[0];
  im->vy = labels.voxel_dims[1];
  im->vz = labels.voxel_dims[2];
  im->wdim = labels.word_size;
  im->wordKind = CGAL::WK_FIXED;
  im->sign = CGAL::SGN_UNSIGNED;
  im->data = const_cast<void *>(labels.data);
  return CGAL::Image_3(im, CGAL::Image_3::DO_NOT_OWN_THE_DATA);
}

// In parallel mode CGAL's cell allocates its circumcenter on the heap, from whichever thread first asks for it. Those
// millions of small blocks cost an allocation each during refinement, and freeing them from other threads, and at the
// end from a single one, contends on the locks of the allocator's per-thread arenas. This cell keeps it inline instead.
// A reader that finds another thread writing it waits for that write, where CGAL's would compute its own and discard it.
template <typename TDS>
class Inline_circumcenter_cell
    : public CGAL::Compact_mesh_cell_3<Point, K::Weighted_point_3, int, std::pair<int, int>, Domain::Index, TDS> {
  using Base = CGAL::Compact_mesh_cell_3<Point, K::Weighted_point_3, int, std::pair<int, int>, Domain::Index, TDS>;
  enum : std::uint8_t { kEmpty, kWriting, kReady };

public:
  using typename Base::Vertex_handle;
  using typename Base::Cell_handle;

  template <typename TDS2>
  struct Rebind_TDS {
    using Other = Inline_circumcenter_cell<TDS2>;
  };

  Inline_circumcenter_cell() = default;
  Inline_circumcenter_cell(const Inline_circumcenter_cell &other) : Base(other) {}
  Inline_circumcenter_cell(Vertex_handle v0, Vertex_handle v1, Vertex_handle v2, Vertex_handle v3)
      : Base(v0, v1, v2, v3) {}
  Inline_circumcenter_cell(Vertex_handle v0, Vertex_handle v1, Vertex_handle v2, Vertex_handle v3, Cell_handle n0,
                           Cell_handle n1, Cell_handle n2, Cell_handle n3)
      : Base(v0, v1, v2, v3, n0, n1, n2, n3) {}

  void invalidate_weighted_circumcenter_cache() const {
    if (state_.load(std::memory_order_relaxed) != kEmpty) state_.store(kEmpty);
  }

  void set_vertex(int i, Vertex_handle v) {
    invalidate_weighted_circumcenter_cache();
    Base::set_vertex(i, v);
  }

  void set_vertices() {
    invalidate_weighted_circumcenter_cache();
    Base::set_vertices();
  }

  void set_vertices(Vertex_handle v0, Vertex_handle v1, Vertex_handle v2, Vertex_handle v3) {
    invalidate_weighted_circumcenter_cache();
    Base::set_vertices(v0, v1, v2, v3);
  }

  template <typename GT>
  const Point &weighted_circumcenter(const GT &gt) const {
    if (state_.load(std::memory_order_acquire) == kReady) return circumcenter_;
    const Point circumcenter = gt.construct_weighted_circumcenter_3_object()(
        this->vertex(0)->point(), this->vertex(1)->point(), this->vertex(2)->point(), this->vertex(3)->point());
    std::uint8_t expected = kEmpty;
    if (state_.compare_exchange_strong(expected, kWriting, std::memory_order_acquire)) {
      circumcenter_ = circumcenter;
      state_.store(kReady, std::memory_order_release);
    } else {
      while (state_.load(std::memory_order_acquire) != kReady) std::this_thread::yield();
    }
    return circumcenter_;
  }

private:
  mutable Point circumcenter_;
  mutable std::atomic<std::uint8_t> state_{kEmpty};
};

struct Inline_circumcenter_cell_generator {
  template <typename TDS>
  struct Rebind_TDS {
    using Other = Inline_circumcenter_cell<TDS>;
  };
};

using Tr = CGAL::Mesh_triangulation_3<Domain, CGAL::Default, CGAL::Parallel_tag, CGAL::Default,
                                      Inline_circumcenter_cell_generator>::type;
using C3t3 = CGAL::Mesh_complex_3_in_triangulation_3<Tr>;
using Criteria = CGAL::Mesh_criteria_3<Tr>;
using Facet_criteria = Criteria::Facet_criteria;
using Cell_criteria = Criteria::Cell_criteria;
using Cell_queue_element = CGAL::CC_safe_handle<Tr::Cell_handle>;
using Cell_quality = Cell_criteria::Cell_quality;
using Cell_queue = std::multimap<Cell_quality, Cell_queue_element>;

} // namespace

// The parallel scan before cell refinement collects the bad cells in thread local lists, which CGAL then inserts into its
// multimap one by one on a single thread, a tree descent and an allocation each. Sorting them in parallel by quality,
// then by the order CGAL inserts them in, and appending them gives the same multimap.
template <>
template <>
void CGAL::Meshes::Filtered_multimap_container_base<Cell_queue_element, Cell_quality, CGAL::Parallel_tag>::
    splice_local_lists_impl<Cell_queue>(Cell_queue &container) {
  if (!container.empty()) {
    for (auto &list : m_local_lists) {
      container.insert(list.begin(), list.end());
      list.clear();
    }
    return;
  }
  struct Entry {
    Cell_quality quality;
    std::size_t position;
    Cell_queue_element cell;
  };
  std::size_t n = 0;
  for (const auto &list : m_local_lists) n += list.size();
  std::vector<Entry> entries;
  entries.reserve(n);
  for (auto &list : m_local_lists) {
    for (const auto &[quality, cell] : list) entries.push_back({quality, entries.size(), cell});
    list.clear();
  }
  tbb::parallel_sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) {
    return a.quality < b.quality || (!(b.quality < a.quality) && a.position < b.position);
  });
  for (const Entry &entry : entries) container.emplace_hint(container.end(), entry.quality, entry.cell);
}

namespace {

// A size per voxel of the label image, at the voxel nearest to the point, as CGAL puts voxel centers on the grid
struct Voxel_field {
  using FT = K::FT;
  using Point_3 = Point;
  using Index = Domain::Index;

  SizeField values;
  double vx, vy, vz;
  std::size_t nx, ny, nz;

  FT operator()(const Point &p, const int, const Index &) const {
    return values[nearest(p.x() / vx, nx) + nx * (nearest(p.y() / vy, ny) + ny * nearest(p.z() / vz, nz))];
  }

  // Points outside of the image only come from rounding at its border
  static std::size_t nearest(double position, std::size_t n) {
    return std::min(std::size_t(std::max(position + 0.5, 0.)), n - 1);
  }
};

// CGAL's .mesh writer formats text through a hash map of vertex handles, writes every facet twice, renumbers the labels,
// and labels each vertex by visiting its incident facets or cells, all of which the caller would discard.
TetMesh extract(const C3t3 &c3t3, bool with_triangles) {
  const Tr &tr = c3t3.triangulation();
  TetMesh mesh;
  // meshing_info only holds a sizing value during refinement and optimization, so it numbers the vertices here
  for (const auto v : tr.finite_vertex_handles()) v->set_meshing_info(0);
  std::int32_t n_nodes = 0;
  const auto number = [&](const Tr::Vertex_handle v) {
    if (v->meshing_info() == 0) {
      v->set_meshing_info(++n_nodes);
      const auto &p = tr.point(v);
      mesh.nodes.insert(mesh.nodes.end(), {p.x(), p.y(), p.z()});
    }
    return std::int32_t(v->meshing_info());
  };

  mesh.tetrahedra.reserve(4 * c3t3.number_of_cells_in_complex());
  mesh.tetrahedra_labels.reserve(c3t3.number_of_cells_in_complex());
  for (const auto c : c3t3.cells_in_complex()) {
    for (int i = 0; i < 4; ++i) mesh.tetrahedra.push_back(number(c->vertex(i)));
    mesh.tetrahedra_labels.push_back(c3t3.subdomain_index(c));
  }

  if (with_triangles) {
    mesh.triangles.reserve(3 * c3t3.number_of_facets_in_complex());
    mesh.triangle_labels.reserve(c3t3.number_of_facets_in_complex());
    for (auto f : c3t3.facets_in_complex()) {
      const auto mirror = tr.mirror_facet(f);
      int label = c3t3.subdomain_index(f.first);
      int other = c3t3.subdomain_index(mirror.first);
      // Oriented as seen from the lower label, as CGAL writes them to .mesh files
      if (label > other) {
        f = mirror;
        std::swap(label, other);
      }
      for (const auto v : tr.vertices(f)) mesh.triangles.push_back(number(v));
      mesh.triangle_labels.push_back(label == 0 ? other : label);
    }
  }
  return mesh;
}

template <typename Size, typename Distance>
TetMesh mesh(const LabelImage &labels, float facet_angle, const Size &facet_size, const Distance &facet_distance,
             float cell_radius_edge_ratio, const Size &cell_size, const MeshOptions &options) {
  CGAL::Image_3 image = wrap_image(labels);

  CGAL::get_default_random() = CGAL::Random(0);

  const Domain domain = Domain::create_labeled_image_mesh_domain(
      image, params::relative_error_bound(options.relative_error_bound));
  const Criteria criteria(Facet_criteria(facet_angle, facet_size, facet_distance),
                          Cell_criteria(cell_radius_edge_ratio, cell_size));

  C3t3 c3t3 = CGAL::make_mesh_3<C3t3>(domain, criteria, params::no_perturb(), params::no_exude());

  if (options.do_lloyd) {
    // Lloyd often fails in parallel: https://github.com/CGAL/cgal/issues/4566
    tbb::task_arena limited(1);
    tbb::task_group tg;
    limited.execute([&] { tg.run([&] { CGAL::lloyd_optimize_mesh_3(c3t3, domain); }); });
    limited.execute([&] { tg.wait(); });
  }
  if (options.do_perturb) CGAL::perturb_mesh_3(c3t3, domain);
  if (options.do_exude) CGAL::exude_mesh_3(c3t3);

  return extract(c3t3, options.with_triangles);
}

} // namespace

TetMesh mesh_image(const LabelImage &labels, float facet_angle, float facet_size, float facet_distance,
                   float cell_radius_edge_ratio, float cell_size, const MeshOptions &options) {
  return mesh<FT, FT>(labels, facet_angle, facet_size, facet_distance, cell_radius_edge_ratio, cell_size, options);
}

TetMesh mesh_image_sizing_field(const LabelImage &labels, float facet_angle, const SizeField &facet_size,
                                const SizeField &facet_distance, float cell_radius_edge_ratio,
                                const SizeField &cell_size, const MeshOptions &options) {
  const auto field = [&](const SizeField &values) {
    return Voxel_field{values,          labels.voxel_dims[0], labels.voxel_dims[1], labels.voxel_dims[2],
                       labels.shape[0], labels.shape[1],      labels.shape[2]};
  };
  return mesh(labels, facet_angle, field(facet_size), field(facet_distance), cell_radius_edge_ratio,
              field(cell_size), options);
}
