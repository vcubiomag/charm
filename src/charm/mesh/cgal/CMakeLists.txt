# CGAL 6 is header-only, so it is fetched as a pinned release tarball. SOURCE_SUBDIR names a path that does not
# exist so that FetchContent_MakeAvailable skips CGAL's own CMake setup and only provides the include tree.
#
# Only Mesh_3, AABB_tree and Surface_mesh are used. None of them reach CGAL_Core or zlib, so both are left out
# (zlib only matters for gzipped .inr, and meshing._write_inr writes uncompressed).
#
# Eigen is required even though Mesh_3 does not include it directly. C3T3_helpers.h includes
# linear_least_squares_fitting_3.h, which picks Default_diagonalize_traits based on CGAL_EIGEN3_ENABLED. Without
# Eigen, CGAL falls back to the deprecated CGAL::Diagonalize_traits, which upstream warns "can lead to precision
# issues". This runs in refine_mesh_3's surface vertex projection, so it changes mesh geometry.
#
# CGAL_DISABLE_GMP makes Boost.Multiprecision the exact number type. CGAL otherwise picks up GMP and MPFR through
# __has_include when they happen to be installed. Exact arithmetic only runs when the floating point filters of a
# predicate fail, and the results are the same.
FetchContent_Declare(
  cgal
  URL https://github.com/CGAL/cgal/releases/download/v6.2/CGAL-6.2-library.tar.xz
  URL_HASH SHA256=f75d2b2486842fb47222c780c7241c262d392802d0811143c4e9b539972ee55b
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SOURCE_SUBDIR do-not-add-subdirectory
)
# Pinned to 3.4.0, the series CGAL 6.2 is tested against (it asks for >= 3.3.7). Distro packages have moved to
# Eigen 5, which CGAL does not support.
FetchContent_Declare(
  eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
  URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  SOURCE_SUBDIR do-not-add-subdirectory
)
FetchContent_MakeAvailable(cgal eigen)

# CGAL only needs the headers of Boost. FetchContent would extract the whole archive, which takes 500 MB and has paths
# that go past the 260 character limit of Windows.
set(boost_version 1.92.0)
set(boost_dir "${FETCHCONTENT_BASE_DIR}/boost-${boost_version}")
if(NOT EXISTS "${boost_dir}/.complete")
  set(boost_archive "${FETCHCONTENT_BASE_DIR}/boost-${boost_version}.tar.xz")
  file(DOWNLOAD
    https://github.com/boostorg/boost/releases/download/boost-${boost_version}/boost-${boost_version}-b2-nodocs.tar.xz
    "${boost_archive}"
    EXPECTED_HASH SHA256=ea7b982002cc9dfbe59b0b217b206f470dc75f3de0bb2973d844118934d82411
  )
  file(ARCHIVE_EXTRACT INPUT "${boost_archive}" DESTINATION "${FETCHCONTENT_BASE_DIR}"
    PATTERNS "boost-${boost_version}/boost/*")
  file(REMOVE "${boost_archive}")
  file(TOUCH "${boost_dir}/.complete")
endif()

charm_add_module(_cgal module.cpp mesh_volumes.cpp segment_intersection.cpp)
target_include_directories(_cgal SYSTEM PRIVATE "${cgal_SOURCE_DIR}/include" "${eigen_SOURCE_DIR}" "${boost_dir}")
target_compile_definitions(_cgal PRIVATE CGAL_CONCURRENT_MESH_3 CGAL_LINKED_WITH_TBB CGAL_EIGEN3_ENABLED CGAL_DISABLE_GMP=1)
# Mesh_3 allocates through tbb::scalable_allocator
charm_link_tbb(_cgal TBB::tbb TBB::tbbmalloc)
