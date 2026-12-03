FetchContent_Declare(
  tbb
  URL https://github.com/uxlfoundation/oneTBB/archive/refs/tags/v2023.1.0.tar.gz
  URL_HASH SHA256=191288b52e1e6b17198000b64d77d194bb65e791be46ebc606e9b091781e2070
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
  EXCLUDE_FROM_ALL
)
# The other projects fetched here also read BUILD_SHARED_LIBS
block()
  # Shared, so that the thread cap set through charm.utils._thickness also holds for the CGAL modules
  set(BUILD_SHARED_LIBS ON)
  set(TBB_TEST OFF)
  set(TBB_EXAMPLES OFF)
  set(TBB_STRICT OFF)
  set(TBBMALLOC_PROXY_BUILD OFF)
  set(TBB_DISABLE_HWLOC_AUTOMATIC_SEARCH ON)
  # Relative to the build directory. Puts the DLLs in build/tbb_release, a path without the wheel tag or compiler version
  # in it, for delvewheel to find them.
  if(WIN32)
    set(TBB_OUTPUT_DIR_BASE ../tbb)
  endif()
  FetchContent_MakeAvailable(tbb)
endblock()
# TBB otherwise loads whichever of its optional libraries the system has. The thread composability manager among them
# makes the process crash at exit. Windows only looks for them next to TBB's own DLL, and ties more to this macro.
if(NOT WIN32)
  target_compile_definitions(tbb PRIVATE __TBB_DYNAMIC_LOAD_ENABLED=0)
endif()

# The wheel is installed without TBB. The path to its build is how auditwheel and delocate find the libraries to bundle,
# and an editable install the ones to load.
function(charm_link_tbb name)
  target_link_libraries(${name} PRIVATE ${ARGN})
  set_target_properties(${name} PROPERTIES INSTALL_RPATH "$<TARGET_FILE_DIR:TBB::tbb>")
  charm_copy_runtime_dlls(${name})
endfunction()
