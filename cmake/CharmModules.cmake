# Builds a nanobind module and its type stub, and installs both into the package directory of the CMakeLists.txt that
# defines them. The stub is written next to the sources, where type checkers find it in an editable install.
function(charm_add_module name)
  # The modules are the numerical hot spots of a run, which nanobind's default of building for size would slow down
  nanobind_add_module(${name} NB_STATIC NOMINSIZE LTO ${ARGN})
  file(RELATIVE_PATH destination "${PROJECT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}")
  install(TARGETS ${name} LIBRARY DESTINATION "${destination}")
  nanobind_add_stub(${name}_stub
    MODULE ${name}
    OUTPUT "${CMAKE_CURRENT_SOURCE_DIR}/${name}.pyi"
    PYTHON_PATH $<TARGET_FILE_DIR:${name}>
    DEPENDS ${name}
  )
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/${name}.pyi" DESTINATION "${destination}")
endfunction()

# Python doesn't look for the DLLs of an extension module on PATH, so on Windows they are copied next to the module for
# the stub generator to import it. Wheels get them from delvewheel instead.
function(charm_copy_runtime_dlls name)
  if(WIN32)
    add_custom_command(TARGET ${name} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different $<TARGET_RUNTIME_DLLS:${name}> $<TARGET_FILE_DIR:${name}>
      COMMAND_EXPAND_LISTS
    )
  endif()
endfunction()
