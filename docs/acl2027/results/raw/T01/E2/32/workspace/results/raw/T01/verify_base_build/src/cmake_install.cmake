# Install script for directory: /data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src

# Set the install prefix
if(NOT DEFINED CMAKE_INSTALL_PREFIX)
  set(CMAKE_INSTALL_PREFIX "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/install")
endif()
string(REGEX REPLACE "/$" "" CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")

# Set the install configuration name.
if(NOT DEFINED CMAKE_INSTALL_CONFIG_NAME)
  if(BUILD_TYPE)
    string(REGEX REPLACE "^[^A-Za-z0-9_]+" ""
           CMAKE_INSTALL_CONFIG_NAME "${BUILD_TYPE}")
  else()
    set(CMAKE_INSTALL_CONFIG_NAME "Release")
  endif()
  message(STATUS "Install configuration: \"${CMAKE_INSTALL_CONFIG_NAME}\"")
endif()

# Set the component getting installed.
if(NOT CMAKE_INSTALL_COMPONENT)
  if(COMPONENT)
    message(STATUS "Install component: \"${COMPONENT}\"")
    set(CMAKE_INSTALL_COMPONENT "${COMPONENT}")
  else()
    set(CMAKE_INSTALL_COMPONENT)
  endif()
endif()

# Install shared libraries without execute permission?
if(NOT DEFINED CMAKE_INSTALL_SO_NO_EXE)
  set(CMAKE_INSTALL_SO_NO_EXE "1")
endif()

# Is this installation the result of a crosscompile?
if(NOT DEFINED CMAKE_CROSSCOMPILING)
  set(CMAKE_CROSSCOMPILING "TRUE")
endif()

# Set path to fallback-tool for dependency-resolution.
if(NOT DEFINED CMAKE_OBJDUMP)
  set(CMAKE_OBJDUMP "/tmp/riscv-toolchain22/riscv/bin/riscv64-unknown-linux-gnu-objdump")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE STATIC_LIBRARY FILES "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/libncnn.a")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/include/ncnn" TYPE FILE FILES
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/allocator.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/benchmark.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/blob.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/c_api.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/command.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/cpu.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/datareader.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/expression.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/gpu.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/layer.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/layer_shader_type.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/layer_type.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/mat.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/modelbin.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/net.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/option.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/paramdict.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/pipeline.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/pipelinecache.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/simpleocv.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/simpleomp.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/simplestl.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/simplemath.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/simplevk.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_tree/src/vulkan_header_fix.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/ncnn_export.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/layer_shader_type_enum.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/layer_type_enum.h"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/platform.h"
    )
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/cmake/ncnn/ncnn.cmake")
    file(DIFFERENT _cmake_export_file_changed FILES
         "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/cmake/ncnn/ncnn.cmake"
         "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/CMakeFiles/Export/790e04ecad7490f293fc4a38f0c73eb1/ncnn.cmake")
    if(_cmake_export_file_changed)
      file(GLOB _cmake_old_config_files "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/cmake/ncnn/ncnn-*.cmake")
      if(_cmake_old_config_files)
        string(REPLACE ";" ", " _cmake_old_config_files_text "${_cmake_old_config_files}")
        message(STATUS "Old export file \"$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/lib/cmake/ncnn/ncnn.cmake\" will be replaced.  Removing files [${_cmake_old_config_files_text}].")
        unset(_cmake_old_config_files_text)
        file(REMOVE ${_cmake_old_config_files})
      endif()
      unset(_cmake_old_config_files)
    endif()
    unset(_cmake_export_file_changed)
  endif()
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib/cmake/ncnn" TYPE FILE FILES "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/CMakeFiles/Export/790e04ecad7490f293fc4a38f0c73eb1/ncnn.cmake")
  if(CMAKE_INSTALL_CONFIG_NAME MATCHES "^([Rr][Ee][Ll][Ee][Aa][Ss][Ee])$")
    file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib/cmake/ncnn" TYPE FILE FILES "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/CMakeFiles/Export/790e04ecad7490f293fc4a38f0c73eb1/ncnn-release.cmake")
  endif()
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib/cmake/ncnn" TYPE FILE FILES
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/ncnnConfig.cmake"
    "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/ncnnConfigVersion.cmake"
    )
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib/pkgconfig" TYPE FILE FILES "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/ncnn.pc")
endif()

string(REPLACE ";" "\n" CMAKE_INSTALL_MANIFEST_CONTENT
       "${CMAKE_INSTALL_MANIFEST_FILES}")
if(CMAKE_INSTALL_LOCAL_ONLY)
  file(WRITE "/data/workspace/chenpengfei/ncnn/docs/acl2027/results/raw/T01/E2/32/workspace/results/raw/T01/verify_base_build/src/install_local_manifest.txt"
     "${CMAKE_INSTALL_MANIFEST_CONTENT}")
endif()
