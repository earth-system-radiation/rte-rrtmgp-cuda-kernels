# CUDA kernels for RTE+RRTMGP: plug-in for the rte-rrtmgp CMake project.
#
# rte-rrtmgp is built with its own CMake, in RTE_KERNEL_MODE=extern, and this
# file adds the CUDA implementation of the kernels. CMake includes it right
# after rte-rrtmgp's project() call when configured with
#
#   cmake -S <rte-rrtmgp> -B build \
#         -DCMAKE_PROJECT_rte-rrtmgp_INCLUDE=<this repository>/cmake/rte-rrtmgp-cuda-kernels.cmake \
#         -DCMAKE_Fortran_COMPILER=nvfortran -DCMAKE_Fortran_FLAGS="-O2 -acc=gpu -gpu=cc80" \
#         -DCMAKE_CUDA_ARCHITECTURES=80 -DRTE_BUILD_TESTING=ON
#
# The CUDA sources are compiled into rte-rrtmgp's own kernel object libraries
# (rtekernels, rrtmgpkernels), so the rte and rrtmgp libraries, and every
# example and test linked against them, contain the CUDA kernels. All
# rte-rrtmgp options (RTE_ENABLE_SP, RTE_BUILD_TESTING, ...) work as usual.
#
# The Fortran frontend should be compiled with OpenACC (nvfortran -acc) so that
# arrays stay on the GPU between kernel calls. Without OpenACC the kernels still
# work, but every array is copied to and from the GPU on every call.
#
# Options:
#   CMAKE_CUDA_ARCHITECTURES      GPU architectures (default: native)
#   RTE_RRTMGP_CUDA_DEBUG_SYNC    synchronize and check after every kernel (default: OFF)

if(CMAKE_VERSION VERSION_LESS 3.19)
    message(FATAL_ERROR "The rte-rrtmgp CUDA kernels need CMake 3.19 or newer")
endif()

if(NOT PROJECT_NAME STREQUAL "rte-rrtmgp")
    message(FATAL_ERROR "rte-rrtmgp-cuda-kernels.cmake must be included by the rte-rrtmgp project "
                        "(CMAKE_PROJECT_rte-rrtmgp_INCLUDE), not by ${PROJECT_NAME}")
endif()

# The CUDA kernels replace the Fortran kernels, which requires the extern mode.
if(DEFINED RTE_KERNEL_MODE AND NOT RTE_KERNEL_MODE STREQUAL "extern")
    message(FATAL_ERROR "The rte-rrtmgp CUDA kernels need RTE_KERNEL_MODE=extern (got ${RTE_KERNEL_MODE})")
endif()
set(RTE_KERNEL_MODE "extern" CACHE STRING "Select the RTE kernel mode" FORCE)

# CUDA language: build for the GPU in this machine unless told otherwise, and
# use the shared CUDA runtime (the one the NVHPC OpenACC runtime uses as well).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "CUDA architectures")
endif()
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
enable_language(CUDA)

option(RTE_RRTMGP_CUDA_DEBUG_SYNC "Synchronize and check for errors after every CUDA kernel" OFF)

# Is the Fortran frontend compiled with OpenACC? Decides which version of the
# Fortran-only DDQ kernels is used (see _rte_rrtmgp_cuda_kernels_add).
if(CMAKE_Fortran_FLAGS MATCHES "(^| )(-acc|-fopenacc|-hacc)")
    set(_rte_rrtmgp_cuda_openacc_default ON)
else()
    set(_rte_rrtmgp_cuda_openacc_default OFF)
endif()
option(RTE_RRTMGP_CUDA_OPENACC_FRONTEND "The Fortran frontend is compiled with OpenACC (default: detected from CMAKE_Fortran_FLAGS)"
       ${_rte_rrtmgp_cuda_openacc_default})

set(_RTE_RRTMGP_CUDA_SRC "${CMAKE_CURRENT_LIST_DIR}/../src")
get_filename_component(_RTE_RRTMGP_CUDA_SRC "${_RTE_RRTMGP_CUDA_SRC}" ABSOLUTE)
message(STATUS "Using the rte-rrtmgp CUDA kernels from ${_RTE_RRTMGP_CUDA_SRC}")

# Runs at the end of rte-rrtmgp's top-level CMakeLists.txt, when its targets exist.
function(_rte_rrtmgp_cuda_kernels_add)
    set(src "${_RTE_RRTMGP_CUDA_SRC}")

    target_sources(
        rtekernels
        PRIVATE
            ${src}/rte_rrtmgp_cuda_runtime.cu
            ${src}/rte_util_array.cu
            ${src}/rte_fluxes_broadband.cu
            ${src}/rte_optical_props.cu
            ${src}/rte_solver.cu
            ${src}/rte_gas_optics_utils.cu
            ${src}/rte_gas_optics_utils_shim.F90
    )
    target_sources(
        rrtmgpkernels
        PRIVATE
            ${src}/rrtmgp_gas_optics.cu
            ${src}/rrtmgp_cloud_optics.cu
    )

    # The byte value the Fortran compiler uses for .true. in logical(c_bool):
    # nvfortran uses -1 (0xFF), other compilers 1.
    if(CMAKE_Fortran_COMPILER_ID MATCHES "NVHPC|PGI")
        set(logical_true 255)
    else()
        set(logical_true 1)
    endif()

    foreach(target IN ITEMS rtekernels rrtmgpkernels)
        target_include_directories(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:${src}>)
        target_compile_definitions(
            ${target}
            PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:RTE_RRTMGP_CUDA_LOGICAL_TRUE=${logical_true}>
                $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${RTE_ENABLE_SP}>>:RTE_USE_SP>
                $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<BOOL:${RTE_RRTMGP_CUDA_DEBUG_SYNC}>>:RTE_RRTMGP_CUDA_DEBUG_SYNC>
        )
        target_compile_options(
            ${target}
            PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -Xptxas=-O3>
        )
    endforeach()

    # The CUDA runtime, for everything that links rte (rrtmgp links rte). The
    # installed package refers to the same library by path, since rte-rrtmgp's
    # package configuration does not look for the CUDA toolkit.
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(
        rte
        PUBLIC
            $<BUILD_INTERFACE:CUDA::cudart>
            $<INSTALL_INTERFACE:${CUDA_cudart_LIBRARY}>
    )

    _rte_rrtmgp_cuda_kernels_select_ddq()

    if(RTE_BUILD_TESTING)
        _rte_rrtmgp_cuda_kernels_add_tests()
    endif()
endfunction()

# The DDQ gas optics kernels are not part of the extern API, so rte-rrtmgp builds
# its CPU version in extern mode. Its frontend, however, wraps the kernel calls
# in OpenACC data regions: with an OpenACC frontend the CPU kernels then write
# host arrays that the data regions overwrite with the device copies on exit.
# Use rte-rrtmgp's OpenACC version of the DDQ kernels instead in that case.
function(_rte_rrtmgp_cuda_kernels_select_ddq)
    set(ddq_dir "${PROJECT_SOURCE_DIR}/ddq")
    if(NOT TARGET ddq OR NOT RTE_RRTMGP_CUDA_OPENACC_FRONTEND OR NOT EXISTS "${ddq_dir}/accel/mo_gas_optics_ddq_kernels.F90")
        return()
    endif()
    get_target_property(sources ddq SOURCES)
    set(new_sources "")
    foreach(source IN LISTS sources)
        if(NOT IS_ABSOLUTE "${source}")
            set(source "${ddq_dir}/${source}")
        endif()
        if(source STREQUAL "${ddq_dir}/mo_gas_optics_ddq_kernels.F90")
            set(source "${ddq_dir}/accel/mo_gas_optics_ddq_kernels.F90")
        endif()
        list(APPEND new_sources "${source}")
    endforeach()
    set_target_properties(ddq PROPERTIES SOURCES "${new_sources}")
    message(STATUS "Using the OpenACC DDQ kernels of rte-rrtmgp (OpenACC frontend)")
endfunction()

# Differential test of the kernel API: tests/kernel_test.F90 is built against
# rte-rrtmgp's Fortran CPU kernels (writing reference results) and against the
# CUDA kernels (comparing with them).
function(_rte_rrtmgp_cuda_kernels_add_tests)
    set(test_src "${_RTE_RRTMGP_CUDA_SRC}/../tests/kernel_test.F90")
    set(rte_kernels "${PROJECT_SOURCE_DIR}/rte/kernels")
    set(rrtmgp_kernels "${PROJECT_SOURCE_DIR}/rrtmgp/kernels")

    # Reference: the default (CPU) kernels, with their own module directory so
    # they do not clash with the extern API modules of the same names.
    add_executable(
        cuda_kernel_test_reference
        ${test_src}
        ${rte_kernels}/mo_rte_kind.F90
        ${rte_kernels}/mo_rte_util_array.F90
        ${rte_kernels}/mo_optical_props_kernels.F90
        ${rte_kernels}/mo_rte_solver_kernels.F90
        ${rte_kernels}/mo_fluxes_broadband_kernels.F90
        ${rte_kernels}/mo_gas_optics_constants.F90
        ${rte_kernels}/mo_gas_optics_utils.F90
        ${rrtmgp_kernels}/mo_cloud_optics_rrtmgp_kernels.F90
    )
    set_target_properties(
        cuda_kernel_test_reference
        PROPERTIES
            Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/cuda-kernel-test/reference-modules
    )
    target_compile_definitions(cuda_kernel_test_reference PRIVATE $<$<BOOL:${RTE_ENABLE_SP}>:RTE_USE_SP>)

    # The same program on the CUDA kernels.
    add_executable(cuda_kernel_test ${test_src})
    set_target_properties(
        cuda_kernel_test
        PROPERTIES
            Fortran_MODULE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/cuda-kernel-test/modules
    )
    target_link_libraries(cuda_kernel_test PRIVATE rte rrtmgp)

    set(reference_file ${CMAKE_CURRENT_BINARY_DIR}/cuda-kernel-test/reference.bin)
    add_test(NAME cuda_kernel_test_reference COMMAND cuda_kernel_test_reference write ${reference_file})
    add_test(NAME cuda_kernel_test COMMAND cuda_kernel_test compare ${reference_file})
    set_tests_properties(cuda_kernel_test_reference PROPERTIES FIXTURES_SETUP cuda_kernel_reference)
    set_tests_properties(cuda_kernel_test PROPERTIES FIXTURES_REQUIRED cuda_kernel_reference)
endfunction()

cmake_language(DEFER CALL _rte_rrtmgp_cuda_kernels_add)
