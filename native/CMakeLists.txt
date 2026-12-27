cmake_minimum_required(VERSION 3.20)
project(usd_composer_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    OUTPUT_VARIABLE nanobind_ROOT
)
find_package(nanobind CONFIG REQUIRED)
find_package(OpenMP)

option(UC_ENABLE_OPTIX "Enable NVIDIA OptiX backend" ON)
set(_UC_DEFAULT_OPTIX_DIR "C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0")
if(DEFINED ENV{OPTIX_SDK_DIR} AND EXISTS "$ENV{OPTIX_SDK_DIR}/include/optix.h")
    set(_UC_DEFAULT_OPTIX_DIR "$ENV{OPTIX_SDK_DIR}")
elseif(DEFINED ENV{OptiX_INSTALL_DIR} AND EXISTS "$ENV{OptiX_INSTALL_DIR}/include/optix.h")
    set(_UC_DEFAULT_OPTIX_DIR "$ENV{OptiX_INSTALL_DIR}")
endif()
set(OptiX_INSTALL_DIR "${_UC_DEFAULT_OPTIX_DIR}" CACHE PATH "Path to NVIDIA OptiX SDK")
set(UC_OPTIX_ENABLED OFF)
if(UC_ENABLE_OPTIX)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND AND EXISTS "${OptiX_INSTALL_DIR}/include/optix.h")
        set(UC_OPTIX_ENABLED ON)
        message(STATUS "USDComposer OptiX Interop ENABLED (CUDA ${CUDAToolkit_VERSION}, OptiX: ${OptiX_INSTALL_DIR})")
    else()
        message(STATUS "USDComposer OptiX Interop DISABLED (CUDA found=${CUDAToolkit_FOUND}, OptiX=${OptiX_INSTALL_DIR})")
    endif()
else()
    message(STATUS "USDComposer OptiX Interop DISABLED (-DUC_ENABLE_OPTIX=OFF)")
endif()

set(UC_BC7ENC_RDO_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/bc7enc_rdo")
if(NOT (EXISTS "${UC_BC7ENC_RDO_DIR}/bc7enc.cpp" AND EXISTS "${UC_BC7ENC_RDO_DIR}/rgbcx.cpp"))
    include(FetchContent)
    FetchContent_Declare(
        bc7enc_rdo
        GIT_REPOSITORY https://github.com/richgel999/bc7enc_rdo.git
        GIT_TAG b9438627eef73a1157e84201b6fa6eb2ffd6d9f0
        GIT_SHALLOW TRUE
        SOURCE_SUBDIR _uc_skip_cmake
    )
    FetchContent_MakeAvailable(bc7enc_rdo)
    set(UC_BC7ENC_RDO_DIR "${bc7enc_rdo_SOURCE_DIR}")
    message(STATUS "USDComposer bc7enc_rdo fetched via FetchContent (${UC_BC7ENC_RDO_DIR})")
endif()

set(UC_NATIVE_SOURCES
    src/bindings.cpp
    src/mesh_accel.cpp
    src/mesh_decimator.cpp
    src/bvh_builder.cpp
    src/subdiv_topo.cpp
    src/dds_cache.cpp
    src/gl_batch_dispatch.cpp
    "${UC_BC7ENC_RDO_DIR}/bc7enc.cpp"
    "${UC_BC7ENC_RDO_DIR}/rgbcx.cpp"
)
if(UC_OPTIX_ENABLED)
    list(APPEND UC_NATIVE_SOURCES
        src/optix_context.cpp
        src/optix_interop.cpp
        src/optix_scene.cpp
    )
endif()

set(MDL_SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/MDL-SDK-2026.0.2-391700.2276-nt-x86-64" CACHE PATH "Path to NVIDIA MDL SDK")
set(UC_MDL_ENABLED OFF)
if(EXISTS "${MDL_SDK_DIR}/include/mi/mdl_sdk.h")
    set(UC_MDL_ENABLED ON)
    list(APPEND UC_NATIVE_SOURCES src/mdl_compiler.cpp)
    message(STATUS "USDComposer NVIDIA MDL SDK ENABLED (${MDL_SDK_DIR})")
else()
    message(STATUS "USDComposer NVIDIA MDL SDK DISABLED (not found at ${MDL_SDK_DIR})")
endif()

set(OPENUSD_SDK_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/OpenUSD-SDK" CACHE PATH "Path to OpenUSD C++ SDK")
set(UC_OPENUSD_ENABLED OFF)
if(EXISTS "${OPENUSD_SDK_DIR}/pxrConfig.cmake")
    if(NOT DEFINED Python3_EXECUTABLE AND DEFINED Python_EXECUTABLE)
        set(Python3_EXECUTABLE "${Python_EXECUTABLE}")
    endif()
    if(NOT DEFINED Python3_ROOT_DIR AND DEFINED Python_EXECUTABLE)
        get_filename_component(_uc_py_root "${Python_EXECUTABLE}" DIRECTORY)
        set(Python3_ROOT_DIR "${_uc_py_root}")
    endif()
    if(NOT DEFINED TBB_DIR AND EXISTS "${OPENUSD_SDK_DIR}/lib/cmake/TBB/TBBConfig.cmake")
        set(TBB_DIR "${OPENUSD_SDK_DIR}/lib/cmake/TBB")
    endif()
    if(NOT DEFINED MaterialX_DIR AND EXISTS "${OPENUSD_SDK_DIR}/lib/cmake/MaterialX/MaterialXConfig.cmake")
        set(MaterialX_DIR "${OPENUSD_SDK_DIR}/lib/cmake/MaterialX")
    endif()
    list(APPEND CMAKE_PREFIX_PATH "${OPENUSD_SDK_DIR}" "${OPENUSD_SDK_DIR}/lib/cmake")
    find_package(pxr CONFIG QUIET)
    if(pxr_FOUND)
        set(UC_OPENUSD_ENABLED ON)
        list(APPEND UC_NATIVE_SOURCES src/usd_fast_extract.cpp)
        message(STATUS "USDComposer OpenUSD C++ SDK ENABLED (${OPENUSD_SDK_DIR}, version ${PXR_VERSION})")
    else()
        message(STATUS "USDComposer OpenUSD C++ SDK DISABLED (pxrConfig.cmake found at ${OPENUSD_SDK_DIR} but find_package(pxr) failed)")
    endif()
else()
    message(STATUS "USDComposer OpenUSD C++ SDK DISABLED (not found at ${OPENUSD_SDK_DIR})")
endif()

set(USD_MDL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/usd-mdl" CACHE PATH "Path to NVIDIA-Omniverse usd-mdl install")
set(UC_USD_MDL_ENABLED OFF)
if(UC_OPENUSD_ENABLED AND UC_MDL_ENABLED AND EXISTS "${USD_MDL_DIR}/lib/cmake/usdMdl/usdMdlConfig.cmake")
    list(APPEND CMAKE_PREFIX_PATH "${USD_MDL_DIR}" "${MDL_SDK_DIR}")
    find_package(usdMdl CONFIG QUIET)
    if(usdMdl_FOUND)
        set(UC_USD_MDL_ENABLED ON)
        message(STATUS "USDComposer usd-mdl Sdr Plugin ENABLED (${USD_MDL_DIR})")
    else()
        message(STATUS "USDComposer usd-mdl Sdr Plugin DISABLED (usdMdlConfig.cmake found at ${USD_MDL_DIR} but find_package(usdMdl) failed)")
    endif()
else()
    message(STATUS "USDComposer usd-mdl Sdr Plugin DISABLED (not found at ${USD_MDL_DIR})")
endif()

nanobind_add_module(
    usd_composer_native
    STABLE_ABI
    NB_STATIC
    ${UC_NATIVE_SOURCES}
)

target_include_directories(usd_composer_native PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${UC_BC7ENC_RDO_DIR}"
)

if(WIN32)
    target_compile_definitions(usd_composer_native PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    target_link_libraries(usd_composer_native PRIVATE opengl32)
endif()

if(UC_OPENUSD_ENABLED)
    target_compile_definitions(usd_composer_native PRIVATE UC_HAS_OPENUSD=1 NOMINMAX)
    target_include_directories(usd_composer_native PRIVATE ${PXR_INCLUDE_DIRS})
    target_link_libraries(usd_composer_native PRIVATE
        usd
        usdGeom
        usdShade
        usdSkel
        usdUtils
        vt
        gf
        sdf
        tf
        work
        ar
        plug
    )
endif()

if(UC_USD_MDL_ENABLED)
    target_compile_definitions(usd_composer_native PRIVATE UC_HAS_USD_MDL=1 NOMINMAX)
    target_link_libraries(usd_composer_native PRIVATE usdMdl::usdMdl)
endif()

set(UC_MATERIALX_SHADERGEN_ENABLED OFF)
if(UC_OPENUSD_ENABLED AND EXISTS "${OPENUSD_SDK_DIR}/include/MaterialXGenMdl/MdlShaderGenerator.h" AND EXISTS "${OPENUSD_SDK_DIR}/include/MaterialXGenGlsl/GlslShaderGenerator.h")
    find_library(_MX_CORE_LIB MaterialXCore PATHS "${OPENUSD_SDK_DIR}/lib" NO_DEFAULT_PATH)
    find_library(_MX_FORMAT_LIB MaterialXFormat PATHS "${OPENUSD_SDK_DIR}/lib" NO_DEFAULT_PATH)
    find_library(_MX_GENSHADER_LIB MaterialXGenShader PATHS "${OPENUSD_SDK_DIR}/lib" NO_DEFAULT_PATH)
    find_library(_MX_GENHW_LIB MaterialXGenHw PATHS "${OPENUSD_SDK_DIR}/lib" NO_DEFAULT_PATH)
    find_library(_MX_GENMDL_LIB MaterialXGenMdl PATHS "${OPENUSD_SDK_DIR}/lib" NO_DEFAULT_PATH)
    find_library(_MX_GENGLSL_LIB MaterialXGenGlsl PATHS "${OPENUSD_SDK_DIR}/lib" NO_DEFAULT_PATH)
    if(_MX_CORE_LIB AND _MX_FORMAT_LIB AND _MX_GENSHADER_LIB AND _MX_GENHW_LIB AND _MX_GENMDL_LIB AND _MX_GENGLSL_LIB)
        set(UC_MATERIALX_SHADERGEN_ENABLED ON)
        target_sources(usd_composer_native PRIVATE src/mtlx_shadergen.cpp)
        target_compile_definitions(usd_composer_native PRIVATE UC_HAS_MATERIALX_SHADERGEN=1 NOMINMAX)
        target_include_directories(usd_composer_native PRIVATE "${OPENUSD_SDK_DIR}/include")
        target_link_libraries(usd_composer_native PRIVATE
            "${_MX_CORE_LIB}"
            "${_MX_FORMAT_LIB}"
            "${_MX_GENSHADER_LIB}"
            "${_MX_GENHW_LIB}"
            "${_MX_GENMDL_LIB}"
            "${_MX_GENGLSL_LIB}"
        )
        message(STATUS "USDComposer MaterialX ShaderGen (MDL + GLSL) ENABLED (${OPENUSD_SDK_DIR})")
    endif()
endif()

if(UC_MDL_ENABLED)
    target_compile_definitions(usd_composer_native PRIVATE UC_HAS_MDL=1)
    target_include_directories(usd_composer_native PRIVATE "${MDL_SDK_DIR}/include")
    set(_mdl_dlls
        "${MDL_SDK_DIR}/bin/libmdl_sdk.dll"
        "${MDL_SDK_DIR}/bin/mdl_distiller.dll"
        "${MDL_SDK_DIR}/bin/libmdl_core.dll"
        "${MDL_SDK_DIR}/bin/nv_openimageio.dll"
        "${MDL_SDK_DIR}/bin/dds.dll"
    )
    foreach(_dll IN LISTS _mdl_dlls)
        if(EXISTS "${_dll}")
            add_custom_command(TARGET usd_composer_native POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:usd_composer_native>"
                VERBATIM
            )
        endif()
    endforeach()
endif()

if(UC_OPTIX_ENABLED)
    target_compile_definitions(usd_composer_native PRIVATE UC_HAS_OPTIX=1)
    target_include_directories(usd_composer_native PRIVATE
        "${OptiX_INSTALL_DIR}/include"
        "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
        ${CUDAToolkit_INCLUDE_DIRS}
    )
    target_link_libraries(usd_composer_native PRIVATE
        CUDA::cudart_static
        CUDA::cuda_driver
        opengl32
    )

    set(OPTIX_SMOKE_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/optix_interop_smoke.cu")
    set(OPTIX_SMOKE_HDR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/pt_types.h")
    set(OPTIX_SMOKE_IR "${CMAKE_CURRENT_SOURCE_DIR}/../usd_composer/renderer/optix_smoke.optixir")
    set(OPTIX_SMOKE_PTX "${CMAKE_CURRENT_SOURCE_DIR}/../usd_composer/renderer/optix_smoke.ptx")

    add_custom_command(
        OUTPUT "${OPTIX_SMOKE_IR}"
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
            --optix-ir
            --allow-unsupported-compiler
            -use_fast_math
            -arch=sm_75
            -std=c++20
            -ccbin "${CMAKE_CXX_COMPILER}"
            -I "${OptiX_INSTALL_DIR}/include"
            -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
            -o "${OPTIX_SMOKE_IR}"
            "${OPTIX_SMOKE_SRC}"
        DEPENDS "${OPTIX_SMOKE_SRC}" "${OPTIX_SMOKE_HDR}"
        COMMENT "Compiling OptiX-IR device module optix_smoke.optixir"
        VERBATIM
    )

    add_custom_command(
        OUTPUT "${OPTIX_SMOKE_PTX}"
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
            --ptx
            --allow-unsupported-compiler
            -use_fast_math
            -arch=sm_75
            -std=c++20
            -ccbin "${CMAKE_CXX_COMPILER}"
            -I "${OptiX_INSTALL_DIR}/include"
            -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
            -o "${OPTIX_SMOKE_PTX}"
            "${OPTIX_SMOKE_SRC}"
        DEPENDS "${OPTIX_SMOKE_SRC}" "${OPTIX_SMOKE_HDR}"
        COMMENT "Compiling PTX fallback device module optix_smoke.ptx"
        VERBATIM
    )

    add_custom_target(optix_smoke_kernels ALL DEPENDS "${OPTIX_SMOKE_IR}" "${OPTIX_SMOKE_PTX}")

    set(OPTIX_PT_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/optix_rt.cu")
    set(OPTIX_PT_IR "${CMAKE_CURRENT_SOURCE_DIR}/../usd_composer/renderer/optix_rt.optixir")
    set(OPTIX_PT_PTX "${CMAKE_CURRENT_SOURCE_DIR}/../usd_composer/renderer/optix_rt.ptx")
    set(VBO_SYNC_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/vbo_sync.cu")
    set(VBO_SYNC_FATBIN "${CMAKE_CURRENT_SOURCE_DIR}/../usd_composer/renderer/vbo_sync.fatbin")
    set(SVGF_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda_svgf.cu")
    set(SVGF_FATBIN "${CMAKE_CURRENT_SOURCE_DIR}/../usd_composer/renderer/cuda_svgf.fatbin")

    if(UC_MDL_ENABLED)
        set(_mdl_nvcc_flags -D UC_HAS_MDL=1 -I "${MDL_SDK_DIR}/include")
        set(_mdl_nvcc_deps "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mdl_tex_types.h")
    else()
        set(_mdl_nvcc_flags "")
        set(_mdl_nvcc_deps "")
    endif()

    add_custom_command(
        OUTPUT "${OPTIX_PT_IR}"
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
            --optix-ir
            --allow-unsupported-compiler
            -use_fast_math
            -arch=sm_75
            -std=c++20
            -ccbin "${CMAKE_CXX_COMPILER}"
            -I "${OptiX_INSTALL_DIR}/include"
            -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
            ${_mdl_nvcc_flags}
            -o "${OPTIX_PT_IR}"
            "${OPTIX_PT_SRC}"
        DEPENDS "${OPTIX_PT_SRC}" "${OPTIX_SMOKE_HDR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/pt_types.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/restir_di.cuh"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/restir_gi.cuh"
            ${_mdl_nvcc_deps}
        COMMENT "Compiling OptiX-IR device module optix_rt.optixir"
        VERBATIM
    )

    add_custom_command(
        OUTPUT "${OPTIX_PT_PTX}"
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
            --ptx
            --allow-unsupported-compiler
            -use_fast_math
            -arch=sm_75
            -std=c++20
            -ccbin "${CMAKE_CXX_COMPILER}"
            -I "${OptiX_INSTALL_DIR}/include"
            -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
            ${_mdl_nvcc_flags}
            -o "${OPTIX_PT_PTX}"
            "${OPTIX_PT_SRC}"
        DEPENDS "${OPTIX_PT_SRC}" "${OPTIX_SMOKE_HDR}"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/pt_types.h"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/restir_di.cuh"
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/restir_gi.cuh"
            ${_mdl_nvcc_deps}
        COMMENT "Compiling PTX device module optix_rt.ptx"
        VERBATIM
    )

    add_custom_command(
        OUTPUT "${VBO_SYNC_FATBIN}"
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
            --fatbin
            --allow-unsupported-compiler
            -use_fast_math
            -gencode arch=compute_75,code=sm_75
            -gencode arch=compute_80,code=sm_80
            -gencode arch=compute_86,code=sm_86
            -gencode arch=compute_89,code=sm_89
            -gencode arch=compute_90,code=sm_90
            -gencode arch=compute_100,code=sm_100
            -gencode arch=compute_120,code=sm_120
            -gencode arch=compute_120,code=compute_120
            -std=c++20
            -ccbin "${CMAKE_CXX_COMPILER}"
            -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
            -o "${VBO_SYNC_FATBIN}"
            "${VBO_SYNC_SRC}"
        DEPENDS "${VBO_SYNC_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/pt_types.h"
        COMMENT "Compiling CUDA VBO sync fatbin module vbo_sync.fatbin"
        VERBATIM
    )

    add_custom_command(
        OUTPUT "${SVGF_FATBIN}"
        COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
            --fatbin
            --allow-unsupported-compiler
            -use_fast_math
            -gencode arch=compute_75,code=sm_75
            -gencode arch=compute_80,code=sm_80
            -gencode arch=compute_86,code=sm_86
            -gencode arch=compute_89,code=sm_89
            -gencode arch=compute_90,code=sm_90
            -gencode arch=compute_100,code=sm_100
            -gencode arch=compute_120,code=sm_120
            -gencode arch=compute_120,code=compute_120
            -std=c++20
            -ccbin "${CMAKE_CXX_COMPILER}"
            -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
            -o "${SVGF_FATBIN}"
            "${SVGF_SRC}"
        DEPENDS "${SVGF_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/pt_types.h"
        COMMENT "Compiling CUDA Temporal SVGF fatbin module cuda_svgf.fatbin"
        VERBATIM
    )

    set(_pt_kernel_deps "${OPTIX_PT_IR}" "${OPTIX_PT_PTX}" "${VBO_SYNC_FATBIN}" "${SVGF_FATBIN}")
    if(UC_MDL_ENABLED)
        set(MDL_TEX_RT_SRC "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mdl_tex_runtime.cu")
        set(MDL_TEX_RT_PTX "${CMAKE_CURRENT_SOURCE_DIR}/../usd_composer/renderer/mdl_tex_runtime.ptx")
        add_custom_command(
            OUTPUT "${MDL_TEX_RT_PTX}"
            COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}"
                --ptx
                --relocatable-device-code=true
                --allow-unsupported-compiler
                -use_fast_math
                -arch=sm_75
                -std=c++20
                -ccbin "${CMAKE_CXX_COMPILER}"
                -I "${MDL_SDK_DIR}/include"
                -I "${CMAKE_CURRENT_SOURCE_DIR}/kernels"
                -o "${MDL_TEX_RT_PTX}"
                "${MDL_TEX_RT_SRC}"
            DEPENDS "${MDL_TEX_RT_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}/kernels/mdl_tex_types.h"
            COMMENT "Compiling MDL CUDA texture runtime PTX mdl_tex_runtime.ptx"
            VERBATIM
        )
        list(APPEND _pt_kernel_deps "${MDL_TEX_RT_PTX}")
    endif()

    add_custom_target(optix_pt_kernels ALL DEPENDS ${_pt_kernel_deps})
    add_dependencies(usd_composer_native optix_smoke_kernels optix_pt_kernels)
endif()

if(MSVC)
    target_compile_options(usd_composer_native PRIVATE /O2 /arch:AVX2 /fp:precise)
    if(OpenMP_CXX_FOUND)
        target_compile_options(usd_composer_native PRIVATE /openmp)
    endif()
else()
    target_compile_options(usd_composer_native PRIVATE -O3 -mavx2 -mfma)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(usd_composer_native PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()

set_target_properties(usd_composer_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../usd_composer/renderer"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../usd_composer/renderer"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/../usd_composer/renderer"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}/../usd_composer/renderer"
)
