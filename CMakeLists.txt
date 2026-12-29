cmake_minimum_required(VERSION 3.16)

option(USE_WEBGPU "Enable the Dawn implementation of WebGPUDevice" ON)
# vcpkg resolves optional dependencies during project().
if(USE_WEBGPU)
    list(APPEND VCPKG_MANIFEST_FEATURES webgpu)
endif()
project(KangEngine)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # For vscode-clangd

# Build type configuration
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type (Debug, Release, RelWithDebInfo)" FORCE)
endif()
message(STATUS "----Build Start, type: ${CMAKE_BUILD_TYPE}")

# Compiler flags for different build types
add_library(build_configs INTERFACE)
target_compile_definitions(build_configs INTERFACE
    $<$<CONFIG:Debug>:KE_DEBUG _DEBUG>
    $<$<CONFIG:Release>:KE_NDEBUG NDEBUG>
    $<$<CONFIG:RelWithDebInfo>:KE_NDEBUG NDEBUG>
)
target_compile_options(build_configs INTERFACE
    $<$<CONFIG:Debug>:-O0 -g>
    $<$<CONFIG:Release>:-O3>
    $<$<CONFIG:RelWithDebInfo>:-O2 -g>
)

set(VCPKG_BUILD_TYPE release)
set(ASSETS_DIR "${CMAKE_SOURCE_DIR}/assets")
set(SRC_DIR "${CMAKE_SOURCE_DIR}/src")
set(THIRDPARTY_DIR "${CMAKE_SOURCE_DIR}/third_party")
set(MAIN_DIR "${CMAKE_SOURCE_DIR}/examples")
set(BIND_DIR "${CMAKE_SOURCE_DIR}/bindings")

option(IS_PYTHON_LIB "Build Python bindings" OFF) # Use -DIS_PYTHON_LIB=ON to enable
option(USE_USD "Enable USD support" OFF) # Use -DUSE_USD=ON to enable
option(USE_PHYSX "Enable Physx support" ON) # Use -DUSE_PHYSX=ON to enable
option(USE_CUDA_INTEROP "Enable CUDA/graphics buffer interop when explicitly configured" OFF)
option(KANGENGINE_BUILD_SMOKES "Build C++ smoke-test executables" OFF)
set(KANGENGINE_USD_PROVIDER "local" CACHE STRING "OpenUSD provider: local or vcpkg")
set_property(CACHE KANGENGINE_USD_PROVIDER PROPERTY STRINGS local vcpkg)
set(USD_DIR "$ENV{HOME}/usd_build" CACHE PATH "Local OpenUSD installation prefix")


##### Link pre-compiled libs #####
find_package(Threads REQUIRED)
add_subdirectory(src/engine/core/tasks)
add_library(pre_compiled_ext INTERFACE)

if(USE_USD)
    if(KANGENGINE_USD_PROVIDER STREQUAL "local")
        if(NOT EXISTS "${USD_DIR}")
            message(FATAL_ERROR "USD_DIR path '${USD_DIR}' does not exist")
        endif()
        # pxrConfig.cmake may discover OpenSubdiv and other dependencies that
        # were installed alongside the local OpenUSD build.
        list(PREPEND CMAKE_PREFIX_PATH "${USD_DIR}")
        # A local USD built with classic TBB expects its own <tbb/...> headers.
        if(EXISTS "${USD_DIR}/include/tbb/tbb_stddef.h")
            include_directories(BEFORE SYSTEM "${USD_DIR}/include")
        endif()
        unset(pxr_DIR CACHE)
        find_package(pxr CONFIG REQUIRED PATHS "${USD_DIR}" NO_DEFAULT_PATH)
    elseif(KANGENGINE_USD_PROVIDER STREQUAL "vcpkg")
        find_package(pxr CONFIG REQUIRED)
    else()
        message(FATAL_ERROR
            "KANGENGINE_USD_PROVIDER must be 'local' or 'vcpkg', got '${KANGENGINE_USD_PROVIDER}'"
        )
    endif()

    target_compile_definitions(pre_compiled_ext INTERFACE KANGENGINE_USE_USD)
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_definitions(pre_compiled_ext INTERFACE 
            TBB_USE_ASSERT=0 
            TBB_USE_THREADING_TOOLS=0 
            TBB_USE_PERFORMANCE_WARNINGS=0
        )
    endif()

    target_link_libraries(pre_compiled_ext INTERFACE
        usd
        usdGeom
        usdLux
        usdPhysics
        usdShade
        usdSkel
        sdf
        tf
    )

    message(STATUS "USD support enabled (${KANGENGINE_USD_PROVIDER})")
endif()

if(USE_PHYSX)
    set(physx_DIR "$ENV{HOME}/Physics/PhysX/physx" CACHE PATH "PhysX SDK physx directory")
    if(NOT EXISTS "${physx_DIR}")
        message(FATAL_ERROR "physx_DIR path '${physx_DIR}' does not exist. Please check your Physx build path.")
    endif()
    
    target_compile_definitions(pre_compiled_ext INTERFACE KANGENGINE_USE_PHYSX)
    #set(PHYSX_BUILD_TYPE "checked" CACHE STRING "The build type of PhysX")
    set(PHYSX_BUILD_TYPE "release" CACHE STRING "The build type of PhysX")
    set_property(CACHE PHYSX_BUILD_TYPE PROPERTY STRINGS debug checked profile release)
    if(NOT CMAKE_BUILD_TYPE)
        if(PHYSX_BUILD_TYPE STREQUAL "debug" OR PHYSX_BUILD_TYPE STREQUAL "checked")
            set(CMAKE_BUILD_TYPE "Debug")
        endif()
    endif()
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        message("Building project in debug with PhysX ${PHYSX_BUILD_TYPE} configuration")
        target_compile_definitions(pre_compiled_ext INTERFACE _DEBUG)
    else()
        message("Building project in release configuration with PhysX ${PHYSX_BUILD_TYPE} configuration")
        target_compile_definitions(pre_compiled_ext INTERFACE NDEBUG)
    endif()

    target_include_directories(pre_compiled_ext INTERFACE ${physx_DIR}/include)
    if(APPLE)
        # Assume PhysX 5.8
        set(PHYSX_BIN_PLATFORM "mac.arm64" CACHE STRING "PhysX binary platform directory")
        target_link_directories(pre_compiled_ext INTERFACE "${physx_DIR}/bin/${PHYSX_BIN_PLATFORM}/${PHYSX_BUILD_TYPE}")
    elseif(UNIX)
        # Assume PhysX 5.8
        set(PHYSX_BIN_PLATFORM "linux.clang" CACHE STRING "PhysX binary platform directory")
        target_link_directories(pre_compiled_ext INTERFACE "${physx_DIR}/bin/${PHYSX_BIN_PLATFORM}/${PHYSX_BUILD_TYPE}") # This is the path where PhysX libraries are installed
    else()
        message(FATAL_ERROR "Not support OS setting for PhysX")
    endif()
    message(STATUS "PhysX include dir: ${physx_DIR}/include")
    message(STATUS "PhysX lib dir: ${physx_DIR}/bin/${PHYSX_BIN_PLATFORM}/${PHYSX_BUILD_TYPE}")

    if(APPLE)
        target_link_libraries(pre_compiled_ext INTERFACE
            PhysXExtensions_static_64
            PhysX_static_64
            PhysXCooking_static_64
            PhysXPvdSDK_static_64
            PhysXCommon_static_64
            PhysXFoundation_static_64
            pthread
            dl
        )
    elseif(UNIX)
        target_link_libraries(pre_compiled_ext INTERFACE
            -Wl,--start-group
            PhysXExtensions_static_64
            PhysX_static_64
            PhysXCooking_static_64
            PhysXPvdSDK_static_64
            PhysXCommon_static_64
            PhysXFoundation_static_64
            -Wl,--end-group
            PhysXGpu_64
            pthread
            dl
        )
        target_link_options(pre_compiled_ext INTERFACE
            "-Wl,-rpath,${physx_DIR}/bin/${PHYSX_BIN_PLATFORM}/${PHYSX_BUILD_TYPE}"
        )
    endif()
endif()
##### Link pre-compiled libs END #####

#add_definitions(-DSTB_IMAGE_IMPLEMENTATION)
# STB_IMAGE_IMPLEMENTATION is defined only in src/backend/base/base_utils.cpp
# Do not define it globally to avoid duplicate symbol errors

find_package(OpenGL REQUIRED)
find_package(glfw3 CONFIG REQUIRED)
find_package(glad CONFIG REQUIRED)
find_package(glm CONFIG REQUIRED)
find_package(Stb REQUIRED)
find_package(imgui CONFIG REQUIRED)
find_package(implot CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)
find_package(tinyobjloader CONFIG REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(tinyxml2 CONFIG REQUIRED)
find_package(yaml-cpp CONFIG REQUIRED)
find_package(mikktspace CONFIG REQUIRED)
set(KANGENGINE_HAS_CUDA OFF)
if(UNIX AND NOT APPLE AND USE_CUDA_INTEROP)
    find_package(CUDAToolkit QUIET)
    if(CUDAToolkit_FOUND AND TARGET CUDA::cudart)
        set(KANGENGINE_HAS_CUDA ON)
        enable_language(CUDA)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            # 89 : 40xx graphics card(tested)
            # 86:30xx, 120:50xx, 
            set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90;100;120" CACHE STRING "CUDA architectures for KangEngine CUDA kernels")
        endif()
    else()
        message(FATAL_ERROR "USE_CUDA_INTEROP=ON requires an explicitly configured CUDA Toolkit")
    endif()
endif()
if(IS_PYTHON_LIB)
    # Prefer system Python over vcpkg's Python
    set(Python_FIND_STRATEGY LOCATION)
    find_package(Python COMPONENTS Interpreter Development REQUIRED)
    message(STATUS "Python: ${Python_EXECUTABLE} (${Python_VERSION})")
    find_package(pybind11 CONFIG REQUIRED)
endif()


###### core libs ######
file(GLOB_RECURSE SOURCE_FILES "${SRC_DIR}/*.cpp")
list(REMOVE_ITEM SOURCE_FILES
    "${SRC_DIR}/engine/core/window/linux_dock_icon.cpp"
    "${SRC_DIR}/engine/graphics/backend/webgpu/webgpu_glfw_surface_linux.cpp")
add_library(engine_core STATIC ${SOURCE_FILES})
target_sources(engine_core PRIVATE
    ${THIRDPARTY_DIR}/ufbx/ufbx.c
    ${THIRDPARTY_DIR}/ImGuiFileDialog/ImGuiFileDialog.cpp
    ${THIRDPARTY_DIR}/ImGuizmo/ImGuizmo.cpp
)
set_target_properties(engine_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(engine_core PUBLIC
    ${SRC_DIR}
    ${Stb_INCLUDE_DIR}
)
target_include_directories(engine_core SYSTEM PRIVATE
    ${THIRDPARTY_DIR}/ufbx
    ${THIRDPARTY_DIR}/IconFontCppHeaders
    ${THIRDPARTY_DIR}/ImGuizmo
    ${THIRDPARTY_DIR}/ImViewGuizmo
    ${THIRDPARTY_DIR}/LBFGSpp/include
    ${THIRDPARTY_DIR}/ImGuiFileDialog
)
target_link_libraries(engine_core PUBLIC
    build_configs
    glfw
    glad::glad
    glm::glm
    imgui::imgui
    implot::implot
    fmt::fmt
    tinyobjloader::tinyobjloader
    Eigen3::Eigen
    tinyxml2::tinyxml2
    mikktspace::mikktspace
)
target_link_libraries(engine_core PUBLIC pre_compiled_ext)
target_link_libraries(engine_core PRIVATE ke_onetbb yaml-cpp::yaml-cpp Threads::Threads ${CMAKE_DL_LIBS})
if(APPLE)
    enable_language(OBJCXX)
    target_sources(engine_core PRIVATE
        ${SRC_DIR}/engine/core/window/mac_editor.mm
        ${SRC_DIR}/engine/core/window/mac_dock_icon.mm)
    set_source_files_properties(
        ${SRC_DIR}/engine/core/window/mac_editor.mm
        ${SRC_DIR}/engine/core/window/mac_dock_icon.mm
        PROPERTIES COMPILE_OPTIONS "-std=c++17;-fobjc-arc")
    target_link_libraries(engine_core PRIVATE "-framework AppKit")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(engine_core PRIVATE
        ${SRC_DIR}/engine/core/window/linux_dock_icon.cpp)
endif()
if(USE_WEBGPU)
    if(NOT APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "The native WebGPU backend currently supports macOS and Linux")
    endif()
    find_package(Dawn CONFIG REQUIRED)
    target_compile_definitions(engine_core PUBLIC KANGENGINE_USE_WEBGPU)
    target_link_libraries(engine_core PRIVATE dawn::webgpu_dawn)
    # Dawn's C++ headers use C++20; keep the rest of the engine on C++17.
    set_source_files_properties(
        ${SRC_DIR}/engine/graphics/backend/webgpu/webgpu_device.cpp
        ${SRC_DIR}/engine/graphics/backend/webgpu/webgpu_glfw_surface_linux.cpp
        PROPERTIES COMPILE_OPTIONS "-std=c++20")
    if(APPLE)
        target_sources(engine_core PRIVATE
            ${SRC_DIR}/engine/core/window/mac_display_link.mm
            ${SRC_DIR}/engine/graphics/backend/webgpu/webgpu_glfw_surface_mac.mm)
        set_source_files_properties(
            ${SRC_DIR}/engine/core/window/mac_display_link.mm
            PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
        set_source_files_properties(
            ${SRC_DIR}/engine/graphics/backend/webgpu/webgpu_glfw_surface_mac.mm
            PROPERTIES COMPILE_OPTIONS "-std=c++20")
    elseif(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        target_sources(engine_core PRIVATE
            ${SRC_DIR}/engine/graphics/backend/webgpu/webgpu_glfw_surface_linux.cpp)
    endif()
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # NVML is optional and loaded at runtime: CPU/RAM monitoring and rendering
    # remain available without the toolkit header or NVIDIA driver library.
    find_path(KANGENGINE_NVML_INCLUDE_DIR nvml.h
        HINTS ${CUDAToolkit_INCLUDE_DIRS} /usr/local/cuda/include /opt/cuda/include)
    if(KANGENGINE_NVML_INCLUDE_DIR)
        target_include_directories(engine_core SYSTEM PRIVATE ${KANGENGINE_NVML_INCLUDE_DIR})
        target_compile_definitions(engine_core PRIVATE KANGENGINE_HAS_NVML_HEADER=1)
    endif()
endif()
if(KANGENGINE_HAS_CUDA)
    target_sources(engine_core PRIVATE
        ${SRC_DIR}/engine/graphics/backend/base/cuda_image_kernels.cu
        ${SRC_DIR}/sim/gpu_transform_kernels.cu
        ${SRC_DIR}/physics/physics_gpu_system_kernels.cu
    )
    target_compile_definitions(engine_core PUBLIC
        KANGENGINE_USE_CUDA
        KANGENGINE_USE_CUDA_GL_INTEROP
    )
    target_link_libraries(engine_core PUBLIC CUDA::cudart)
    message(STATUS "CUDA/OpenGL external buffer interop enabled")
endif()
###### core libs END ######

# Executable for KangEngine
#file(GLOB MAIN_FILE "${MAIN_DIR}/base_template.cpp")
#file(GLOB MAIN_FILE "${MAIN_DIR}/test_stl.cpp")
#file(GLOB MAIN_FILE "${MAIN_DIR}/test_xml.cpp")
#file(GLOB MAIN_FILE "${MAIN_DIR}/physx_drop_box.cpp")
#file(GLOB MAIN_FILE "${MAIN_DIR}/test_prims.cpp")
#file(GLOB MAIN_FILE "${MAIN_DIR}/physics/xpbd_cloth.cpp")

# Active PhysX Examples
#file(GLOB MAIN_FILE "${MAIN_DIR}/physics/physx_articulation.cpp")
#file(GLOB MAIN_FILE "${MAIN_DIR}/physics/physx_h1_jointmonkey.cpp")
#file(GLOB MAIN_FILE "${MAIN_DIR}/physics/physx_h1_ragdoll.cpp")
#if(KANGENGINE_HAS_CUDA)
#    set(MAIN_FILE "${MAIN_DIR}/physics/physx_gpu_box_instancing.cpp")
#else()
#    set(MAIN_FILE "${MAIN_DIR}/physics/physx_box_instancing.cpp")
#endif()
#file(GLOB MAIN_FILE "${MAIN_DIR}/physics/physx_h1_instancing.cpp")
#file(GLOB MAIN_FILE "${MAIN_DIR}/view_fbx_character.cpp")
file(GLOB MAIN_FILE "${MAIN_DIR}/physics/physx_mjcf_articulation_gallery.cpp")
#file(GLOB MAIN_FILE "${MAIN_DIR}/view_bvh_character.cpp")
#file(GLOB MAIN_FILE "${MAIN_DIR}/debug_camera_frustum.cpp")

add_executable(${PROJECT_NAME} ${MAIN_FILE})
target_link_libraries(${PROJECT_NAME} PRIVATE engine_core)

add_executable(bvh_load_benchmark EXCLUDE_FROM_ALL
    examples/animation/bvh_load_benchmark.cpp)
target_link_libraries(bvh_load_benchmark PRIVATE engine_core)

add_executable(frame_work_benchmark EXCLUDE_FROM_ALL
    examples/animation/frame_work_benchmark.cpp)
target_link_libraries(frame_work_benchmark PRIVATE engine_core ke_onetbb)

add_executable(pose_update_benchmark EXCLUDE_FROM_ALL
    examples/animation/pose_update_benchmark.cpp)
target_link_libraries(pose_update_benchmark PRIVATE engine_core)

if(USE_WEBGPU)
    add_executable(webgpu_wave EXCLUDE_FROM_ALL examples/rendering/webgpu_wave.cpp)
    target_link_libraries(webgpu_wave PRIVATE engine_core)
endif()

if(KANGENGINE_BUILD_SMOKES)
    file(GLOB_RECURSE KANGENGINE_SMOKE_SOURCES CONFIGURE_DEPENDS
        "${MAIN_DIR}/smokes/*.cpp")
    foreach(SMOKE_SOURCE IN LISTS KANGENGINE_SMOKE_SOURCES)
        get_filename_component(SMOKE_TARGET "${SMOKE_SOURCE}" NAME_WE)
        if(SMOKE_TARGET STREQUAL "usd_layer_smoke" AND NOT USE_USD)
            continue()
        endif()
        if(SMOKE_TARGET MATCHES "^webgpu_" AND NOT USE_WEBGPU)
            continue()
        endif()
        if((SMOKE_TARGET STREQUAL "cuda_gl_buffer_interop_smoke" OR
            SMOKE_TARGET STREQUAL "physx_gpu_step_smoke") AND
           NOT KANGENGINE_HAS_CUDA)
            continue()
        endif()
        add_executable(${SMOKE_TARGET} "${SMOKE_SOURCE}")
        target_link_libraries(${SMOKE_TARGET} PRIVATE engine_core)
        if(SMOKE_TARGET STREQUAL "mouse_selection_smoke")
            target_include_directories(${SMOKE_TARGET} SYSTEM PRIVATE ${THIRDPARTY_DIR}/ImGuizmo)
        endif()
        set_property(TARGET ${SMOKE_TARGET} PROPERTY FOLDER "smokes")
    endforeach()
endif()

# Define asset path macro for C++ executable
target_compile_definitions(${PROJECT_NAME} PRIVATE
    KANGENGINE_ASSETS_ROOT="${CMAKE_SOURCE_DIR}/assets"
)

# Python Module for pybind11
if(IS_PYTHON_LIB)
    set(PYTHON_MODULE_NAME "_kangengine")
    set(PYTHON_PACKAGE_NAME "kangengine")
    set(KANGENGINE_PYTHON_OUTPUT_DIR
        "${CMAKE_SOURCE_DIR}/python/${PYTHON_PACKAGE_NAME}"
        CACHE PATH "Output directory for the Python extension and its assets"
    )
    set(PYTHON_DL_DIR "${KANGENGINE_PYTHON_OUTPUT_DIR}")
    #file(GLOB_RECURSE PYBIND_SOURCE_FILES "${BIND_DIR}/*.cpp")
    file(GLOB PYBIND_SOURCE_FILES
        "${BIND_DIR}/module.cpp"
        "${BIND_DIR}/bind_core.cpp"
        "${BIND_DIR}/bind_tasks.cpp"
        "${BIND_DIR}/bind_texture_batch.cpp"
        "${BIND_DIR}/bind_scene_import.cpp"
        "${BIND_DIR}/bind_sim_buffer.cpp"
        "${BIND_DIR}/bind_render.cpp"
        "${BIND_DIR}/bind_material.cpp"
        "${BIND_DIR}/bind_geometry.cpp"
        "${BIND_DIR}/bind_animation.cpp"
        "${BIND_DIR}/bind_scene.cpp"
        "${BIND_DIR}/bind_scene_input.cpp"
        "${BIND_DIR}/bind_asset.cpp"
        "${BIND_DIR}/bind_articulation_desc.cpp"
        "${BIND_DIR}/bind_sim_visual.cpp"
        "${BIND_DIR}/bind_physics.cpp"
        "${BIND_DIR}/bind_physics_gpu.cpp"
        "${BIND_DIR}/bind_scene_render.cpp"
        "${BIND_DIR}/bind_animation_visual.cpp"
        "${BIND_DIR}/bind_viewer.cpp"
    )
    message(STATUS "PY_SOURCE: ${PYBIND_SOURCE_FILES}")
    
    Python_add_library(${PYTHON_MODULE_NAME} MODULE
        ${PYBIND_SOURCE_FILES}
    )
    target_include_directories(${PYTHON_MODULE_NAME} SYSTEM PRIVATE
        ${THIRDPARTY_DIR}/IconFontCppHeaders
    )
    # Define asset path macro for python lib
    target_compile_definitions(${PYTHON_MODULE_NAME} PRIVATE
        KANGENGINE_ASSETS_ROOT="${PYTHON_DL_DIR}/assets"
    )
    
    target_link_libraries(${PYTHON_MODULE_NAME} PRIVATE
        engine_core
        pybind11::headers   
    )

    set_target_properties(${PYTHON_MODULE_NAME} PROPERTIES
        PREFIX ""
        SUFFIX ".so"
        LIBRARY_OUTPUT_DIRECTORY "${PYTHON_DL_DIR}"  # Unix
        # RUNTIME_OUTPUT_DIRECTORY "${PYTHON_DL_DIR}"  # Windows
        INTERPROCEDURAL_OPTIMIZATION ON
        CXX_VISIBILITY_PRESET default
        VISIBILITY_INLINES_HIDDEN ON
    )

    set(KANGENGINE_LICENSE_PROJECTS
        glm fmt eigen3 tinyobjloader tinyxml2 yaml-cpp ufbx mikktspace
        stb tbb pybind11 glad glfw3 imgui imguizmo implot
        LBFGSpp IconFontCppHeaders ImGuiFileDialog ImViewGuizmo)
    if(USE_USD)
        list(APPEND KANGENGINE_LICENSE_PROJECTS OpenUSD zlib)
    endif()
    if(USE_PHYSX)
        list(APPEND KANGENGINE_LICENSE_PROJECTS PhysX)
    endif()
    set(KANGENGINE_WEBGPU_BACKEND "")
    if(USE_WEBGPU)
        list(APPEND KANGENGINE_LICENSE_PROJECTS dawn)
        if(APPLE)
            set(KANGENGINE_WEBGPU_BACKEND "metal")
        else()
            set(KANGENGINE_WEBGPU_BACKEND "vulkan")
        endif()
    endif()
    # Record optional static dependencies for wheel validation.
    file(WRITE "${PYTHON_DL_DIR}/_build_config.json"
        "{\"webgpu_backend\": \"${KANGENGINE_WEBGPU_BACKEND}\"}\n")
    set(KANGENGINE_LICENSE_FILES)
    foreach(dependency IN LISTS KANGENGINE_LICENSE_PROJECTS)
        set(notice_dir "${CMAKE_SOURCE_DIR}/licenses/${dependency}")
        configure_file("${notice_dir}/LICENSE"
            "${PYTHON_DL_DIR}/licenses/${dependency}/LICENSE" COPYONLY)
        list(APPEND KANGENGINE_LICENSE_FILES "${dependency}/LICENSE")
        file(GLOB additional_notices CONFIGURE_DEPENDS "${notice_dir}/NOTICE*")
        foreach(notice IN LISTS additional_notices)
            get_filename_component(notice_name "${notice}" NAME)
            configure_file("${notice}"
                "${PYTHON_DL_DIR}/licenses/${dependency}/${notice_name}" COPYONLY)
            list(APPEND KANGENGINE_LICENSE_FILES "${dependency}/${notice_name}")
        endforeach()
    endforeach()
    configure_file("${CMAKE_SOURCE_DIR}/licenses/versions.json"
        "${PYTHON_DL_DIR}/licenses/versions.json" COPYONLY)
    # Include linked dependencies even when their code is statically embedded.
    string(REPLACE ";" "\n" KANGENGINE_LICENSE_MANIFEST "${KANGENGINE_LICENSE_FILES}")
    file(WRITE "${PYTHON_DL_DIR}/licenses/manifest.txt" "${KANGENGINE_LICENSE_MANIFEST}\n")

    set(PYTHON_ASSETS_DIR "${PYTHON_DL_DIR}/assets")
    if(EXISTS "${PYTHON_ASSETS_DIR}" OR IS_SYMLINK "${PYTHON_ASSETS_DIR}")
        file(REMOVE_RECURSE "${PYTHON_ASSETS_DIR}")
    endif()
    file(MAKE_DIRECTORY "${PYTHON_ASSETS_DIR}")
    file(COPY "${ASSETS_DIR}/"
        DESTINATION "${PYTHON_ASSETS_DIR}"
        PATTERN ".git" EXCLUDE
        PATTERN "external" EXCLUDE
    )
    # Shader and UI asset edits do not trigger a module relink.
    add_custom_target(sync_python_ui_assets
        COMMAND "${Python_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/python/scripts/sync_ui_assets.py"
            "${ASSETS_DIR}" "${PYTHON_ASSETS_DIR}"
        VERBATIM)
    add_dependencies(${PYTHON_MODULE_NAME} sync_python_ui_assets)
    # cmake --build build/release --target install
    install(DIRECTORY "${ASSETS_DIR}/" 
        DESTINATION "${PYTHON_ASSETS_DIR}"
        PATTERN "external" EXCLUDE)
    install(TARGETS ${PYTHON_MODULE_NAME}
        LIBRARY  DESTINATION ${PYTHON_DL_DIR}
    )
endif()
