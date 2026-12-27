cmake_minimum_required(VERSION 3.24)
project(KangEngineWeb LANGUAGES C CXX)

get_filename_component(ENGINE_ROOT ".." ABSOLUTE)
set(ASSETS_DIR "${ENGINE_ROOT}/assets")
set(SRC_DIR "${ENGINE_ROOT}/src")
set(THIRDPARTY_DIR "${ENGINE_ROOT}/third_party")
set(GRAPHICS_DIR "${SRC_DIR}/engine/graphics")

set(KANGENGINE_WEB_PHYSX_ROOT "" CACHE PATH "Optional PhysX 5.8 source repository root")

##### Web toolchain and dependencies #####
if(NOT EMSCRIPTEN)
    message(FATAL_ERROR "Configure this directory with emcmake and Emscripten 5.0.2")
endif()

set(EMDAWNWEBGPU_PORT "" CACHE FILEPATH "Pinned Emdawnwebgpu emdawnwebgpu.port.py")
if(NOT EXISTS "${EMDAWNWEBGPU_PORT}")
    message(FATAL_ERROR "Set EMDAWNWEBGPU_PORT to the v20260423.175430 port")
endif()

get_filename_component(EMDAWNWEBGPU_DIR "${EMDAWNWEBGPU_PORT}" DIRECTORY)
file(READ "${EMDAWNWEBGPU_DIR}/VERSION.txt" EMDAWNWEBGPU_VERSION)
if(NOT EMDAWNWEBGPU_VERSION MATCHES "Dawn release v20260423\\.175430 ")
    message(FATAL_ERROR "This target requires Emdawnwebgpu v20260423.175430")
endif()

include(cmake/Dependencies.cmake)

###### Scene viewer ######
include(cmake/ViewerSources.cmake)
add_executable(scene_viewer ${VIEWER_SOURCES})
target_link_libraries(scene_viewer PRIVATE yaml-cpp::yaml-cpp)
set_target_properties(scene_viewer PROPERTIES SUFFIX ".js")

target_include_directories(scene_viewer PRIVATE
    "${SRC_DIR}"
)
target_include_directories(scene_viewer SYSTEM PRIVATE
    "${THIRDPARTY_DIR}/IconFontCppHeaders"
    "${THIRDPARTY_DIR}/ImGuizmo"
    "${THIRDPARTY_DIR}/ImViewGuizmo"
    "${glm_SOURCE_DIR}"
    "${stb_SOURCE_DIR}"
    "${mikktspace_SOURCE_DIR}"
    "${imgui_SOURCE_DIR}"
    "${tinyobj_SOURCE_DIR}"
    "${tinyxml_SOURCE_DIR}"
    "${THIRDPARTY_DIR}/ufbx"
    "${fmt_SOURCE_DIR}/include"
    "${eigen_SOURCE_DIR}"
)

target_compile_features(scene_viewer PRIVATE cxx_std_17)
target_compile_definitions(scene_viewer PRIVATE KANGENGINE_USE_WEBGPU)

# Only the translation units that include Dawn headers require C++20.
set_source_files_properties(
    src/main.cpp
    "${GRAPHICS_DIR}/backend/webgpu/webgpu_device.cpp"
    PROPERTIES COMPILE_OPTIONS "-std=c++20"
)

target_compile_options(scene_viewer PRIVATE
    "--use-port=${EMDAWNWEBGPU_PORT}"
    -fexceptions
)
target_link_options(scene_viewer PRIVATE
    "--use-port=${EMDAWNWEBGPU_PORT}"
    -fexceptions
    -sALLOW_MEMORY_GROWTH=1
    -sEXIT_RUNTIME=0
    "-sASSERTIONS=$<IF:$<CONFIG:Debug>,1,0>"
    "-sEXPORTED_FUNCTIONS=['_main','_malloc','_free']"
    -sSTACK_SIZE=2097152
    "-sEXPORTED_RUNTIME_METHODS=['HEAPU8','FS']"
)

if(KANGENGINE_WEB_PHYSX_ROOT)
    include(cmake/PhysX.cmake)
    target_sources(scene_viewer PRIVATE src/physics_runtime.cpp)
    target_link_libraries(scene_viewer PRIVATE web_physics)
endif()
###### Scene viewer END ######

##### Browser assets #####
# Preserve engine-relative paths in the Emscripten virtual filesystem.
set(WEB_UI_ASSETS
    branding/favicon-512.png
    fonts/Roboto/Roboto-Regular.ttf
    fonts/Roboto/Roboto-Medium.ttf
    fonts/Roboto/Roboto-Bold.ttf
    fonts/godoFont/GodoM.ttf
    fonts/IconFont/fa-solid-900.ttf
)
set(WEB_SHADER_DIR "shaders/rhi/webgpu")
foreach(asset IN ITEMS ${WEB_SHADER_DIR} ${WEB_UI_ASSETS})
    target_link_options(scene_viewer PRIVATE "--preload-file=${ASSETS_DIR}/${asset}@/assets/${asset}")
endforeach()

# Repackage shader and UI edits even when no C++ object needs rebuilding.
file(GLOB_RECURSE WEB_SHADERS CONFIGURE_DEPENDS "${ASSETS_DIR}/${WEB_SHADER_DIR}/*.wgsl")
list(TRANSFORM WEB_UI_ASSETS PREPEND "${ASSETS_DIR}/" OUTPUT_VARIABLE WEB_UI_FILES)
set_property(TARGET scene_viewer APPEND PROPERTY LINK_DEPENDS ${WEB_SHADERS} ${WEB_UI_FILES})

configure_file(index.html index.html COPYONLY)
configure_file(scene_input.js scene_input.js COPYONLY)

##### Licenses #####
file(COPY "${ENGINE_ROOT}/LICENSE" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
set(KANGENGINE_LICENSE_PROJECTS
    glm stb IconFontCppHeaders ImViewGuizmo mikktspace dawn
    imguizmo tinyobjloader tinyxml2 ufbx fmt eigen3 yaml-cpp
)
foreach(dependency IN LISTS KANGENGINE_LICENSE_PROJECTS)
    file(COPY "${ENGINE_ROOT}/licenses/${dependency}" DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/licenses")
endforeach()

configure_file("${ASSETS_DIR}/fonts/Roboto/LICENSE.txt"
    "licenses/Roboto/LICENSE.txt" COPYONLY)
file(COPY "${ASSETS_DIR}/fonts/godoFont/license.txt"
    DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/licenses/godoFont")
configure_file("${ASSETS_DIR}/fonts/IconFont/LICENSE.txt"
    "licenses/FontAwesome/LICENSE.txt" COPYONLY)
file(COPY "${EMSCRIPTEN_ROOT_PATH}/LICENSE"
    DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/licenses/emscripten")
file(COPY "${imgui_SOURCE_DIR}/LICENSE.txt"
    DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/licenses/imgui")
