# Build CPU-only PhysX from the SDK source lists without invoking the host
# platform generator, which writes configuration headers into the checkout.
function(physx_web_replace path original replacement)
    file(READ "${sdk}/${path}" source)
    string(REPLACE "${original}" "${replacement}" patched "${source}")
    if(source STREQUAL patched)
        message(FATAL_ERROR "Unexpected PhysX source in ${path}. Use the pinned PhysX 5.8 revision.")
    endif()
    file(CONFIGURE OUTPUT "${PHYSX_ROOT_DIR}/${path}" CONTENT "@patched@" @ONLY)
endfunction()

function(build_web_physx)
    set(PHYSX_ROOT_DIR "${CMAKE_CURRENT_BINARY_DIR}/physx-sdk")
    set(sdk "${KANGENGINE_WEB_PHYSX_ROOT}/physx")
    # These source substitutions target the 5.8.0 SDK layout.
    file(STRINGS "${sdk}/include/foundation/PxPhysicsVersion.h" version_lines
         REGEX "^#define PX_PHYSICS_VERSION_(MAJOR|MINOR|BUGFIX) ")
    list(TRANSFORM version_lines REPLACE "^#define PX_PHYSICS_VERSION_[A-Z]+ +" "")
    if(NOT version_lines STREQUAL "5;8;0")
        message(FATAL_ERROR "KANGENGINE_WEB_PHYSX_ROOT requires the PhysX 5.8.0 source repository")
    endif()
    file(COPY "${sdk}/pvdruntime/include" DESTINATION "${PHYSX_ROOT_DIR}/pvdruntime")
    file(COPY "${sdk}/source" "${sdk}/include"
         DESTINATION "${PHYSX_ROOT_DIR}" PATTERN "PxMath.h" EXCLUDE
         PATTERN "PxHash.h" EXCLUDE PATTERN "FdTempAllocator.cpp" EXCLUDE
         PATTERN "FdUnixThread.cpp" EXCLUDE PATTERN "FdUnixMutex.cpp" EXCLUDE
         PATTERN "GuBV4Build.cpp" EXCLUDE)
    file(COPY "${KANGENGINE_WEB_PHYSX_ROOT}/LICENSE.md"
         DESTINATION "${CMAKE_CURRENT_BINARY_DIR}/licenses/physx")

    # Emscripten uses the SDK's Unix paths but has no glibc symbol versions.
    physx_web_replace(include/foundation/PxMath.h "PX_LINUX_FAMILY && !PX_ARM_FAMILY"
                      "PX_LINUX_FAMILY && !PX_ARM_FAMILY && !PX_EMSCRIPTEN")
    physx_web_replace(source/foundation/unix/FdUnixThread.cpp
                      [[__asm__ __volatile__("pause");]] "return;")
    # The single-threaded runtime has no POSIX real-time priority protocols.
    physx_web_replace(source/foundation/unix/FdUnixMutex.cpp
                      "#if PX_LINUX" "#if PX_LINUX && !PX_EMSCRIPTEN")
    # wasm32 size_t is unsigned long, distinct from both overloads. The BVH
    # stores its invalid pointer sentinel in size_t, which must compare equal.
    physx_web_replace(include/foundation/PxHash.h "#if PX_APPLE_FAMILY"
                      "#if PX_APPLE_FAMILY || PX_EMSCRIPTEN")
    physx_web_replace(source/foundation/FdTempAllocator.cpp
                      "PxU32(size) + sizeof(Chunk) - 1" "PxU32(size + sizeof(Chunk) - 1)")
    physx_web_replace(source/geomutils/src/mesh/GuBV4Build.cpp
                      "0xffffffffffffffff" "SIZE_MAX")

    set(TARGET_BUILD_PLATFORM linux)
    set(PROJECT_CMAKE_FILES_DIR source/compiler/cmake)
    set(PUBLIC_RELEASE 1)
    set(PX_GENERATE_STATIC_LIBRARIES ON)
    set(PHYSX_LINUX_COMPILE_DEFS PX_PUBLIC_RELEASE=1 DISABLE_CUDA_PHYSX
        PX_SUPPORT_PVD=0 PX_SUPPORT_OMNI_PVD=0 PX_NVTX=0 PX_SIMD_DISABLED NDEBUG)
    foreach(component PhysXFoundation LowLevel LowLevelAABB LowLevelDynamics PhysX
                      PhysXCommon PhysXCooking PhysXExtensions SceneQuery
                      SimulationController PhysXPvdSDK PhysXTask)
        include("${PHYSX_ROOT_DIR}/${PROJECT_CMAKE_FILES_DIR}/${component}.cmake")
        target_compile_options(${component} PRIVATE -fno-exceptions -fno-rtti -O2)
    endforeach()
    get_target_property(sources PhysX SOURCES)
    list(FILTER sources EXCLUDE REGEX "/src/gpu/.*cpp$")
    set_property(TARGET PhysX PROPERTY SOURCES "${sources}")
    set_property(TARGET PhysX PROPERTY INTERFACE_LINK_LIBRARIES "")
    set_property(TARGET PhysX PROPERTY LINK_LIBRARIES PhysXPvdSDK PhysXCommon PhysXFoundation)

    add_library(web_physics STATIC
        "${SRC_DIR}/bridge/physics_bridge.cpp"
        "${SRC_DIR}/physics/force_drag_controller.cpp"
        "${SRC_DIR}/physics/physics.cpp"
        "${SRC_DIR}/engine/scene/component/scene_physics_system.cpp"
        "${SRC_DIR}/engine/scene/component/scene_physics_session.cpp"
        "${SRC_DIR}/physics/articulation.cpp"
        "${SRC_DIR}/physics/d6_joint.cpp"
        "${SRC_DIR}/engine/core/app/fixed_step_clock.cpp"
        "${SRC_DIR}/engine/core/app/scene_physics_preview.cpp"
    )
    target_include_directories(web_physics PUBLIC "${SRC_DIR}")
    target_include_directories(web_physics SYSTEM PUBLIC
        "${PHYSX_ROOT_DIR}/include"
        "${glm_SOURCE_DIR}"
        "${eigen_SOURCE_DIR}"
        "${fmt_SOURCE_DIR}/include"
    )
    target_compile_features(web_physics PUBLIC cxx_std_17)
    target_compile_definitions(web_physics PUBLIC
        KANGENGINE_USE_PHYSX
        PX_PHYSX_STATIC_LIB
        ${PHYSX_LINUX_COMPILE_DEFS}
    )
    target_compile_options(web_physics PRIVATE -fexceptions)
    target_link_libraries(web_physics PUBLIC
        PhysXExtensions
        PhysXCooking
        PhysX
        PhysXPvdSDK
        PhysXCommon
        PhysXFoundation
    )

    add_executable(physx_step EXCLUDE_FROM_ALL
        tests/physx_step.cpp
        "${fmt_SOURCE_DIR}/src/format.cc"
    )
    target_link_libraries(physx_step PRIVATE web_physics)
    target_compile_options(physx_step PRIVATE -fexceptions)
    target_link_options(physx_step PRIVATE
        -fexceptions
        -sALLOW_MEMORY_GROWTH=1
        -sSTACK_SIZE=2097152
    )
    set_target_properties(physx_step PROPERTIES SUFFIX ".js")
endfunction()

build_web_physx()
