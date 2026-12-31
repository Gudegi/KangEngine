# Select the shared engine sources that can run without a desktop window or OpenGL.
set(SCENE_DIR "${SRC_DIR}/engine/scene")
set(RENDERER_DIR "${GRAPHICS_DIR}/renderer")

set(VIEWER_SOURCES
    # Browser viewer
    src/main.cpp
    src/scene_input.cpp
    src/scene_editor.cpp
    src/asset_input.cpp
    src/scene_playback.cpp
    src/cube_fixture.cpp
    src/viewer_panels.cpp
    "${SRC_DIR}/engine/core/app/interaction_controller.cpp"
    "${THIRDPARTY_DIR}/ImGuizmo/ImGuizmo.cpp"

    # Asset import and animation
    "${SRC_DIR}/asset/mesh_loader.cpp"
    "${SRC_DIR}/asset/ply_loader.cpp"
    "${SRC_DIR}/asset/fbx_loader.cpp"
    "${SRC_DIR}/asset/mjcf_loader.cpp"
    "${SRC_DIR}/asset/urdf_loader.cpp"
    "${SRC_DIR}/animation/skeleton_tree.cpp"
    "${SRC_DIR}/animation/skeleton_state.cpp"
    "${SRC_DIR}/animation/skeleton_fk.cpp"
    "${SRC_DIR}/animation/skeleton_motion.cpp"
    "${SRC_DIR}/animation/skinning.cpp"
    "${SRC_DIR}/bridge/articulation_visual_bridge.cpp"

    # Scene creation and render registration
    "${SCENE_DIR}/io/scene_archive.cpp"
    "${SCENE_DIR}/native/native_scene.cpp"
    "${SCENE_DIR}/component/scene_render_system.cpp"

    # Import dependencies
    "${tinyxml_SOURCE_DIR}/tinyxml2.cpp"
    "${fmt_SOURCE_DIR}/src/format.cc"
    "${THIRDPARTY_DIR}/ufbx/ufbx.c"

    # ImGui and shared panels
    "${imgui_SOURCE_DIR}/imgui.cpp"
    "${imgui_SOURCE_DIR}/imgui_draw.cpp"
    "${imgui_SOURCE_DIR}/imgui_tables.cpp"
    "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
    "${SRC_DIR}/engine/core/ui/imgui_rhi_renderer.cpp"
    "${SRC_DIR}/engine/core/ui/panel_layout.cpp"
    "${SRC_DIR}/engine/core/ui/sequencer_widget.cpp"
    "${SRC_DIR}/engine/core/ui/renderer_widgets.cpp"

    # Geometry processing and graphics backends
    "${mikktspace_SOURCE_DIR}/mikktspace.c"
    "${GRAPHICS_DIR}/backend/base/base_utils.cpp"
    "${GRAPHICS_DIR}/backend/base/profile_types.cpp"
    "${GRAPHICS_DIR}/backend/base/shader_preprocessor.cpp"
    "${GRAPHICS_DIR}/backend/webgpu/webgpu_device.cpp"
    "${GRAPHICS_DIR}/backend/webgpu/webgpu_framebuffer.cpp"
    "${GRAPHICS_DIR}/backend/webgpu/webgpu_image_texture.cpp"

    # Renderer
    "${RENDERER_DIR}/renderer.cpp"
    "${RENDERER_DIR}/renderer_profiler.cpp"
    "${RENDERER_DIR}/rasterizer.cpp"
    "${RENDERER_DIR}/frustum_culling_pass.cpp"
    "${RENDERER_DIR}/mesh_instancer.cpp"
    "${RENDERER_DIR}/shader_library.cpp"
    "${RENDERER_DIR}/raster_pipeline_library.cpp"
    "${RENDERER_DIR}/forward_pass.cpp"
    "${RENDERER_DIR}/shadow_pass.cpp"
    "${RENDERER_DIR}/skybox_pass.cpp"
    "${RENDERER_DIR}/picking_pass.cpp"
    "${RENDERER_DIR}/selection_mask_pass.cpp"
    "${RENDERER_DIR}/selection_outline_processor.cpp"
    "${RENDERER_DIR}/post_processor.cpp"
    "${RENDERER_DIR}/debug_renderer.cpp"
    "${RENDERER_DIR}/text_renderer.cpp"
    "${RENDERER_DIR}/render_backend/render_text_data.cpp"
    "${RENDERER_DIR}/render_backend/native/native_render_system.cpp"
    "${RENDERER_DIR}/render_backend/native/native_render_extension.cpp"

    # Scene graph and components
    "${SCENE_DIR}/types/camera.cpp"
    "${SCENE_DIR}/native/prim.cpp"
    "${SCENE_DIR}/native/xform_token.cpp"
    "${SCENE_DIR}/prim_path.cpp"
    "${SCENE_DIR}/scene_resource_manager.cpp"
    "${SCENE_DIR}/render/scene_render_bridge.cpp"
    "${SCENE_DIR}/render/render_scene_data_collector.cpp"
    "${SCENE_DIR}/component/transform_component.cpp"
    "${SCENE_DIR}/component/render_component.cpp"
    "${SCENE_DIR}/component/mesh_component.cpp"
    "${SCENE_DIR}/component/material_binding_component.cpp"
    "${SCENE_DIR}/component/resource_component.cpp"
    "${SCENE_DIR}/component/selection_component.cpp"
    "${SCENE_DIR}/component/light_component.cpp"
    "${SCENE_DIR}/component/camera_component.cpp"
    "${SCENE_DIR}/component/articulation_component.cpp"
    "${SCENE_DIR}/component/articulation_binding_component.cpp"
    "${SCENE_DIR}/component/collision_shape_component.cpp"
    "${SCENE_DIR}/component/rigid_body_component.cpp"

    # Geometry
    "${SRC_DIR}/geometry/bounds.cpp"
    "${SRC_DIR}/geometry/mesh_bvh.cpp"
    "${SRC_DIR}/geometry/primitive_mesh.cpp"
)

if(NOT KANGENGINE_WEB_PHYSX_ROOT)
    set(GALLERY_SOURCES
        examples/render_prim_scene.cpp
        examples/view_pbr.cpp
        examples/view_pbr_studio.cpp
        examples/view_motion.cpp
        examples/motion_matching_g1.cpp
        "${SRC_DIR}/animation/articulation_motion.cpp"
        "${SRC_DIR}/animation/articulation_motion_mapper.cpp"
        "${SRC_DIR}/animation/motion_matching_search.cpp"
        "${SRC_DIR}/animation/skeleton_motion_player.cpp"
        "${SRC_DIR}/animation/skeleton_pose_smoother.cpp"
    )
else()
    set(GALLERY_SOURCES
        examples/sim_world_minimal.cpp
        examples/sim_world_multi_env.cpp
        examples/mjcf_dof_control.cpp
    )
endif()
