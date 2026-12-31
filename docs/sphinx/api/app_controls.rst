Window, input and playback
==========================

Use these controls on the App thread after initialization. Start with :doc:`Hello App <../guide/getting_started/HELLO_APP>` for the complete lifecycle. For the main Python wrappers see :doc:`python`.

Native App controls
-------------------

.. autoclass:: kangengine.ColorType
   :no-members:

.. autoclass:: kangengine.GizmoOperation
   :no-members:

.. autoclass:: kangengine.GizmoSpace
   :no-members:

.. autoclass:: kangengine.InteractionMode
   :no-members:

.. autoclass:: kangengine.UILayoutMode
   :no-members:

.. automethod:: kangengine.App.active_scene_camera_path

.. automethod:: kangengine.App.add_renderable

.. automethod:: kangengine.App.add_skinned_renderable

.. automethod:: kangengine.App.check_error

.. automethod:: kangengine.App.clear_active_scene_camera

.. automethod:: kangengine.App.clear_debug_lines

.. automethod:: kangengine.App.clear_debug_points

.. automethod:: kangengine.App.clear_screen_text

.. automethod:: kangengine.App.clear_selection

.. automethod:: kangengine.App.clear_world_text

.. automethod:: kangengine.App.consume_simulation_step

.. automethod:: kangengine.App.consume_video_recording_toggle_requested

.. automethod:: kangengine.App.get_camera

.. automethod:: kangengine.App.get_camera_move_speed

.. automethod:: kangengine.App.get_delta_time

.. automethod:: kangengine.App.get_dropped_wall_time

.. automethod:: kangengine.App.get_external_force_drag_enabled

.. automethod:: kangengine.App.get_fixed_update_hz

.. automethod:: kangengine.App.get_frame_capture_active

.. automethod:: kangengine.App.get_gizmo_operation

.. automethod:: kangengine.App.get_gizmo_space

.. automethod:: kangengine.App.get_graphics_device

.. automethod:: kangengine.App.get_height

.. automethod:: kangengine.App.get_interaction_mode

.. automethod:: kangengine.App.get_max_catch_up_steps

.. automethod:: kangengine.App.get_max_frame_delta

.. automethod:: kangengine.App.get_projection_matrix

.. automethod:: kangengine.App.get_render_height

.. automethod:: kangengine.App.get_render_hz

.. automethod:: kangengine.App.get_render_width

.. automethod:: kangengine.App.get_scene_render_system

.. automethod:: kangengine.App.get_scene_resource_manager

.. automethod:: kangengine.App.get_selection

.. automethod:: kangengine.App.get_simulation_hotkeys_enabled

.. automethod:: kangengine.App.get_ui_layout_mode

.. automethod:: kangengine.App.get_ui_scale

.. automethod:: kangengine.App.get_view_matrix

.. automethod:: kangengine.App.get_vsync

.. automethod:: kangengine.App.get_width

.. automethod:: kangengine.App.has_active_scene_camera

.. automethod:: kangengine.App.has_selection

.. automethod:: kangengine.App.is_key_pressed

.. automethod:: kangengine.App.is_simulation_paused

.. automethod:: kangengine.App.log_debug_axes

.. automethod:: kangengine.App.log_debug_lines

.. automethod:: kangengine.App.log_debug_points

.. automethod:: kangengine.App.on_force_drag_begin

.. automethod:: kangengine.App.on_force_drag_end

.. automethod:: kangengine.App.on_force_drag_update

.. automethod:: kangengine.App.on_ray_pick_hover

.. automethod:: kangengine.App.on_ray_picked

.. automethod:: kangengine.App.poll_ui_image

.. automethod:: kangengine.App.ray_pick

.. automethod:: kangengine.App.read_rgb_pixels_resized

.. automethod:: kangengine.App.remove_all_debug

.. automethod:: kangengine.App.remove_debug

.. automethod:: kangengine.App.remove_prim

.. automethod:: kangengine.App.remove_screen_text

.. automethod:: kangengine.App.remove_world_text

.. automethod:: kangengine.App.request_close

.. automethod:: kangengine.App.request_simulation_step

.. automethod:: kangengine.App.request_ui_image

.. automethod:: kangengine.App.reset_remote_input

.. automethod:: kangengine.App.select_prim

.. automethod:: kangengine.App.send_key_event

.. automethod:: kangengine.App.send_pointer_event

.. automethod:: kangengine.App.send_text_input

.. automethod:: kangengine.App.set_active_scene_camera

.. automethod:: kangengine.App.set_background_color

.. automethod:: kangengine.App.set_bloom

.. automethod:: kangengine.App.set_camera_move_speed

.. automethod:: kangengine.App.set_debug_visible

.. automethod:: kangengine.App.set_exposure

.. automethod:: kangengine.App.set_external_force_drag_enabled

.. automethod:: kangengine.App.set_fixed_update_hz

.. automethod:: kangengine.App.set_frame_capture_active

.. automethod:: kangengine.App.set_gamma

.. automethod:: kangengine.App.set_gizmo_operation

.. automethod:: kangengine.App.set_gizmo_space

.. automethod:: kangengine.App.set_ground_style

.. automethod:: kangengine.App.set_interaction_mode

.. automethod:: kangengine.App.set_light_ambient

.. automethod:: kangengine.App.set_light_color

.. automethod:: kangengine.App.set_light_direction

.. automethod:: kangengine.App.set_light_intensity

.. automethod:: kangengine.App.set_max_catch_up_steps

.. automethod:: kangengine.App.set_max_frame_delta

.. automethod:: kangengine.App.set_renderable_alpha_mode

.. automethod:: kangengine.App.set_renderable_casts_shadow

.. automethod:: kangengine.App.set_renderable_colors

.. automethod:: kangengine.App.set_renderable_double_sided

.. automethod:: kangengine.App.set_renderable_texture

.. automethod:: kangengine.App.set_screen_text

.. automethod:: kangengine.App.set_screen_text_hidden

.. automethod:: kangengine.App.set_screen_text_position

.. automethod:: kangengine.App.set_screen_text_string

.. automethod:: kangengine.App.set_simulation_paused

.. automethod:: kangengine.App.set_skybox

.. automethod:: kangengine.App.set_tone_map

.. automethod:: kangengine.App.set_ui_layout_mode

.. automethod:: kangengine.App.set_vsync

.. automethod:: kangengine.App.set_world_text

.. automethod:: kangengine.App.set_world_text_hidden

.. automethod:: kangengine.App.set_world_text_position

.. automethod:: kangengine.App.set_world_text_string

.. automethod:: kangengine.App.update_renderable_geometry

.. automethod:: kangengine.App.update_renderable_skinning_matrices

.. automethod:: kangengine.App.update_renderable_transforms

.. automethod:: kangengine.App.write_pixels_png

Fixed simulation clock
----------------------

.. autoclass:: kangengine.FixedStepClock
   :no-members:

.. automethod:: kangengine.FixedStepClock.advance

.. automethod:: kangengine.FixedStepClock.get_accumulator

.. automethod:: kangengine.FixedStepClock.get_dropped_wall_time

.. automethod:: kangengine.FixedStepClock.get_max_catch_up_steps

.. automethod:: kangengine.FixedStepClock.get_max_frame_delta

.. automethod:: kangengine.FixedStepClock.get_step_hz

.. automethod:: kangengine.FixedStepClock.get_step_interval

.. automethod:: kangengine.FixedStepClock.is_paused

.. automethod:: kangengine.FixedStepClock.request_single_step

.. automethod:: kangengine.FixedStepClock.reset

.. automethod:: kangengine.FixedStepClock.set_max_catch_up_steps

.. automethod:: kangengine.FixedStepClock.set_max_frame_delta

.. automethod:: kangengine.FixedStepClock.set_paused

.. automethod:: kangengine.FixedStepClock.set_step_hz

Motion sequencer
----------------

.. autoclass:: kangengine.MotionSequencerPanel
   :no-members:

.. automethod:: kangengine.MotionSequencerPanel.build_panel

.. automethod:: kangengine.MotionSequencerPanel.clear_loop_range

.. automethod:: kangengine.MotionSequencerPanel.clear_motions

.. automethod:: kangengine.MotionSequencerPanel.current_frame

.. automethod:: kangengine.MotionSequencerPanel.current_time

.. automethod:: kangengine.MotionSequencerPanel.duration

.. automethod:: kangengine.MotionSequencerPanel.handle_playback_shortcuts

.. automethod:: kangengine.MotionSequencerPanel.is_playing

.. automethod:: kangengine.MotionSequencerPanel.legend_width

.. automethod:: kangengine.MotionSequencerPanel.loop

.. automethod:: kangengine.MotionSequencerPanel.loop_range

.. automethod:: kangengine.MotionSequencerPanel.set_current_frame

.. automethod:: kangengine.MotionSequencerPanel.set_current_time

.. automethod:: kangengine.MotionSequencerPanel.set_folded

.. automethod:: kangengine.MotionSequencerPanel.set_legend_width

.. automethod:: kangengine.MotionSequencerPanel.set_loop

.. automethod:: kangengine.MotionSequencerPanel.set_loop_range

.. automethod:: kangengine.MotionSequencerPanel.set_motion

.. automethod:: kangengine.MotionSequencerPanel.set_motions

.. automethod:: kangengine.MotionSequencerPanel.set_overlay

.. automethod:: kangengine.MotionSequencerPanel.set_overlay_width_ratio

.. automethod:: kangengine.MotionSequencerPanel.set_playing

.. automethod:: kangengine.MotionSequencerPanel.set_playing_changed_callback

.. automethod:: kangengine.MotionSequencerPanel.set_show_progress_bar

.. automethod:: kangengine.MotionSequencerPanel.set_time_scale

.. automethod:: kangengine.MotionSequencerPanel.set_transparent

.. automethod:: kangengine.MotionSequencerPanel.set_ui_scale

.. automethod:: kangengine.MotionSequencerPanel.time_scale

.. automethod:: kangengine.MotionSequencerPanel.ui_scale

Keyboard and gamepad input
--------------------------

.. autoclass:: kangengine.input.Gamepad
   :no-members:

.. autoclass:: kangengine.input.GamepadState
   :no-members:

.. autoclass:: kangengine.input.GamepadVisualizer
   :no-members:

.. autoclass:: kangengine.input.Input
   :no-members:

.. autoclass:: kangengine.input.Keyboard
   :no-members:

.. autoclass:: kangengine.input.KeyboardVisualizer
   :no-members:

.. autoclass:: kangengine.input.LocomotionInput
   :no-members:

.. automethod:: kangengine.input.Gamepad.get_left_joystick

.. automethod:: kangengine.input.Gamepad.get_right_joystick

.. automethod:: kangengine.input.Gamepad.state

.. automethod:: kangengine.input.GamepadVisualizer.draw

.. automethod:: kangengine.input.Input.gamepad

.. automethod:: kangengine.input.Keyboard.down

.. automethod:: kangengine.input.Keyboard.pressed

.. automethod:: kangengine.input.Keyboard.released

.. automethod:: kangengine.input.KeyboardVisualizer.draw

.. automethod:: kangengine.input.KeyboardVisualizer.draw_key

.. automethod:: kangengine.input.LocomotionInput.sample

Capture and recording
---------------------

.. autoclass:: kangengine.recording.VideoCaptureController
   :no-members:

.. automethod:: kangengine.recording.VideoCaptureController.close

.. automethod:: kangengine.recording.VideoCaptureController.configure

.. automethod:: kangengine.recording.VideoCaptureController.on_frame_rendered

.. automethod:: kangengine.recording.VideoCaptureController.recording_fps

.. automethod:: kangengine.recording.VideoCaptureController.recording_resolution

.. automethod:: kangengine.recording.VideoCaptureController.set_max_resolution

.. automethod:: kangengine.recording.VideoCaptureController.start

.. automethod:: kangengine.recording.VideoCaptureController.stop

.. automethod:: kangengine.recording.VideoCaptureController.toggle

.. automethod:: kangengine.recording.VideoRecorder.add_frame

.. automethod:: kangengine.recording.VideoRecorder.clear

.. automethod:: kangengine.recording.VideoRecorder.close

.. automethod:: kangengine.recording.VideoRecorder.get_fps

.. automethod:: kangengine.recording.VideoRecorder.get_frames

.. automethod:: kangengine.recording.VideoRecorder.get_num_frames

.. automethod:: kangengine.recording.VideoRecorder.get_resolution

.. automethod:: kangengine.recording.VideoRecorder.is_active

.. automethod:: kangengine.recording.VideoRecorder.save

.. automethod:: kangengine.recording.VideoRecorder.start

.. automethod:: kangengine.recording.VideoRecorder.stop
