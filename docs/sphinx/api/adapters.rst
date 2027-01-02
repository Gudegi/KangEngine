Simulation and retargeting adapters
===================================

Install the dependency for the backend you use. See :doc:`MimicKit <../guide/MIMICKIT>`, :doc:`Newton <../guide/NEWTON>` and :doc:`Robot IK <../guide/animation/RETARGETING>` for setup.

MimicKit engine interface
-------------------------

The first axis indexes environments. Body positions are environment-relative and body rotations use XYZW. Body overrides used while viewing a clip do not replace the root and DOF setters for a simulated articulation.

.. autoclass:: kangengine.KangEngineEngine
   :no-members:

.. automethod:: kangengine.KangEngineEngine.calc_obj_mass

.. automethod:: kangengine.KangEngineEngine.close

.. automethod:: kangengine.KangEngineEngine.create_env

.. automethod:: kangengine.KangEngineEngine.create_obj

.. automethod:: kangengine.KangEngineEngine.draw_lines

.. automethod:: kangengine.KangEngineEngine.enabled_record_video

.. automethod:: kangengine.KangEngineEngine.find_obj_body_id

.. automethod:: kangengine.KangEngineEngine.get_body_ang_vel

.. automethod:: kangengine.KangEngineEngine.get_body_pos

.. automethod:: kangengine.KangEngineEngine.get_body_rot

.. automethod:: kangengine.KangEngineEngine.get_body_vel

.. automethod:: kangengine.KangEngineEngine.get_camera_dir

.. automethod:: kangengine.KangEngineEngine.get_camera_pos

.. automethod:: kangengine.KangEngineEngine.get_contact_forces

.. automethod:: kangengine.KangEngineEngine.get_control_mode

.. automethod:: kangengine.KangEngineEngine.get_dof_forces

.. automethod:: kangengine.KangEngineEngine.get_dof_pos

.. automethod:: kangengine.KangEngineEngine.get_dof_vel

.. automethod:: kangengine.KangEngineEngine.get_gravity

.. automethod:: kangengine.KangEngineEngine.get_ground_contact_forces

.. automethod:: kangengine.KangEngineEngine.get_name

.. automethod:: kangengine.KangEngineEngine.get_num_envs

.. automethod:: kangengine.KangEngineEngine.get_obj_body_names

.. automethod:: kangengine.KangEngineEngine.get_obj_dof_limits

.. automethod:: kangengine.KangEngineEngine.get_obj_num_bodies

.. automethod:: kangengine.KangEngineEngine.get_obj_num_dofs

.. automethod:: kangengine.KangEngineEngine.get_obj_pd_gains

.. automethod:: kangengine.KangEngineEngine.get_obj_torque_limits

.. automethod:: kangengine.KangEngineEngine.get_obj_type

.. automethod:: kangengine.KangEngineEngine.get_objs_per_env

.. automethod:: kangengine.KangEngineEngine.get_record_dir

.. automethod:: kangengine.KangEngineEngine.get_rgb_pixels

.. automethod:: kangengine.KangEngineEngine.get_root_ang_vel

.. automethod:: kangengine.KangEngineEngine.get_root_pos

.. automethod:: kangengine.KangEngineEngine.get_root_rot

.. automethod:: kangengine.KangEngineEngine.get_root_vel

.. automethod:: kangengine.KangEngineEngine.get_sim_time

.. automethod:: kangengine.KangEngineEngine.get_sim_timestep

.. automethod:: kangengine.KangEngineEngine.get_timestep

.. automethod:: kangengine.KangEngineEngine.get_video_recording

.. automethod:: kangengine.KangEngineEngine.initialize_sim

.. automethod:: kangengine.KangEngineEngine.register_keyboard_callback

.. automethod:: kangengine.KangEngineEngine.release

.. automethod:: kangengine.KangEngineEngine.render

.. automethod:: kangengine.KangEngineEngine.set_body_ang_vel

.. automethod:: kangengine.KangEngineEngine.set_body_forces

.. automethod:: kangengine.KangEngineEngine.set_body_pos

.. automethod:: kangengine.KangEngineEngine.set_body_rot

.. automethod:: kangengine.KangEngineEngine.set_body_vel

.. automethod:: kangengine.KangEngineEngine.set_camera_pose

.. automethod:: kangengine.KangEngineEngine.set_cmd

.. automethod:: kangengine.KangEngineEngine.set_dof_pos

.. automethod:: kangengine.KangEngineEngine.set_dof_vel

.. automethod:: kangengine.KangEngineEngine.set_root_ang_vel

.. automethod:: kangengine.KangEngineEngine.set_root_pos

.. automethod:: kangengine.KangEngineEngine.set_root_rot

.. automethod:: kangengine.KangEngineEngine.set_root_vel

.. automethod:: kangengine.KangEngineEngine.start_video_recording

.. automethod:: kangengine.KangEngineEngine.step

.. automethod:: kangengine.KangEngineEngine.stop_video_recording

MimicKit installation and data
------------------------------

.. autoclass:: kangengine.adapters.mimickit.MimicControlMode
   :no-members:

.. autoclass:: kangengine.adapters.mimickit.MimicObjType
   :no-members:

.. autofunction:: kangengine.adapters.mimickit.load_articulation_motion

.. autofunction:: kangengine.build_mimickit_engine

.. autofunction:: kangengine.install_mimickit_engine_builder

MuJoCo
------

.. autoclass:: kangengine.adapters.mujoco.MuJoCoMotionAdapter
   :no-members:

.. autoclass:: kangengine.adapters.mujoco.MuJoCoMotionBuffers
   :no-members:

.. autoclass:: kangengine.adapters.mujoco.MuJoCoMotionState
   :no-members:

.. autoclass:: kangengine.adapters.mujoco.MuJoCoUnavailableError
   :no-members:

.. automethod:: kangengine.adapters.mujoco.MuJoCoMotionAdapter.frame_buffers

.. automethod:: kangengine.adapters.mujoco.MuJoCoMotionAdapter.pack

.. automethod:: kangengine.adapters.mujoco.MuJoCoMotionAdapter.pack_sample

.. automethod:: kangengine.adapters.mujoco.MuJoCoMotionAdapter.prepare_body_motion

.. automethod:: kangengine.adapters.mujoco.MuJoCoMotionAdapter.prepare_motion

.. automethod:: kangengine.adapters.mujoco.MuJoCoMotionAdapter.unpack

.. automethod:: kangengine.adapters.mujoco.MuJoCoMotionAdapter.validate_model

Newton
------

.. autoclass:: kangengine.adapters.newton.NewtonMotionAdapter
   :no-members:

.. autoclass:: kangengine.adapters.newton.NewtonMotionBuffers
   :no-members:

.. autoclass:: kangengine.adapters.newton.NewtonMotionState
   :no-members:

.. autoclass:: kangengine.adapters.newton.NewtonUnavailableError
   :no-members:

.. autoclass:: kangengine.adapters.newton.NewtonViewer
   :no-members:

.. autoclass:: kangengine.adapters.newton.NewtonVisualizer
   :no-members:

.. autofunction:: kangengine.adapters.newton.is_newton_available

.. automethod:: kangengine.adapters.newton.NewtonMotionAdapter.frame_buffers

.. automethod:: kangengine.adapters.newton.NewtonMotionAdapter.pack

.. automethod:: kangengine.adapters.newton.NewtonMotionAdapter.pack_sample

.. automethod:: kangengine.adapters.newton.NewtonMotionAdapter.prepare_body_motion

.. automethod:: kangengine.adapters.newton.NewtonMotionAdapter.prepare_motion

.. automethod:: kangengine.adapters.newton.NewtonMotionAdapter.unpack

.. automethod:: kangengine.adapters.newton.NewtonMotionAdapter.validate_model

.. automethod:: kangengine.adapters.newton.NewtonViewer.apply_forces

.. automethod:: kangengine.adapters.newton.NewtonViewer.close

.. automethod:: kangengine.adapters.newton.NewtonViewer.end_frame

.. automethod:: kangengine.adapters.newton.NewtonViewer.is_key_down

.. automethod:: kangengine.adapters.newton.NewtonViewer.is_paused

.. automethod:: kangengine.adapters.newton.NewtonViewer.is_recording

.. automethod:: kangengine.adapters.newton.NewtonViewer.is_running

.. automethod:: kangengine.adapters.newton.NewtonViewer.log_array

.. automethod:: kangengine.adapters.newton.NewtonViewer.log_contacts

.. automethod:: kangengine.adapters.newton.NewtonViewer.log_instances

.. automethod:: kangengine.adapters.newton.NewtonViewer.log_lines

.. automethod:: kangengine.adapters.newton.NewtonViewer.log_mesh

.. automethod:: kangengine.adapters.newton.NewtonViewer.log_mujoco_contacts

.. automethod:: kangengine.adapters.newton.NewtonViewer.log_points

.. automethod:: kangengine.adapters.newton.NewtonViewer.log_scalar

.. automethod:: kangengine.adapters.newton.NewtonViewer.log_state

.. automethod:: kangengine.adapters.newton.NewtonViewer.notify_model_changed

.. automethod:: kangengine.adapters.newton.NewtonViewer.release

.. automethod:: kangengine.adapters.newton.NewtonViewer.save_screenshot

.. automethod:: kangengine.adapters.newton.NewtonViewer.set_camera

.. automethod:: kangengine.adapters.newton.NewtonViewer.set_model

.. automethod:: kangengine.adapters.newton.NewtonViewer.set_visible_worlds

.. automethod:: kangengine.adapters.newton.NewtonViewer.set_world_offsets

.. automethod:: kangengine.adapters.newton.NewtonViewer.should_step

.. automethod:: kangengine.adapters.newton.NewtonViewer.start_recording

.. automethod:: kangengine.adapters.newton.NewtonViewer.stop_recording

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.apply_forces

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.close

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.end_frame

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.log_array

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.log_contacts

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.log_instances

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.log_lines

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.log_mesh

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.log_mujoco_contacts

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.log_points

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.log_scalar

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.log_state

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.notify_model_changed

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.release

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.set_model

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.set_visible_worlds

.. automethod:: kangengine.adapters.newton.NewtonVisualizer.set_world_offsets

PhysX motion adapter
--------------------

.. autoclass:: kangengine.adapters.physx.PhysXMotionBuffers
   :no-members:

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.frame_buffers

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.make_dof_mapping

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.pack

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.pack_sample

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.pack_skeleton_motion

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.prepare_body_motion

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.prepare_motion

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.reorder_joint_state

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.reorder_joint_values

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.restore_joint_state_order

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.restore_joint_values_order

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.to_skeleton_pose

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.unpack

.. automethod:: kangengine.adapters.physx.PhysXMotionAdapter.validate_articulation

Pyroki trajectory solving
-------------------------

.. autoclass:: kangengine.adapters.pyroki.PyrokiOfflineRetargetResult
   :no-members:

.. autoclass:: kangengine.adapters.pyroki.PyrokiPoseIKConfig
   :no-members:

.. autoclass:: kangengine.adapters.pyroki.PyrokiPoseIKResult
   :no-members:

.. autoclass:: kangengine.adapters.pyroki.PyrokiRobotModel
   :no-members:

.. autoclass:: kangengine.adapters.pyroki.PyrokiTrajectoryIKConfig
   :no-members:

.. autoclass:: kangengine.adapters.pyroki.PyrokiTrajectoryIKProgress
   :no-members:

.. autoclass:: kangengine.adapters.pyroki.PyrokiTrajectoryIKResult
   :no-members:

.. autoclass:: kangengine.adapters.pyroki.PyrokiTrajectoryState
   :no-members:

.. autoclass:: kangengine.adapters.pyroki.PyrokiUnavailableError
   :no-members:

.. autofunction:: kangengine.adapters.pyroki.load_urdf_model

.. autofunction:: kangengine.adapters.pyroki.retarget_motion_offline

.. autofunction:: kangengine.adapters.pyroki.solve_pose_ik

.. autofunction:: kangengine.adapters.pyroki.solve_trajectory_ik

.. autofunction:: kangengine.adapters.pyroki.solve_trajectory_ik_windowed

.. autofunction:: kangengine.adapters.pyroki.trajectory_result_to_articulation_motion

.. autofunction:: kangengine.adapters.pyroki.validate_profile

.. automethod:: kangengine.adapters.pyroki.PyrokiRobotModel.connection_mask

.. automethod:: kangengine.adapters.pyroki.PyrokiRobotModel.forward_kinematics

.. automethod:: kangengine.adapters.pyroki.PyrokiTrajectoryState.slice
