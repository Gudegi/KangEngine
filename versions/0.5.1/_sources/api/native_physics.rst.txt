Physics handles and simulation buffers
======================================

Use :doc:`physics` for Python wrappers and :doc:`simulation` for batched worlds. These lower-level objects are for native interoperability. Keep the owning world alive while using actor handles, scene registrations and borrowed device views.

On Linux with CUDA, :doc:`GPU buffer lifetime and synchronization <../guide/advanced/PHYSX_GPU>`
applies to every borrowed view. Refresh state with the matching fetch or
compute call before reading it. Wait for the producer's ``ready_event_handle``
on the consuming stream. Copy the valid rows for a snapshot before a step,
reset or world teardown. A view does not keep the allocation alive.

Simulation buffers and inspection
---------------------------------

.. autoclass:: kangengine.physics.ConvexCookingOptions
   :no-members:

.. autoclass:: kangengine.physics.GpuArrayView
   :no-members:

.. autoclass:: kangengine.physics.NativePhysicsBridge
   :no-members:

.. autoclass:: kangengine.physics.RigidStatic
   :no-members:

.. autoclass:: kangengine.physics.SimDType
   :no-members:

.. autoclass:: kangengine.physics.SimLifetimePolicy
   :no-members:

.. autoclass:: kangengine.physics.SimMemoryType
   :no-members:

.. autoclass:: kangengine.physics.SimModel
   :no-members:

.. autoclass:: kangengine.physics.SimState
   :no-members:

.. autoclass:: kangengine.physics.SimVisualBatch
   :no-members:

.. automethod:: kangengine.physics.ArticulationBuilder.build

.. automethod:: kangengine.physics.ArticulationTemplate.create

.. automethod:: kangengine.physics.ArticulationTemplate.num_dofs

.. automethod:: kangengine.physics.ArticulationTemplate.num_links

.. automethod:: kangengine.physics.ConvexMeshPart.from_mesh_data

.. automethod:: kangengine.physics.GpuArrayView.set_owner

.. automethod:: kangengine.physics.GpuArrayView.torch

.. automethod:: kangengine.physics.NativePhysicsBridge.add

.. automethod:: kangengine.physics.NativePhysicsBridge.add_collision_visuals

.. automethod:: kangengine.physics.NativePhysicsBridge.set_collision_visible

.. automethod:: kangengine.physics.NativePhysicsBridge.sync

.. automethod:: kangengine.physics.PhysXInspectionSource.body_info

.. automethod:: kangengine.physics.PhysXInspectionSource.body_motion

.. automethod:: kangengine.physics.PhysXInspectionSource.body_poses

.. automethod:: kangengine.physics.PhysXInspectionSource.body_reference

.. automethod:: kangengine.physics.PhysXInspectionSource.clear_com_cache

.. automethod:: kangengine.physics.PhysXInspectionSource.clear_contact_cache

.. automethod:: kangengine.physics.PhysXInspectionSource.clear_frame_cache

.. automethod:: kangengine.physics.PhysXInspectionSource.clear_pose_cache

.. automethod:: kangengine.physics.PhysXInspectionSource.com_positions

.. automethod:: kangengine.physics.PhysXInspectionSource.contact_data

.. automethod:: kangengine.physics.PhysXInspectionSource.contact_display_settings

.. automethod:: kangengine.physics.PhysXInspectionSource.dynamic_shapes

.. automethod:: kangengine.physics.PhysXInspectionSource.frame_poses

.. automethod:: kangengine.physics.PhysXInspectionSource.pick

.. automethod:: kangengine.physics.PhysXInspectionSource.resolve_selection

.. automethod:: kangengine.physics.PhysXInspectionSource.static_shapes

.. automethod:: kangengine.physics.RigidStatic.get_collision_materials

.. automethod:: kangengine.physics.RigidStatic.get_convex_collision_meshes

.. automethod:: kangengine.physics.RigidStatic.get_root_position

.. automethod:: kangengine.physics.RigidStatic.get_root_quat_xyzw

.. automethod:: kangengine.physics.RigidStatic.num_shapes

.. automethod:: kangengine.physics.RigidStatic.release

.. automethod:: kangengine.physics.RigidStatic.set_root_pose

.. automethod:: kangengine.physics.ScenePhysicsSystem.get_state

.. automethod:: kangengine.physics.ScenePhysicsSystem.register_subtree

.. automethod:: kangengine.physics.ScenePhysicsSystem.sync_after_simulation

.. automethod:: kangengine.physics.ScenePhysicsSystem.sync_before_simulation

.. automethod:: kangengine.physics.ScenePhysicsSystem.unregister

.. automethod:: kangengine.physics.SimModel.add_object_boundary

.. automethod:: kangengine.physics.SimModel.add_shape

.. automethod:: kangengine.physics.SimModel.is_valid

.. automethod:: kangengine.physics.SimModel.set_body_renderables

.. automethod:: kangengine.physics.SimState.body_index

.. automethod:: kangengine.physics.SimState.body_matrix

.. automethod:: kangengine.physics.SimState.get_body_pos

.. automethod:: kangengine.physics.SimState.get_body_quat_xyzw

.. automethod:: kangengine.physics.SimState.resize

.. automethod:: kangengine.physics.SimState.set_body_transform

.. automethod:: kangengine.physics.SimVisualBatch.clear

.. automethod:: kangengine.physics.SimVisualBatch.external_transform_desc

.. automethod:: kangengine.physics.SimVisualBatch.prepare_from_state

.. automethod:: kangengine.physics.SimVisualBatch.renderable

.. automethod:: kangengine.physics.SimVisualBatch.set_model

.. automethod:: kangengine.physics.SimVisualBatch.transforms

Native articulation
-------------------

.. autoclass:: kangengine.physics.NativeArticulation
   :no-members:

.. automethod:: kangengine.physics.NativeArticulation.add_link_force

.. automethod:: kangengine.physics.NativeArticulation.add_link_force_at_position

.. automethod:: kangengine.physics.NativeArticulation.build

.. automethod:: kangengine.physics.NativeArticulation.build_from_template

.. automethod:: kangengine.physics.NativeArticulation.calc_mass

.. automethod:: kangengine.physics.NativeArticulation.get_body_id

.. automethod:: kangengine.physics.NativeArticulation.get_collision_materials

.. automethod:: kangengine.physics.NativeArticulation.get_dof_effort_limits

.. automethod:: kangengine.physics.NativeArticulation.get_dof_forces

.. automethod:: kangengine.physics.NativeArticulation.get_dof_gpu_indices

.. automethod:: kangengine.physics.NativeArticulation.get_dof_joint_force_indices

.. automethod:: kangengine.physics.NativeArticulation.get_dof_limits

.. automethod:: kangengine.physics.NativeArticulation.get_dof_names

.. automethod:: kangengine.physics.NativeArticulation.get_dof_positions

.. automethod:: kangengine.physics.NativeArticulation.get_dof_projected_joint_forces

.. automethod:: kangengine.physics.NativeArticulation.get_dof_velocities

.. automethod:: kangengine.physics.NativeArticulation.get_effort_limits

.. automethod:: kangengine.physics.NativeArticulation.get_kds

.. automethod:: kangengine.physics.NativeArticulation.get_kps

.. automethod:: kangengine.physics.NativeArticulation.get_link_angular_velocities

.. automethod:: kangengine.physics.NativeArticulation.get_link_incoming_joint_forces

.. automethod:: kangengine.physics.NativeArticulation.get_link_indices

.. automethod:: kangengine.physics.NativeArticulation.get_link_linear_velocities

.. automethod:: kangengine.physics.NativeArticulation.get_link_local_com_poses

.. automethod:: kangengine.physics.NativeArticulation.get_link_mass_space_inertias

.. automethod:: kangengine.physics.NativeArticulation.get_link_masses

.. automethod:: kangengine.physics.NativeArticulation.get_link_positions

.. automethod:: kangengine.physics.NativeArticulation.get_link_quats_xyzw

.. automethod:: kangengine.physics.NativeArticulation.get_link_shape_counts

.. automethod:: kangengine.physics.NativeArticulation.get_local_debug_frames

.. automethod:: kangengine.physics.NativeArticulation.get_root_angular_velocity

.. automethod:: kangengine.physics.NativeArticulation.get_root_linear_velocity

.. automethod:: kangengine.physics.NativeArticulation.get_root_position

.. automethod:: kangengine.physics.NativeArticulation.get_root_quat_xyzw

.. automethod:: kangengine.physics.NativeArticulation.joints

.. automethod:: kangengine.physics.NativeArticulation.link

.. automethod:: kangengine.physics.NativeArticulation.num_dofs

.. automethod:: kangengine.physics.NativeArticulation.num_links

.. automethod:: kangengine.physics.NativeArticulation.release

.. automethod:: kangengine.physics.NativeArticulation.reset_root

.. automethod:: kangengine.physics.NativeArticulation.set_armature

.. automethod:: kangengine.physics.NativeArticulation.set_armatures

.. automethod:: kangengine.physics.NativeArticulation.set_collision_material

.. automethod:: kangengine.physics.NativeArticulation.set_collision_material_overrides

.. automethod:: kangengine.physics.NativeArticulation.set_dof_state

.. automethod:: kangengine.physics.NativeArticulation.set_drive_targets

.. automethod:: kangengine.physics.NativeArticulation.set_drive_velocity_targets

.. automethod:: kangengine.physics.NativeArticulation.set_effort_limits

.. automethod:: kangengine.physics.NativeArticulation.set_joint_forces

.. automethod:: kangengine.physics.NativeArticulation.set_kds

.. automethod:: kangengine.physics.NativeArticulation.set_kps

.. automethod:: kangengine.physics.NativeArticulation.set_link_local_com_poses

.. automethod:: kangengine.physics.NativeArticulation.set_link_mass_space_inertias

.. automethod:: kangengine.physics.NativeArticulation.set_link_masses

.. automethod:: kangengine.physics.NativeArticulation.set_root_state

.. automethod:: kangengine.physics.NativeArticulation.set_root_velocity

.. automethod:: kangengine.physics.NativeArticulation.set_velocity_limits

GPU mirrors and commands
------------------------

GPU mirrors are non-owning. Complete a fetch or compute operation for the current step, wait for its producer event on the consuming stream, then read the appropriate row. Copy snapshots before a later write or release. See :doc:`GPU state and lifetime <../guide/advanced/PHYSX_GPU>`.

.. autoclass:: kangengine.physics.NativePhysicsGpuSystem
   :no-members:

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_articulation_joint_forces

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_articulation_joint_positions

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_articulation_joint_velocities

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_articulation_link_forces

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_articulation_link_torques

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_articulation_root_pose

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_articulation_root_vel

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_articulation_target_joint_positions

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_articulation_target_joint_velocities

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_rigid_data

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_rigid_force

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_rigid_torque

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.apply_rigid_vel

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_centroidal_bias_forces

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_centroidal_momentum_matrices

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_com_root

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_com_world

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_coriolis_forces

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_count

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_dense_jacobians

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_dof_count

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_generalized_dof_count

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_gravity_forces

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_jacobian_row_count

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_joint_accelerations

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_joint_forces

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_joint_positions

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_joint_velocities

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_link_accelerations

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_link_count

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_link_data

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_link_forces

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_link_incoming_joint_forces

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_link_torques

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_mass_matrices

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_max_dofs

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_max_generalized_dofs

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_max_jacobian_rows

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_max_links

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_row

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_target_joint_positions

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.articulation_target_joint_velocities

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.check_initialized

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.clear_articulation_commands

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.clear_contact_data

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.clear_rigid_commands

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.compact_mask_indices

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.compute_articulation_centroidal_momentum

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.compute_articulation_com_root

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.compute_articulation_com_world

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.compute_articulation_coriolis_forces

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.compute_articulation_dense_jacobians

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.compute_articulation_gravity_forces

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.compute_articulation_mass_matrices

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.contact_pair_body_refs

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.contact_pair_count

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.contact_pair_headers

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.contact_pairs

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.contact_point_count

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.contact_point_pair_indices

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.contact_points

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.cuda_stream

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_articulation_joint_accelerations

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_articulation_joint_forces

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_articulation_joint_positions

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_articulation_joint_velocities

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_articulation_link_accelerations

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_articulation_link_incoming_joint_force

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_articulation_link_pose

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_articulation_link_vel

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_articulation_target_joint_positions

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_articulation_target_joint_velocities

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_contact_pairs

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_d6_wrenches

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_rigid_accelerations

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.fetch_rigid_data

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.init

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.invalidate

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.is_initialized

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.prepare_articulation_link_commands

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.rigid_accelerations

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.rigid_data

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.rigid_force

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.rigid_row

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.rigid_torque

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.set_cuda_stream

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.step_finish

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.step_start

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.sync_poses_gpu_to_cpu

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.update_articulation_kinematics

.. automethod:: kangengine.physics.NativePhysicsGpuSystem.views

Native physics world
--------------------

.. autoclass:: kangengine.physics.NativePhysicsWorld
   :no-members:

.. automethod:: kangengine.physics.NativePhysicsWorld.add_default_ground

.. automethod:: kangengine.physics.NativePhysicsWorld.add_heightfield

.. automethod:: kangengine.physics.NativePhysicsWorld.add_heightmap_collision

.. automethod:: kangengine.physics.NativePhysicsWorld.add_static_box

.. automethod:: kangengine.physics.NativePhysicsWorld.add_triangle_mesh

.. automethod:: kangengine.physics.NativePhysicsWorld.clear_contacts

.. automethod:: kangengine.physics.NativePhysicsWorld.clear_ground_actors

.. automethod:: kangengine.physics.NativePhysicsWorld.create_d6_joint

.. automethod:: kangengine.physics.NativePhysicsWorld.create_dynamic_box

.. automethod:: kangengine.physics.NativePhysicsWorld.create_dynamic_convex_compound

.. automethod:: kangengine.physics.NativePhysicsWorld.create_dynamic_rigid

.. automethod:: kangengine.physics.NativePhysicsWorld.create_dynamic_sphere

.. automethod:: kangengine.physics.NativePhysicsWorld.create_rigid_from_prim

.. automethod:: kangengine.physics.NativePhysicsWorld.create_static_convex_compound

.. automethod:: kangengine.physics.NativePhysicsWorld.create_static_rigid

.. automethod:: kangengine.physics.NativePhysicsWorld.get_collision_geometry

.. automethod:: kangengine.physics.NativePhysicsWorld.get_contact_forces

.. automethod:: kangengine.physics.NativePhysicsWorld.get_contacts

.. automethod:: kangengine.physics.NativePhysicsWorld.get_ground_contact_forces

.. automethod:: kangengine.physics.NativePhysicsWorld.get_rigid_contact_force

.. automethod:: kangengine.physics.NativePhysicsWorld.get_rigid_ground_contact_force

.. automethod:: kangengine.physics.NativePhysicsWorld.get_scene_physics_system

.. automethod:: kangengine.physics.NativePhysicsWorld.get_simulation_statistics

.. automethod:: kangengine.physics.NativePhysicsWorld.get_static_collision_geometry

.. automethod:: kangengine.physics.NativePhysicsWorld.joint_body

.. automethod:: kangengine.physics.NativePhysicsWorld.num_body_actors

.. automethod:: kangengine.physics.NativePhysicsWorld.num_cached_materials

.. automethod:: kangengine.physics.NativePhysicsWorld.num_cached_triangle_meshes

.. automethod:: kangengine.physics.NativePhysicsWorld.num_contacts

.. automethod:: kangengine.physics.NativePhysicsWorld.num_ground_actors

.. automethod:: kangengine.physics.NativePhysicsWorld.query_collisions

.. automethod:: kangengine.physics.NativePhysicsWorld.remove_static_actor

.. automethod:: kangengine.physics.NativePhysicsWorld.set_dt

.. automethod:: kangengine.physics.NativePhysicsWorld.set_rigid_collision_material

.. automethod:: kangengine.physics.NativePhysicsWorld.set_rigid_collision_material_overrides

.. automethod:: kangengine.physics.NativePhysicsWorld.step
