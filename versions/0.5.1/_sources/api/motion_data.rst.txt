Motion data and conversion
==========================

Use :doc:`animation` for skeleton playback and file conversion. Match the source hierarchy and the target coordinate layout before sharing motion buffers. See :doc:`Articulation motion <../guide/animation/ARTICULATION_MOTION>`.

Motion coordinates and sampling
-------------------------------

.. autoclass:: kangengine.animation.AngleRetargetConfig
   :no-members:

.. autoclass:: kangengine.animation.AngleRetargetResult
   :no-members:

.. autoclass:: kangengine.animation.AngleRetargeter
   :no-members:

.. autoclass:: kangengine.animation.AngleTargetProfile
   :no-members:

.. autoclass:: kangengine.animation.ArticulationCoordinateBlock
   :no-members:

.. autoclass:: kangengine.animation.ArticulationCoordinateLayout
   :no-members:

.. autoclass:: kangengine.animation.ArticulationCoordinateType
   :no-members:

.. autoclass:: kangengine.animation.ArticulationMappingResult
   :no-members:

.. autoclass:: kangengine.animation.ArticulationMotion
   :no-members:

.. autoclass:: kangengine.animation.ArticulationMotionMappingResult
   :no-members:

.. autoclass:: kangengine.animation.AuxiliaryRetargetPoint
   :no-members:

.. autoclass:: kangengine.animation.IKEffectorMapping
   :no-members:

.. autoclass:: kangengine.animation.IKRetargetConfig
   :no-members:

.. autoclass:: kangengine.animation.IKRetargetResult
   :no-members:

.. autoclass:: kangengine.animation.IKTargetProfile
   :no-members:

.. autoclass:: kangengine.animation.MotionMatch
   :no-members:

.. autoclass:: kangengine.animation.MotionMatchingSearch
   :no-members:

.. autoclass:: kangengine.animation.MotionSourceProfile
   :no-members:

.. autoclass:: kangengine.animation.SkeletonMotionPlayer
   :no-members:

.. autoclass:: kangengine.animation.SkeletonMotionState
   :no-members:

.. autoclass:: kangengine.animation.SkeletonPoseSample
   :no-members:

.. autoclass:: kangengine.animation.SkeletonPoseSmoother
   :no-members:

.. autofunction:: kangengine.animation.convert_motion_coordinates

.. autofunction:: kangengine.animation.convert_skeleton_coordinates

.. autofunction:: kangengine.animation.convert_state_coordinates

.. autofunction:: kangengine.animation.load_articulation_motion_npz

.. autofunction:: kangengine.animation.retarget_angle_motion

.. autofunction:: kangengine.animation.save_articulation_motion_npz

.. autofunction:: kangengine.animation.scale_skeleton_motion

.. autofunction:: kangengine.animation.trajectory_spring_position

.. autofunction:: kangengine.animation.trajectory_spring_rotation

.. autofunction:: kangengine.animation.transform_motion

.. automethod:: kangengine.animation.AngleRetargetConfig.from_dict

.. automethod:: kangengine.animation.AngleRetargetConfig.load

.. automethod:: kangengine.animation.AngleRetargetConfig.save

.. automethod:: kangengine.animation.AngleRetargetConfig.to_dict

.. automethod:: kangengine.animation.AngleRetargeter.retarget_motion

.. automethod:: kangengine.animation.AngleRetargeter.retarget_pose

.. automethod:: kangengine.animation.AngleRetargeter.retarget_state

.. automethod:: kangengine.animation.AngleTargetProfile.from_dict

.. automethod:: kangengine.animation.AngleTargetProfile.load

.. automethod:: kangengine.animation.AngleTargetProfile.save

.. automethod:: kangengine.animation.AngleTargetProfile.to_dict

.. automethod:: kangengine.animation.ArticulationMotion.duration

.. automethod:: kangengine.animation.ArticulationMotion.fps

.. automethod:: kangengine.animation.ArticulationMotion.from_arrays

.. automethod:: kangengine.animation.ArticulationMotion.motion_name

.. automethod:: kangengine.animation.ArticulationMotion.num_frames

.. automethod:: kangengine.animation.ArticulationMotionMapper.to_articulation_coordinates

.. automethod:: kangengine.animation.ArticulationMotionMapper.to_articulation_motion

.. automethod:: kangengine.animation.ArticulationMotionMapper.to_skeleton_motion

.. automethod:: kangengine.animation.ArticulationMotionMapper.to_skeleton_state

.. automethod:: kangengine.animation.FootContactDetector.reset

.. automethod:: kangengine.animation.IKRetargetConfig.load

.. automethod:: kangengine.animation.IKRetargetConfig.save

.. automethod:: kangengine.animation.IKRetargetConfig.to_dict

.. automethod:: kangengine.animation.IKRetargetConfig.validate_urdf_path

.. automethod:: kangengine.animation.IKTargetProfile.from_dict

.. automethod:: kangengine.animation.IKTargetProfile.load

.. automethod:: kangengine.animation.IKTargetProfile.save

.. automethod:: kangengine.animation.IKTargetProfile.to_dict

.. automethod:: kangengine.animation.MotionLibrary.adapted_buffers

.. automethod:: kangengine.animation.MotionLibrary.add_motion

.. automethod:: kangengine.animation.MotionLibrary.body_buffers

.. automethod:: kangengine.animation.MotionLibrary.compile

.. automethod:: kangengine.animation.MotionLibrary.forward_kinematics

.. automethod:: kangengine.animation.MotionLibrary.from_file

.. automethod:: kangengine.animation.MotionLibrary.motion

.. automethod:: kangengine.animation.MotionLibrary.motion_id

.. automethod:: kangengine.animation.MotionLibrary.sample_arti_state

.. automethod:: kangengine.animation.MotionLibrary.sample_body_state

.. automethod:: kangengine.animation.MotionLibrary.sample_motion_ids

.. automethod:: kangengine.animation.MotionLibrary.sample_motion_times

.. automethod:: kangengine.animation.MotionLibrary.sample_skel_state

.. automethod:: kangengine.animation.MotionLibrary.sample_times

.. automethod:: kangengine.animation.MotionLibrary.set_weights

.. automethod:: kangengine.animation.MotionLibrary.source_buffers

.. automethod:: kangengine.animation.MotionLibrary.source_motion

.. automethod:: kangengine.animation.MotionLibrary.to

.. automethod:: kangengine.animation.MotionMatchingController.make_query

.. automethod:: kangengine.animation.MotionMatchingController.reset

.. automethod:: kangengine.animation.MotionMatchingController.step

.. automethod:: kangengine.animation.MotionMatchingDatabase.make_query

.. automethod:: kangengine.animation.MotionMatchingDatabase.reference_position

.. automethod:: kangengine.animation.MotionMatchingDatabase.reference_positions

.. automethod:: kangengine.animation.MotionMatchingDatabase.reference_quat_wxyz

.. automethod:: kangengine.animation.MotionMatchingDatabase.reference_quats_wxyz

.. automethod:: kangengine.animation.MotionMatchingDatabase.root_position

.. automethod:: kangengine.animation.MotionMatchingDatabase.root_positions

.. automethod:: kangengine.animation.MotionMatchingDatabase.save_npz

.. automethod:: kangengine.animation.MotionMatchingDatabase.search

.. automethod:: kangengine.animation.MotionMatchingSearch.search

.. automethod:: kangengine.animation.MotionSourceProfile.from_dict

.. automethod:: kangengine.animation.MotionSourceProfile.load

.. automethod:: kangengine.animation.MotionSourceProfile.save

.. automethod:: kangengine.animation.MotionSourceProfile.to_dict

.. automethod:: kangengine.animation.SkeletonMotionPlayer.advance

.. automethod:: kangengine.animation.SkeletonMotionPlayer.reset

.. automethod:: kangengine.animation.SkeletonMotionPlayer.reset_placed

.. automethod:: kangengine.animation.SkeletonMotionPlayer.transition

.. automethod:: kangengine.animation.SkeletonMotionPlayer.transition_placed

.. automethod:: kangengine.animation.SkeletonPoseSmoother.advance

.. automethod:: kangengine.animation.SkeletonPoseSmoother.reset

.. automethod:: kangengine.animation.SkeletonPoseSmoother.transition

.. automethod:: kangengine.animation.WalkingFeatures.build_clip

.. automethod:: kangengine.animation.WalkingFeatures.describe

.. automethod:: kangengine.animation.WalkingFeatures.encode_pose

.. automethod:: kangengine.animation.WalkingFeatures.make_query

.. automethod:: kangengine.animation.WalkingFeatures.reference_quats_wxyz

Dataset locations and clips
---------------------------

.. autoclass:: kangengine.animation.datasets.AMASSConfig
   :no-members:

.. py:data:: kangengine.animation.datasets.ASCEND_NATIVE_TO_Y_UP

   Rotation from the ASCEND source axes to a Y-up scene.

.. autoclass:: kangengine.animation.datasets.AscendConfig
   :no-members:

.. py:data:: kangengine.animation.datasets.DATASET_URI_PREFIX

   Prefix identifying a path relative to the motion dataset location.

.. autoclass:: kangengine.animation.datasets.DatasetConfig
   :no-members:

.. autoclass:: kangengine.animation.datasets.DatasetType
   :no-members:

.. py:data:: kangengine.animation.datasets.MOTION_DATASETS_DIR_ENV

   Environment variable that supplies the base directory for motion data.

.. autofunction:: kangengine.animation.datasets.amass.load_motion

.. py:data:: kangengine.animation.datasets.ascend.ASCEND_NATIVE_TO_Y_UP

   Rotation from the ASCEND source axes to a Y-up scene.

.. autofunction:: kangengine.animation.datasets.ascend.load_motion

.. autofunction:: kangengine.animation.datasets.dataset_uri_from_path

.. autofunction:: kangengine.animation.datasets.detect_dataset_type

.. autofunction:: kangengine.animation.datasets.load_motion

.. autofunction:: kangengine.animation.datasets.resolve_dataset_path

.. automethod:: kangengine.animation.datasets.AscendConfig.load_person
