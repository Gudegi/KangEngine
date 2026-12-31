Rotation and joint mapping helpers
==================================

Choose the group matching the input quaternion order. See :doc:`First Scene <../guide/getting_started/FIRST_SCENE>` for a worked conversion and :doc:`utils` for device boundaries.

Conversions and joint profiles
------------------------------

.. py:data:: kangengine.COMMON

   Public alias for :data:`kangengine.utils.COMMON`.

.. py:data:: kangengine.DEFAULT_PROFILE_ORDER

   Public alias for :data:`kangengine.utils.DEFAULT_PROFILE_ORDER`.

.. py:data:: kangengine.GENO

   Public alias for :data:`kangengine.utils.GENO`.

.. py:data:: kangengine.JOINT_PROFILES

   Public alias for :data:`kangengine.utils.JOINT_PROFILES`.

.. py:data:: kangengine.KW

   Public alias for :data:`kangengine.utils.KW`.

.. py:data:: kangengine.KW5

   Public alias for :data:`kangengine.utils.KW5`.

.. py:data:: kangengine.MIXAMO

   Public alias for :data:`kangengine.utils.MIXAMO`.

.. autoclass:: kangengine.Mat3
   :no-members:

.. autoclass:: kangengine.Mat4
   :no-members:

.. autofunction:: kangengine.scale

.. autofunction:: kangengine.translate

.. py:data:: kangengine.utils.COMMON

   Candidate names for each semantic joint in the COMMON profile.

.. py:data:: kangengine.utils.DEFAULT_CONTACT_SEMANTICS

   Default semantic joints used when locating contact probes.

.. py:data:: kangengine.utils.DEFAULT_PROFILE_ORDER

   Priority order for resolving joint names across known naming conventions.

.. py:data:: kangengine.utils.DEFAULT_TRACKING_SEMANTICS

   Default semantic joints used for body tracking.

.. py:data:: kangengine.utils.GENO

   Candidate names for each semantic joint in the GENO profile.

.. py:data:: kangengine.utils.JOINT_ALIASES

   Merged candidate names for each semantic joint across profiles.

.. py:data:: kangengine.utils.JOINT_PROFILES

   Mapping from profile name to semantic joints and their candidate names.

.. py:data:: kangengine.utils.KW

   Candidate names for each semantic joint in the KW profile.

.. py:data:: kangengine.utils.KW5

   Candidate names for each semantic joint in the KW5 profile.

.. py:data:: kangengine.utils.MIXAMO

   Candidate names for each semantic joint in the MIXAMO profile.

.. autoclass:: kangengine.utils.SimBuffer
   :no-members:

.. autofunction:: kangengine.utils.coordinate_conversion_matrix

.. autofunction:: kangengine.utils.log_debug_axes

.. autofunction:: kangengine.utils.matrix_to_quat_wxyz

.. autofunction:: kangengine.utils.matrix_to_rotation_6d

.. autofunction:: kangengine.utils.normalize_vector

.. autofunction:: kangengine.utils.resolve_device

.. autofunction:: kangengine.utils.rotation_6d_to_matrix

.. autofunction:: kangengine.utils.to_external_transform_desc

Scalar-first rotations (WXYZ)
-----------------------------

.. autofunction:: kangengine.utils.quat_wxyz_conjugate

.. autofunction:: kangengine.utils.quat_wxyz_from_angle_axis

.. autofunction:: kangengine.utils.quat_wxyz_from_rotation_vector_numpy

.. autofunction:: kangengine.utils.quat_wxyz_heading_quat

.. autofunction:: kangengine.utils.quat_wxyz_heading_quat_inverse

.. autofunction:: kangengine.utils.quat_wxyz_heading_xy

.. autofunction:: kangengine.utils.quat_wxyz_heading_xz

.. autofunction:: kangengine.utils.quat_wxyz_heading_yz

.. autofunction:: kangengine.utils.quat_wxyz_multiply

.. autofunction:: kangengine.utils.quat_wxyz_multiply_numpy

.. autofunction:: kangengine.utils.quat_wxyz_normalize

.. autofunction:: kangengine.utils.quat_wxyz_rotate

.. autofunction:: kangengine.utils.quat_wxyz_rotate_inverse

.. autofunction:: kangengine.utils.quat_wxyz_rotate_numpy

.. autofunction:: kangengine.utils.quat_wxyz_slerp

.. autofunction:: kangengine.utils.quat_wxyz_slerp_numpy

.. autofunction:: kangengine.utils.quat_wxyz_to_matrix

.. autofunction:: kangengine.utils.quat_wxyz_to_matrix_numpy

.. autofunction:: kangengine.utils.quat_wxyz_to_rotation_6d

.. autofunction:: kangengine.utils.quat_wxyz_to_rotation_vector_numpy

.. autofunction:: kangengine.utils.quat_wxyz_to_tangent_normal

.. autofunction:: kangengine.utils.quat_wxyz_twist_angle

Scalar-last rotations (XYZW)
----------------------------

.. autofunction:: kangengine.utils.quat_xyzw_conjugate

.. autofunction:: kangengine.utils.quat_xyzw_from_rotation_vector

.. autofunction:: kangengine.utils.quat_xyzw_from_two_vectors

.. autofunction:: kangengine.utils.quat_xyzw_heading_quat

.. autofunction:: kangengine.utils.quat_xyzw_heading_quat_inverse

.. autofunction:: kangengine.utils.quat_xyzw_heading_xy

.. autofunction:: kangengine.utils.quat_xyzw_heading_xz

.. autofunction:: kangengine.utils.quat_xyzw_heading_yz

.. autofunction:: kangengine.utils.quat_xyzw_multiply

.. autofunction:: kangengine.utils.quat_xyzw_normalize

.. autofunction:: kangengine.utils.quat_xyzw_rotate

.. autofunction:: kangengine.utils.quat_xyzw_rotate_inverse

.. autofunction:: kangengine.utils.quat_xyzw_to_matrix

.. autofunction:: kangengine.utils.quat_xyzw_to_rotation_6d

.. autofunction:: kangengine.utils.quat_xyzw_to_tangent_normal
