# Animation

| Task | Representation | Verify before playback |
| --- | --- | --- |
| Play BVH, FBX or AMASS poses on a character | `SkeletonMotion` | Joint hierarchy, root translation in meters and local rotations in WXYZ |
| Apply a solved trajectory to a robot | `ArticulationMotion` | Model signature, joint order and the layout of position `q` and velocity `qd` |

AMASS poses and robot trajectories can both use NPZ but need different
loaders. Try the [two generated clips](LOAD_MOTION.md) without a dataset.

- [Load and Play Motion](LOAD_MOTION.md)
- [Articulation Motion](ARTICULATION_MOTION.md)
- [Pose Visualization](VISUALS.md)
- [Motion Retargeting](RETARGETING.md)
- [Motion Matching](MOTION_MATCHING.md)
- [Foot Contact](FOOT_CONTACT.md)
- [SMPL Models](SMPL.md)
