"""Control Unitree G1 with WASD and Shift using a generated motion library."""

# To respect motion data copyrights, this demo generates all clips procedurally.

import argparse
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

import kangengine as ke
from motion_matching_g1 import CONFIG, DEFAULT_CHARACTER, RUN_SPEED, WALK_SPEED, Viewer


FPS = 60


def database(mapper, clips) -> ke.animation.MotionMatchingDatabase:
    return ke.animation.MotionMatchingDatabase.from_motions(
        [mapper.to_skeleton_motion(clip) for clip in clips],
        config=replace(
            CONFIG,
            # Let braking and direction changes outweigh a continuing stride.
            feature_weights=(1, 1, 12, 6),
        ),
        feature_builder=ke.animation.WalkingFeatures(
            position_filter_window=1.0, rotation_filter_window=1.0
        ),
    )


def leg_ik(blocks, targets, yaw):
    """Solve both stance and swing frames for a level sole using the MJCF axes."""
    angles = np.tile([-0.4, 0, 0, 0.8, -0.4, 0], (len(yaw), 1))
    angles[:, 0] -= np.arctan2(targets[:, 0], -targets[:, 2] - 0.12)
    angles[:, 2] = yaw
    goal = Rotation.from_euler("z", yaw[:, None])
    for _ in range(8):
        p = np.zeros_like(targets)
        rotation = Rotation.identity(len(yaw))
        origins, axes = [], []
        for block, angle in zip(blocks, angles.T):
            p = p + rotation.apply(np.asarray(block.reference_translation))
            rest = np.asarray(block.reference_rotation)
            rotation = rotation * Rotation.from_quat(np.roll(rest, -1))
            axis = np.asarray(block.axis)
            origins.append(p)
            axes.append(rotation.apply(axis))
            rotation = rotation * Rotation.from_rotvec(angle[:, None] * axis)

        # A small damping term keeps the knee stable near full extension.
        linear = np.cross(axes, p - np.asarray(origins))
        jacobian = np.concatenate((linear, axes), axis=2).transpose(1, 2, 0)
        error = np.column_stack((targets - p, (goal * rotation.inv()).as_rotvec()))
        jt = jacobian.transpose(0, 2, 1)
        step = np.linalg.solve(
            jt @ jacobian + 0.0002 * np.eye(6), jt @ error[..., None]
        )
        angles += np.clip(step[..., 0], -0.4, 0.4)
        for column, block in zip(angles.T, blocks):
            np.clip(column, block.lower_limit, block.upper_limit, out=column)
        # Stay on the forward-bending knee branch during toe-off.
        angles[:, 3] = np.maximum(angles[:, 3], 0.1)
    return angles


def stride(layout, name, speed, turn) -> ke.animation.ArticulationMotion:
    """Author Z-up footsteps along a straight line or circular arc."""
    t = np.arange(6 * FPS) / FPS
    running = speed == RUN_SPEED
    period = 0.52 if running else 0.88
    phase = t / period
    # Each take includes a start, steady strides, braking and a stationary tail.
    weight = np.clip(np.minimum(t - 0.5, 4.8 - t) / 0.45, 0, 1)
    if not speed and not turn:
        weight[:] = 0
    elapsed = np.cumsum(weight) / FPS
    heading = turn * elapsed
    center = np.cumsum(speed * weight * np.exp(1j * heading), axis=0) / FPS
    sway = weight * np.cos(2 * np.pi * phase)
    root = center + 0.024j * sway * np.exp(1j * heading)
    height = 0.76 - weight * (0.052 if running else 0.028)
    height += weight * (-0.026 if running else 0.012) * np.cos(4 * np.pi * phase)
    q = np.zeros((len(t), layout.nq), dtype=np.float32)
    q[:, :3] = np.column_stack((root.real, root.imag, height))
    q[:, 3], q[:, 6] = np.cos(heading / 2), np.sin(heading / 2)
    joints = {b.joint_name: b.q_offset for b in layout.blocks}
    q[:, joints["waist_pitch_joint"]] = 0.04 + weight * speed * 0.055
    q[:, joints["waist_yaw_joint"]] = -0.11 * weight * np.sin(2 * np.pi * phase)
    q[:, joints["waist_roll_joint"]] = 0.035 * sway - weight * turn * speed * 0.04

    for side, sign in (("left", 1), ("right", -1)):
        # Keep each foot at its world contact until the next swing.
        stance = 0.33 if running else 0.51
        u = phase + (0.5 if sign < 0 else 0) + stance / 2
        start = t - (u % 1 - stance / 2) * period
        swing = np.maximum(0, (u % 1 - stance) / (1 - stance))
        blend = swing**2 * (3 - 2 * swing)
        track = center + sign * 0.098j * np.exp(1j * heading)

        def between(samples):
            a = np.interp(start, t, samples)
            b = np.interp(start + period, t, samples)
            return a + blend * (b - a)

        foot = (between(track) - root) * np.exp(-1j * heading)
        lift = (0.145 if running else 0.075) * np.sin(np.pi * swing) ** 2
        z = 0.035 + lift * weight - height
        target = np.column_stack((foot.real, foot.imag, z))
        offset = joints[side + "_hip_pitch_joint"]
        blocks = [b for b in layout.blocks if offset <= b.q_offset < offset + 6]
        q[:, offset : offset + 6] = leg_ik(blocks, target, between(heading) - heading)

        arm = sign * weight * np.sin(2 * np.pi * phase)
        q[:, joints[side + "_shoulder_pitch_joint"]] = (
            0.1 - (0.52 if running else 0.32) * arm
        )
        q[:, joints[side + "_shoulder_roll_joint"]] = sign * (0.16 + 0.04 * weight)
        q[:, joints[side + "_elbow_joint"]] = 1.22 - weight * (
            1.05 if running else 0.36
        )

    # The mapper only consumes positions when constructing skeleton clips.
    return ke.animation.ArticulationMotion.from_arrays(
        layout=layout,
        q=q,
        qd=np.zeros((len(q), layout.nv), dtype=np.float32),
        fps=FPS,
        motion_name=name,
    )


def make_clips():
    data = ke.asset.MJCFLoader.load(mjcf_path=str(DEFAULT_CHARACTER), order="DFS")
    layout = ke.animation.ArticulationCoordinateLayout.from_data(
        data=data, free_root=True
    )
    clips = [stride(layout, "Idle", 0, 0)]
    for name, speed in (("Walk", WALK_SPEED), ("Run", RUN_SPEED)):
        clips.append(stride(layout, name, speed, 0))
        for side, sign in (("left", 1), ("right", -1)):
            for rate in (0.8, 1.8):
                clips.append(
                    stride(layout, f"{name} {side} {rate}", speed, sign * rate)
                )
    clips.extend(
        [stride(layout, "Pivot left", 0, 3), stride(layout, "Pivot right", 0, -3)]
    )
    return ke.animation.ArticulationMotionMapper(layout), clips


if __name__ == "__main__":
    mapper, clips = make_clips()
    app = Viewer(database(mapper, clips), argparse.Namespace())
    app.initialize(width=1280, height=720, up_axis=ke.UpAxis.Z)
    app.start()
