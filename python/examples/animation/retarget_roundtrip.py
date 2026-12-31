"""Generate two short clips and reuse a saved G1 mapping without a motion dataset."""

import argparse
import json
from pathlib import Path

import kangengine as ke
import numpy as np

PROFILES = Path(__file__).resolve().parents[3] / "assets/retarget"


def sample_clip(distance: float) -> ke.animation.SkeletonMotion:
    # Synthetic joint offsets in meters, Y up and Z forward. The names match
    # the example mappings. No body model or captured motion is required.
    names = ["pelvis", "spine1", "spine2", "spine3", "neck", "head"]
    parents = [-1, 0, 1, 2, 3, 4]
    offsets = [[0, 0, 0]] + [[0, 0.12, 0]] * 5
    for side, sign in (("left", 1), ("right", -1)):
        start = len(names)
        names.extend(
            f"{side}_{part}"
            for part in (
                "hip",
                "knee",
                "ankle",
                "foot",
                "collar",
                "shoulder",
                "elbow",
                "wrist",
                "hand",
            )
        )
        parents.extend(
            [
                0,
                start,
                start + 1,
                start + 2,
                3,
                start + 4,
                start + 5,
                start + 6,
                start + 7,
            ]
        )
        offsets.extend(
            [
                [0.1 * sign, -0.1, 0],
                [0, -0.4, 0],
                [0, -0.4, 0],
                [0, -0.05, 0.14],
                [0.08 * sign, 0.1, 0],
                [0.12 * sign, 0, 0],
                [0.28 * sign, 0, 0],
                [0.26 * sign, 0, 0],
                [0.08 * sign, 0, 0],
            ]
        )
    bind = np.tile([1, 0, 0, 0], (len(names), 1)).astype(np.float32)
    skeleton: ke.animation.SkeletonTree = ke.animation.SkeletonTree(
        names=names,
        parents=parents,
        local_translations=offsets,
        local_rotations_wxyz=bind,
    )
    t = np.linspace(0, 1, 12)
    roots = np.column_stack((0 * t, 0.95 + 0 * t, distance * t))
    rotations = np.tile(bind, (len(t), 1, 1))
    elbow = names.index("right_elbow")
    rotations[:, elbow, 0] = np.cos(t * 0.4)
    rotations[:, elbow, 2] = np.sin(t * 0.4)
    return ke.animation.SkeletonMotion.from_arrays(
        skeleton_tree=skeleton,
        root_translations=roots,
        local_rotations_wxyz=rotations,
        fps=30,
    )


def save_pair(directory: Path, method: str) -> Path:
    source = json.loads((PROFILES / "motions/smpl_motion.json").read_text())
    source["reference_skeleton"] = "first.bvh"
    (directory / "sample_motion.json").write_text(json.dumps(source, indent=2))
    template = PROFILES / method / "pairs" / f"smpl_to_g1_{method}_retarget.json"
    pair = json.loads(template.read_text())
    pair["source_profile"] = "sample_motion.json"
    pair["target_profile"] = str((template.parent / pair["target_profile"]).resolve())
    path = directory / f"sample_{method}_retarget.json"
    path.write_text(json.dumps(pair, indent=2))
    return path


def main(directory: Path, ik: bool):
    directory.mkdir(parents=True)
    inputs = []
    for name, distance in (("first", 0.06), ("second", 0.12)):
        path = directory / f"{name}.bvh"
        ke.exports.save_motion_bvh(path=path, motion=sample_clip(distance))
        original: ke.animation.SkeletonMotion = ke.asset.BVHLoader.load_motion(
            bvh_path=str(path), scale=1.0
        )
        assert original.num_frames() == 12
        np.testing.assert_allclose(
            original.root_translations()[-1], [0, 0.95, distance], atol=1e-5
        )
        inputs.append(path)

    angle: ke.animation.AngleRetargetProcessor = ke.animation.AngleRetargetProcessor(
        config_path=save_pair(directory, "angle")
    )
    results = angle.process_files(input_paths=inputs, output_directory=directory)
    for result, distance in zip(results, (0.06, 0.12), strict=True):
        clip: ke.animation.SkeletonMotion = ke.asset.BVHLoader.load_motion(
            bvh_path=str(result.output_path), scale=1.0
        )
        assert clip.num_frames() == 12
        roots = clip.root_translations()
        np.testing.assert_allclose(
            roots[-1] - roots[0],
            [0, 0, distance * angle.config.translation_scale],
            atol=1e-5,
        )
        np.testing.assert_allclose(clip.fps(), 30, atol=1e-3)
        print(result.output_path.name, clip.num_frames(), roots[-1] - roots[0])

    if ik:
        solver: ke.animation.IKRetargetProcessor = ke.animation.IKRetargetProcessor(
            config_path=save_pair(directory, "ik")
        )
        for path in inputs:
            output = path.with_suffix(".npz")
            solver.process_file(
                input_path=path, output_path=output, detect_contacts=False
            )
            motion: ke.animation.ArticulationMotion = (
                ke.animation.load_articulation_motion_npz(
                    path=output, layout=solver.layout
                )
            )
            assert motion.q.shape == (12, 36) and motion.qd.shape == (12, 35)
            assert np.isfinite(motion.q).all() and np.isfinite(motion.qd).all()
            assert motion.q[-1, 0] > motion.q[0, 0]
            np.testing.assert_allclose(motion.fps(), 30, atol=1e-3)
            print(
                output.name,
                motion.q.shape,
                motion.qd.shape,
                motion.q[-1, :3] - motion.q[0, :3],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="A new directory for the generated files"
    )
    parser.add_argument(
        "--ik", action="store_true", help="Also solve robot trajectories with Pyroki"
    )
    args = parser.parse_args()
    main(args.directory, args.ik)
