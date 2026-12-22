"""Check the native BVH task lifecycle through the public Python API."""

from pathlib import Path
import time

import pytest

from kangengine import asset


@pytest.fixture
def bvh_path(tmp_path: Path) -> str:
    path = tmp_path / "walk.bvh"
    path.write_text(
        """HIERARCHY
ROOT Armature {
    OFFSET 0 0 0
    CHANNELS 1 Zrotation
    JOINT Hip {
        OFFSET 0 1 0
        CHANNELS 4 Xposition Yposition Zposition Xrotation
        End Site { OFFSET 0 1 0 }
    }
}
MOTION
Frames: 2
Frame Time: 0.025
0 1 2 3 45
0 4 5 6 90
""",
        encoding="utf-8",
    )
    return str(path)


def wait_for(task: asset.MotionLoadTask) -> None:
    deadline = time.monotonic() + 5
    while not task.done():
        assert time.monotonic() < deadline, "BVH worker timed out"
        time.sleep(0.001)


def test_matches_sync_after_session_close(bvh_path: str):
    options = dict(bvh_path=bvh_path, scale=2.0, has_armature_joint=True)
    expected = asset.BVHLoader.load_motion(**options)
    with asset.BackgroundTasks() as tasks:
        task = asset.BVHLoader.load_motion_async(tasks=tasks, **options)
        wait_for(task)
        assert task.progress() == ("converting", 2, 2)

    motion = task.result()
    assert motion is not None
    assert motion.num_joints() == 1
    assert motion.fps() == 40.0
    assert motion.root_translations_flat() == expected.root_translations_flat()
    assert motion.local_rotations_wxyz_flat() == expected.local_rotations_wxyz_flat()
    with pytest.raises(RuntimeError, match="consumed"):
        task.result()
    tasks.close()
    with pytest.raises(RuntimeError, match="closed"):
        asset.BVHLoader.load_motion_async(tasks=tasks, **options)


def test_skeleton_and_parse_match_sync(bvh_path: str):
    options = dict(bvh_path=bvh_path, scale=2.0, has_armature_joint=True)
    loader = asset.BVHLoader
    with asset.BackgroundTasks() as tasks:
        skeleton = loader.load_skeleton_async(tasks, **options)
        parsed = loader.parse_async(tasks, **options, after=[skeleton])
        parsed.wait()

    assert skeleton.result().node_names() == loader.load_skeleton(**options).node_names()
    actual, expected = parsed.result(), loader.parse(**options)
    assert actual.frame_count == expected.frame_count
    assert actual.frame_rate == expected.frame_rate
    assert actual.motion.root_translations_flat() == expected.motion.root_translations_flat()


def test_cancel_error_and_retry(bvh_path: str):
    with asset.BackgroundTasks() as tasks:
        for path in (bvh_path, bvh_path + ".missing"):
            task = asset.BVHLoader.load_motion_async(tasks=tasks, bvh_path=path)
            wait_for(task)
            task.cancel()
            assert task.result() is None

        failed = asset.BVHLoader.load_motion_async(
            tasks=tasks, bvh_path=bvh_path + ".missing"
        )
        wait_for(failed)
        with pytest.raises(RuntimeError, match="Failed to open BVH"):
            failed.result()
        with pytest.raises(RuntimeError, match="consumed"):
            failed.result()

        retry = asset.BVHLoader.load_motion_async(tasks=tasks, bvh_path=bvh_path)
        wait_for(retry)
        assert retry.result().num_frames() == 2


def test_priorities_and_fan_in(bvh_path: str):
    priority = asset.TaskPriority
    load = asset.BVHLoader.load_motion_async
    with asset.BackgroundTasks(workers=2) as tasks:
        first = load(tasks, bvh_path, priority=priority.PREFETCH)
        second = load(tasks, bvh_path)
        joined = load(tasks, bvh_path, priority=priority.INTERACTIVE,
                      after=[first, second])
        wait_for(joined)
        assert first.done() and second.done()
        assert first.result().num_frames() == 2
        assert second.result().num_frames() == 2
        assert joined.result().num_frames() == 2

        # A consumed result still has a successful execution outcome.
        late = load(tasks, bvh_path, after=[joined])
        wait_for(late)
        assert late.result().num_frames() == 2


def test_failed_branch_and_foreign_session(bvh_path: str):
    load = asset.BVHLoader.load_motion_async
    with asset.BackgroundTasks(workers=1) as tasks, asset.BackgroundTasks() as other:
        failed = load(tasks, bvh_path + ".missing")
        independent = load(tasks, bvh_path)
        blocked = load(tasks, bvh_path, after=[failed, independent])
        child = load(tasks, bvh_path, after=[blocked])
        wait_for(child)
        assert child.result() is None
        assert blocked.result() is None
        with pytest.raises(RuntimeError, match="Failed to open"):
            failed.result()
        wait_for(independent)
        assert independent.result().num_frames() == 2
        with pytest.raises(ValueError, match="another session"):
            load(other, bvh_path, after=[independent])
        with pytest.raises(TypeError):
            load(tasks, bvh_path, after=[None])


@pytest.mark.parametrize("workers", [0, -1, 9])
def test_worker_limit(workers: int):
    with pytest.raises(ValueError, match="workers"):
        asset.BackgroundTasks(workers=workers)
