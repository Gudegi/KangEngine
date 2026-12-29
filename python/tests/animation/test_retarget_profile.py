from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import kangengine as ke
import pytest


ROOT = Path(__file__).resolve().parents[3]


def test_mixamo_angle_config_uses_profile_units_for_bind_root():
    motion = json.loads(
        (ROOT / "assets/retarget/motions/mixamo_motion.json").read_text()
    )
    pair = json.loads(
        (
            ROOT
            / "assets/retarget/angle/pairs/mixamo_to_kw5_angle_retarget.json"
        ).read_text()
    )

    assert motion["translation_unit_scale"] == pytest.approx(0.01)
    assert pair["translation_scale"] == pytest.approx(0.95109008)
    assert pair["source_bind_root"] == pytest.approx(
        [6.0e-8, 1.0427047, 0.01554256]
    )


def test_angle_editor_can_wait_for_a_clip_without_a_dataset(monkeypatch, tmp_path):
    pair = ROOT / "assets/retarget/angle/pairs/mixamo_to_kw5_angle_retarget.json"
    monkeypatch.delenv("KE_MOTION_DATASETS_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="KE_MOTION_DATASETS_DIR"):
        ke.animation.AngleRetargetConfig.load(pair)

    load = ke.animation.AngleRetargetConfig._load_for_clip
    pending = load(pair, None)
    assert pending.source_profile.reference_skeleton is None
    assert pending.target_profile.skeleton.name == "kw5.xml"
    assert len(pending.joint_map) == 17
    for source in (tmp_path / "clip.fbx", tmp_path / "clip.bvh"):
        config = load(pair, source)
        assert config.source_profile.reference_skeleton == source
        assert config.joint_map == pending.joint_map
        assert config.source_profile.translation_unit_scale == 0.01

    monkeypatch.setenv("KE_MOTION_DATASETS_DIR", str(tmp_path))
    reference = tmp_path / "Mixamo/bvh/T-Pose.bvh"
    reference.parent.mkdir(parents=True)
    reference.touch()
    assert load(pair, None) == ke.animation.AngleRetargetConfig.load(pair)


def test_angle_editor_does_not_defer_invalid_profiles(tmp_path):
    path = tmp_path / "test_angle_retarget.json"
    source = tmp_path / "test_motion.json"
    target = tmp_path / "test_angle_target.json"
    path.write_text(json.dumps({
        "version": 2, "joint_map": {}, "source_profile": source.name, "target_profile": target.name,
    }))
    load = ke.animation.AngleRetargetConfig._load_for_clip
    with pytest.raises(FileNotFoundError, match=source.name):
        load(path, None)
    ke.animation.MotionSourceProfile("test").save(source)
    with pytest.raises(ValueError, match="reference_skeleton"):
        load(path, None)
    ke.animation.MotionSourceProfile("test", reference_skeleton=tmp_path / "missing.bvh").save(source)
    with pytest.raises(FileNotFoundError, match=target.name):
        load(path, None)


def test_angle_save_as_keeps_other_pair_profiles(tmp_path):
    first = tmp_path / "first_angle_retarget.json"
    second = tmp_path / "second_angle_retarget.json"
    config = ke.animation.AngleRetargetConfig(
        joint_map={"root": "root"},
        source_profile=ke.animation.MotionSourceProfile(
            "clip", translation_unit_scale=0.01, reference_skeleton=tmp_path / "clip.fbx"
        ),
        target_profile=ke.animation.AngleTargetProfile("robot", tmp_path / "robot.xml"),
    )
    config.save(first)
    original = ke.animation.AngleRetargetConfig.load(first)
    changed = replace(
        config,
        source_profile=replace(config.source_profile, translation_unit_scale=1.0),
        target_profile=replace(config.target_profile, skeleton=tmp_path / "other/robot.xml"),
    )
    changed.save(second)
    assert ke.animation.AngleRetargetConfig.load(first) == original
    assert ke.animation.AngleRetargetConfig.load(second) == changed
    assert changed.source_profile_path != original.source_profile_path
    assert changed.target_profile_path != original.target_profile_path

    # Saving the same calibration again must reuse the files it already owns.
    repeated = replace(changed, source_profile_path="", target_profile_path="")
    repeated.save(second)
    assert repeated == changed


def test_angle_and_ik_share_smpl_motion_profile():
    angle = ke.animation.AngleRetargetConfig.load(
        ROOT / "assets/retarget/angle/pairs/smpl_to_kw5_angle_retarget.json"
    )
    ik = ke.animation.IKRetargetConfig.load(
        ROOT / "assets/retarget/ik/pairs/smpl_to_g1_ik_retarget.json"
    )

    assert angle.source_profile_path == str(ik.source_profile_path)
    assert angle.source_profile == ik.source_profile


def test_skeleton_profile_round_trip(tmp_path: Path):
    reference = tmp_path / "robot.xml"
    profile = ke.animation.AngleTargetProfile("robot", reference, "z_up_x_forward")
    path = tmp_path / "robot_angle_target.json"

    profile.save(path)

    assert ke.animation.AngleTargetProfile.load(path) == profile
    with pytest.raises(ValueError, match="_angle_target.json"):
        profile.save(tmp_path / "robot.json")


def test_motion_profile_preserves_dataset_reference(tmp_path: Path):
    dataset_root = tmp_path / "datasets"
    reference = dataset_root / "soma" / "reference.bvh"
    reference.parent.mkdir(parents=True)
    reference.touch()
    profile_path = tmp_path / "soma_motion.json"
    profile_path.write_text(
        '{"version": 1, "name": "soma", '
        '"reference_skeleton": "dataset://soma/reference.bvh"}',
        encoding="utf-8",
    )

    with patch.dict(
        "os.environ", {"KE_MOTION_DATASETS_DIR": str(dataset_root)}, clear=False
    ):
        profile = ke.animation.MotionSourceProfile.load(profile_path)
        profile.save(profile_path)
        reloaded = ke.animation.MotionSourceProfile.load(profile_path)

    assert profile.reference_skeleton == reference.resolve()
    assert reloaded == profile
    assert "dataset://soma/reference.bvh" in profile_path.read_text(encoding="utf-8")
