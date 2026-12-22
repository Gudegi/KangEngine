"""FBX clip selection and animation layer sampling."""

import numpy as np
import pytest

from kangengine import UpAxis, asset, tasks


@pytest.fixture
def layered_motion(tmp_path):
    path = tmp_path / "layers.fbx"
    path.write_text("""; FBX 7.4.0 project file
FBXHeaderExtension: {
 FBXHeaderVersion: 1003
 FBXVersion: 7400
}
Objects: {
 Model: 10, "Model::Camera", "Camera" { }
 NodeAttribute: 11, "NodeAttribute::Camera", "Camera" { }
 Model: 12, "Model::Switcher", "CameraSwitcher" { }
 NodeAttribute: 13, "NodeAttribute::Switcher", "CameraSwitcher" { }
 Model: 1, "Model::Root", "LimbNode" {
  Properties70: {
   P: "Lcl Translation", "Lcl Translation", "", "A",0,0,0
  }
 }
 AnimationStack: 2, "AnimStack::Empty", "" {
  Properties70: {
   P: "LocalStart", "KTime", "Time", "",0
   P: "LocalStop", "KTime", "Time", "",92372316000
  }
 }
 AnimationStack: 3, "AnimStack::Move", "" {
  Properties70: {
   P: "LocalStart", "KTime", "Time", "",0
   P: "LocalStop", "KTime", "Time", "",46186158000
  }
 }
 AnimationLayer: 4, "AnimLayer::Base", "" { }
 AnimationLayer: 5, "AnimLayer::Offset", "" {
  Properties70: {
   P: "Weight", "Number", "", "A",50
   P: "BlendMode", "enum", "", "",0
  }
 }
 AnimationCurveNode: 6, "AnimCurveNode::T", "" { }
 AnimationCurveNode: 7, "AnimCurveNode::T", "" { }
 AnimationCurve: 8, "AnimCurve::BaseX", "" {
  KeyTime: *2 { a: 0,46186158000 }
  KeyValueFloat: *2 { a: 0,100 }
  KeyAttrFlags: *1 { a: 4 }
  KeyAttrDataFloat: *4 { a: 0,0,0,0 }
  KeyAttrRefCount: *1 { a: 2 }
 }
 AnimationCurve: 9, "AnimCurve::OffsetX", "" {
  KeyTime: *2 { a: 0,46186158000 }
  KeyValueFloat: *2 { a: 40,40 }
  KeyAttrFlags: *1 { a: 4 }
  KeyAttrDataFloat: *4 { a: 0,0,0,0 }
  KeyAttrRefCount: *1 { a: 2 }
 }
}
Connections: {
 C: "OO",10,0
 C: "OO",11,10
 C: "OO",12,0
 C: "OO",13,12
 C: "OO",1,0
 C: "OO",4,3
 C: "OO",5,3
 C: "OO",6,4
 C: "OO",7,5
 C: "OP",6,1,"Lcl Translation"
 C: "OP",7,1,"Lcl Translation"
 C: "OP",8,6,"d|X"
 C: "OP",9,7,"d|X"
}
""")
    return path


def test_layered_motion_and_empty_take(layered_motion):
    path = layered_motion
    clips = asset.FBXLoader.load_animation_clip_infos(str(path))
    assert [clip.name for clip in clips] == ["Move", "Empty"]
    # The empty take spans two seconds, twice as long as the animated take.
    assert asset.FBXLoader.load_motion(str(path)).motion_name() == "Move"
    result = asset.FBXLoader.parse(str(path), clip_index=0, fps=2)
    assert result.motion.motion_name() == "Move"
    assert result.motion.node_names() == ["Model::Root"]
    assert asset.FBXLoader.load_skeleton(str(path)).node_names() == ["Model::Root"]

    # The 50% additive layer shifts every frame by 20 cm before scaling.
    np.testing.assert_allclose(
        result.motion.root_translations()[:, 0], [0.2, 0.7, 1.2], atol=1e-6
    )
    empty = asset.FBXLoader.load_motion(str(path), clip_index=1, fps=2)
    assert empty.motion_name() == "Empty"
    with pytest.raises(RuntimeError, match="out of range"):
        asset.FBXLoader.load_motion(str(path), clip_index=2)


def test_async_motion_options_and_mesh_dependency(layered_motion):
    path = str(layered_motion)
    obj = layered_motion.with_suffix(".obj")
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")
    options = dict(clip_index=0, fps=12, scale=0.5, up_axis=None)
    expected = asset.FBXLoader.load_motion(path, **options)
    with tasks.BackgroundTasks() as session:
        mesh = asset.load_obj_async(session, str(obj))
        failed = asset.FBXLoader.load_motion_async(session, path, clip_index=2)
        failed.wait()
        with pytest.raises(RuntimeError, match="out of range"):
            failed.result()
        request = asset.FBXLoader.load_motion_async(session, path, after=[mesh], **options)
        request.wait()
        assert request.progress() == ("sampling", expected.num_frames(), expected.num_frames())
        assert mesh.result() is not None
        actual = request.result()
    assert actual.motion_name() == expected.motion_name()
    assert actual.fps() == expected.fps()
    np.testing.assert_array_equal(actual.root_translations(), expected.root_translations())
    np.testing.assert_array_equal(actual.local_rotations_wxyz(), expected.local_rotations_wxyz())


def test_animated_z_up_translation_uses_target_axis_and_units(layered_motion):
    settings = """GlobalSettings: {
 Properties70: {
  P: "UpAxis", "int", "Integer", "",2
  P: "FrontAxis", "int", "Integer", "",1
  P: "FrontAxisSign", "int", "Integer", "",-1
  P: "CoordAxis", "int", "Integer", "",0
  P: "UnitScaleFactor", "double", "Number", "",0.1
 }
}
"""
    text = layered_motion.read_text().replace("Objects:", settings + "Objects:")
    layered_motion.write_text(text.replace("d|X", "d|Z"))
    path = str(layered_motion)
    # The source curve is in millimeters along +Z, including the first frame.
    heights = np.array([20, 70, 120])
    motion = asset.FBXLoader.load_motion(path, fps=2)
    expected = heights[:, None] * [0, 0.001, 0]
    np.testing.assert_allclose(motion.root_translations(), expected, atol=1e-7)
    np.testing.assert_allclose(motion.global_positions()[:, 0], expected, atol=1e-7)
    for axis in (UpAxis.Z, None):
        raw = asset.FBXLoader.load_motion(path, -1, 2, 1.0, up_axis=axis)
        np.testing.assert_allclose(raw.root_translations(), heights[:, None] * [0, 0, 1])
        assert raw.node_names() == motion.node_names()
