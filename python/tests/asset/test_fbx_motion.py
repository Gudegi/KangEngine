"""FBX clip selection and animation layer sampling."""

import numpy as np
import pytest

from kangengine import asset


def test_layered_motion_and_empty_take(tmp_path):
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
 AnimationStack: 2, "AnimStack::Empty", "" { }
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
    clips = asset.FBXLoader.load_animation_clip_infos(str(path))
    assert [clip.name for clip in clips] == ["Move", "Empty"]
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
