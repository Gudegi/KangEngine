"""Bind-space conversion shared by FBX characters and deformable surfaces."""

import base64
from pathlib import Path

import numpy as np
import pytest

from kangengine import UpAxis, animation, asset, tasks, visual


def _write_skin(path, *, inconsistent=False, unit_cm=1, front_sign=1, rotated_root=False):
    def values(matrix):
        return ",".join(str(v) for v in matrix.T.ravel())

    mesh_bind = np.diag([2.0, 3.0, 4.0, 1.0])
    mesh_bind[:3, 3] = (5, 6, 7)
    clusters = []
    for slot in range(2):
        bone_bind = np.eye(4)
        bone_bind[1, 3] = slot + 1
        if rotated_root and slot == 0:
            bone_bind[:2, :2] = [[0, -1], [1, 0]]
        relative = np.linalg.inv(bone_bind) @ mesh_bind
        if inconsistent and slot == 1:
            relative[0, 3] += 1
        clusters.append(f"""
        Deformer: {20 + slot}, "SubDeformer::Bone{slot}", "Cluster" {{
            Indexes: *3 {{ a: 0,1,2 }}
            Weights: *3 {{ a: 0.5,0.5,0.5 }}
            Transform: *16 {{ a: {values(relative)} }}
            TransformLink: *16 {{ a: {values(bone_bind)} }}
        }}""")
    text = (
        """; FBX 7.4.0 project file
FBXHeaderExtension: { FBXHeaderVersion: 1003
 FBXVersion: 7400
}
Objects: {
 Geometry: 1, "Geometry::Triangle", "Mesh" {
  Vertices: *9 { a: 0,0,0,1,0,0,0,1,0 }
  PolygonVertexIndex: *3 { a: 0,1,-3 }
  LayerElementNormal: 0 {
   Version: 101
   Name: ""
   MappingInformationType: "ByPolygonVertex"
   ReferenceInformationType: "Direct"
   Normals: *9 { a: 1,1,0,1,1,0,1,1,0 }
  }
 }
 Model: 2, "Model::Triangle", "Mesh" { Version: 232 }
 Model: 3, "Model::Bone0", "LimbNode" {
  Version: 232
  Properties70: {
   P: "Lcl Translation", "Lcl Translation", "", "A",0,1,0
  }
 }
 Model: 4, "Model::Bone1", "LimbNode" {
  Version: 232
  Properties70: {
   P: "Lcl Translation", "Lcl Translation", "", "A",0,1,0
  }
 }
 Deformer: 10, "Deformer::Skin", "Skin" { Version: 101 }
 AnimationStack: 30, "AnimStack::Static", "" {
  Properties70: {
   P: "LocalStart", "KTime", "Time", "",0
   P: "LocalStop", "KTime", "Time", "",46186158000
  }
 }
 AnimationLayer: 31, "AnimLayer::Base", "" { }
"""
        + "\n".join(clusters)
        + """
}
Connections: {
 C: "OO",1,2
 C: "OO",2,0
 C: "OO",3,0
 C: "OO",4,3
 C: "OO",10,1
 C: "OO",20,10
 C: "OO",21,10
 C: "OO",3,20
 C: "OO",4,21
 C: "OO",31,30
}
"""
    )
    settings = f"""GlobalSettings: {{
 Properties70: {{
  P: "UpAxis", "int", "Integer", "",1
  P: "FrontAxis", "int", "Integer", "",2
  P: "FrontAxisSign", "int", "Integer", "",{front_sign}
  P: "CoordAxis", "int", "Integer", "",0
  P: "UnitScaleFactor", "double", "Number", "",{unit_cm}
 }}
}}
"""
    path.write_text(text.replace("Objects:", settings + "Objects:"))


def test_recover_parent_local_bind_without_changing_animation(tmp_path):
    path = tmp_path / "posed.fbx"
    _write_skin(path, rotated_root=True)
    loader = asset.FBXLoader
    options = dict(scale=0.5, up_axis=UpAxis.Z)
    original = loader.load_skeleton(str(path), **options)
    character = loader.parse(str(path), **options)
    skin = character.skinned_meshes[0]
    tree = loader.load_skeleton(str(path), bind_pose=True, **options)
    with tasks.BackgroundTasks() as session:
        request = loader.load_skeleton_async(session, str(path), bind_pose=True, **options)
        request.wait()
        async_tree = request.result()

    for bind in (tree, async_tree):
        rotations = np.stack([np.asarray(bind.local_rotation(i)) for i in range(2)])
        state = animation.SkeletonState.from_rotation_and_root_translation(
            bind, rotations, bind.local_translation(0), True
        )
        np.testing.assert_allclose(state.compute_global_matrices(), skin.bind_bone_matrices, atol=1e-6)
        np.testing.assert_allclose(bind.local_translation(1), [0.5, 0, 0], atol=1e-6)
    np.testing.assert_allclose(original.local_translation(1), [0, 0.5, 0], atol=1e-6)
    assert not np.allclose(character.motion.frame(0).compute_global_matrices(), skin.bind_bone_matrices)


@pytest.mark.parametrize("clip_index,skin", [(-1, True), (-1, False), (None, True)])
def test_editor_import_keeps_bind_separate_from_the_first_sample(tmp_path, clip_index, skin):
    path = tmp_path / "posed.fbx"
    _write_skin(path, rotated_root=True)
    loader = asset.FBXLoader
    options = dict(fbx_path=str(path), scale=0.5)
    reference = loader.parse(**options)
    bind = loader.load_skeleton(**options, bind_pose=True)
    options.update(clip_index=clip_index, skin=skin)
    with tasks.BackgroundTasks() as session:
        request = loader._parse_clip_async(session, **options)
        request.wait()
        background = request.result()

    for result in (loader._parse_clip(**options), background):
        assert result.bind_tree.node_names() == bind.node_names()
        for idx in range(bind.num_joints()):
            np.testing.assert_array_equal(result.bind_tree.local_translation(idx), bind.local_translation(idx))
            np.testing.assert_array_equal(result.bind_tree.local_rotation(idx), bind.local_rotation(idx))
        if clip_index is not None:
            np.testing.assert_array_equal(
                result.motion.local_rotations_wxyz(), reference.motion.local_rotations_wxyz()
            )
        else:
            assert result.motion is None
        meshes = result.meshes
        assert bool(meshes) == skin
        if skin:
            np.testing.assert_array_equal(
                meshes[0].bind_bone_matrices, reference.skinned_meshes[0].bind_bone_matrices
            )


def test_bind_pose_record_and_unweighted_end(tmp_path):
    path = tmp_path / "pose.fbx"
    path.write_text("""; FBX 7.4.0 project file
FBXHeaderExtension: { FBXHeaderVersion: 1003
 FBXVersion: 7400
}
Objects: {
 Model: 1, "Model::Root", "LimbNode" { }
 Model: 2, "Model::End", "LimbNode" {
  Properties70: {
   P: "Lcl Translation", "Lcl Translation", "", "A",2,0,0
  }
 }
 Pose: 3, "Pose::BindPose", "BindPose" {
  PoseNode: {
   Node: 1
   Matrix: *16 { a: 0,1,0,0,-1,0,0,0,0,0,1,0,0,3,0,1 }
  }
 }
}
Connections: {
 C: "OO",1,0
 C: "OO",2,1
}
""")
    tree = asset.FBXLoader.load_skeleton(str(path), scale=1, up_axis=None, bind_pose=True)
    rotations = np.stack([np.asarray(tree.local_rotation(i)) for i in range(2)])
    state = animation.SkeletonState.from_rotation_and_root_translation(
        tree, rotations, tree.local_translation(0), True
    )
    np.testing.assert_allclose(state.compute_global_matrices()[:, :3, 3], [[0, 3, 0], [0, 5, 0]], atol=1e-6)

    # An Angle target may contain only a skeleton, without an animation stack.
    rig = asset.FBXLoader._parse_clip(str(path), scale=1, clip_index=None)
    assert rig.motion is None and not rig.meshes
    assert rig.bind_tree.node_names() == tree.node_names()


def test_units_and_target_axes_match_across_geometry_fk_and_bind(tmp_path):
    path = tmp_path / "meters.fbx"
    _write_skin(path, unit_cm=100)
    source = str(path)
    result = asset.FBXLoader.parse(source, up_axis=UpAxis.Z)
    mesh = result.skinned_meshes[0]
    np.testing.assert_allclose(
        mesh.vertices, [[5, -7, 6], [7, -7, 6], [5, -7, 9]], atol=1e-6
    )
    np.testing.assert_allclose(
        result.motion.global_positions()[0], [[0, 0, 1], [0, 0, 2]], atol=1e-6
    )
    np.testing.assert_allclose(
        result.motion.frame(0).compute_global_matrices() @ mesh.inverse_bind_matrices,
        np.stack([np.eye(4)] * 2),
        atol=1e-6,
    )
    static = asset.FBXLoader.load_meshes(source, up_axis=UpAxis.Z)[0]
    assert static.mesh_data.vertices[2].z == pytest.approx(1)
    tree = asset.FBXLoader.load_skeleton(source, up_axis=UpAxis.X)
    assert tree.local_translation(0).x == pytest.approx(1)
    manual = asset.FBXLoader.load_skinned_meshes(source, 0.5, up_axis=None)[0]
    np.testing.assert_allclose(manual.vertices[0], [2.5, 3, 3.5])


def test_separate_files_resolve_units_independently(tmp_path):
    motion, bind = tmp_path / "cm.fbx", tmp_path / "meters.fbx"
    _write_skin(motion)
    _write_skin(bind, unit_cm=100)
    character = asset.FBXLoader.load_character_with_bind(
        str(motion), str(bind), up_axis=UpAxis.Z
    )
    np.testing.assert_allclose(
        character.motion.root_translations()[0], [0, 0, 0.01], atol=1e-7
    )
    np.testing.assert_allclose(character.skinned_meshes[0].vertices[0], [5, -7, 6])
    assert character.skinned_meshes[0].bone_node_indices == [0, 1]


def test_left_handed_bind_and_winding(tmp_path):
    path = tmp_path / "left.fbx"
    _write_skin(path, front_sign=-1, unit_cm=100)
    mesh = asset.FBXLoader.load_skinned_meshes(str(path))[0]
    np.testing.assert_allclose(mesh.vertices[0], [5, 6, -7], atol=1e-6)
    a, b, c = mesh.vertices[mesh.mesh_data.indices]
    assert np.cross(b - a, c - a)[2] < 0
    raw = asset.FBXLoader.load_skinned_meshes(str(path), up_axis=None)[0]
    np.testing.assert_allclose(raw.vertices[0], [5, 6, 7])


def test_bind_baked_once_across_loader_paths_and_surface(tmp_path):
    path = tmp_path / "skin.fbx"
    _write_skin(path)
    mesh = asset.FBXLoader.load_skinned_meshes(str(path), scale=1)[0]
    expected = np.array(((5, 6, 7), (7, 6, 7), (5, 9, 7)))
    np.testing.assert_allclose(mesh.vertices, expected, atol=1e-6)
    normal = np.array((0.5, 1 / 3, 0))
    normal /= np.linalg.norm(normal)
    np.testing.assert_allclose(mesh.normals, np.tile(normal, (3, 1)), atol=1e-6)
    tree = asset.FBXLoader.load_skeleton(str(path), scale=1)
    surface = visual.SkinnedSurfaceAsset.from_fbx(tree, mesh)
    np.testing.assert_allclose(surface.positions, expected, atol=1e-6)
    single = asset.FBXLoader.load_character(str(path), scale=1, fps=30)
    bind_path = tmp_path / "separate_bind.fbx"
    bind_path.write_bytes(path.read_bytes())
    split = asset.FBXLoader.load_character_with_bind(
        str(path), str(bind_path), scale=1, fps=30
    )
    for character in (single, split):
        np.testing.assert_allclose(
            character.skinned_meshes[0].vertices, expected, atol=1e-6
        )


def test_external_skeleton_maps_names_and_rejects_missing_bones(tmp_path):
    path = tmp_path / "skin.fbx"
    _write_skin(path)
    tree = animation.SkeletonTree(
        names=["Model::Bone1", "Model::Bone0"],
        parents=[1, -1],
        local_translations=[[0, 1, 0], [0, 1, 0]],
        local_rotations_wxyz=[[1, 0, 0, 0]] * 2,
    )
    mesh = asset.FBXLoader.load_skinned_meshes(str(path), scale=1, skeleton_tree=tree)[
        0
    ]
    assert mesh.bone_node_indices == [
        tree.node_names().index(name) for name in mesh.bone_names
    ]
    missing = animation.SkeletonTree(
        names=["Missing"],
        parents=[-1],
        local_translations=[[0, 0, 0]],
        local_rotations_wxyz=[[1, 0, 0, 0]],
    )
    with pytest.raises(RuntimeError, match="missing from target skeleton"):
        asset.FBXLoader.load_skinned_meshes(str(path), scale=1, skeleton_tree=missing)


def test_inconsistent_cluster_bind_transforms_are_rejected(tmp_path):
    path = tmp_path / "bad_skin.fbx"
    _write_skin(path, inconsistent=True)
    with pytest.raises(RuntimeError, match="inconsistent bind transforms"):
        asset.FBXLoader.load_skinned_meshes(str(path), scale=1)


def test_async_character_and_bind_keep_units_and_skin(tmp_path):
    motion, bind = tmp_path / "motion.fbx", tmp_path / "bind.fbx"
    _write_skin(motion)
    _write_skin(bind, unit_cm=100)
    options = dict(clip_index=0, fps=12, up_axis=UpAxis.Z)
    with tasks.BackgroundTasks(workers=2) as session:
        single = asset.FBXLoader.parse_async(session, str(motion), **options)
        split = asset.FBXLoader.parse_with_bind_async(
            session, str(motion), str(bind), after=[single], **options
        )
        split.wait()
        assert isinstance(single, asset.FBXImportTask)
        assert split.status() == tasks.TaskStatus.SUCCEEDED

    expected = asset.FBXLoader.parse(str(motion), **options)
    expected_split = asset.FBXLoader.parse_with_bind(str(motion), str(bind), **options)
    for request, reference in ((single, expected), (split, expected_split)):
        result = request.result()
        assert [c.name for c in result.clips] == [c.name for c in reference.clips]
        assert result.diagnostics.warnings == reference.diagnostics.warnings
        assert result.character.motion.fps() == 12
        np.testing.assert_array_equal(
            result.motion.root_translations(), reference.motion.root_translations()
        )
        mesh, source = result.skinned_meshes[0], reference.skinned_meshes[0]
        assert mesh.bone_node_indices == source.bone_node_indices
        np.testing.assert_array_equal(mesh.vertices, source.vertices)
        np.testing.assert_array_equal(mesh.bone_weights, source.bone_weights)
        np.testing.assert_array_equal(mesh.inverse_bind_matrices, source.inverse_bind_matrices)


def test_async_fbx_values_match_sync(tmp_path):
    motion, bind = tmp_path / "motion.fbx", tmp_path / "bind.fbx"
    _write_skin(motion)
    _write_skin(bind, unit_cm=100)
    loader = asset.FBXLoader
    path = str(motion)
    options = dict(scale=0.25, up_axis=UpAxis.Z)
    tree = loader.load_skeleton(path, **options)
    expected = loader.load_skinned_meshes(path, skeleton_tree=tree, **options)
    with tasks.BackgroundTasks(workers=2) as session:
        skeleton = loader.load_skeleton_async(session, path, **options)
        clips = loader.load_animation_clip_infos_async(session, path)
        skins = loader.load_skinned_meshes_async(
            session, path, skeleton_tree=tree, after=[skeleton], **options
        )
        del tree
        single = loader.load_character_async(session, path, 0, 12, **options)
        split = loader.load_character_with_bind_async(
            session, path, str(bind), 0, 12, after=[single, clips, skins], **options
        )
        split.wait()

    assert skeleton.result().node_names() == loader.load_skeleton(path, **options).node_names()
    assert [c.name for c in clips.result()] == [
        c.name for c in loader.load_animation_clip_infos(path)
    ]
    np.testing.assert_array_equal(skins.result()[0].vertices, expected[0].vertices)
    for result, reference in (
        (single.result(), loader.load_character(path, 0, 12, **options)),
        (split.result(), loader.load_character_with_bind(path, str(bind), 0, 12, **options)),
    ):
        assert type(result) is type(reference)
        assert result.motion.fps() == reference.motion.fps() == 12
        np.testing.assert_array_equal(
            result.skinned_meshes[0].vertices, reference.skinned_meshes[0].vertices
        )


def test_concurrent_embedded_texture_publication(tmp_path, monkeypatch):
    for variable in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(variable, str(tmp_path))
    path = tmp_path / "model.fbx"
    _write_skin(path)
    name = "body.png"
    data = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4096
    objects = f"""
 Material: 50, "Material::Paint", "" {{
  Version: 102
  ShadingModel: "phong"
 }}
 Texture: 51, "Texture::Albedo", "" {{
  Type: "TextureVideoClip"
  FileName: "{name}"
  RelativeFilename: "{name}"
 }}
 Video: 52, "Video::Body", "Clip" {{
  Type: "Clip"
  FileName: "{name}"
  RelativeFilename: "{name}"
  Content: , "{base64.b64encode(data).decode()}"
 }}
"""
    links = """
 C: "OO",50,2
 C: "OP",51,50,"DiffuseColor"
 C: "OO",52,51
"""
    source = path.read_text().replace("Objects: {", "Objects: {" + objects)
    path.write_text(source.replace("Connections: {", "Connections: {" + links))
    with tasks.BackgroundTasks(workers=4) as session:
        characters = [asset.FBXLoader.parse_async(session, str(path)) for _ in range(2)]
        meshes = [asset.FBXLoader.load_meshes_async(session, str(path)) for _ in range(2)]
        for request in characters + meshes:
            request.wait()
        imports = [request.result().skinned_meshes[0] for request in characters]
        imports.extend(request.result()[0] for request in meshes)

    cache = tmp_path / "kangengine" / "fbx_embedded_textures"
    published, = cache.iterdir()
    assert published.read_bytes() == data
    for mesh in imports:
        material = mesh.materials[0]
        assert material.has_embedded_diffuse_texture
        assert Path(material.diffuse_texture_path) == published
    assert len(imports[-1].mesh_data.vertices) == 3

    # A blocked destination must leave no staging file behind.
    published.unlink()
    published.mkdir()
    asset.FBXLoader.load_meshes(str(path))
    assert list(cache.iterdir()) == [published]
    published.rmdir()
    asset.FBXLoader.load_meshes(str(path))
    assert published.read_bytes() == data
