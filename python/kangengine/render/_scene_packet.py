"""Owned scene packets shared by static files and the browser scene stream."""

from dataclasses import dataclass
from pathlib import Path
import struct
from types import MappingProxyType

import numpy as np

MAX_PACKET_BYTES = 64 * 1024 * 1024
HEADER = struct.Struct("<4sIIQQIIIII5f")
EXTENSION = struct.Struct("<4I")


def _floats(values):
    return np.asarray(values, dtype="<f4").tobytes()


def _matrix(values):
    # Public arrays are [row, column]; GLM and the wire use column-major order.
    return np.asarray(values, dtype="<f4").tobytes(order="F")


def _bytes(values):
    return values + b"\0" * (-len(values) % 4)


def _mesh_record(identity, mesh):
    if mesh.colors:
        raise ValueError("Browser scene input does not yet support vertex colors")
    positions = np.asarray(mesh.vertices, dtype="<f4")
    normals = np.asarray(mesh.normals, dtype="<f4")
    uvs = np.asarray(mesh.uvs, dtype="<f4")
    if not len(uvs):
        # Untextured skin sources need no authored UVs; upload a constant attribute.
        uvs = np.zeros((len(positions), 2), dtype="<f4")
    indices = np.asarray(mesh.indices, dtype="<u4")
    if normals.shape != positions.shape or uvs.shape != (len(positions), 2):
        raise ValueError("Browser meshes require normals and UVs for every vertex")
    return (
        struct.pack("<QII", identity, len(positions), indices.size)
        + positions.tobytes()
        + normals.tobytes()
        + uvs.tobytes()
        + indices.tobytes()
    )


def _texture_record(texture):
    pixels = texture["pixels"]
    if pixels is None:
        from PIL import Image

        with Image.open(texture["path"]) as image:
            pixels = np.asarray(image.convert("RGBA"))
    height, width, channels = pixels.shape
    sampler = texture["sampler"]
    flags = int(texture["srgb"]) | int(texture["flip"]) << 1
    return struct.pack(
        "<Q8I",
        texture["id"],
        width,
        height,
        channels,
        flags,
        int(sampler.wrap_u),
        int(sampler.wrap_v),
        int(sampler.min_filter),
        int(sampler.mag_filter),
    ) + _bytes(np.asarray(pixels, dtype=np.uint8).tobytes())


def _light_records(lights):
    records = []
    kinds = {"directional": 0, "point": 1, "spot": 2, "rect": 3, "dome": 4}
    for item in lights:
        light, kind = item["light"], item["type"]
        record = (
            struct.pack("<I", kinds[kind])
            + _matrix(item["world"])
            + _floats(light.color)
            + _floats([light.intensity])
        )
        if kind == "directional":
            record += _floats(light.direction) + _floats(light.ambient)
        elif kind == "point":
            record += _floats(light.position) + _floats([light.range])
        elif kind == "spot":
            record += (
                _floats(light.position)
                + _floats(light.direction)
                + _floats([light.range, light.inner_cone_angle, light.outer_cone_angle])
            )
        else:
            if light.texture_path:
                raise ValueError(
                    "Browser scene input does not yet support textured lights"
                )
            record += struct.pack(
                "<fII3f",
                light.exposure,
                light.normalize,
                light.enable_color_temperature,
                light.color_temperature,
                light.diffuse,
                light.specular,
            )
            if kind == "rect":
                record += _floats([light.width, light.height])
        records.append(record)
    return tuple(records)


@dataclass(frozen=True)
class ObjectRecord:
    data: bytes
    mesh_id: int
    texture_id: int


def _object_record(item):
    material = item["material"]
    if (
        material["model"] != "pbr"
        or material["unlit"]
        or material["has_native_textures"]
        or material["style"] != 0
        or item["alpha_mode"] != 0
        or item["color"][3] != 1
        or material["base_color"][3] != 1
    ):
        raise ValueError(f"{item['path']}: browser scene input requires opaque lit PBR")
    if set(item["textures"]) - {"base_color_texture"}:
        raise ValueError(
            "Browser scene input supports only the base-color texture slot"
        )
    texture = item["textures"].get("base_color_texture")
    texture_id = 0 if texture is None else texture["id"]
    flags = sum(
        int(item[key]) << shift
        for shift, key in enumerate(
            ("visible", "pickable", "double_sided", "casts_shadow")
        )
    )
    path = item["path"].encode("utf-8")
    data = (
        struct.pack(
            "<4QI", item["id"], item["mesh_id"], item["material_id"], texture_id, flags
        )
        + _matrix(item["world"])
        + _floats(item["color"])
        + _floats(material["base_color"])
        + _floats([material["metallic"], material["roughness"]])
        + _floats(material["emissive"])
        + struct.pack("<I", len(path))
        + _bytes(path)
    )
    return ObjectRecord(data, item["mesh_id"], texture_id)


@dataclass(frozen=True)
class Snapshot:
    sequence: int
    meshes: object
    textures: object
    objects: object
    lights: tuple
    settings: tuple
    skins: object
    batches: object
    geometry: object


@dataclass(frozen=True)
class BatchRecord:
    data: bytes
    mesh_id: int
    texture_id: int
    skin_id: int


def _matrices(values):
    # Each [row, column] matrix has its own column-major wire layout.
    return np.asarray(values, dtype="<f4").swapaxes(1, 2).tobytes()


def _geometry_record(kind, identity, geometry):
    if geometry is None:
        return None
    return (
        struct.pack(
            "<IQII", kind, identity, len(geometry.positions), len(geometry.normals)
        )
        + _floats(geometry.positions)
        + _floats(geometry.normals)
    )


class ScenePacketState:
    """Freeze native values on their owner thread; snapshots contain bytes only."""

    def __init__(self):
        self.snapshot = None
        self._skin_ids = {}
        self._next_skin = 1
        self._geometry_sources = {}

    def update(self, frame, *, background=(0.2, 0.3, 0.3, 1), exposure=1):
        # Copy the maps so clients can still diff against acknowledged snapshots.
        previous = self.snapshot if frame["incremental"] else None
        meshes = dict(previous.meshes) if previous else {}
        textures = dict(previous.textures) if previous else {}
        objects = dict(previous.objects) if previous else {}
        geometry = dict(previous.geometry) if previous else {}
        geometry_sources = dict(self._geometry_sources) if previous else {}

        def freeze_geometry(kind, identity, value):
            key = (kind, identity)
            # Geometry updates replace immutable native sources. Identity is
            # enough to reuse the serialized bytes of an unchanged surface.
            cached = geometry_sources.get(key)
            if cached is not None and cached[0] is value:
                return cached[1]
            data = _geometry_record(kind, identity, value)
            geometry_sources[key] = (value, data)
            return data

        for item in frame["objects"]:
            record = _object_record(item)
            if record.mesh_id not in meshes:
                meshes[record.mesh_id] = _mesh_record(record.mesh_id, item["mesh"])
            for texture in item["textures"].values():
                if texture["id"] not in textures:
                    textures[texture["id"]] = _texture_record(texture)
            objects[item["id"]] = record
            geometry[0, item["id"]] = freeze_geometry(0, item["id"], item["geometry"])
        for identity in frame["removed_objects"]:
            objects.pop(identity, None)

        # Batches are a complete owner-thread snapshot; source definitions are shared.
        batches, skins, skin_ids = {}, {}, {}
        for item in frame.get("batches", ()):
            if item["external"] is not None:
                raise ValueError(
                    "Browser streaming requires explicit CPU snapshots of GPU buffers"
                )
            source = item["skin"]
            skin_id = 0
            if source is not None:
                key = (item["mesh_id"], source)
                skin_id = skin_ids.get(key, self._skin_ids.get(key))
                if skin_id is None:
                    skin_id = self._next_skin
                    self._next_skin += 1
                skin_ids[key] = skin_id
                if skin_id not in skins:
                    if previous and skin_id in previous.skins:
                        skins[skin_id] = previous.skins[skin_id]
                    else:
                        skins[skin_id] = (
                            struct.pack(
                                "<QQII",
                                skin_id,
                                item["mesh_id"],
                                source.bone_count,
                                len(source.indices),
                            )
                            + np.asarray(source.indices, dtype="<i4").tobytes()
                            + _floats(source.weights)
                        )
            base = _object_record({**item, "world": np.eye(4), "color": (1, 1, 1, 1)})
            matrices, colors = item["transforms"], item["colors"]
            joints = item["joints"] if source is not None else np.empty((0, 4, 4))
            owners = item["instance_ids"]
            data = (
                base.data
                + struct.pack(
                    "<Q4I",
                    skin_id,
                    len(matrices),
                    len(colors),
                    len(joints),
                    len(owners),
                )
                + _matrices(matrices)
                + _floats(colors)
                + _matrices(joints)
                + np.asarray(owners, dtype="<u8").tobytes()
            )
            batches[item["id"]] = BatchRecord(
                data, base.mesh_id, base.texture_id, skin_id
            )
            if base.mesh_id not in meshes:
                meshes[base.mesh_id] = _mesh_record(base.mesh_id, item["mesh"])
            for texture in item["textures"].values():
                if texture["id"] not in textures:
                    textures[texture["id"]] = _texture_record(texture)
            geometry[1, item["id"]] = freeze_geometry(1, item["id"], item["geometry"])

        # Drop unreferenced definitions only after both owner lists are complete.
        geometry = {
            key: value
            for key, value in geometry.items()
            if key[1] in (batches if key[0] else objects) and value is not None
        }
        records = (*objects.values(), *batches.values())
        mesh_ids = {value.mesh_id for value in records}
        texture_ids = {value.texture_id for value in records}
        meshes = {key: value for key, value in meshes.items() if key in mesh_ids}
        textures = {key: value for key, value in textures.items() if key in texture_ids}
        lights = (
            _light_records(frame["lights"])
            if frame["lights"] is not None
            else previous.lights
            if previous
            else ()
        )
        settings = (*background, exposure)
        if (
            previous
            and objects == previous.objects
            and lights == previous.lights
            and settings == previous.settings
            and batches == previous.batches
            and geometry == previous.geometry
        ):
            return previous
        sequence = 1 if self.snapshot is None else self.snapshot.sequence + 1
        snapshot = Snapshot(
            sequence,
            MappingProxyType(meshes),
            MappingProxyType(textures),
            MappingProxyType(objects),
            lights,
            settings,
            MappingProxyType(skins),
            MappingProxyType(batches),
            MappingProxyType(geometry),
        )

        # Apply the size limit before publishing or advancing the accepted baseline.
        total_bytes = (
            HEADER.size
            + EXTENSION.size
            + sum(map(len, meshes.values()))
            + sum(map(len, textures.values()))
            + sum(len(record.data) for record in objects.values())
            + sum(len(record.data) for record in batches.values())
            + sum(map(len, skins.values()))
            + sum(map(len, geometry.values()))
            + sum(map(len, lights))
        )
        if total_bytes > MAX_PACKET_BYTES:
            raise ValueError("Browser scene packet exceeds the limit of about 67 MB")
        self.snapshot = snapshot
        self._skin_ids = skin_ids
        self._geometry_sources = {
            key: value for key, value in geometry_sources.items() if key in geometry
        }
        return snapshot


def encode_packet(snapshot, baseline=None):
    """Diff from an acknowledged snapshot, so skipped states cannot lose deletions."""
    meshes = [
        data
        for identity, data in snapshot.meshes.items()
        if baseline is None or identity not in baseline.meshes
    ]
    textures = [
        data
        for identity, data in snapshot.textures.items()
        if baseline is None or identity not in baseline.textures
    ]
    objects = [
        record.data
        for identity, record in snapshot.objects.items()
        if baseline is None or baseline.objects.get(identity) != record
    ]
    removed = (
        [] if baseline is None else baseline.objects.keys() - snapshot.objects.keys()
    )
    skins = [
        data
        for identity, data in snapshot.skins.items()
        if baseline is None or identity not in baseline.skins
    ]
    batches = [
        record.data
        for identity, record in snapshot.batches.items()
        if baseline is None or baseline.batches.get(identity) != record
    ]
    removed_batches = (
        [] if baseline is None else baseline.batches.keys() - snapshot.batches.keys()
    )
    geometry = [
        data
        for key, data in snapshot.geometry.items()
        if baseline is None or baseline.geometry.get(key) != data
    ]
    if baseline is not None:
        for kind, identity in baseline.geometry.keys() - snapshot.geometry.keys():
            if identity in (snapshot.batches if kind else snapshot.objects):
                geometry.append(struct.pack("<IQII", kind, identity, 0, 0))
    lighting_changed = baseline is None or snapshot.lights != baseline.lights
    lights = snapshot.lights if lighting_changed else ()
    flags = int(baseline is None) | int(lighting_changed) << 1
    header = HEADER.pack(
        b"KSCN",
        2,
        flags,
        snapshot.sequence,
        0 if baseline is None else baseline.sequence,
        len(meshes),
        len(textures),
        len(objects),
        len(removed),
        len(lights),
        *snapshot.settings,
    )
    packet = b"".join(
        [
            header,
            EXTENSION.pack(
                len(skins), len(batches), len(removed_batches), len(geometry)
            ),
            *meshes,
            *textures,
            *objects,
            *(struct.pack("<Q", identity) for identity in removed),
            *lights,
            *skins,
            *batches,
            *(struct.pack("<Q", identity) for identity in removed_batches),
            *geometry,
        ]
    )
    if len(packet) > MAX_PACKET_BYTES:
        raise ValueError("Browser scene packet exceeds the limit of about 67 MB")
    return packet


def export_scene(
    scene, resources, output_path: str | Path, *, camera_path: str
) -> None:
    """Write an owned static scene packet for the WASM viewer without creating a GPU.

    Args:
        scene: Native scene containing registered meshes, materials, and lights.
            Exports authored sources, not an App's live instance/skin/deformation state.
        resources: Resource manager belonging to the scene.
        output_path: Destination .kscene file, including all referenced texture pixels.
        camera_path: Existing perspective camera used by the common collector.
            Browser camera controls remain local; its pose is not overwritten.

    Raises:
        ValueError: The scene contains unsupported material or mesh inputs.
    """
    from .._core import _ke

    collector = _ke._RenderSceneDataCollector()
    frame = collector.collect(scene, resources, camera_path)
    snapshot = ScenePacketState().update(frame)
    Path(output_path).write_bytes(encode_packet(snapshot))
