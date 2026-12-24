"""Read and write .kproj archives independently of the live editor."""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO
from zipfile import ZIP_STORED, ZipFile

import numpy as np
from numpy.lib import format as npy

from kangengine.animation._editing.curves import INTERPOLATIONS
from kangengine.animation._editing.motion_document import MotionSnapshot

from .workspaces.folders import ADDON_ID


_FORMAT = "kangengine.project"
_ARRAYS = ("offsets", "bind_wxyz", "roots", "local_wxyz")
USD_EXTENSIONS = (".usd", ".usda", ".usdc")


def project_extension(path: Path) -> str:
    """Use the same format selection for queued and synchronous Open."""
    extension = path.suffix.lower()
    if extension not in (".kproj", ".kscene", *USD_EXTENSIONS):
        raise ValueError("Choose a .kproj, .kscene or USD file.")
    return extension


@dataclass(frozen=True)
class LinkedScene:
    """Keep a project-relative USD source, its edit layer and navigation view."""

    source: str
    edits: str
    viewport: dict


@dataclass(frozen=True)
class ProjectSnapshot:
    """Hold the scene and optional motion captured for one project save."""

    # Both captures use the resolved destination folder for relative asset links.
    scene: str | LinkedScene
    motion: MotionSnapshot | None = None
    # Preserve the original bytes at addons/<owner>/<key>.json.
    addons: dict[str, bytes] = field(default_factory=dict)


@dataclass(frozen=True)
class ProjectData:
    """Hold the decoded scene, motion and add-on data until the editor restores them.

    Motion arrays use F frames and J joints in skeleton order.

    - offsets [J, 3] and bind_wxyz [J, 4] store the parent-local bind pose.
    - roots [F, 3] stores root translations in the clip's coordinate frame.
    - local_wxyz [F, J, 4] stores parent-local joint rotations.

    Translations are in meters and quaternions use WXYZ order.
    """

    scene: str | LinkedScene
    # Scene-only projects have no motion metadata and an empty array mapping.
    motion_metadata: dict | None
    arrays: dict[str, np.ndarray]
    addons: dict[str, bytes]


def addon_entry(owner, key):
    """Use the same path rules for archive entries and add-on registrations."""
    for token in (owner, key):
        if (
            not isinstance(token, str)
            or token in (".", "..")
            or not ADDON_ID.fullmatch(token)
        ):
            raise ValueError(f"Invalid add-on entry: {owner}/{key}")
    return f"addons/{owner}/{key}.json"


def _check_addon(name):
    parts = name.split("/")
    if len(parts) != 3 or parts[0] != "addons" or not parts[2].endswith(".json"):
        raise ValueError(f"Unexpected project entry: {name}")

    addon_entry(parts[1], parts[2][:-5])


def write_project(stream: BinaryIO, snapshot: ProjectSnapshot) -> None:
    """Write a project archive and leave the caller's stream open.

    Args:
        stream: Empty binary destination for the complete archive.
        snapshot: Captured documents and any add-on entries to preserve.
    """
    scene = snapshot.scene
    manifest = {"format": _FORMAT, "version": 1}
    if isinstance(scene, LinkedScene):
        manifest["scene"] = dict(
            kind="usd", source=scene.source, viewport=scene.viewport
        )
        entry, payload = "scene/edits.usda", scene.edits
    else:
        manifest["scene"] = {"kind": "native"}
        entry, payload = "scene.kscene", scene
    motion = snapshot.motion
    if motion is not None:
        manifest["motion"] = motion.metadata

    with ZipFile(stream, "w", compression=ZIP_STORED, allowZip64=True) as archive:
        text = json.dumps(manifest, allow_nan=False, ensure_ascii=False)
        archive.writestr("project.json", text)
        archive.writestr(entry, payload)

        # Stream each array directly into its entry to avoid a second clip copy.
        if motion is not None:
            for name in _ARRAYS:
                with archive.open(f"motion/{name}.npy", "w", force_zip64=True) as entry:
                    np.save(entry, motion.arrays[name], allow_pickle=False)

        for name, data in snapshot.addons.items():
            _check_addon(name)
            archive.writestr(name, data)


def publish_project(path: Path, snapshot: ProjectSnapshot) -> None:
    """Atomically replace a .kproj file without changing document save markers."""
    publish_staged(stage_project(path, snapshot), path)


def stage_project(path: Path, snapshot: ProjectSnapshot) -> Path:
    """Return a closed archive for the owner to publish or discard."""
    if path.suffix.lower() != ".kproj":
        raise ValueError("Use a .kproj project filename")

    # Keep the temporary archive on the same volume for the final rename.
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    temp = Path(file.name)
    try:
        with file:
            write_project(file, snapshot)
        return temp
    except BaseException:
        temp.unlink(missing_ok=True)
        raise


def publish_staged(temp: Path, path: Path) -> None:
    try:
        temp.replace(path)
    except OSError:
        temp.unlink(missing_ok=True)
        raise


def finite_number(text):
    """Reject both nonstandard JSON constants and exponents that overflow float."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Project JSON requires finite numbers")
    return value


def _read_array(archive, name, dtype, expected):
    """Check the NPY header against the stored byte count before NumPy allocates.

    A None dimension in expected accepts any positive size.
    """
    info = archive.getinfo(f"motion/{name}.npy")
    with archive.open(info) as entry:
        version = npy.read_magic(entry)
        if version == (1, 0):
            shape, fortran, actual = npy.read_array_header_1_0(entry)
        elif version == (2, 0):
            shape, fortran, actual = npy.read_array_header_2_0(entry)
        else:
            raise ValueError(f"Unsupported NPY version for {name}")

        if fortran or actual != np.dtype(dtype):
            raise ValueError(f"Invalid dtype or order for {name}")
        if len(shape) != len(expected) or any(
            type(n) is not int or n <= 0 or (size is not None and n != size)
            for n, size in zip(shape, expected)
        ):
            raise ValueError(f"Invalid shape for {name}")
        if entry.tell() + math.prod(shape) * actual.itemsize != info.file_size:
            raise ValueError(f"Invalid byte count for {name}")

        entry.seek(0)
        return np.load(entry, allow_pickle=False)


def _check_edits(edits, frames, joints):
    """Reject out-of-range edits before NumPy can wrap negative indices."""

    def check_index(idx, limit, minimum=0):
        if type(idx) is not int or not minimum <= idx < limit:
            raise ValueError("Motion edit outside clip or skeleton")

    # Channel -1 is root translation. Other channels index joint rotations.
    seen = set()
    for key in edits["keys"]:
        check_index(key["frame"], frames)
        check_index(key["channel"], joints, minimum=-1)
        if "axis" in key:
            check_index(key["axis"], 3)

        address = (key["frame"], key["channel"], key.get("axis"))
        if address in seen or key.get("interpolation", "single") not in INTERPOLATIONS:
            raise ValueError("Duplicate key or invalid interpolation")
        seen.add(address)

    # Each target frame must lie in its half-open interval [start, end).
    for target in edits["targets"]:
        check_index(target["joint"], joints)
        check_index(target["start"], frames)
        check_index(target["end"], frames + 1, minimum=target["start"] + 1)
        check_index(target["frame"], target["end"], minimum=target["start"])

    for hinge in edits.get("hinges", ()):
        check_index(hinge["joint"], joints, minimum=1)


def _read_motion(archive, meta):
    """Validate the clip layout before handing its arrays to MotionDocument."""
    required = {"version", "name", "names", "parents", "fps", "edits"}
    if (
        not required <= meta.keys()
        or meta.keys() - required - {"skin"}
        or meta["version"] != 5
    ):
        raise ValueError("Invalid or unsupported motion metadata")

    fps = meta["fps"]
    if type(fps) not in (int, float) or not 0 < fps <= float(np.finfo(np.float32).max):
        raise ValueError("Invalid motion FPS")

    # The skeleton starts at the root and each parent precedes its children.
    names, parents = meta["names"], meta["parents"]
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) for name in names)
    ):
        raise ValueError("Expected a nonempty list of joint names")

    joints = len(names)
    if not isinstance(parents, list) or len(parents) != joints or parents[0] != -1:
        raise ValueError("Invalid skeleton parents")
    for joint_idx, parent_idx in enumerate(parents):
        if type(parent_idx) is not int or (
            joint_idx > 0 and not 0 <= parent_idx < joint_idx
        ):
            raise ValueError(f"Invalid parent for joint {joint_idx}")

    # Root samples determine the frame count for edits and joint rotations.
    roots = _read_array(archive, "roots", "<f4", (None, 3))
    frames = len(roots)
    _check_edits(meta["edits"], frames, joints)

    arrays = dict(roots=roots)
    for name, dtype, shape in (
        ("offsets", "<f8", (joints, 3)),
        ("bind_wxyz", "<f8", (joints, 4)),
        ("local_wxyz", "<f4", (frames, joints, 4)),
    ):
        arrays[name] = _read_array(archive, name, dtype, shape)
    return arrays


def _scene_entry(scene):
    """Validate the manifest layout before native viewport and layer validation."""
    if scene == {"kind": "native"}:
        return "scene.kscene"
    if (
        not isinstance(scene, dict)
        or set(scene) != {"kind", "source", "viewport"}
        or scene["kind"] != "usd"
        or not isinstance(scene["source"], str)
        or "\0" in scene["source"]
        or Path(scene["source"]).suffix.lower() not in USD_EXTENSIONS
    ):
        raise ValueError("Invalid project scene or USD source")

    view = scene["viewport"]
    scalars = {"nearPlane", "farPlane", "verticalFovDegrees"}
    if (
        not isinstance(view, dict)
        or view.keys() != scalars | {"position", "target"}
        or any(type(view[key]) not in (int, float) for key in scalars)
    ):
        raise ValueError("Invalid project viewport")
    for key in ("position", "target"):
        point = view[key]
        if (
            not isinstance(point, list)
            or len(point) != 3
            or any(type(v) not in (int, float) for v in point)
        ):
            raise ValueError(f"Invalid viewport {key}")
    return "scene/edits.usda"


def read_project(stream: BinaryIO) -> ProjectData:
    """Decode a project in memory without extracting files.

    Args:
        stream: Seekable binary stream containing the entire archive.

    Returns:
        Decoded data independent of the stream. Resolve relative asset links
        from the project folder when restoring the documents.
    """
    # Bound stored entry sizes by the archive length before reading any payload.
    remaining = stream.seek(0, 2)
    with ZipFile(stream) as archive:
        names = set()
        for info in archive.infolist():
            name = info.filename
            if name in names or name != info.orig_filename:
                raise ValueError(f"Duplicate or ambiguous project entry: {name}")
            if info.flag_bits & 1 or info.compress_type != ZIP_STORED:
                raise ValueError(f"Encrypted or compressed project entry: {name}")

            remaining -= info.file_size
            if info.file_size != info.compress_size or remaining < 0:
                raise ValueError(f"Invalid stored size for {name}")
            names.add(name)

        if "project.json" not in names:
            raise ValueError("Missing project.json")

        manifest = json.loads(
            archive.read("project.json").decode("utf-8"),
            parse_float=finite_number,
            parse_constant=finite_number,
        )
        if (
            not isinstance(manifest, dict)
            or manifest.get("format") != _FORMAT
            or type(manifest.get("version")) is not int
            or manifest["version"] != 1
            or manifest.keys() - {"format", "version", "scene", "motion"}
        ):
            raise ValueError("Invalid or unsupported project manifest")

        descriptor = manifest.get("scene")
        entry = _scene_entry(descriptor)
        if entry not in names:
            raise ValueError(f"Missing project entry: {entry}")
        required = {"project.json", entry}
        motion = manifest.get("motion")
        if "motion" in manifest:
            required.update(f"motion/{name}.npy" for name in _ARRAYS)
            if not isinstance(motion, dict) or not required <= names:
                raise ValueError("Incomplete motion data")

        # Only add-ons may contribute entries outside the core layout.
        addon_names = names - required
        for name in addon_names:
            _check_addon(name)

        arrays = _read_motion(archive, motion) if motion is not None else {}
        scene = archive.read(entry).decode("utf-8")
        if descriptor["kind"] == "usd":
            scene = LinkedScene(descriptor["source"], scene, descriptor["viewport"])
        addons = {name: archive.read(name) for name in addon_names}
        return ProjectData(scene, motion, arrays, addons)
