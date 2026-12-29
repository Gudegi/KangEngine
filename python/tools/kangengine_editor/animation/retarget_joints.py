"""Resolve Angle joint pairs and pose pivots from the complete rig on each side."""

from collections import defaultdict
import re

from kangengine.utils import COMMON


def _name_key(name: str) -> str:
    """Return a conservative key for matching common joint-name styles."""
    leaf = re.split(r"[:|/\\]", name)[-1].lower()
    leaf = re.sub(r"^(mixamorig|bip\d*|bone)[_\-. ]*", "", leaf)
    leaf = re.sub(r"left", "l", leaf)
    leaf = re.sub(r"right", "r", leaf)
    leaf = re.sub(r"[^a-z0-9]", "", leaf)
    leaf = re.sub(r"(joint|bone)$", "", leaf)
    # Keep literal matches for names such as "Bone" that normalize to an empty key.
    return {"hips": "pelvis", "hip": "pelvis"}.get(leaf, leaf) or name


def joint_roles(names):
    """Return one matching key per joint, keeping ordinary names for custom parts."""
    return _roles([_name_key(name) for name in names])


def _roles(keys, *, split_spine=False):
    available = set(keys)
    roles = {}

    def claim(role, *preferred):
        # A wrist takes priority over a hand, and an ankle over a foot. A more
        # specific pivot can also change the meaning of an otherwise exact name.
        side = role[0] if role.startswith(("left_", "right_")) else ""
        common = (_name_key(name).removeprefix(side) for name in COMMON.get(role, ()))
        for part in (*preferred, *common):
            matches = available.intersection((side + part, part + side))
            if matches:
                for key in matches:
                    roles[key] = role
                available.difference_update(matches)
                return

    claim("hips", "pelvis", "root")

    # Match all three levels only when the destination also has a split torso.
    # KW's single Chest uses Spine2 even on a three-segment SMPL spine.
    if split_spine:
        claim("lower_spine", "spine1", "waistyawlink")
        claim("middle_spine", "spine2", "waistrolllink")
        claim("chest", "spine3", "torsolink")
    else:
        claim("chest", "chest", "torsolink")
    claim("neck")
    claim("head", "head", "headlink")

    for side in ("left", "right"):
        # Mixamo and SOMA put the upper arm below a clavicle named Shoulder.
        claim(f"{side}_shoulder", "upperarm", "arm", "shoulder", "shoulderpitchlink")
        claim(f"{side}_collar", "collar", "clavicle", "shoulder")
        claim(f"{side}_elbow", "forearm", "lowerarm", "elbow", "elbowlink")
        claim(f"{side}_wrist", "wrist", "wristrolllink", "hand")
        claim(f"{side}_hand", "hand", "wristyawlink")

        # Leg is below UpLeg on Mixamo and above Shin on SOMA.
        claim(f"{side}_knee", "knee", "kneelink", "shin", "lowerleg", "calf")
        claim(f"{side}_hip", "hip", "hippitchlink", "upperleg", "upleg", "thigh", "leg")
        claim(f"{side}_ankle", "ankle", "anklepitchlink", "foot")
        claim(f"{side}_foot", "foot", "anklerolllink")
        claim(f"{side}_toe", "toe", "toeend")

    return [roles.get(key, key) for key in keys]


def auto_map_joints(sources, targets, existing):
    """Fill unique pairs without reassigning either end of a manual mapping."""
    spine = {"spine1", "spine2", "spine3"}
    waist = {"waistyawlink", "waistrolllink", "torsolink"}
    source_keys = [_name_key(name) for name in sources]
    target_keys = [_name_key(name) for name in targets]
    source_names, target_names = set(source_keys), set(target_keys)
    split_spine = (spine <= source_names and waist <= target_names) or (
        waist <= source_names and spine <= target_names
    )

    def groups(names, keys, used):
        result = defaultdict(list)
        for name, role in zip(names, _roles(keys, split_spine=split_spine)):
            if name not in used:
                result[role].append(name)
        return result

    by_source = groups(sources, source_keys, existing)
    by_target = groups(targets, target_keys, set(existing.values()))
    mapping = existing.copy()
    for role, candidates in by_source.items():
        matches = by_target.get(role)
        if not matches:
            continue
        if len(candidates) == len(matches) == 1:
            mapping[candidates[0]] = matches[0]
            continue

        # Full paths can disambiguate joints that share a leaf name.
        exact = set(candidates).intersection(matches)
        for name in candidates:
            if name in exact:
                mapping[name] = name
        remaining = [name for name in candidates if name not in exact]
        free = [name for name in matches if name not in exact]
        if len(remaining) == len(free) == 1:
            mapping[remaining[0]] = free[0]
    return mapping
