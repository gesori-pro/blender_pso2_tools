"""Pose an imported face to the character file's face-shape sliders.

A face model references a shape motion through CMX, sometimes shared,
`pl_rfm_<motionId>_00.aqm` inside `pl_fm_<motionId>.ice`, whose frames are the
slider extremes. Frame 0 is the neutral face and each slider owns a pair of
frames - eye shape at 34 and 36, mouth at 66 to 76, and so on - which the
game blends between exactly the way the body proportions work:

    t = slider / 127
    t < 0 : blend frame 0 towards the min frame by -t
    t >= 0: blend frame 0 towards the max frame by t

Positions add, scales multiply, rotations compose. Without this the face
imports at its neutral shape, which is a different face: the eyes sit at
the wrong spacing and the nose and mouth are the model's defaults rather
than the character's.

The frame numbers come from Salon Tool's CharacterProportionConstants,
which defines them but never uses them. Two of its names are misleading -
checked against a running game, "FaceShape1" is headVerts and "FaceShape2"
is faceShapeVerts, and its two nose groups are swapped - so the mapping
below is the corrected one.
"""

import math
import struct
from functools import lru_cache
from typing import NamedTuple

from mathutils import Matrix, Quaternion, Vector

from . import aqm, ice, import_model, objects
from .debug import debug_print
from .preferences import get_preferences

# Character-file field -> the motion frames holding that slider's extremes.
# `<expr>` stands for the expression preset the resting face uses. A slider
# with no min frame is a one-sided one: it blends frame 0 towards its single
# frame by value / 127.
_FACE_SLIDERS: tuple[tuple[str, int | None, int], ...] = (
    ("baseFIGR.noseHeightVerts.Z", 6, 8),
    ("baseFIGR.headVerts.X", 10, 12),
    ("baseFIGR.headVerts.Y", 14, 16),
    ("baseFIGR.headVerts.Z", 18, 20),
    ("baseFIGR.faceShapeVerts.X", 22, 24),
    ("baseFIGR.faceShapeVerts.Y", 26, 28),
    ("baseFIGR.faceShapeVerts.Z", 30, 32),
    ("baseFIGR.eyeShapeVerts.X", 34, 36),
    ("baseFIGR.eyeShapeVerts.Y", 38, 40),
    ("baseFIGR.eyeShapeVerts.Z", 42, 44),
    # ...and again for the right eye, which this one slider keys in its own
    # block forty frames earlier. The bones at 3-5 are the mirror of the ones
    # at 43-45, right lid for left lid, and the running game blends both by
    # the same slider. Reading only the left half leaves the right eye a
    # third of a millimetre from where the game puts it.
    ("baseFIGR.eyeShapeVerts.Z", 2, 4),
    ("baseFIGR.noseHeightVerts.X", 46, 48),
    ("baseFIGR.noseHeightVerts.Y", 50, 52),
    ("baseFIGR.noseShapeVerts.X", 54, 56),
    ("baseFIGR.noseShapeVerts.Y", 58, 60),
    ("baseFIGR.noseShapeVerts.Z", 62, 64),
    ("baseFIGR.mouthVerts.X", 66, 68),
    ("baseFIGR.mouthVerts.Y", 70, 72),
    ("baseFIGR.mouthVerts.Z", 74, 76),
    ("eyeHorizontalPosition", 82, 84),
    # Some rigs key eye rotation/iris scales at 86-92. The measured
    # eye-size and expression iris-size controls use UV transforms.
    ("<expr>.leftEyebrowVertical", 94, 96),
    ("<expr>.leftMouthVertical", 98, 100),
    ("<expr>.rightEyebrowVertical", 102, 104),
    ("<expr>.rightMouthVertical", 106, 108),
    ("<expr>.eyeCorner", 110, 112),
    ("<expr>.leftEyelidVertical", 114, 116),
    ("<expr>.leftEyebrowExpression", 118, 120),
    ("<expr>.rightEyelidVertical", 122, 124),
    ("<expr>.rightEyebrowExpression", 126, 128),
    ("<expr>.mouthA", None, 130),
    ("<expr>.mouthI", None, 132),
    ("<expr>.mouthU", None, 134),
    ("<expr>.mouthE", None, 136),
    ("<expr>.mouthO", None, 138),
    ("<expr>.tongue", None, 144),
    ("ngsSLID.mouthVertical", 146, 148),
    ("ngsSLID.eyebrowHoriz", 150, 152),
    ("ngsSLID.irisVertical", 154, 156),
    # V11 onwards. V16 nests the first 18 fields one level deeper.
    ("<expr>.tongueVertical", 158, 160),
    ("<expr>.tongueHorizontal", 162, 164),
)

# Live sy_script.ice: chara_edit_expression_custom_config.lua names Borg00..11;
# graphic/character_param.lua gives their min/max frames. They occupy ODD
# frames between the old, even-numbered controls, not new frames after 164.
# Verified offline against face motions 100070, 200090, 200120 and 200130.
# Borg12 (pupil shape, 165/167) and Borg13 (lip-sync strength, 169/171) have
# no transform keys. They drive eye UVs and the vowel preview respectively.
BORG_SLIDERS: tuple[tuple[str, int, int], ...] = (
    ("<expr>.mouthOpenClose", 117, 119),
    ("<expr>.mouthCornerPosition", 121, 123),
    ("<expr>.mouthCornerShape", 125, 127),
    ("<expr>.upperLipShape", 129, 131),
    ("<expr>.lowerLipShape", 133, 135),
    ("<expr>.upperLowerLipRatio", 137, 139),
    ("<expr>.teethOpenClose", 141, 143),
    ("<expr>.teethVerticalPosition", 145, 147),
    ("<expr>.lowerJawOpenClose", 149, 151),
    ("<expr>.eyelashAngle", 153, 155),
    ("<expr>.eyelashLength", 157, 159),
    ("<expr>.eyeShadows", 161, 163),
)
_FACE_SLIDERS += BORG_SLIDERS

# The expression the face rests in. The file carries ten or eleven presets. This is
# the one the character creator shows when nothing else is playing.
DEFAULT_EXPRESSION = "faceNatural"

# Slider edits reuse the parsed motion, but an ICE replacement invalidates it.
_MOTION_CACHE: dict[tuple[str, int, int], aqm.AqmMotion] = {}

# V10-V15 call the last two presets "unused". V16 adds a third custom slot.
EXPRESSIONS: tuple[tuple[str, str], ...] = (
    ("faceNatural", "Natural"),
    ("faceSmile", "Smile"),
    ("faceAngry", "Angry"),
    ("faceSad", "Sad"),
    ("faceSus", "Suspicious"),
    ("faceEyesClosed", "Eyes Closed"),
    ("faceSmile2", "Smile 2"),
    ("faceWink", "Wink"),
    ("faceCustom1", "Custom 1"),
    ("faceCustom2", "Custom 2"),
    ("faceCustom3", "Custom 3"),
)


# V10 files call the last presets "unused" where V16 calls them custom, so a
# preset picked by its V16 name has to fall back to the older spelling.
_EXPRESSION_ALIASES = {
    "faceCustom1": "faceUnused1",
    "faceCustom2": "faceUnused2",
}


def slider(char, field: str, expression: str) -> int | None:
    """One slider's value, wherever this file version keeps it.

    V16 moved the eighteen expression values down two levels, from
    `faceNatural.eyeCorner` to `faceNatural.expStruct.expStruct.eyeCorner`,
    and put the tongue pair one level down. Reading only the old path left
    every expression slider unread on a file saved by the live game, which
    imports the face with its brows, lids and mouth corners at neutral.
    """
    names = [expression]
    alias = _EXPRESSION_ALIASES.get(expression)
    if alias:
        names.append(alias)

    for preset in names:
        for prefix in ("", "expStruct.expStruct.", "expStruct."):
            name = field.replace("<expr>.", f"{preset}.{prefix}")
            try:
                value = char[name]
            except (KeyError, TypeError):
                continue
            if isinstance(value, int):
                return int(value)
    return None


class FaceMotionRef(NamedTuple):
    model: str
    motion_id: int
    animation: str
    eye_yaw: float = 0.0


def _eye_yaw(raw: int) -> float:
    """FACE2Split stores the outward angle per eye as float bits in AML.

    On 100070 the two eye meshes in the creator capture differ from the
    AQM-only pose by +/-8 degrees after aligning the surrounding face.
    The shared motion does not carry this face-specific resting angle.
    """
    angle = struct.unpack("<f", struct.pack("<i", raw))[0]
    return angle if 0.0 < angle <= math.radians(45) else 0.0


@lru_cache(maxsize=3)
def _motion_refs(bin_path):
    """Resolve FACE -> FCMN once per installation. Never retain .NET objects."""
    try:
        from AquaModelLibrary.Data.Utility import ReferenceGenerator

        cmx = ReferenceGenerator.ExtractCMX(str(bin_path))
        motions = {
            int(i): str(cmx.fcmnDict[i].proportionAnim or "").lower()
            for i in cmx.fcmnDict.Keys
        }
        refs = {}
        for i in cmx.faceDict.Keys:
            if i < 100000:
                continue
            item = cmx.faceDict[i]
            motion_id = int(item.face2.unkInt3)
            eye_data = getattr(item, "face2Split", None)
            refs[int(i)] = FaceMotionRef(
                str(item.dataString or "").lower(),
                motion_id,
                motions.get(motion_id, ""),
                _eye_yaw(int(getattr(eye_data, "unkInt6", 0))),
            )
        return refs
    except Exception as error:
        debug_print("Could not resolve face motions from CMX:", error)
        return {}


def motion_ref(context, face_id):
    data_path = get_preferences(context).get_pso2_data_path()
    return _motion_refs(data_path.parent).get(face_id)


def _load_motion(context, face_id: int) -> aqm.AqmMotion | None:
    """Use the indexed motion or, on unindexed installs, the exact face ID."""
    data_path = get_preferences(context).get_pso2_data_path()
    ref = motion_ref(context, face_id)
    motion_id = ref.motion_id if ref else face_id
    if motion_id <= 0:
        return None
    animation = (ref and ref.animation) or f"pl_rfm_{motion_id}_00.aqm"
    name = objects.CmxFileName(f"character/making_reboot/pl_fm_{motion_id}.ice")
    path = import_model._get_ice_path(name, data_path, True)
    if path is None or not path.exists():
        debug_print(f"No face-shape motion for face {face_id}")
        return None

    stat = path.stat()
    cache_key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    if cache_key in _MOTION_CACHE:
        return _MOTION_CACHE[cache_key]

    entry = next(
        (
            f
            for f in ice.IceFile.load(path).get_files()
            if f.name.lower() == animation
        ),
        None,
    )
    if entry is None:
        return None

    motion = aqm.parse_aqm(entry.data)
    for key in list(_MOTION_CACHE):
        if key[0] == cache_key[0]:
            del _MOTION_CACHE[key]
    _MOTION_CACHE[cache_key] = motion
    if len(_MOTION_CACHE) > 8:
        del _MOTION_CACHE[next(iter(_MOTION_CACHE))]
    return motion


def _key_at(node, key_type, frame: int):
    key_set = node.get_key_set(key_type)
    if key_set is None:
        return None
    frames = list(key_set.frames())
    if frame not in frames:
        return None
    return list(key_set.vec4_keys[frames.index(frame)])


def _changed_keys(position, rotation, scale, neutral) -> bool:
    """Ignore terminal/held neutral keys, including equivalent q and -q.

    The final slider frame can key the entire skeleton. Treating unchanged
    keys as deformation would overwrite the head's existing body proportions.
    """
    base_position, base_rotation, base_scale = neutral
    if position is not None and any(
        abs(a - b) > 1e-9 for a, b in zip(position[:3], base_position[:3], strict=True)
    ):
        return True
    if scale is not None and any(
        abs(a - b) > 1e-9 for a, b in zip(scale[:3], base_scale[:3], strict=True)
    ):
        return True
    if rotation is not None:
        difference = min(
            max(abs(a - b) for a, b in zip(rotation, base_rotation, strict=True)),
            max(abs(a + b) for a, b in zip(rotation, base_rotation, strict=True)),
        )
        return difference > 1e-9
    return False


# Legacy motions also key odd frames while returning from the preceding
# slider. Those keys are unrelated to the newer expression controls.
_BORG_BONES = {
    frame: prefixes
    for (_, low, high), prefixes in zip(
        BORG_SLIDERS,
        [
            *(("lip_",) for _ in range(6)),
            ("mouthsizecontrol_", "lip_"),
            ("mouthsizecontrol_", "lip_"),
            ("jaw", "faceline_"),
            ("eyelash_", "eye_l_shadow", "eye_r_shadow"),
            ("eyelash_",),
            ("eye_l_shadow", "eye_r_shadow"),
        ],
        strict=True,
    )
    for frame in (low, high)
}


def _motion_keys(motion):
    """Index actual transforms once for a blend or the entire control list."""
    keys = {}
    for node in motion.nodes:
        channels = []
        for kind in (aqm.KEY_TYPE_POSITION, aqm.KEY_TYPE_ROTATION, aqm.KEY_TYPE_SCALE):
            channel = node.get_key_set(kind)
            values = {}
            if channel:
                for frame, value in zip(channel.frames(), channel.vec4_keys, strict=True):
                    values.setdefault(frame, value)
            channels.append(values)
        positions, rotations, scales = channels
        neutral = (
            positions.get(0, (0, 0, 0, 0)),
            rotations.get(0, (0, 0, 0, 1)),
            scales.get(0, (1, 1, 1, 0)),
        )
        for frame in positions.keys() | rotations.keys() | scales.keys():
            if not frame:
                continue
            prefixes = _BORG_BONES.get(frame)
            if prefixes and not node.name.lower().startswith(prefixes):
                continue
            values = (positions.get(frame), rotations.get(frame), scales.get(frame))
            if _changed_keys(*values, neutral):
                keys.setdefault(frame, []).append((node.name, *values, neutral))

    # A few older motions key only mouthsizecontrol_lower on 145/147
    # while exiting the tongue pose. No extended lip frames exist there.
    if not any(frame in keys for frame in range(117, 141, 2)):
        for frame in (141, 143, 145, 147):
            keys.pop(frame, None)
    return keys


def available_fields(motion):
    return set(slider_directions(motion))


def slider_directions(motion):
    """Mask for actual endpoints. One control can reference multiple pairs."""
    keys = _motion_keys(motion)
    directions = {}
    for field, low, high in _FACE_SLIDERS:
        mask = int(low in keys) | (int(high in keys) << 1)
        if mask:
            directions[field] = directions.get(field, 0) | mask
    return directions


def has_slider_motion(motion, field: str) -> bool:
    return field in available_fields(motion)


# The game applies frame 1 independently of the sliders. It includes the
# small socket correction which a frame-0-only baseline would drop.
_BASE_CORRECTION_FRAME = 1

# Part FIG motions start with the negative end of X, not a face correction.
PART_SLIDERS = {
    "hairPart": (("ngsSLID.hairAdjust", 1, 3),),
    "earsPart": (
        ("baseFIGR.ear_hornVerts.X", 1, 3),
        ("baseFIGR.ear_hornVerts.Y", 5, 7),
        ("baseFIGR.ear_hornVerts.Z", 9, 11),
    ),
    "hornPart": (("horns.X", 1, 3), ("horns.Y", 5, 7), ("horns.Z", 9, 11)),
}


def _neutral_target(position, rotation, scale):
    return {
        "position": list(position[:3]),
        "rotation": Quaternion((rotation[3], *rotation[:3])),
        "scale": list(scale[:3]),
    }


def _blend(char, motion, expression: str, *, eye_yaw: float = 0.0, sliders=None) -> dict[str, dict]:
    """Node name -> the PSO2-space transform the sliders ask for.

    Only return nodes affected by sliders or static face corrections. The
    remaining nodes retain the body proportions, including the head size.
    """
    keys = _motion_keys(motion)
    result: dict[str, dict] = {}
    if sliders is None:
        sliders = (("", None, _BASE_CORRECTION_FRAME), *_FACE_SLIDERS)
    for field, min_frame, max_frame in sliders:
        value = slider(char, field, expression) if field else 127
        if value is None:
            continue

        t = max(-1.0, min(1.0, value / 127.0))
        if min_frame is None:
            frame, weight = max_frame, max(0.0, t)
        elif t < 0:
            frame, weight = min_frame, -t
        else:
            frame, weight = max_frame, t
        if weight == 0.0:
            continue

        for name, position, rotation, scale, neutral in keys.get(frame, ()):
            base_position, base_rotation, base_scale = neutral
            if name not in result:
                result[name] = _neutral_target(*neutral)
            entry = result[name]

            if position is not None:
                for axis in range(3):
                    entry["position"][axis] += (
                        position[axis] - base_position[axis]
                    ) * weight

            if scale is not None:
                for axis in range(3):
                    if abs(base_scale[axis]) > 1e-9:
                        ratio = scale[axis] / base_scale[axis]
                        entry["scale"][axis] *= 1.0 + (ratio - 1.0) * weight

            if rotation is not None:
                target = Quaternion(
                    (rotation[3], rotation[0], rotation[1], rotation[2])
                )
                base = Quaternion(
                    (
                        base_rotation[3],
                        base_rotation[0],
                        base_rotation[1],
                        base_rotation[2],
                    )
                )
                delta = target @ base.inverted()
                entry["rotation"] = (
                    Quaternion().slerp(delta, weight) @ entry["rotation"]
                )

    # In the PSO2 eye parent frame X is the horizontal gaze rotation.
    # Keep this separate from the saved slider (which can even translate
    # the eye on some faces) and from the view-dependent gaze in the game.
    if eye_yaw:
        for node in motion.nodes:
            name = node.name
            if name not in ("eye_l_attach", "eye_r_attach"):
                continue
            if name not in result:
                # With neutral sliders there may be no animated target.
                # Preserve the frame-0 bind transform, including any tilt.
                q = _key_at(node, aqm.KEY_TYPE_ROTATION, 0)
                if q is None:
                    continue
                result[name] = _neutral_target(
                    _key_at(node, aqm.KEY_TYPE_POSITION, 0) or (0, 0, 0),
                    q,
                    _key_at(node, aqm.KEY_TYPE_SCALE, 0) or (1, 1, 1),
                )
            angle = eye_yaw if name == "eye_l_attach" else -eye_yaw
            entry = result[name]
            entry["rotation"] = Quaternion((1, 0, 0), angle) @ entry["rotation"]

    return result


def _pose(armature, targets, bones_by_name, correction: Matrix) -> int:
    """Write the blended transforms onto one armature, in its own axes.

    The conversion is the one motion import uses: a key is in the PSO2
    node's axes, which the FBX importer rotated by the correction when it
    built the bone, so it has to be undone on the way in.
    """
    correction3 = correction.to_3x3()
    correction3_inv = correction3.inverted()
    applied = 0

    for name, target in targets.items():
        bone_name = bones_by_name.get(name.lower())
        if bone_name is None:
            continue
        pose_bone = armature.pose.bones[bone_name]
        bone = pose_bone.bone

        if bone.parent is not None:
            rest = bone.parent.matrix_local.inverted() @ bone.matrix_local
            parent_correction3_inv = correction3_inv
        else:
            rest = bone.matrix_local.copy()
            # A parentless bone hangs off the armature object, not a bone,
            # so nothing corrected its axes.
            parent_correction3_inv = Matrix.Identity(3)

        rest_translation = rest.to_translation()
        rest_rotation_inv = rest.to_quaternion().inverted()

        pose_bone.location = rest_rotation_inv @ (
            (parent_correction3_inv @ Vector(target["position"])) - rest_translation
        )

        rotation = (
            rest_rotation_inv
            @ (
                parent_correction3_inv @ target["rotation"].to_matrix() @ correction3
            ).to_quaternion()
        )
        rotation.normalize()
        pose_bone.rotation_mode = "QUATERNION"
        pose_bone.rotation_quaternion = rotation

        pose_bone.scale = (
            correction3_inv @ Matrix.Diagonal(Vector(target["scale"])) @ correction3
        ).to_scale()

        applied += 1

    return applied
