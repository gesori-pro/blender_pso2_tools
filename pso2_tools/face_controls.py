"""Per-face, reversible editing of the verified face-motion blend weights.

These are character sliders (-127..127), not replacement vertex weights.
Every edit rebuilds the selected rig from its saved pose and the face's own
AQM, so returning a slider to zero cannot leave its last deformation behind.
No other character, mesh data, action, or rest pose is modified.
"""
from .translations import report as _report


import re
from contextlib import contextmanager
from pathlib import Path

import bpy
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix

from . import aqm, charfile, classes, face_shape, import_aqm
from .debug import debug_print

SETTINGS = "pso2_face_settings"
SOURCE = "pso2_face_source"
ORIGINAL = "pso2_face_imported_values"
BASE = "pso2_face_base"
AVAILABLE = "pso2_face_available"
DIRECTIONS = "pso2_face_directions"
EYES = "pso2_face_eyes"
FOLLOWERS = "pso2_face_followers"
UV_FIELDS = ("eyeSize", "<expr>.irisSize", "<expr>.pupilShape")
LIP_SYNC = "<expr>.lipSyncStrength"
VOWELS = "AIUEO"
_BUSY: set[int] = set()

_LABELS = {
    "eyeHorizontalPosition": ("Eyes", "Horizontal Position"),
    "ngsSLID.mouthVertical": ("Mouth", "Vertical Position"),
    "ngsSLID.eyebrowHoriz": ("Brows", "Horizontal Position"),
    "ngsSLID.irisVertical": ("Eyes", "Iris Vertical Position"),
    "leftEyebrowVertical": ("Brows", "Left Vertical Position"),
    "rightEyebrowVertical": ("Brows", "Right Vertical Position"),
    "leftEyebrowExpression": ("Brows", "Left Expression"),
    "rightEyebrowExpression": ("Brows", "Right Expression"),
    "leftMouthVertical": ("Mouth", "Left Mouth Corner"),
    "rightMouthVertical": ("Mouth", "Right Mouth Corner"),
    "eyeCorner": ("Eyes", "Eye Corner"),
    "leftEyelidVertical": ("Eyes", "Left Eyelid"),
    "rightEyelidVertical": ("Eyes", "Right Eyelid"),
    "mouthA": ("Mouth", "A"),
    "mouthI": ("Mouth", "I"),
    "mouthU": ("Mouth", "U"),
    "mouthE": ("Mouth", "E"),
    "mouthO": ("Mouth", "O"),
    "tongue": ("Tongue", "Extension"),
    "tongueVertical": ("Tongue", "Vertical Position"),
    "tongueHorizontal": ("Tongue", "Horizontal Position"),
    "mouthOpenClose": ("Lip Customization", "Open / Close"),
    "mouthCornerPosition": ("Lip Customization", "Mouth Corner Position"),
    "mouthCornerShape": ("Lip Customization", "Mouth Corner Shape"),
    "upperLipShape": ("Lip Customization", "Upper Lip Shape"),
    "lowerLipShape": ("Lip Customization", "Lower Lip Shape"),
    "upperLowerLipRatio": ("Lip Customization", "Upper / Lower Lip Ratio"),
    "teethOpenClose": ("Teeth / Jaw", "Teeth Open / Close"),
    "teethVerticalPosition": ("Teeth / Jaw", "Teeth Vertical Position"),
    "lowerJawOpenClose": ("Teeth / Jaw", "Lower Jaw Open / Close"),
    "eyelashAngle": ("Eyelashes / Shadow", "Eyelash Angle"),
    "eyelashLength": ("Eyelashes / Shadow", "Eyelash Length"),
    "eyeShadows": ("Eyelashes / Shadow", "Eye Shadow"),
}
_GROUPS = {
    "headVerts": "Head Shape",
    "faceShapeVerts": "Face Shape",
    "eyeShapeVerts": "Eye Shape",
    "noseHeightVerts": "Nose Height",
    "noseShapeVerts": "Nose Shape",
    "mouthVerts": "Mouth Shape",
}


def _controls():
    result = []
    seen = set()
    for field, minimum, _ in face_shape._FACE_SLIDERS:
        if field in seen:
            continue  # eyeShapeVerts.Z has two frame pairs, one shared control.
        seen.add(field)
        if field.startswith("baseFIGR."):
            stem, axis = field.removeprefix("baseFIGR.").split(".")
            group, label = _GROUPS[stem], axis
        else:
            group, label = _LABELS[field.removeprefix("<expr>.")]
        key = "weight_" + str(len(result))
        result.append((key, field, group, label, 0 if minimum is None else -127))
    # Append UV controls to preserve the RNA keys of existing scenes.
    for field, label in zip(UV_FIELDS, ("Eye Size", "Iris Size", "Pupil Shape"), strict=True):
        result.append((f"weight_{len(result)}", field, "Eyes", label, -127))
    result.append((f"weight_{len(result)}", LIP_SYNC, "Mouth", "Lip Sync Strength", 0))
    return tuple(result)


CONTROLS = _controls()


@contextmanager
def _suspend(armature):
    pointer = armature.as_pointer()
    _BUSY.add(pointer)
    try:
        yield
    finally:
        _BUSY.discard(pointer)


def is_face(armature) -> bool:
    if armature is None or armature.type != "ARMATURE":
        return False
    _, names = import_aqm._get_bone_maps(armature)
    return "eyestop" in names and "nosetop" in names


def selected_face(context):
    armature = import_aqm._find_target_armature(context)
    return armature if is_face(armature) else None


def _field(field, expression):
    return field.replace("<expr>.", expression + ".")


def _restore(armature):
    for name, saved in armature.get(BASE, {}).items():
        bone = armature.pose.bones.get(name)
        if bone is None:
            continue
        values = saved["basis"]
        bone.rotation_mode = saved["mode"]
        bone.matrix_basis = Matrix([values[i : i + 4] for i in range(0, 16, 4)])


def _check_static(armature):
    animation = armature.animation_data
    if animation and (
        animation.action or any(not track.mute for track in animation.nla_tracks)
    ):
        raise ValueError(
            "An action/NLA is active on this face. Use a static copy first."
        )


def face_materials(armature):
    """Get materials from this face only, isolating any shared with other rigs."""
    meshes = [
        obj for obj in bpy.data.objects
        if obj.type == "MESH" and (obj.parent == armature or obj.find_armature() == armature)
    ]
    slots = [slot for obj in meshes for slot in obj.material_slots if slot.material]
    materials = {slot.material for slot in slots}
    if not materials:
        return materials
    # Imported parts may reuse an existing material by name. Only split when
    # it also belongs to another mesh, and keep all this face's slots together.
    owned = set(meshes)
    shared = {
        slot.material
        for obj in bpy.data.objects
        if obj.type == "MESH" and obj not in owned
        for slot in obj.material_slots
        if slot.material in materials
    }
    if shared:
        copies = {m: m.copy() for m in shared}
        for slot in slots:
            if slot.material in copies:
                material = copies[slot.material]
                slot.link = "OBJECT"
                slot.material = material
        materials = (materials - shared) | set(copies.values())
    return materials


def _capture_eyes(armature):
    from . import import_character as importer

    eyes = {}
    for material in importer._eye_materials(face_materials(armature)):
        tree = material.node_tree
        if not any(n.type == "TEX_IMAGE" for n in tree.nodes):
            continue
        node = tree.nodes.get(importer.shader_1104.IRIS_SIZE)
        entry = {"material": material}
        if node:
            for name in ("Scale", "Location"):
                entry[name] = list(node.inputs[name].default_value)
        eyes[str(len(eyes))] = entry
    armature[EYES] = eyes


def _apply_eyes(armature, source, expression):
    from . import import_character as importer

    scale = importer._iris_uv_scale(source.get("eyeSize", 0))
    scale *= importer._iris_uv_scale(source.get(expression + ".irisSize", 0))
    pupil = source.get(expression + ".pupilShape", 0)
    for entry in armature.get(EYES, {}).values():
        material = entry.get("material")
        if material and material.use_nodes:
            importer._scale_iris(material, scale, pupil)


def _restore_eyes(armature):
    from .shaders import shader_1104

    for entry in armature.get(EYES, {}).values():
        material = entry.get("material")
        if not material or not material.use_nodes:
            continue
        nodes = material.node_tree.nodes
        mapping = nodes.get(shader_1104.IRIS_SIZE)
        if not mapping:
            continue
        if "Scale" in entry:
            for name in ("Scale", "Location"):
                mapping.inputs[name].default_value = entry[name]
        else:
            uv = next((link.from_node for link in mapping.inputs["Vector"].links), None)
            nodes.remove(mapping)
            if uv and uv.name.startswith(shader_1104.IRIS_SIZE_UV) and not uv.outputs[0].links:
                nodes.remove(uv)


def bind_follower(face, part, *, keep_offset=False):
    """Store corresponding bones for this import, including numbered teeth."""
    _, names = import_aqm._get_bone_maps(face)
    bones = {}
    for bone in part.pose.bones:
        key = bone.name.split("#")[0].strip().lower()
        if keep_offset and not key.startswith(("eye", "lip_", "mouth", "jaw")):
            continue
        src = names.get(key)
        if not src and not keep_offset:
            # FBX suffixes shared anchors (head4, mouthtop5). Do not collapse
            # legitimate numbered joints such as eyelid_l_01 and eyelid_l_02.
            base = re.sub(r"\d+$", "", key)
            if base in {"head", "mouthtop", "mouthtop_counter", "mouthsizecontrol_upper",
                        "mouthsizecontrol_lower", "jaw", "tongue_root"}:
                src = names.get(base)
        if not src:
            continue
        entry = {"source": src}
        if keep_offset:
            target = face.matrix_world @ face.pose.bones[src].matrix
            offset = target.inverted_safe() @ part.matrix_world @ bone.matrix
            entry["offset"] = [v for row in offset for v in row]
        bones[bone.name] = entry
    if bones:
        if FOLLOWERS not in face:
            face[FOLLOWERS] = {}
        followers = face[FOLLOWERS]
        followers[str(len(followers))] = {"part": part, "bones": bones}


def sync_followers(context, face):
    """Apply in parent order so children always see the evaluated parent."""
    levels = {}
    for follower in face.get(FOLLOWERS, {}).values():
        part = follower.get("part")
        if not part or part.type != "ARMATURE" or part == face:
            continue
        try:
            _check_static(part)
        except ValueError:
            continue
        transform = part.matrix_world.inverted_safe() @ face.matrix_world
        for name, entry in follower["bones"].items():
            bone = part.pose.bones.get(name)
            source = face.pose.bones.get(entry["source"])
            if bone is None or source is None:
                continue
            matrix = transform @ source.matrix
            if "offset" in entry:
                values = entry["offset"]
                matrix = matrix @ Matrix([values[i:i + 4] for i in range(0, 16, 4)])
            levels.setdefault(len(bone.parent_recursive), []).append((bone, matrix))
    for level in sorted(levels):
        for bone, matrix in levels[level]:
            bone.matrix = matrix
        context.view_layer.update()


def _preview_vowel(source, expression, vowel):
    """Preview one full vowel without changing the expression's saved mouth."""
    strength = source.get(_field(LIP_SYNC, expression), 0)
    if vowel == "OFF" or strength <= 0:
        return source
    result = source.copy()
    # shortcut: static vowel blend only, revisit when a speech track is available.
    weight = min(strength, 127) / 127
    for letter in VOWELS:
        key = expression + ".mouth" + letter
        current = source.get(key, 0)
        target = 127 if vowel == letter else 0
        result[key] = round(current + weight * (target - current))
    return result


def apply(context, armature):
    settings = getattr(armature, SETTINGS)
    if not settings.loaded:
        raise ValueError("Load a face character file first.")
    _check_static(armature)
    motion = face_shape._load_motion(context, settings.face_id)
    if motion is None:
        raise ValueError(
            f"Face motion {settings.face_id} is missing from the game data."
        )
    source = dict(armature[SOURCE])
    _, names = import_aqm._get_bone_maps(armature)
    ref = face_shape.motion_ref(context, settings.face_id)
    targets = face_shape._blend(
        _preview_vowel(source, settings.expression, settings.vowel_preview),
        motion, settings.expression, eye_yaw=ref.eye_yaw if ref else 0.0
    )
    # Validate before restoring/writing any pose.
    connected = [
        names[name.lower()]
        for name in targets
        if name.lower() in names
        and armature.data.bones[names[name.lower()]].use_connect
    ]
    if connected:
        raise ValueError(
            "Disconnect connected facial bones before editing their position."
        )
    _restore(armature)
    count = face_shape._pose(
        armature, targets, names, import_aqm.bone_correction(armature)
    )
    _apply_eyes(armature, source, settings.expression)
    context.view_layer.update()
    sync_followers(context, armature)
    settings.status = f"{count} facial bones posed (selected rig only)"
    return count


def _apply_update(context, armature):
    try:
        apply(context, armature)
        return True
    except (OSError, KeyError, ValueError, aqm.AqmError) as error:
        getattr(armature, SETTINGS).status = str(error)
        debug_print("Face customization:", error)
        return False


def _weight_update(field):
    def update(settings, context):
        armature = settings.id_data
        if not settings.loaded or armature.as_pointer() in _BUSY:
            return
        key = next(key for key, item, *_ in CONTROLS if item == field)
        source = dict(armature[SOURCE])
        name = _field(field, settings.expression)
        if name not in source or not armature.get(AVAILABLE, {}).get(field, True):
            with _suspend(armature):
                setattr(settings, key, int(source.get(name, 0)))
            settings.status = "This control has no field / deformation on this face."
            return
        previous = source[name]
        source[name] = getattr(settings, key)
        armature[SOURCE] = source
        if not _apply_update(context, armature):
            armature[SOURCE][name] = previous
            _read_controls(armature)

    return update


def _expression_update(settings, context):
    armature = settings.id_data
    if not settings.loaded or armature.as_pointer() in _BUSY:
        return
    _read_controls(armature)
    if _apply_update(context, armature):
        settings.active_preset = settings.expression
    else:
        with _suspend(armature):
            settings.expression = settings.active_preset
        _read_controls(armature)


def _preview_update(settings, context):
    armature = settings.id_data
    if not settings.loaded or armature.as_pointer() in _BUSY:
        return
    if not _apply_update(context, armature):
        with _suspend(armature):
            settings.vowel_preview = "OFF"


def _preset(source, requested):
    if any(key.startswith(requested + ".") for key in source):
        return requested
    return face_shape.DEFAULT_EXPRESSION


def _read_controls(armature):
    settings = getattr(armature, SETTINGS)
    source = armature[SOURCE]
    with _suspend(armature):
        for key, field, _, _, _ in CONTROLS:
            setattr(
                settings, key, int(source.get(_field(field, settings.expression), 0))
            )


_PRESETS = [(name, label, label) for name, label in face_shape.EXPRESSIONS]


def _expression_items(settings, _context):
    # Preserve existing enum indices. Keep the strings alive for Blender RNA.
    armature = settings.id_data
    if armature and SOURCE in armature and not any(
        key.startswith("faceCustom3.") for key in armature[SOURCE]
    ):
        return _PRESETS[:-1]
    return _PRESETS


@classes.register
class PSO2FaceSettings(bpy.types.PropertyGroup):
    loaded: bpy.props.BoolProperty(default=False, options={"HIDDEN"})
    face_id: bpy.props.IntProperty(default=0, options={"HIDDEN"})
    source_name: bpy.props.StringProperty(options={"HIDDEN"})
    status: bpy.props.StringProperty(options={"HIDDEN"})
    active_preset: bpy.props.StringProperty(
        default=face_shape.DEFAULT_EXPRESSION, options={"HIDDEN"}
    )
    expression: bpy.props.EnumProperty(
        name="Expression",
        items=_expression_items,
        default=0,
        options=set(),
        update=_expression_update, translation_context="PSO2Tools",
    )
    vowel_preview: bpy.props.EnumProperty(
        name="Vowel Preview",
        items=[("OFF", "Off", "")] + [(v, v, "") for v in VOWELS],
        default="OFF", options=set(), update=_preview_update, translation_context="PSO2Tools",
    )


for _key, _name, _group, _label, _minimum in CONTROLS:
    PSO2FaceSettings.__annotations__[_key] = bpy.props.IntProperty(
        name=_label,
        description="Face-motion blend weight divided by 127",
        min=_minimum,
        max=127,
        default=0,
        options=set(),  # Static pose controls; frame-driven evaluation is not implemented.
        update=_weight_update(_name), translation_context="PSO2Tools",
    )


def add_properties():
    setattr(
        bpy.types.Object, SETTINGS, bpy.props.PointerProperty(type=PSO2FaceSettings)
    )


def remove_properties():
    if hasattr(bpy.types.Object, SETTINGS):
        delattr(bpy.types.Object, SETTINGS)


def load(context, armature, char, expression=face_shape.DEFAULT_EXPRESSION):
    if not is_face(armature):
        raise ValueError(
            "Select the face armature or a mesh bound to it, not the body rig."
        )
    _check_static(armature)
    face_id = int(char["baseSLCT.faceTypePart"])
    match = re.search(r"pl_r?fc_(\d+)", armature.name, re.IGNORECASE)
    if match and int(match[1]) != face_id:
        raise ValueError(
            "The character file's face type does not match this face model."
        )
    model = re.search(r"pl_rhd_\d+", armature.name, re.IGNORECASE)
    if model:
        ref = face_shape.motion_ref(context, face_id)
        # A variant's AQN can retain the shared motion's root name
        # (e.g. 200060 is rooted at pl_rhd_200030).
        if ref and ref.model and model[0].lower() not in {
            ref.model, f"pl_rhd_{ref.motion_id}"
        }:
            raise ValueError("The character file's face type does not match this face model.")
    motion = face_shape._load_motion(context, face_id)
    if motion is None:
        raise ValueError(
            _report("Face {id} has no available shape motion. Keeping the base model.").format(id=face_id)
        )
    _, names = import_aqm._get_bone_maps(armature)
    matched = [names[n.name.lower()] for n in motion.nodes if n.name.lower() in names]
    if not matched:
        raise ValueError("No motion bones match this face rig.")
    # The FBX importer connects coincident bones such as noseroot on
    # several models. Blender then silently ignores their location tracks.
    # Only lift this restriction on keyed joints of a PSO2 face rig.
    connected = [name for name in matched if armature.data.bones[name].use_connect]
    if connected and model and armature.data.users == 1:
        keyed = {
            names[name.lower()]
            for entries in face_shape._motion_keys(motion).values()
            for name, *_ in entries if name.lower() in names
        }
        connected = [name for name in connected if name in keyed]
        import_aqm.disconnect_bones(context, armature, connected)
    if any(armature.data.bones[name].use_connect for name in connected):
        raise ValueError(
            "Disconnect connected facial bones before editing their position."
        )
    if EYES not in armature:
        _capture_eyes(armature)
    if BASE not in armature:
        armature[BASE] = {
            name: {
                "basis": [
                    value
                    for row in armature.pose.bones[name].matrix_basis
                    for value in row
                ],
                "mode": armature.pose.bones[name].rotation_mode,
            }
            for name in matched
        }
    source = {}
    for _, field, _, _, _ in CONTROLS:
        presets = face_shape.EXPRESSIONS if "<expr>" in field else [(expression, "")]
        for preset, _ in presets:
            value = face_shape.slider(char, field, preset)
            if value is not None:
                source[_field(field, preset)] = value
    # Keep the non-transform values as well, even on rigs without the
    # corresponding features. They are not substitutes for static AQM keys.
    for preset, _ in face_shape.EXPRESSIONS:
        for name in ("leftEyebrowVerticalUnused", "rightEyebrowVerticalUnused"):
            value = face_shape.slider(char, "<expr>." + name, preset)
            if value is not None:
                source[preset + "." + name] = value
    armature[SOURCE] = source
    armature[ORIGINAL] = source
    directions = face_shape.slider_directions(motion)
    armature[DIRECTIONS] = directions
    active = set(directions)
    if len(armature[EYES]):
        active.update(UV_FIELDS)
    if any("<expr>.mouth" + v in directions for v in VOWELS):
        active.add(LIP_SYNC)
    armature[AVAILABLE] = {
        field: field in active
        for _, field, _, _, _ in CONTROLS
    }
    settings = getattr(armature, SETTINGS)
    with _suspend(armature):
        settings.loaded = True
        settings.face_id = face_id
        settings.vowel_preview = "OFF"
        settings.expression = _preset(source, expression)
        settings.active_preset = settings.expression
    _read_controls(armature)
    return apply(context, armature)


@classes.register
class PSO2_OT_LoadFaceCustomization(bpy.types.Operator, ImportHelper):
    """Load the file's facial proportions and expressions onto the selected face"""

    bl_idname = "pso2.load_face_customization"
    bl_label = "Load Face Customization"
    bl_options = {"UNDO"}
    filename_ext = ".fnp"
    filter_glob: bpy.props.StringProperty(
        default="*.fhp;*.fnp;*.fcp;*.fdp;*.mhp;*.mnp;*.mcp;*.mdp;"
        "*.fhpu;*.fnpu;*.fcpu;*.fdpu;*.mhpu;*.mnpu;*.mcpu;*.mdpu",
        options={"HIDDEN"},
    )

    @classmethod
    def poll(cls, context):
        return selected_face(context) is not None

    def execute(self, context):
        armature = selected_face(context)
        if armature is None:
            self.report({"ERROR"}, _report('Select the face armature or its mesh first.'))
            return {"CANCELLED"}
        try:
            count = load(context, armature, charfile.CharacterFile.load(self.filepath))
        except (OSError, KeyError, ValueError, aqm.AqmError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        settings = getattr(armature, SETTINGS)
        settings.source_name = Path(self.filepath).name
        self.report({"INFO"}, _report('Applied facial customization to {value0} bones').format(value0=count))
        return {"FINISHED"}


def _reset_expression(context, armature, source):
    settings = getattr(armature, SETTINGS)
    previous, preview = dict(armature[SOURCE]), settings.vowel_preview
    armature[SOURCE] = source
    with _suspend(armature):
        settings.vowel_preview = "OFF"
        if not _apply_update(context, armature):
            armature[SOURCE] = previous
            settings.vowel_preview = preview
            return {"CANCELLED"}
    _read_controls(armature)
    return {"FINISHED"}


@classes.register
class PSO2_OT_RestoreExpression(bpy.types.Operator):
    """Restore only this expression's saved values, keeping common edits"""

    bl_idname = "pso2.restore_expression"
    bl_label = "Restore Saved Expression"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        face = selected_face(context)
        return face is not None and ORIGINAL in face and getattr(face, SETTINGS).loaded

    def execute(self, context):
        armature = selected_face(context)
        prefix = getattr(armature, SETTINGS).expression + "."
        source = {
            key: armature[ORIGINAL].get(key, value) if key.startswith(prefix) else value
            for key, value in armature[SOURCE].items()
        }
        return _reset_expression(context, armature, source)


@classes.register
class PSO2_OT_ResetFaceCustomization(bpy.types.Operator):
    """Set the selected expression's weights and common face sliders to zero"""

    bl_idname = "pso2.reset_face_customization"
    bl_label = "Neutral Sliders"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        face = selected_face(context)
        return face is not None and getattr(face, SETTINGS).loaded

    def execute(self, context):
        armature = selected_face(context)
        try:
            _check_static(armature)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        settings = getattr(armature, SETTINGS)
        source = dict(armature[SOURCE])
        for _, field, _, _, _ in CONTROLS:
            name = _field(field, settings.expression)
            if name in source and armature.get(AVAILABLE, {}).get(field, True):
                source[name] = 0
        return _reset_expression(context, armature, source)


@classes.register
class PSO2_OT_ClearFaceCustomization(bpy.types.Operator):
    """Restore the facial pose saved before loading customization"""

    bl_idname = "pso2.clear_face_customization"
    bl_label = "Restore Previous Face"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        face = selected_face(context)
        return face is not None and BASE in face

    def execute(self, context):
        armature = selected_face(context)
        try:
            _check_static(armature)
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        _restore(armature)
        _restore_eyes(armature)
        context.view_layer.update()
        sync_followers(context, armature)
        for prop in (SOURCE, ORIGINAL, BASE, AVAILABLE, DIRECTIONS, EYES):
            if prop in armature:
                del armature[prop]
        getattr(armature, SETTINGS).loaded = False
        context.view_layer.update()
        return {"FINISHED"}
