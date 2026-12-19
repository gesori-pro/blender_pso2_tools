"""Edit the 36 accessory slider poses in the accessory's own bone space."""
import base64
from math import atan2, degrees, hypot, isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from mathutils import Matrix, Quaternion, Vector

from . import aqm, classes, import_aqm, import_fnp, scene_props

SUFFIX = "_fig.aqm"
SOURCE = "pso2_accessory_fig"
SKELETON = "pso2_accessory_fig_aqn"
SCALE_MODE = "pso2_fig_inherit_scale"
FRAMES = range(36)
CHANNELS = ("location", "rotation_quaternion", "scale")
CENTRES = ((2, 6, 10), (14, 18, 22), (26, 30, 34))


def sample(key, frame, rotation):
    frames = key.frames()
    values = key.vec4_keys
    if frame <= frames[0]:
        return values[0]
    for i in range(1, len(frames)):
        if frame <= frames[i]:
            t = (frame - frames[i - 1]) / (frames[i] - frames[i - 1])
            a, b = values[i - 1:i + 1]
            if rotation:
                q = _quat(a).slerp(_quat(b), t)
                return (q.x, q.y, q.z, q.w)
            return tuple(x + (y - x) * t for x, y in zip(a, b, strict=True))
    return values[-1]


def _quat(v):
    return Quaternion((v[3], *v[:3])).normalized()


def _skeleton(raw):
    from AquaModelLibrary.Data.PSO2.Aqua import AquaNode
    try:
        return AquaNode(raw)
    except Exception as ex:
        raise ValueError(f"Could not read accessory AQN: {ex}") from ex


def _pair(path):
    return path.with_name(path.name[:-len(SUFFIX)] + ".aqn")


def _bones(rig):
    result = {}
    for b in rig.data.bones:
        index = b.get(scene_props.BONE_ID)
        if index is None:
            continue
        if index in result or index < 0 or (index == 0 and b.parent):
            raise ValueError(f"Duplicate or invalid PSO2 bone ID {index} on {b.name}")
        result[index] = b
    # FIG slider tracks start at 1. The static model root can be an explicit
    # deform bone on imported rigs or be represented by the armature itself.
    result.pop(0, None)
    return result


def match_name(name):
    """Some authored FIGs pad node names with spaces. Keep the file spelling on write."""
    return name.strip(" ")


def _check_nodes(sk, bones):
    for i, n in enumerate(sk.nodeList):
        if i == 0:
            continue
        b = bones.get(i)
        if (b is None or match_name(b.name.split("#")[0]) != match_name(str(sk.GetNodeName(i)))
                or (b.parent.get(scene_props.BONE_ID) if b.parent else 0) != n.parentId):
            raise ValueError(f"AQN node {i} ({sk.GetNodeName(i)}) does not match the selected rig")


def _enable_fig_scale(rig, action):
    """Keep each FIG scale independent while this action is active."""
    # shortcut: Blender loses orientation at exact zero scale; use a separate pose solver if zero-scale previews are needed.
    modes = bpy.types.Bone.bl_rna.properties["inherit_scale"].enum_items
    action[SCALE_MODE] = modes["NONE"].value
    data = rig.data
    path = f'animation_data.action["{SCALE_MODE}"]'
    drivers = data.animation_data_create().drivers
    for bone in data.bones:
        if not bone.parent or scene_props.BONE_ID not in bone:
            continue
        existing = drivers.find(bone.path_from_id("inherit_scale"))
        if existing:
            var = existing.driver.variables.get(SCALE_MODE)
            if var and var.targets[0].data_path == path:
                var.targets[0].id = rig
            continue
        previous = modes[bone.inherit_scale].value
        driver = bone.driver_add("inherit_scale").driver
        driver.type = "AVERAGE"
        var = driver.variables.new()
        var.name = SCALE_MODE
        var.type = "SINGLE_PROP"
        target = var.targets[0]
        target.id, target.data_path = rig, path
        # Switching back to an ordinary action restores this bone's previous mode.
        target.use_fallback_value, target.fallback_value = True, previous


def load_action(context, rig, path, summary):
    raw = path.read_bytes()
    motion = aqm.parse_aqm(raw)
    if motion.end_frame != 35 or motion.max_key_frame() > 35 or motion.variant != aqm.VARIANT_STD_ANIM:
        raise ValueError("Expected an accessory FIG with slider frames 0 through 35")
    if rig.get(scene_props.BONE_AXES) == "AUTO":
        raise ValueError("Re-import the accessory with Automatic Bone Orientation off")
    sk_bytes = _pair(path).read_bytes()
    sk = _skeleton(sk_bytes)
    bones = _bones(rig)
    _check_nodes(sk, bones)
    root_name = match_name(str(sk.GetNodeName(0)))
    if match_name(rig.name.split("#")[0]) != root_name and not any(
        match_name(b.name.split("#")[0]) == root_name for b in rig.data.bones
    ):
        raise ValueError("Select the imported accessory rig that matches this FIG and AQN")
    for i, node in enumerate(motion.nodes):
        if node.node_id != i:
            raise ValueError(f"FIG track {i} {node.name!r} has node ID {node.node_id}, expected {i}")
        if i >= sk.nodeList.Count:
            raise ValueError(f"FIG track {i} {node.name!r} has no corresponding AQN node")
        expected = str(sk.GetNodeName(i))
        if match_name(node.name) != match_name(expected):
            raise ValueError(f"FIG track {i} is named {node.name!r}, but AQN node {i} is named {expected!r}")
        for k, channel in enumerate(("position", "rotation", "scale"), 1):
            key = node.get_key_set(k)
            if not key or not key.vec4_keys:
                raise ValueError(f"FIG track {i} {node.name!r} has no {channel} vector keys")
        if any(min(v[:3]) < 0 for v in node.get_key_set(3).vec4_keys):
            raise ValueError(f"Mirrored scale on FIG track {node.name} is unsupported")
    if any(not key.is_constant() for key in motion.nodes[0].key_sets):
        raise ValueError("Animated accessory object roots are not supported")
    if rig.data.users > 1:
        rig.data = rig.data.copy()
        bones = _bones(rig)
    # Leaving Edit Mode invalidates Bone references. Keep names across that switch.
    names = {i: bone.name for i, bone in bones.items()}
    import_aqm.disconnect_bones(context, rig, [names[n.node_id] for n in motion.nodes[1:]])
    action = bpy.data.actions.new(path.stem)
    slot = action.slots.new(id_type="OBJECT", name=rig.name)
    bag = action.layers.new("Slider poses").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    correction = import_aqm.bone_correction(rig)
    # Give each integer pose its own editable key. Editing a single endpoint
    # then cannot extrapolate its value into the next slider.
    for node in motion.nodes[1:]:
        pb = rig.pose.bones[names[node.node_id]]
        for kind in (1, 2, 3):
            key = node.get_key_set(kind)
            key.vec4_keys = [sample(key, f, kind == 2) for f in FRAMES]
            key.timings = aqm.make_baked_timings(35, key.time_multiplier)
        import_aqm._apply_bone_motion(pb, node, bag, False, correction, key_unit_scale=True)
    for label, centres in zip(("Position", "Rotation", "Scale"), CENTRES):
        for axis, centre in zip("XYZ", centres):
            action.pose_markers.new(f"{label} {axis} ({centre-1}-{centre+1})").frame = centre
    action[SOURCE] = base64.b64encode(raw).decode("ascii")
    action.use_fake_user = True
    rig[SKELETON] = base64.b64encode(sk_bytes).decode("ascii")
    anim = rig.animation_data_create()
    anim.action = action
    anim.action_slot = slot
    _enable_fig_scale(rig, action)
    summary.actions.append(action)
    summary.matched += len(motion.nodes)
    return motion


def menu_func_pose(self, context):
    if context.object and SKELETON in context.object:
        self.layout.operator(PSO2_OT_RegisterFigBones.bl_idname)


@classes.register
class PSO2_OT_RegisterFigBones(bpy.types.Operator):
    """Assign accessory skeleton IDs to selected new pose bones before painting weights or exporting"""
    bl_idname = "pso2.register_fig_bones"
    bl_label = "Register Accessory Slider Bones"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "POSE" and context.object and SKELETON in context.object

    def execute(self, context):
        rig = context.object
        sk = _skeleton(base64.b64decode(rig[SKELETON]))
        selected = {pb.name for pb in context.selected_pose_bones or ()}
        original = {match_name(str(sk.GetNodeName(i))) for i in range(sk.nodeList.Count)}
        pending = [b for b in rig.data.bones
                   if b.name in selected and match_name(b.name.split("#")[0]) not in original]
        taken = {b.get(scene_props.BONE_ID) for b in rig.data.bones if b.name not in selected}
        next_id = max([sk.nodeList.Count - 1] + [b.get(scene_props.BONE_ID, 0) for b in rig.data.bones]) + 1
        names = [match_name(b.name.split("#")[0]) for b in rig.data.bones]
        for b in pending:
            name = b.name.split("#")[0]
            if (not match_name(name) or names.count(match_name(name)) != 1
                    or len(name.encode("utf8")) > 31 or name.endswith("_end")
                    or not b.parent or (b.parent not in pending and b.parent.get(scene_props.BONE_ID) is None)):
                self.report({"ERROR"}, f"Use a unique short bone name and a numbered accessory parent for {b.name}")
                return {"CANCELLED"}
        anim = rig.animation_data
        bag = None
        if anim and anim.action and SOURCE in anim.action and anim.action.layers:
            strip = next(iter(anim.action.layers[0].strips), None)
            if strip:
                bag = strip.channelbag(anim.action_slot)
        if rig.data.users > 1 and (pending or bag):
            rig.data = rig.data.copy()
            pending = [rig.data.bones[b.name] for b in pending]
        for b in pending:
            i = b.get(scene_props.BONE_ID)
            if i is None or i < sk.nodeList.Count or i in taken:
                b[scene_props.BONE_ID] = next_id
                i = next_id
                next_id += 1
            # A newly authored bone has no imported pose. Model export must
            # reset it to rest even when the timeline is on a slider endpoint.
            rig.pose.bones[b.name][import_fnp.MODEL_POSE_PROP] = (0, 0, 0, 1, 0, 0, 0, 1, 1, 1)
            if bag:
                pb = rig.pose.bones[b.name]
                for ch, neutral in zip(CHANNELS, ((0, 0, 0), (1, 0, 0, 0), (1, 1, 1))):
                    path = pb.path_from_id(ch)
                    if not any(c.data_path == path for c in bag.fcurves):
                        import_aqm._add_fcurves(bag, path, pb.name, FRAMES, [neutral] * 36, len(neutral))
            taken.add(i)
        import_aqm.disconnect_bones(context, rig, [b.name for b in pending])
        if bag:
            _enable_fig_scale(rig, anim.action)
        self.report({"INFO"}, f"Registered {len(pending)} accessory bones")
        return {"FINISHED"}


def _bind_euler_xzy(q):
    """AQN XZY angles in degrees, from the local bind quaternion (System.Numerics row vectors)."""
    from System.Numerics import Vector3

    # Compute these rotation matrix entries in double precision. In float32
    # M12 can round to exactly 1 before the bone reaches a quarter turn.
    x, y, z, w = q.X, q.Y, q.Z, q.W
    m11 = w*w + x*x - y*y - z*z
    m13 = 2 * (x*z - w*y)
    cos_z = hypot(m11, m13)
    angle_z = atan2(2 * (x*y + w*z), cos_z)
    if cos_z < 1e-12:
        # At either pole only the combined X/Y turn is determined.
        angle_x = atan2(2 * (y*z + w*x), w*w + z*z - x*x - y*y)
        angle_y = 0.0
    else:
        angle_x = atan2(2 * (w*x - y*z), w*w + y*y - x*x - z*z)
        angle_y = atan2(-m13, m11)
    return Vector3(degrees(angle_x), degrees(angle_y), degrees(angle_z))


def model_skeleton(rig, converted):
    """Keep the accessory's original bind data. Only new NODEs come from FBX."""
    from System.Numerics import Quaternion as NetQuaternion
    sk = _skeleton(base64.b64decode(rig[SKELETON]))
    bones = _bones(rig)
    effect_nodes = {str(n.boneName.GetString()) for n in sk.nodoList}
    for b in rig.data.bones:
        if b.use_deform and scene_props.BONE_ID not in b and b.name.split("#")[0] not in effect_nodes:
            raise ValueError(f"Use Register Accessory Slider Bones on {b.name} before exporting the model")
    _check_nodes(sk, bones)
    _check_nodes(converted, bones)
    if set(bones) != set(range(1, converted.nodeList.Count)):
        raise ValueError("Export all registered accessory bones together with their weighted meshes")
    if converted.nodeList.Count < sk.nodeList.Count:
        raise ValueError("Export omitted original accessory bones")
    original_count = sk.nodeList.Count
    for i in range(converted.nodeList.Count):
        generated = converted.nodeList[i]
        if i < original_count:
            n = sk.nodeList[i]
            if i and any(abs(getattr(getattr(n, row), col) - getattr(getattr(generated, row), col)) > 2e-4
                         for row in ("m1", "m2", "m3", "m4") for col in "XYZW"):
                raise ValueError(f"The bind pose of {sk.GetNodeName(i)} changed. Export at the imported rest pose.")
            n.firstChild, n.nextSibling = generated.firstChild, generated.nextSibling
            sk.nodeList[i] = n
        else:
            parent = sk.nodeList[generated.parentId]
            # Assimp can store centimetre-scaled local offsets while writing
            # correct inverse binds. Derive both local fields from those binds.
            local = generated.GetInverseBindPoseMatrixInverted() * parent.GetInverseBindPoseMatrix()
            generated.pos = local.Translation
            q = NetQuaternion.Normalize(NetQuaternion.CreateFromRotationMatrix(local))
            generated.eulRot = _bind_euler_xzy(q)
            sk.nodeList.Add(generated)
    return sk


def _basis_to_key(bone, correction, kind, value):
    rest = bone.matrix_local
    parent_axes = Matrix.Identity(4)
    if bone.parent:
        rest = bone.parent.matrix_local.inverted() @ rest
        parent_axes = correction
    if kind == 1:
        return (*(parent_axes @ rest @ Vector(value)), 0.0)
    if kind == 2:
        q = (parent_axes.to_quaternion() @ rest.to_quaternion() @ Quaternion(value)
             @ correction.to_quaternion().inverted()).normalized()
        return (q.x, q.y, q.z, q.w)
    s = correction.to_3x3() @ Matrix.Diagonal(Vector(value)) @ correction.to_3x3().inverted()
    return (s[0][0], s[1][1], s[2][2], 0.0)


def _equal(a, b, kind):
    if kind == 2 and sum(x*y for x, y in zip(a, b)) < 0:
        b = tuple(-v for v in b)
    return max(abs(x-y) for x, y in zip(a, b)) < 2e-5


def export_bytes(rig, path):
    anim = rig.animation_data
    if not anim or not anim.action or SOURCE not in anim.action:
        raise ValueError("Import the original _fig.aqm and edit its active slider action first")
    action = anim.action
    raw = base64.b64decode(action[SOURCE])
    motion = aqm.parse_aqm(raw)
    original_count = len(motion.nodes)
    bones = _bones(rig)
    template = _skeleton(base64.b64decode(rig[SKELETON]))
    _check_nodes(template, bones)
    root_name = match_name(motion.nodes[0].name)
    if match_name(str(template.GetNodeName(0))) != root_name:
        raise ValueError("The active FIG action belongs to another accessory")
    added = len(bones) + 1 > template.nodeList.Count
    sk = template
    if added or _pair(path).exists():
        if not _pair(path).is_file():
            raise ValueError("Export the accessory AQP and updated AQN beside the FIG first")
        sk = _skeleton(_pair(path).read_bytes())
        _check_nodes(sk, bones)
        if sk.nodeList.Count != len(bones) + 1 or match_name(str(sk.GetNodeName(0))) != root_name:
            raise ValueError("Export the matching AQP and updated AQN beside the FIG first")
    if len(action.layers) != 1 or len(action.layers[0].strips) != 1:
        raise ValueError("Expected a single slider action layer and keyframe strip")
    bag = action.layers[0].strips[0].channelbag(anim.action_slot)
    if not bag:
        raise ValueError("Select the accessory's slider action slot")
    paths = {rig.pose.bones[b.name].path_from_id(ch): (i, kind)
             for i, b in bones.items() for kind, ch in enumerate(CHANNELS, 1)}
    # Blender can key the add-on's imported pose snapshot alongside the slider channels.
    model_pose_paths = {f'{pb.path_from_id()}["{import_fnp.MODEL_POSE_PROP}"]' for pb in rig.pose.bones}
    curves = {}
    for fc in bag.fcurves:
        if fc.data_path in model_pose_paths:
            continue
        if fc.data_path not in paths:
            raise ValueError(f"Unsupported slider curve {fc.data_path}. FIG supports location, quaternion rotation "
                             "and scale on registered bones. Register new bones from the Pose menu.")
        frames = {p.co.x for p in fc.keyframe_points}
        if any(f not in FRAMES for f in frames):
            raise ValueError("FIG poses must be keyed on whole frames 0 through 35")
        curves.setdefault(paths[fc.data_path], {})[fc.array_index] = (fc, frames)
    last = max(original_count - 1, max((i for i, _ in curves), default=0))
    if added:
        last = max(last, max(bones))
    correction = import_aqm.bone_correction(rig)
    changed = False
    for i in range(1, last + 1):
        bone = bones[i]
        new = i >= original_count
        if new:
            motion.nodes.append(aqm.AqmNode(aqm.NODE_TYPE_STANDARD, i, bone.name.split("#")[0]))
        node = motion.nodes[i]
        if match_name(node.name) != match_name(bone.name.split("#")[0]):
            raise ValueError(f"FIG node {i} no longer matches {bone.name}")
        for kind, default in enumerate(((0, 0, 0), (1, 0, 0, 0), (1, 1, 1)), 1):
            channel = curves.get((i, kind), {})
            key = node.get_key_set(kind)
            if new:
                key = aqm.AqmKeySet(kind, 3 if kind == 2 else 1, 0)
                key.vec4_keys = [_basis_to_key(bone, correction, kind, default)]
                if i >= template.nodeList.Count and kind in (1, 2):
                    from AquaModelLibrary.Helpers.MathHelpers import MathExtras, RotationOrder
                    native_node = sk.nodeList[i]
                    if kind == 1:
                        bind = tuple(getattr(native_node.pos, ax) for ax in "XYZ") + (0,)
                    else:
                        q = MathExtras.EulerToQuaternion(native_node.eulRot, RotationOrder.XZY)
                        bind = tuple(getattr(q, ax) for ax in "XYZW")
                    if not _equal(key.vec4_keys[0], bind, kind):
                        field = "position" if kind == 1 else "rotation"
                        raise ValueError(
                            f"{bone.name}: rest {field} differs from {_pair(path)}. "
                            "Export the AQP with Ignore Pose to a fresh folder, then save the FIG beside its AQN."
                        )
                node.key_sets.append(key)
            if not channel:
                continue
            values = [sample(key, f, kind == 2) for f in FRAMES]
            touched = False
            for f in FRAMES:
                if new and not any(f in frames for _, frames in channel.values()):
                    continue
                v = list(default)
                for axis, (fc, frames) in channel.items():
                    if not new or f in frames:
                        v[axis] = fc.evaluate(f)
                if not all(isfinite(x) for x in v) or (kind == 2 and sum(x*x for x in v) < 1e-12):
                    raise ValueError(f"Invalid transform on {bone.name} at frame {f}")
                if kind == 3 and min(v) < 0:
                    raise ValueError(f"Mirrored scale on {bone.name} at frame {f} is unsupported")
                native = _basis_to_key(bone, correction, kind, v)
                if not _equal(native, values[f], kind):
                    values[f] = native
                    touched = True
            if touched:
                key.vec4_keys = values
                key.timings = aqm.make_baked_timings(35, key.time_multiplier)
                changed = True
    motion.node_count = len(motion.nodes)
    return aqm.serialize_aqm(motion) if changed or last >= original_count else raw


def save(rig, path):
    data = export_bytes(rig, path)
    with TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / path.name
        tmp.write_bytes(data)
        tmp.replace(path)


def save_model_pair(package, sk, path, overwrite):
    aqn_path = path.with_suffix(".aqn")
    skeleton = bytes(sk.GetBytesNIFL())
    previous = aqn_path.read_bytes() if aqn_path.exists() else None
    if previous is not None and skeleton != previous and not overwrite:
        raise ValueError("Export to a new folder or enable Overwrite .aqn for the edited accessory skeleton")
    with TemporaryDirectory(dir=path.parent) as temp:
        model = Path(temp) / path.name
        package.WritePackage(str(model))
        node = model.with_suffix(".aqn")
        if previous != skeleton:
            node.write_bytes(skeleton)
            node.replace(aqn_path)
        try:
            model.replace(path)
        except OSError:
            if previous is None:
                aqn_path.unlink(missing_ok=True)
            elif previous != skeleton:
                node.write_bytes(previous)
                node.replace(aqn_path)
            raise
