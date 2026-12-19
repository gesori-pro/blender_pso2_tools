"""Run in background Blender with -- <Glow Cube ICE> [additional accessory ICE]."""
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy
from mathutils import Euler, Quaternion
from AquaModelLibrary.Data.PSO2.Aqua import AquaNode, AquaPackage
from bl_ext.user_default.pso2_tools import accessory_fig as fig, aqm, ice, import_aqm, import_fnp, scene_props


def check_bind_angles():
    from AquaModelLibrary.Helpers.MathHelpers import MathExtras, RotationOrder
    from System.Numerics import Vector3

    for middle in (0, 37, 89.5, 89.99, 90, 90.01, -89.99, -90, -90.01, 170):
        source = MathExtras.EulerToQuaternion(Vector3(29, 63, middle), RotationOrder.XZY)
        decoded = MathExtras.EulerToQuaternion(fig._bind_euler_xzy(source), RotationOrder.XZY)
        assert fig._equal(tuple(getattr(source, ax) for ax in "XYZW"),
                          tuple(getattr(decoded, ax) for ax in "XYZW"), 2), middle


def check(archive, folder):
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for entry in ice.IceFile.load(archive).get_files():
        (folder / Path(entry.name).name).write_bytes(entry.data)
    model = next(folder.glob("*.aqp"))
    source = next(folder.glob("*_fig.aqm"))
    target = folder / "output" / source.name
    target.parent.mkdir()
    assert bpy.ops.pso2.import_aqp(filepath=str(model)) == {"FINISHED"}
    rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    rig.hide_set(False)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    other = bpy.data.objects.new("Unedited accessory", rig.data)
    assert bpy.ops.pso2.import_aqm(filepath=str(source)) == {"FINISHED"}
    assert rig.data != other.data and not other.data.animation_data
    bpy.data.objects.remove(other)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end, scene.render.fps = 1, 250, 60
    top = next(pb for pb in rig.pose.bones if pb.name.startswith("acce_top"))
    import_fnp.store_model_pose(rig)
    prop = f'["{import_fnp.MODEL_POSE_PROP}"]'
    assert top.keyframe_insert(data_path=prop, frame=40)
    action = rig.animation_data.action
    bag = action.layers[0].strips[0].channelbag(rig.animation_data.action_slot)
    path = top.path_from_id() + prop
    assert sum(fc.data_path == path for fc in bag.fcurves) == 10
    assert bpy.ops.pso2.export_aqm(filepath=str(target)) == {"FINISHED"}
    assert sum(fc.data_path == path for fc in bag.fcurves) == 10
    assert target.read_bytes() == source.read_bytes(), "Untouched FIG changed"
    top["artist_control"] = 1.
    assert top.keyframe_insert(data_path='["artist_control"]', frame=13)
    try:
        bpy.ops.pso2.export_aqm(filepath=str(target))
    except RuntimeError as error:
        assert "artist_control" in str(error)
    else:
        raise AssertionError("Silently discarded an unknown rig control")
    assert target.read_bytes() == source.read_bytes()
    scene.frame_set(33)
    for pb in rig.pose.bones:
        if pb.name.split("#")[0] == "model005":
            assert max(abs(s - 1) for s in pb.matrix.to_scale()) < 1e-5
    # A third-party FIG may have padding on both root and non-root names.
    # A genuinely different root must still fail before replacing the action.
    motion = aqm.read_aqm(source)
    root = motion.nodes[0].name
    action = rig.animation_data.action
    motion.nodes[0].name = "other_accessory"
    aqm.write_aqm(source, motion)
    try:
        bpy.ops.pso2.import_aqm(filepath=str(source))
    except RuntimeError as error:
        assert "other_accessory" in str(error) and root in str(error), error
    else:
        raise AssertionError("Accepted unrelated FIG root")
    assert rig.animation_data.action == action
    motion.nodes[0].name = " " + root
    motion.nodes[1].name += " "
    aqm.write_aqm(source, motion)
    assert bpy.ops.pso2.import_aqm(filepath=str(source)) == {"FINISHED"}
    assert bpy.ops.pso2.export_aqm(filepath=str(target)) == {"FINISHED"}
    assert target.read_bytes() == source.read_bytes(), "FIG name padding lost"
    # A beta-3 working action already has editable keys, but no scale drivers.
    rig.data.animation_data_clear()
    del rig.animation_data.action[fig.SCALE_MODE]
    for bone in rig.data.bones:
        bone.inherit_scale = "FULL"
    model_before = AquaNode(model.with_suffix(".aqn").read_bytes())
    count = model_before.nodeList.Count
    parent = next(b for b in rig.data.bones if b.name.startswith("acce_top"))
    parent_name = parent.name
    bpy.ops.object.mode_set(mode="EDIT")
    parent = rig.data.edit_bones[parent_name]
    tip_name = "Rod1"
    b = rig.data.edit_bones.new(tip_name)
    b.parent = parent
    b.head = parent.tail
    b.tail = b.head.copy()
    b.tail.y += .02
    if model.stem == "pl_rac_119362":
        # The beta-2 writer flattened this near-pole rest rotation on AQP
        # export, then rejected its own companion skeleton on FIG export.
        c = import_aqm.bone_correction(rig)
        rotation = Euler(tuple(map(math.radians, (29, 63, 89.99))), "XZY")
        rest = parent.matrix @ c.inverted() @ rotation.to_matrix().to_4x4() @ c
        rest.translation = b.head.copy()
        b.matrix = rest
    bpy.ops.object.mode_set(mode="POSE")
    bpy.ops.pose.select_all(action="DESELECT")
    pb = rig.pose.bones[tip_name]
    pb.bone.inherit_scale = "ALIGNED"
    rig.data.bones.active = pb.bone
    if hasattr(pb, "select"):
        pb.select = True
    else:
        pb.bone.select = True
    bpy.context.preferences.view.show_developer_ui = False
    from types import SimpleNamespace
    buttons = []
    menu = SimpleNamespace(layout=SimpleNamespace(operator=buttons.append))
    assert fig.menu_func_pose in bpy.types.VIEW3D_MT_pose.draw._draw_funcs
    fig.menu_func_pose(menu, bpy.context)
    assert buttons == ["pso2.register_fig_bones"] and bpy.ops.pso2.register_fig_bones.poll()
    other = bpy.data.objects.new("Previous accessory rig", rig.data)
    assert bpy.ops.pso2.register_fig_bones() == {"FINISHED"}
    bpy.context.view_layer.update()
    assert rig.data != other.data and not other.data.animation_data
    bpy.data.objects.remove(other)
    pb = rig.pose.bones[tip_name]
    assert pb.bone[scene_props.BONE_ID] == count
    assert all(b.inherit_scale == "NONE" for b in rig.data.bones
               if b.parent and scene_props.BONE_ID in b)
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh = next(o for o in scene.objects if o.type == "MESH")
    mesh.vertex_groups.new(name=tip_name).add([0, 1, 2], 1, "REPLACE")
    q = Quaternion((0, 1, 0), math.radians(30))
    pb.rotation_quaternion = q
    pb.keyframe_insert("rotation_quaternion", frame=29)
    pb.location.x = .01
    pb.keyframe_insert("location", frame=31)
    pb.scale = (.8, .8, .8)
    pb.keyframe_insert("scale", frame=33)
    top = rig.pose.bones[parent_name]
    assert top.keyframe_insert(data_path=prop, index=0, frame=27)
    scene.frame_set(25)
    top.scale = (0, 1, 1)
    top.keyframe_insert("scale", frame=25)
    scene.frame_set(27)
    top.scale = (.6, .6, .6)
    top.keyframe_insert("scale", frame=27)
    scene.frame_set(33)
    top.scale = (.5, 1.4, .75)
    top.keyframe_insert("scale", frame=33)
    for frame, size in ((27, 1.), (33, .8)):
        scene.frame_set(frame)
        expected_head = top.matrix @ (top.bone.matrix_local.inverted() @ pb.bone.head_local)
        assert (pb.head - expected_head).length < 1e-5, (frame, pb.head, expected_head)
        assert max(abs(v - size) for v in pb.matrix.to_scale()) < 1e-5, (frame, pb.matrix.to_scale())
    slider_action = rig.animation_data.action
    rig.animation_data.action = bpy.data.actions.new("Unrelated motion")
    bpy.context.view_layer.update()
    assert pb.bone.inherit_scale == "ALIGNED"
    rig.animation_data.action = slider_action
    scene.frame_set(27)
    assert pb.bone.inherit_scale == "NONE"
    # A stale paired skeleton must not overwrite a previously working FIG.
    out_model = target.with_name(model.name)
    out_model.with_suffix(".aqn").write_bytes(model.with_suffix(".aqn").read_bytes())
    try:
        bpy.ops.pso2.export_aqm(filepath=str(target))
    except RuntimeError as error:
        assert "AQN" in str(error), error
    else:
        raise AssertionError("Exported FIG with a missing slider bone in the paired AQN")
    assert target.read_bytes() == source.read_bytes()
    # A hidden Game Version value left over from a manual rebuild must not
    # change an imported accessory when exporting newly registered bones.
    ngs = AquaPackage(model.read_bytes()).models[0].IsNGS
    assert bpy.ops.pso2.export_aqp(
        filepath=str(out_model), overwrite_aqn=True, game_version="CLASSIC" if ngs else "NGS"
    ) == {"FINISHED"}
    assert AquaPackage(out_model.read_bytes()).models[0].IsNGS == ngs
    assert bpy.ops.pso2.export_aqm(filepath=str(target)) == {"FINISHED"}
    motion = aqm.read_aqm(target)
    original = aqm.read_aqm(source)
    assert motion.frame_speed == original.frame_speed and motion.end_frame == 35
    assert motion.node_count == count + 1
    for node in original.nodes:
        assert motion.nodes[node.node_id].name == node.name
        for key in node.key_sets:
            actual = motion.nodes[node.node_id].get_key_set(key.key_type)
            if node.name.strip(" ") == parent_name.split("#")[0] and key.key_type == 3:
                for f in fig.FRAMES:
                    expected = fig.sample(key, f, False)
                    if f in (25, 27, 33):
                        scene.frame_set(f)
                        expected = fig._basis_to_key(top.bone, import_aqm.bone_correction(rig), 3, top.scale)
                    assert fig._equal(fig.sample(actual, f, False), expected, 3)
            else:
                assert key == actual, (node.name, key.key_type)
    sk = AquaNode(out_model.with_suffix(".aqn").read_bytes())
    assert sk.GetNodeName(count) == motion.nodes[count].name == tip_name
    assert sk.nodeList[count].parentId == top.bone[scene_props.BONE_ID]
    for i in range(count):
        n, before = sk.nodeList[i], model_before.nodeList[i]
        assert n.pos == before.pos and n.eulRot == before.eulRot and n.m4 == before.m4
    tip = motion.nodes[count]
    rot = tip.get_key_set(2)
    a, b = (fig._quat(fig.sample(rot, f, True)) for f in (0, 29))
    assert abs(a.rotation_difference(b).angle - math.radians(30)) < 1e-4
    for f in fig.FRAMES:
        if f != 29:
            assert fig._equal(fig.sample(rot, f, True), fig.sample(rot, 0, True), 2)
        s = fig.sample(tip.get_key_set(3), f, False)
        assert fig._equal(s, ((.8,) * 3 if f == 33 else (1,) * 3) + (0,), 3)
    pos = fig.sample(tip.get_key_set(1), 0, False)
    for f in fig.FRAMES:
        moved = fig.sample(tip.get_key_set(1), f, False)
        delta = math.dist(pos[:3], moved[:3])
        assert abs(delta - (.01 if f == 31 else 0)) < 1e-5
    assert max(abs(pos[j] - getattr(sk.nodeList[count].pos, ax)) for j, ax in enumerate("XYZ")) < 1e-5
    from AquaModelLibrary.Helpers.MathHelpers import MathExtras, RotationOrder
    bind_q = MathExtras.EulerToQuaternion(sk.nodeList[count].eulRot, RotationOrder.XZY)
    assert fig._equal(fig.sample(rot, 0, True), tuple(getattr(bind_q, ax) for ax in "XYZW"), 2), (
        fig.sample(rot, 0, True), str(bind_q))
    # Same bone IDs and parents, but a genuine rest edit after exporting the
    # model must still be rejected without overwriting the working FIG.
    before = target.read_bytes()
    bpy.ops.object.mode_set(mode="EDIT")
    edit = rig.data.edit_bones[tip_name]
    old_roll = edit.roll
    edit.roll += .2
    bpy.ops.object.mode_set(mode="OBJECT")
    try:
        bpy.ops.pso2.export_aqm(filepath=str(target))
    except RuntimeError as error:
        assert tip_name in str(error) and "rest rotation" in str(error), error
    else:
        raise AssertionError("Accepted a stale AQN with matching IDs")
    assert target.read_bytes() == before
    bpy.ops.object.mode_set(mode="EDIT")
    rig.data.edit_bones[tip_name].roll = old_roll
    bpy.ops.object.mode_set(mode="OBJECT")
    m = AquaPackage(out_model.read_bytes()).models[0]
    assert any(pal == count and weight > 0 for vs in m.vtxlList
               for indices, weights in zip(vs.vertWeightIndices, vs.vertWeightsNGS, strict=True)
               for idx, weight in zip(indices, weights, strict=True)
               for pal in [m.bonePalette[idx] if m.objc.bonePaletteOffset > 0 else vs.bonePalette[idx]])
    # Open the exported set just as the recipient would. Its sparse input and
    # new dense tracks must now both survive a second editing session.
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    assert bpy.ops.pso2.import_aqp(filepath=str(out_model)) == {"FINISHED"}
    assert bpy.ops.pso2.import_aqm(filepath=str(target)) == {"FINISHED"}
    before = target.read_bytes()
    assert bpy.ops.pso2.export_aqm(filepath=str(target)) == {"FINISHED"}
    assert target.read_bytes() == before
    print("PASS", archive, original.node_count, "->", motion.node_count, "tracks")


check_bind_angles()
for path in sys.argv[sys.argv.index("--") + 1:]:
    with TemporaryDirectory() as work:
        check(Path(path), Path(work))
