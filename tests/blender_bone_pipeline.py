"""Real-input pipeline integration; invoke on a read-only source blend copy.

Arguments: editing-recipe idle-recipe output-folder reference-aqn
"""

import importlib
import json
from pathlib import Path
import sys
import traceback

import bpy
import numpy as np
from mathutils import Vector

P = "bl_ext.user_default.pso2_tools."
module = importlib.import_module(P + "bone_pipeline")
fnp = importlib.import_module(P + "import_fnp")
pr = importlib.import_module(P + "proportions")
cf = importlib.import_module(P + "charfile")
ia = importlib.import_module(P + "import_aqm")
aq = importlib.import_module(P + "aqm")
ss = importlib.import_module(P + "shape_sliders")
editing_path, idle_path, output, reference = sys.argv[sys.argv.index("--") + 1 :]
output = Path(output)
report = {}
try:
    source = bpy.data.objects["pl_rbd_218620_bw#1CF#0"]
    original = {
        b.name: (
            [list(r) for r in b.bone.matrix_local],
            [list(r) for r in b.matrix_basis],
            b.bone.use_connect,
        )
        for b in source.pose.bones
    }
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    source.hide_set(False)
    source.select_set(True)
    bpy.context.view_layer.objects.active = source
    assert bpy.ops.pso2.build_bone_pipeline(filepath=editing_path) == {"FINISHED"}
    rig = bpy.context.object
    trace = json.loads(bpy.data.texts[rig[module.TRACE_PROP]].as_string())
    assert tuple(trace["stages"]) == module.STAGES
    assert trace["native_physics_reconstructed"] is False
    root = "hemroot"
    neutral_head = np.array(trace["stages"]["NEUTRAL"]["bones"][root]["head"])
    native_reference = importlib.import_module(P + "game_skinning").read_reference_aqn(
        Path(reference)
    )
    assert np.linalg.norm(neutral_head - native_reference[root]["head"]) * 1000 < 0.01
    edited_head = np.array(trace["stages"]["BIND"]["bones"][root]["head"])
    report["neutral_head_restored_mm"] = float(
        (neutral_head[1] - edited_head[1]) * 1000
    )
    for stage in ("SA", "BIND", "NEUTRAL", "BODY", "SA"):
        assert bpy.ops.pso2.show_bone_pipeline_stage(stage=stage) == {"FINISHED"}
        actual = np.array(rig.pose.bones["hemroot#2#0"].matrix)
        expected = np.array(trace["stages"][stage]["bones"][root]["pose"])
        assert np.max(np.abs(actual - expected)) < 1e-5
    assert bpy.ops.pso2.inspect_bone_pipeline(bone="hemroot") == {"FINISHED"}
    report["stage_switches"] = True
    recipe = module.load_recipe(editing_path)
    body = pr.compute(
        cf.CharacterFile.load(Path(recipe["character"])), apply_outfit_adjust=False
    )
    fnp.apply_proportions(rig, body["bones"])
    basis = rig.pose.bones["hemroot#2#0"].matrix_basis.copy()
    fnp.apply_proportions(rig, body["bones"])
    assert (
        max(
            abs(a - b)
            for row_a, row_b in zip(
                basis, rig.pose.bones["hemroot#2#0"].matrix_basis, strict=True
            )
            for a, b in zip(row_a, row_b, strict=True)
        )
        < 1e-7
    )
    report["fnp_reapply_does_not_accumulate_neutral"] = True
    assert trace["capture_comparison"]["captured_final_verified"] is True
    report["editing_comparison"] = trace["capture_comparison"]["meshes"]
    report["editing_matches_gpu"] = trace["capture_comparison"][
        "calculated_pose_matches_capture"
    ]
    assert (
        report["editing_matches_gpu"] is False
    )  # An observed residual is not a restored physics solver.
    # Each native pose and edited inverse-bind must recover the same skin matrix.
    for name in ["hip", "spine1_efce", "hemroot"]:
        state = trace["stages"]["SA"]["bones"][name]
        result = np.array(state["native_pose_model"]) @ np.array(
            trace["native_bind"][name]["inverse_bind"]
        )
        np.testing.assert_allclose(result, state["skin"], atol=2e-6)
    report["native_pose_times_edited_inverse_bind"] = True
    assert bpy.ops.pso2.show_bone_pipeline_stage(stage="SA") == {"FINISHED"}
    # Use a second clone from the original, not a pipeline on top of a pipeline.
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    source.select_set(True)
    bpy.context.view_layer.objects.active = source
    assert bpy.ops.pso2.build_bone_pipeline(filepath=idle_path) == {"FINISHED"}
    idle_rig = bpy.context.object
    idle_trace = json.loads(bpy.data.texts[idle_rig[module.TRACE_PROP]].as_string())
    report["character_idle_id"] = idle_trace["character_idle_id"]
    report["idle_matches_gpu"] = idle_trace["capture_comparison"][
        "calculated_pose_matches_capture"
    ]
    assert report["idle_matches_gpu"] is False
    # Absolute idle position replaces the neutral base; body deltas are added once.
    motion = aq.read_aqm(Path(module.load_recipe(idle_path)["idle"]))
    node = next(n for n in motion.nodes if n.name == "hemroot")
    position = Vector(node.get_key_set(aq.KEY_TYPE_POSITION).vec4_keys[0][:3])
    bone = idle_rig.pose.bones["hemroot#2#0"]
    rest = bone.parent.bone.matrix_local.inverted() @ bone.bone.matrix_local
    C = ia.bone_correction(idle_rig).to_3x3()
    expected = rest.to_quaternion().inverted() @ (
        C.inverted() @ position - rest.translation
    )
    body_delta = ss.get_body_deltas(idle_rig).get(bone.name)
    if body_delta:
        expected += body_delta["location"]
    assert (bone.location - expected).length < 1e-5
    report["absolute_idle_replaces_neutral_once"] = True
    for b in source.pose.bones:
        assert original[b.name] == (
            [list(r) for r in b.bone.matrix_local],
            [list(r) for r in b.matrix_basis],
            b.bone.use_connect,
        )
    report["source_unchanged"] = True
    (output / "editing_trace.json").write_text(json.dumps(trace, indent=2))
    (output / "idle_trace.json").write_text(json.dumps(idle_trace, indent=2))
    for collection in idle_rig.users_collection:
        collection.hide_viewport = True
        collection.hide_render = True
    for obj in source.children:
        if obj.type == "MESH":
            obj.hide_set(True)
    for o in list(bpy.context.selected_objects):
        o.select_set(False)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.wm.save_as_mainfile(filepath=str(output / "bone_pipeline_review.blend"))
    report["saved"] = True
except Exception:
    report["error"] = traceback.format_exc()
(output / "pipeline_test.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
