"""Reopen the review copy; verify persisted stages and opt-in isolation.

Arguments: report-json
"""

import hashlib
import importlib
import json
from pathlib import Path
import sys
import traceback

import bpy
import numpy as np

P = "bl_ext.user_default.pso2_tools."
module = importlib.import_module(P + "bone_pipeline")
fnp = importlib.import_module(P + "import_fnp")
report = {}
try:
    assert module.PSO2_OT_BuildBonePipeline.is_registered
    rigs = [
        o for o in bpy.data.objects if o.type == "ARMATURE" and module.TRACE_PROP in o
    ]
    assert len(rigs) == 2
    for rig in rigs:
        trace = json.loads(bpy.data.texts[rig[module.TRACE_PROP]].as_string())
        for key, expected in trace["input_sha256"].items():
            assert (
                hashlib.sha256(Path(trace["recipe"][key]).read_bytes()).hexdigest()
                == expected
            )
        for collection in rig.users_collection:
            collection.hide_viewport = False
        for o in list(bpy.context.selected_objects):
            o.select_set(False)
        rig.hide_set(False)
        rig.select_set(True)
        bpy.context.view_layer.objects.active = rig
        for stage in module.STAGES:
            assert bpy.ops.pso2.show_bone_pipeline_stage(stage=stage) == {"FINISHED"}
            for name in ("hip", "spine1_efce", "hemroot"):
                bone = next(
                    b for b in rig.pose.bones if b.name.split("#", 1)[0] == name
                )
                np.testing.assert_allclose(
                    bone.matrix,
                    trace["stages"][stage]["bones"][name]["pose"],
                    atol=2e-6,
                )
        previous_texts = set(bpy.data.texts.keys())
        assert bpy.ops.pso2.inspect_bone_pipeline(bone="hemroot") == {"FINISHED"}
        text = bpy.data.texts[(set(bpy.data.texts.keys()) - previous_texts).pop()]
        layers = json.loads(text.as_string())
        assert layers["capture_comparison"]["observed_skin"] is not None
        assert layers["capture_comparison"]["native_physics_reconstructed"] is False
        assert trace["capture_comparison"]["captured_final_verified"] is True
    report["embedded_traces_and_stage_switches"] = True
    report["input_hashes_match"] = True
    # A legacy rig must not silently receive the experimental rotation/neutral mode.
    source = bpy.data.objects["pl_rbd_218620_bw#1CF#0"]
    legacy = source.copy()
    legacy.data = source.data.copy()
    bpy.context.scene.collection.objects.link(legacy)
    legacy.animation_data_clear()
    for key in (module.NEUTRAL_PROP, "pso2_game_parent_rotation"):
        if key in legacy:
            del legacy[key]
    recipe = trace["recipe"]
    character = module.charfile.CharacterFile.load(Path(recipe["character"]))
    body = module.proportions.compute(character, apply_outfit_adjust=False)
    fnp.apply_proportions(legacy, body["bones"])
    for bone in legacy.pose.bones:
        assert abs(bone.rotation_quaternion.w - 1) < 1e-7
        assert sum(abs(c) for c in tuple(bone.rotation_quaternion)[1:]) < 1e-7
    assert module.NEUTRAL_PROP not in legacy
    report["legacy_mode_unchanged"] = True
    bpy.data.objects.remove(legacy, do_unlink=True)
    report["success"] = True
except Exception:
    report["error"] = traceback.format_exc()
Path(sys.argv[sys.argv.index("--") + 1]).write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
