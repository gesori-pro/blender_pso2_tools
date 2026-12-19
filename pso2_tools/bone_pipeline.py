"""Separate an edited bind from absolute motion positions and body layers.

The calculated pre-physics pose and the observed GPU final pose are kept
separate. Their residual is not labelled a recovered FLTD solver.
"""
from .translations import report as _report


import hashlib
import json
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.io_utils import ImportHelper
from mathutils import Matrix, Vector

from . import aqm, charfile, classes, game_skinning, import_aqm, import_fnp
from . import proportions, scene_props, shape_sliders, skinning_math
from . import import_shape_adjust

NEUTRAL_PROP = "pso2_game_neutral_aqm"
TRACE_PROP = "pso2_bone_pipeline_trace"
STAGES = ("BIND", "NEUTRAL", "BODY", "SA", "IDLE")


def _names(rig):
    return {b.name.split("#", 1)[0]: b.name for b in rig.pose.bones}


def neutral_position_offsets(rig, motion):
    """Absolute AQM parent-local positions relative to the EDITED bind.

    Use the same signed axis correction as motion import. Node names are
    authoritative: costume nodes inserted in the AQN shift numeric IDs.
    """
    names = _names(rig)
    correction = import_aqm.bone_correction(rig).to_3x3()
    result = {}
    for node in motion.nodes:
        name = names.get(node.name)
        channel = node.get_key_set(aqm.KEY_TYPE_POSITION)
        if name is None or channel is None or not channel.vec4_keys:
            continue
        frames = channel.frames()
        index = frames.index(0) if 0 in frames else 0
        position = Vector(channel.vec4_keys[index][:3])
        bone = rig.data.bones[name]
        rest = (
            bone.parent.matrix_local.inverted() @ bone.matrix_local
            if bone.parent
            else bone.matrix_local
        )
        parent_correction = correction if bone.parent else Matrix.Identity(3)
        offset = rest.to_quaternion().inverted() @ (
            parent_correction.inverted() @ position - rest.translation
        )
        result[name] = offset
    return result


def apply_neutral_positions(rig, motion):
    """Add the absolute-neutral/bind difference after a freshly reset body.

    This function is not an accumulating updater: apply_proportions resets
    the pose first, and motion position keys subsequently REPLACE the base.
    """
    offsets = neutral_position_offsets(rig, motion)
    for name, offset in offsets.items():
        rig.pose.bones[name].location += offset
    return offsets


def _native_bind(path):
    from . import dotnet

    dotnet.load()
    import System
    from AquaModelLibrary.Data.PSO2.Aqua import AquaNode

    nodes = AquaNode(System.Array[System.Byte](Path(path).read_bytes())).nodeList
    result = {}
    for node in nodes:
        inverse = Matrix(
            [
                [float(getattr(row, c)) for c in "XYZW"]
                for row in (node.m1, node.m2, node.m3, node.m4)
            ]
        ).transposed()
        result[str(node.boneName.GetString())] = {
            "inverse_bind": [list(row) for row in inverse],
            "world_bind": [list(row) for row in inverse.inverted()],
        }
    return result


def _snapshot(rig, provider):
    bpy.context.view_layer.update()
    return {
        "provider": provider,
        "object_matrix": [list(row) for row in rig.matrix_world],
        "bones": {
            b.name.split("#", 1)[0]: {
                "basis": [list(row) for row in b.matrix_basis],
                "pose": [list(row) for row in b.matrix],
                "skin": [
                    list(row) for row in b.matrix @ b.bone.matrix_local.inverted()
                ],
                "head": list(b.head),
            }
            for b in rig.pose.bones
        },
    }


def _shape_layer(rig, motion):
    deltas = import_shape_adjust.extract_frame1_deltas(motion)
    names = _names(rig)
    record = {}
    for entry in deltas.values():
        name = names.get(entry["name"])
        if name is None:
            continue
        bone = rig.pose.bones[name]
        scale, position, rotation = shape_sliders.delta_to_blender(
            bone,
            entry["scale"] or [1, 1, 1],
            entry["pos"] or [0, 0, 0],
            entry["rotQuat"] or [0, 0, 0, 1],
        )
        bone.scale = [a * b for a, b in zip(bone.scale, scale, strict=True)]
        bone.location += position
        bone.rotation_mode = "QUATERNION"
        bone.rotation_quaternion = bone.rotation_quaternion @ rotation
        record[name] = shape_sliders.pack_pieces(scale, position, rotation)
    rig[shape_sliders.BODY_SA_PROP] = record
    return len(record)


def _named_motion(rig, motion):
    """Let the existing importer compose body/SA, with verified name mapping.

    Remapping is confined to the clone, and IDs are restored after import.
    Otherwise a standard-motion index may refer to an inserted cloth node.
    """
    names = _names(rig)
    previous = {b.name: b.get(scene_props.BONE_ID) for b in rig.data.bones}
    try:
        for bone in rig.data.bones:
            if scene_props.BONE_ID in bone:
                del bone[scene_props.BONE_ID]
        for index, node in enumerate(motion.nodes):
            if node.name in names:
                rig.data.bones[names[node.name]][scene_props.BONE_ID] = index
        return import_aqm.apply_motion(rig, motion, name="PSO2 pipeline idle")
    finally:
        for bone in rig.data.bones:
            old = previous[bone.name]
            if old is None:
                if scene_props.BONE_ID in bone:
                    del bone[scene_props.BONE_ID]
            else:
                bone[scene_props.BONE_ID] = old


def _fltd_metadata(path):
    """Expose parsed inputs without guessing meanings for unknown fields."""
    from . import dotnet

    dotnet.load()
    import System
    from AquaModelLibrary.Data.PSO2.Aqua import FLTDPhysics

    physics = FLTDPhysics(System.Array[System.Byte](Path(path).read_bytes()))
    return {
        "version": int(physics.header.version),
        "parsed_groups": [
            {
                "name": group.name,
                "references": [
                    {"node": sub.nodeName, "other": sub.nodeName2}
                    for sub in group.subNodes
                ],
            }
            for group in physics.mainNodes
        ],
        "solver": "unresolved; parsed FLTD references are not a dynamics implementation",
    }


def compare_final(trace, capture):
    """Report pre-physics disagreement as well as observed-final validation."""
    final = trace["stages"]["IDLE"]["bones"]
    if "hip" not in final or "hip" not in capture["bone_matrices"]:
        raise ValueError("Hip is required for explicit translation alignment")
    offset = (
        np.array(capture["bone_matrices"]["hip"]) - np.array(final["hip"]["skin"])
    )[:3, 3]
    calculated = {}
    residual = {}
    envelope = trace["source_model"]
    # Keep all uploaded matrices for bone inspection, including unweighted
    # parents such as hemroot. Only the mesh palette participates in skinning.
    for name in capture["bone_matrices"]:
        if name in final:
            matrix = np.array(final[name]["skin"], dtype=np.float32)
        elif name == envelope:
            matrix = np.eye(4, dtype=np.float32)
        else:
            raise ValueError(f"Capture bone missing from calculated rig: {name}")
        matrix[:3, 3] += offset
        calculated[name] = matrix.tolist()
        observed = np.array(capture["bone_matrices"][name])
        if observed.shape != (4, 4) or not np.isfinite(observed).all():
            raise ValueError(f"Invalid captured matrix: {name}")
        residual[name] = (observed @ np.linalg.inv(matrix)).tolist()
    meshes = []
    for mesh in capture["meshes"]:
        args = (
            mesh["positions"],
            mesh["weights_u16"],
            mesh["bone_indices"],
            capture["palette"],
        )
        pre = skinning_math.skin_positions(*args, calculated)
        observed = skinning_math.skin_positions(*args, capture["bone_matrices"])
        item = {"event": mesh.get("event"), "vertices": len(pre)}
        if "gpu_positions" in mesh:
            gpu = np.array(mesh["gpu_positions"])
            pre_error = np.linalg.norm(pre - gpu, axis=1) * 1000
            observed_error = np.linalg.norm(observed - gpu, axis=1) * 1000
            item.update(
                {
                    "calculated_prephysics_vs_gpu_max_mm": float(pre_error.max()),
                    "calculated_prephysics_vs_gpu_rms_mm": float(
                        np.sqrt(np.mean(pre_error**2))
                    ),
                    "captured_final_vs_gpu_max_mm": float(observed_error.max()),
                }
            )
        meshes.append(item)
    return {
        "hip_alignment_m": offset.tolist(),
        "calculated_skin_matrices_aligned": calculated,
        "observed_skin_matrices": capture["bone_matrices"],
        "meshes": meshes,
        "residual_kind": "unresolved_after_idle; may include motion mismatch, physics and composition errors",
        "residual_left_matrices": residual,
        "native_physics_reconstructed": False,
        "calculated_pose_matches_capture": bool(meshes)
        and all(
            m.get("calculated_prephysics_vs_gpu_max_mm", float("inf")) < 0.005
            for m in meshes
        ),
        "captured_final_verified": bool(meshes)
        and all(
            m.get("captured_final_vs_gpu_max_mm", float("inf")) < 0.005 for m in meshes
        ),
    }


def load_recipe(path):
    path = Path(path)
    recipe = json.loads(path.read_text(encoding="utf8"))
    if recipe.get("format") != "pso2_bone_pipeline" or recipe.get("version") != 1:
        raise ValueError("Unsupported PSO2 bone pipeline recipe")
    for key in ("character", "neutral", "shape", "idle", "capture", "fltd", "bind"):
        value = recipe.get(key)
        if not value:
            if key in ("character", "neutral", "shape"):
                raise ValueError(f"Missing input: {key}")
            continue
        value = Path(value)
        if not value.is_absolute():
            value = path.parent / value
        if not value.is_file():
            raise ValueError(f"Missing {key} file: {value}")
        recipe[key] = str(value.resolve())
    return recipe


def _clone(context, source):
    if source.get(game_skinning.PREVIEW_PROP):
        raise ValueError("Select the original rig")
    if source.constraints or any(b.constraints for b in source.pose.bones):
        raise ValueError("Pipeline requires a source without constraints")
    meshes = [
        o
        for o in context.scene.objects
        if o.type == "MESH"
        and any(m.type == "ARMATURE" and m.object == source for m in o.modifiers)
    ]
    if any(o.constraints for o in meshes):
        raise ValueError("Pipeline does not support constrained mesh objects")
    collection = bpy.data.collections.new("PSO2 Bone Pipeline")
    context.scene.collection.children.link(collection)
    rig = source.copy()
    rig.data = source.data.copy()
    rig.animation_data_clear()
    rig.name = source.name + " [Bone Pipeline]"
    rig.parent = None
    rig.matrix_world = source.matrix_world.copy()
    rig[game_skinning.PREVIEW_PROP] = "PIPELINE"
    collection.objects.link(rig)
    for obj in list(context.selected_objects):
        obj.select_set(False)
    rig.hide_viewport = False
    rig.hide_set(False)
    rig.select_set(True)
    context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for bone in rig.data.edit_bones:
            bone.use_connect = False
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    for obj in meshes:
        clone = obj.copy()
        clone.data = obj.data.copy()
        clone.animation_data_clear()
        clone.name = obj.name + " [Bone Pipeline]"
        clone.parent = rig
        clone.matrix_world = obj.matrix_world.copy()
        clone[game_skinning.PREVIEW_PROP] = "PIPELINE"
        for mod in clone.modifiers:
            if mod.type == "ARMATURE" and mod.object == source:
                mod.object = rig
                mod.use_deform_preserve_volume = False
        collection.objects.link(clone)
    return rig


def build_pipeline(context, source, recipe):
    # Parse input formats before creating scene data.
    character = charfile.CharacterFile.load(Path(recipe["character"]))
    neutral = aqm.read_aqm(Path(recipe["neutral"]))
    shape = aqm.read_aqm(Path(recipe["shape"]))
    idle = aqm.read_aqm(Path(recipe["idle"])) if recipe.get("idle") else None
    capture = (
        skinning_math.load_capture(recipe["capture"]) if recipe.get("capture") else None
    )
    physics = _fltd_metadata(recipe["fltd"]) if recipe.get("fltd") else None
    native_bind = _native_bind(recipe["bind"]) if recipe.get("bind") else {}
    if native_bind:
        for bone in source.data.bones:
            entry = native_bind.get(bone.name.split("#", 1)[0])
            if (
                entry
                and (
                    Vector(Matrix(entry["world_bind"]).translation) - bone.head_local
                ).length
                > 1e-5
            ):
                raise ValueError(f"Edited AQN does not match source rest: {bone.name}")
    body = proportions.compute(character, apply_outfit_adjust=False)
    rig = _clone(context, source)
    rig[NEUTRAL_PROP] = recipe["neutral"]
    rig["pso2_game_parent_rotation"] = bool(
        recipe.get("parent_space_body_rotation", True)
    )
    import_fnp.reset_pose(rig)
    import_fnp.set_inherit_scale(rig)
    for prop in shape_sliders.SHAPE_PROPS:
        if prop in rig:
            del rig[prop]
    trace = {
        "source_model": source.name.split("#", 1)[0],
        "recipe": recipe,
        "input_sha256": {
            key: hashlib.sha256(Path(recipe[key]).read_bytes()).hexdigest()
            for key in (
                "character",
                "neutral",
                "shape",
                "idle",
                "capture",
                "fltd",
                "bind",
            )
            if recipe.get(key)
        },
        "coordinates": "column matrices, PSO2 model metres; skin = pose @ inverse(bind)",
        "character_idle_id": int(character["ngsMTON.idleMotion"]),
        "motion_selection": "explicit recipe; character ID alone does not prove the capture used this motion",
        "motion_composition_status": "existing importer with recorded body/SA deltas; order under a non-neutral motion remains unverified against runtime",
        "stages": {},
        "bind": {
            b.name.split("#", 1)[0]: [list(row) for row in b.matrix_local]
            for b in rig.data.bones
        },
    }
    stages = trace["stages"]
    stages["BIND"] = _snapshot(rig, "edited AQN bind; no pose layers")
    offsets = apply_neutral_positions(rig, neutral)
    stages["NEUTRAL"] = _snapshot(rig, recipe["neutral"] + " frame 0 absolute POSITION")
    trace["neutral_offsets_local"] = {
        name.split("#", 1)[0]: list(value) for name, value in offsets.items()
    }
    import_fnp.apply_proportions(rig, body["bones"])
    if recipe.get("ground_contact", False):
        trace["ground_contact"] = import_fnp.solve_ground_contact(rig)
    stages["BODY"] = _snapshot(
        rig, recipe["character"] + "; per-outfit table disabled to prevent duplicate SA"
    )
    trace["shape_bones"] = _shape_layer(rig, shape)
    stages["SA"] = _snapshot(rig, recipe["shape"] + " frame 1 relative adjustment")
    if idle:
        action = _named_motion(rig, idle)
        rig["pso2_pipeline_idle_action"] = action.name
        context.scene.frame_set(int(recipe.get("frame", 0)))
        stages["IDLE"] = _snapshot(
            rig, recipe["idle"] + "; absolute keys then recorded body/SA deltas"
        )
    else:
        stages["IDLE"] = _snapshot(rig, "no idle supplied; SA pose only")
    trace["native_bind"] = native_bind
    for step in stages.values():
        for name, values in step["bones"].items():
            if name in native_bind:
                values["native_pose_model"] = [
                    list(row)
                    for row in Matrix(values["skin"])
                    @ Matrix(native_bind[name]["world_bind"])
                ]
    if physics:
        trace["fltd"] = physics
    if capture:
        trace["capture_comparison"] = compare_final(trace, capture)
    trace["native_physics_reconstructed"] = False
    text = bpy.data.texts.new("PSO2 Bone Pipeline Trace")
    text.write(json.dumps(trace, indent=2, ensure_ascii=False))
    rig[TRACE_PROP] = text.name
    return rig, trace


@classes.register
class PSO2_OT_BuildBonePipeline(bpy.types.Operator, ImportHelper):
    bl_idname = "pso2.build_bone_pipeline"
    bl_label = 'Build Bone Pipeline'
    bl_options = {"REGISTER", "UNDO"}
    filename_ext = ".json"
    filter_glob: bpy.props.StringProperty(default="*.json", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return (
            context.mode == "OBJECT"
            and import_aqm._find_target_armature(context) is not None
        )

    def execute(self, context):
        try:
            recipe = load_recipe(self.filepath)
            source = import_aqm._find_target_armature(context)
            rig, _trace = build_pipeline(context, source, recipe)
        except (ValueError, OSError, KeyError, TypeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, _report('Created {value0}; trace: {value1}').format(value0=rig.name,value1=rig[TRACE_PROP]))
        return {"FINISHED"}


@classes.register
class PSO2_OT_PipelineStage(bpy.types.Operator):
    bl_idname = "pso2.show_bone_pipeline_stage"
    bl_label = "Show Bone Calculation Stage"
    bl_options = {"REGISTER", "UNDO"}
    stage: bpy.props.EnumProperty(items=[(s, s, s) for s in STAGES], translation_context="PSO2Tools")

    @classmethod
    def poll(cls, context):
        rig = import_aqm._find_target_armature(context)
        return rig is not None and TRACE_PROP in rig

    def execute(self, context):
        rig = import_aqm._find_target_armature(context)
        trace = json.loads(bpy.data.texts[rig[TRACE_PROP]].as_string())
        step = trace["stages"][self.stage]
        rig.animation_data_clear()
        rig.matrix_world = Matrix(step["object_matrix"])
        names = _names(rig)
        for name, bone in step["bones"].items():
            rig.pose.bones[names[name]].matrix_basis = Matrix(bone["basis"])
        context.view_layer.update()
        return {"FINISHED"}


@classes.register
class PSO2_OT_InspectBonePipeline(bpy.types.Operator):
    bl_idname = "pso2.inspect_bone_pipeline"
    bl_label = 'Inspect Bone Layers'
    bone: bpy.props.StringProperty(name="Bone", default="hemroot", translation_context="PSO2Tools")

    @classmethod
    def poll(cls, context):
        rig = import_aqm._find_target_armature(context)
        return rig is not None and TRACE_PROP in rig

    def invoke(self, context, event):
        if context.active_pose_bone:
            self.bone = context.active_pose_bone.name.split("#", 1)[0]
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        rig = import_aqm._find_target_armature(context)
        trace = json.loads(bpy.data.texts[rig[TRACE_PROP]].as_string())
        name = self.bone.split("#", 1)[0]
        if name not in trace["bind"]:
            self.report({"ERROR"}, _report('Bone not found: {value0}').format(value0=name))
            return {"CANCELLED"}
        report = {
            "bone": name,
            "bind": trace["bind"][name],
            "neutral_offset_local": trace["neutral_offsets_local"].get(name),
            "stages": {
                stage: {"provider": step["provider"], **step["bones"][name]}
                for stage, step in trace["stages"].items()
            },
            "physics": trace.get("capture_comparison", {}).get(
                "residual_kind", "no observed final pose supplied"
            ),
        }
        comparison = trace.get("capture_comparison")
        if comparison:
            report["capture_comparison"] = {
                "hip_alignment_m": comparison["hip_alignment_m"],
                "calculated_skin": comparison["calculated_skin_matrices_aligned"].get(
                    name
                ),
                "observed_skin": comparison["observed_skin_matrices"].get(name),
                "unresolved_left_residual": comparison["residual_left_matrices"].get(
                    name
                ),
                "native_physics_reconstructed": False,
            }
        output = bpy.data.texts.new("PSO2 Bone Layers " + name)
        output.write(json.dumps(report, indent=2, ensure_ascii=False))
        self.report({"INFO"}, "Text Editor: " + output.name)
        return {"FINISHED"}
