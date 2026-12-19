"""Explicit regeneration of measured-profile PSO2 shadow maps.

The receiver sampler follows the original shader. Map generation below is
an offline software rasterization preview, not bit-exact D3D rasterization.
No hidden fitting constants or frozen final-pose shadows are applied.
"""
import json
import math
import time
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.io_utils import ImportHelper
from mathutils import Vector

from . import classes, shadow_math
from .shaders.shadow_sampling import IMAGE_PREFIX

PROFILE = "pso2_shadow_profile"
MATRICES = "pso2_shadow_receiver_matrices"


def _matrix_profile(scene, profile):
    # Keep the measured cascade footprint. This is not a reconstruction of
    # the game's camera-dependent cascade fitting algorithm.
    source = Vector(profile["source_sun"])
    sun = bpy.data.objects.get("PSO2 Sun")
    if sun is None:
        raise ValueError("A PSO2 Sun and a measured shadow profile are required")
    current = sun.matrix_world.to_3x3() @ Vector((0,0,1))
    current.normalize()
    source.normalize()
    if abs(current.z-source.z)>1e-5:
        raise ValueError("Measured cascade footprint requires the captured sun elevation")
    yaw = math.atan2(source.y,source.x)-math.atan2(current.y,current.x)
    rotation = np.array(((math.cos(yaw),-math.sin(yaw),0),
                         (math.sin(yaw),math.cos(yaw),0),(0,0,1)),dtype=float)
    convert = np.array(((1,0,0),(0,0,1),(0,-1,0)), dtype=float)
    transform = np.eye(4)
    transform[:3,:3] = convert @ rotation
    return [np.asarray(x, dtype=float).reshape(4,4) @ transform for x in profile["matrices"]]


def _casters(scene, depsgraph):
    cache = {}
    for obj in scene.objects:
        if obj.type != "MESH" or obj.hide_render or not obj.visible_get():
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            if not mesh.loop_triangles:
                continue
            vertices = np.empty(len(mesh.vertices)*3, dtype=np.float32)
            mesh.vertices.foreach_get("co",vertices)
            matrix = np.array(evaluated.matrix_world, dtype=float)
            vertices = vertices.reshape(-1,3) @ matrix[:3,:3].T + matrix[:3,3]
            loop_vertices = np.empty(len(mesh.loops),dtype=np.int32)
            mesh.loops.foreach_get("vertex_index",loop_vertices)
            positions = vertices[loop_vertices]
            normals = np.empty(len(mesh.corner_normals)*3,dtype=np.float32)
            mesh.corner_normals.foreach_get("vector",normals)
            normals = normals.reshape(-1,3) @ matrix[:3,:3].T
            normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-12)
            uv = np.zeros((len(mesh.loops),2),dtype=np.float32)
            if mesh.uv_layers.active:
                mesh.uv_layers.active.data.foreach_get("uv",uv.ravel())
            triangles = np.array([t.loops[:] for t in mesh.loop_triangles])
            materials = np.array([t.material_index for t in mesh.loop_triangles])
            for index,slot in enumerate(obj.material_slots):
                mat = slot.material
                if mat is None or not mat.use_nodes:
                    continue
                blend = mat.get("pso2_source_blend_type", "")
                if blend in ("add","modulate"):
                    continue
                selected = triangles[materials==index]
                if not len(selected):
                    continue
                alpha = None
                if blend in ("hollow","blendalpha"):
                    diffuse = mat.node_tree.nodes.get("Diffuse")
                    if diffuse is None or diffuse.image is None:
                        raise ValueError(f"Missing source alpha: {mat.name}")
                    im = diffuse.image
                    if im.name not in cache:
                        a = np.empty(len(im.pixels),dtype=np.float32)
                        im.pixels.foreach_get(a)
                        cache[im.name] = a.reshape(im.size[1],im.size[0],4)[...,3].copy()
                    alpha = cache[im.name]
                yield positions, normals, uv, selected, alpha, mat.use_backface_culling
        finally:
            evaluated.to_mesh_clear()


def attach(scene):
    """Connect measured-map sampling to 1100 forward light inputs only."""
    if MATRICES not in scene:
        return 0
    profile = json.loads(scene[PROFILE])
    matrices = json.loads(scene[MATRICES])
    if not all(bpy.data.images.get(IMAGE_PREFIX+str(i)) for i in range(3)):
        raise ValueError("Shadow map data missing; rebuild rather than assuming light")
    count = 0
    seen = set()
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        for group in mat.node_tree.nodes:
            tree = getattr(group,"node_tree",None)
            if tree is None or tree.name in seen:
                continue
            seen.add(tree.name)
            targets = [n for n in tree.nodes if n.bl_idname=="ShaderNodePso2ForwardLight"]
            if not targets:
                continue
            node = next((n for n in tree.nodes if n.bl_idname=="ShaderNodePso2ShadowMap"),None)
            if node is None:
                node = tree.nodes.new("ShaderNodePso2ShadowMap")
                geometry = tree.nodes.new("ShaderNodeNewGeometry")
                tree.links.new(geometry.outputs["Position"],node.inputs["Position"])
            camera = next((n for n in tree.nodes if n.get("pso2_shadow_camera_depth")),None)
            if camera is None:
                camera = tree.nodes.new("ShaderNodeCameraData")
                camera["pso2_shadow_camera_depth"] = True
            tree.links.new(camera.outputs["View Z Depth"],node.inputs["View Depth"])
            for n in list(tree.nodes):
                if n.get("pso2_shadow_view_direction") or n.get("pso2_shadow_view_offset"):
                    tree.nodes.remove(n)
            for i,value in enumerate(profile["splits"]):
                node.inputs[f"Split {i}"].default_value = value
            for i,matrix in enumerate(matrices):
                for row in range(3):
                    node.inputs[f"C{i} Row{row}"].default_value = matrix[row][:3]
                    node.inputs[f"C{i} Offset{row}"].default_value = matrix[row][3]
            node.inputs["Cloud"].default_value = profile["cloud"]
            node.inputs["Exposure"].default_value = scene.pso2_exposure
            node.inputs["Enabled"].default_value = 1.
            gi = next((n for n in tree.nodes if n.type=="GROUP_INPUT"),None)
            if gi and gi.outputs.get("Receive Shadow"):
                tree.links.new(gi.outputs["Receive Shadow"],node.inputs["Receive"])
            for target in targets:
                tree.links.new(node.outputs["Shadow"],target.inputs["Shadow"])
                target.inputs["Indirect Specular"].default_value = profile["indirect_specular"]
                count += 1
    return count


def rebuild(context):
    scene = context.scene
    if PROFILE not in scene:
        raise ValueError("Load a measured shadow profile first; no guessed profile is supplied")
    profile = json.loads(scene[PROFILE])
    if profile["size"] != 2048 or profile["compare"] != "Less" or profile["address"] != "ClampEdge":
        raise ValueError("This shader variant requires 2048 maps, Less comparison and ClampEdge")
    if scene.camera is None:
        raise ValueError("Scene camera required")
    matrices = _matrix_profile(scene,profile)
    maps = [np.zeros((2048,2048),dtype=np.float32) for _ in range(3)]
    direction = np.array(scene.camera.matrix_world.to_3x3() @ Vector((0,0,-1)))
    started = time.monotonic()
    parts = 0
    for positions,normals,uv,triangles,alpha,cull in _casters(scene,context.evaluated_depsgraph_get()):
        # shadow_u0t0a_charaofsp: measured normal/camera and instance offsets.
        shifted = positions + .003*normals*(normals@direction)[:,None]
        shifted += direction*profile["instance_offset"]
        world = np.c_[shifted,np.ones(len(shifted))]
        for cascade in range(2):
            state = profile["raster"][cascade]["alpha" if alpha is not None else "opaque"]
            shadow_math.rasterize(maps[cascade],world@matrices[cascade].T,uv,triangles,
                                  alpha,profile["caster_cutoff"],cull,
                                  state["depth_bias"],state["slope_bias"],profile["depth_bits"][cascade])
        parts += 1
    for i,array in enumerate(maps):
        name = IMAGE_PREFIX+str(i)
        image = bpy.data.images.get(name) or bpy.data.images.new(name,2048,2048,float_buffer=True)
        if hasattr(image, "use_half_precision"):
            image.use_half_precision = False
        image.colorspace_settings.name="Non-Color"
        rgba = np.ones((2048,2048,4),dtype=np.float32)
        rgba[...,:3] = array[::-1,:,None]
        image.pixels.foreach_set(rgba.ravel())
        image.pack()
        image["pso2_shadow_provenance"]="regenerated from current evaluated geometry; software rasterizer"
    scene[MATRICES] = json.dumps([m.tolist() for m in matrices])
    scene["pso2_shadow_generation"] = json.dumps({"frame":scene.frame_current,"parts":parts,
        "seconds":time.monotonic()-started,"far_regenerated":False,
        "hardware_raster_parity":False})
    return attach(scene)


@classes.register
class PSO2_OT_LoadShadowProfile(bpy.types.Operator, ImportHelper):
    """Load an explicitly measured profile and regenerate current geometry shadows"""
    bl_idname="pso2.load_shadow_profile"
    bl_label="Load Measured PSO2 Shadow Profile"
    filename_ext=".json"
    filter_glob:bpy.props.StringProperty(default="*.json",options={"HIDDEN"})

    def execute(self,context):
        previous=context.scene.get(PROFILE)
        try:
            profile=json.loads(Path(self.filepath).read_text("utf-8"))
            context.scene[PROFILE]=json.dumps(profile)
            count=rebuild(context)
        except (OSError,ValueError,KeyError) as error:
            if previous is None:
                context.scene.pop(PROFILE,None)
            else:
                context.scene[PROFILE]=previous
            self.report({"ERROR"},str(error))
            return {"CANCELLED"}
        self.report({"INFO"},f"Updated {count} forward shadow inputs")
        return {"FINISHED"}


@classes.register
class PSO2_OT_RebuildGameShadows(bpy.types.Operator):
    """Regenerate shadows after changing geometry, camera, light or frame"""
    bl_idname="pso2.rebuild_game_shadows"
    bl_label="Rebuild PSO2 Shadow Maps"

    def execute(self,context):
        try:
            count=rebuild(context)
        except (ValueError,KeyError) as error:
            self.report({"ERROR"},str(error))
            return {"CANCELLED"}
        self.report({"INFO"},f"Updated {count} forward shadow inputs")
        return {"FINISHED"}
