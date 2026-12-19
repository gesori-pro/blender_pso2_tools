"""Recognise fingerless gloves and open stockings on layered NGS basewear.

Some edited outfits keep the opaque 1100 material of the original outfit but
use diffuse alpha to mark openings over a separate 1102 skin mesh. Leave the
source blend type, shared images, material slots and body shader intact.
"""

import numpy as np
from mathutils.kdtree import KDTree

from . import transparency

ATTRIBUTE = "pso2_limb_cutout"
_LIMBS = (
    "l_finger_",
    "r_finger_",
    "l_hand",
    "r_hand",
    "l_foot",
    "r_foot",
    "l_toe",
    "r_toe",
)
_SKIN_DISTANCE = 0.010  # Rig-local metres, before posing.


def _limb_groups(obj):
    return {g.index for g in obj.vertex_groups if g.name.startswith(_LIMBS)}


def _skin_tree(skins):
    tree = KDTree(sum(len(obj.data.vertices) for obj in skins))
    for obj in skins:
        transform = obj.matrix_local
        for vertex in obj.data.vertices:
            tree.insert(transform @ vertex.co, vertex.index)
    tree.balance()
    return tree


def _openings(obj, groups, alpha, skin):
    """Mark only the fabric close to weighted hands and feet in bind pose."""
    mesh = obj.data
    layer = next((uv for uv in mesh.uv_layers if uv.active_render), None)
    if not layer or not mesh.loops:
        return None
    uv = np.empty((len(mesh.loops), 2), dtype=np.float32)
    layer.uv.foreach_get("vector", uv.ravel())
    if not np.isfinite(uv).all():
        return None
    height, width = alpha.shape
    u, v = np.floor(uv * [width, height]).astype(np.int64).T
    values = alpha[v % height, u % width]
    # Require both solid fabric and a substantial, near-zero mask. Small
    # variations in compressed opaque fabric are not transparency.
    if np.mean(values > 0.90) < 0.05 or np.mean(values < 0.10) < 0.05:
        return None

    transform = obj.matrix_local
    eligible = np.zeros(len(mesh.vertices), dtype=np.float32)
    for vertex in mesh.vertices:
        if any(g.group in groups and g.weight > 0 for g in vertex.groups):
            distance = skin.find(transform @ vertex.co)[2]
            if distance is not None and distance <= _SKIN_DISTANCE:
                eligible[vertex.index] = 1
    indices = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", indices)
    # The opening must cover at least half of the supported limb samples.
    # Black spots on the fabric do not count, only the alpha channel does.
    limb = values[eligible[indices] > 0]
    if not limb.size or np.mean(limb < 0.10) < 0.5:
        return None
    return eligible


def _connect(tree, diffuse):
    """Keep opacity/fade drivers downstream. Unmarked meshes read zero."""
    if "PSO2 Limb Cutout" in tree.nodes:
        return True
    opaque = tree.nodes.get("PSO2 Opaque Alpha")
    if not opaque or not opaque.get(transparency.GAME_TAG):
        return False
    links = [
        link for link in opaque.outputs[0].links if link.to_node.get(transparency.TAG)
    ]
    if not links:
        return False
    targets = [link.to_socket for link in links]
    x, y = diffuse.location
    area = tree.nodes.new("ShaderNodeAttribute")
    area.attribute_type = "GEOMETRY"
    area.attribute_name = ATTRIBUTE
    area.name = area.label = "PSO2 Skin Under Fabric"
    area.location = (x + 300, y + 360)
    fabric = tree.nodes.new("ShaderNodeMath")
    fabric.name = fabric.label = "PSO2 Fabric Coverage"
    fabric.operation = "GREATER_THAN"
    fabric.inputs[1].default_value = 0.5
    fabric.location = (x + 300, y + 120)
    mask = tree.nodes.new("ShaderNodeMix")
    mask.name = mask.label = "PSO2 Limb Cutout"
    mask.data_type = "FLOAT"
    mask.location = (x + 520, y + 360)
    tree.links.new(diffuse.outputs["Alpha"], fabric.inputs[0])
    tree.links.new(area.outputs["Fac"], mask.inputs["Factor"])
    tree.links.new(opaque.outputs[0], mask.inputs["A"])
    tree.links.new(fabric.outputs[0], mask.inputs["B"])
    for target in targets:
        tree.links.new(mask.outputs["Result"], target)
    return True


def apply(rig, model):
    """Limit the override to limb surfaces backed by skin on this same rig."""
    skins, candidates = [], {}
    for obj in rig.children:
        if (
            obj.type != "MESH"
            or len(obj.material_slots) != 1
            or not obj.active_material
        ):
            continue
        mat = obj.active_material
        source = model.materials.get(mat.name)
        if not source or not mat.node_tree:
            continue
        diffuse = mat.node_tree.nodes.get("Diffuse")
        if not diffuse or diffuse.type != "TEX_IMAGE" or not diffuse.image:
            continue
        if (
            source.shaders == ["1102p", "1102"]
            and source.special_type == "rbd_sk"
            and "pl_body_skin_diffuse.dds" in source.textures
            and not obj.hide_render
            and obj.data.vertices
            and obj.data.polygons
            and _limb_groups(obj)
        ):
            skins.append(obj)
        elif (
            source.shaders == ["1100p", "1100"]
            and source.special_type == "rbd"
            and source.blend_type == "opaque"
            and "pl_body_base_diffuse.dds" in source.textures
            and not diffuse.inputs["Vector"].is_linked
            and obj.data.users == 1
            and ATTRIBUTE not in obj.data.attributes
            and (groups := _limb_groups(obj))
        ):
            candidates.setdefault(diffuse.image, {}).setdefault(mat, []).append(
                (obj, groups)
            )
    if not skins or not candidates:
        return
    skin = _skin_tree(skins)
    for image, materials in candidates.items():
        width, height = image.size
        if (
            not width
            or not height
            or image.channels != 4
            or image.alpha_mode != "STRAIGHT"
        ):
            continue
        # Blender decodes the image on each Python pixel access. Read it once
        # per shared atlas and release the RGBA buffer before the next one.
        try:
            pixels = np.empty(width * height * 4, dtype=np.float32)
            image.pixels.foreach_get(pixels)
        except (MemoryError, RuntimeError):
            continue
        alpha = pixels.reshape(height, width, 4)[:, :, 3]
        for mat, meshes in materials.items():
            tree = mat.node_tree
            for obj, groups in meshes:
                weights = _openings(obj, groups, alpha, skin)
                if weights is not None and _connect(tree, tree.nodes["Diffuse"]):
                    attr = obj.data.attributes.new(ATTRIBUTE, "FLOAT", "POINT")
                    attr.data.foreach_set("value", weights)
        del pixels, alpha
