"""Import a whole character from one .fnp: every part, its colours and shape.

A character file names dozens of parts by id - costume, hair, eyes, ears and
so on - but nothing loads them together. This walks the file's part ids, pulls
each one out of the game data through the object database, and drops the whole
character into the scene in one step. Accessories are included by default and
placed after the character is posed. Turn off Accessories for a faster
import when working on the base model.

Parts come in two shapes. Most (hair, costume, ears, teeth) carry their own
model, so they import like any object. Eyes, eyebrows and eyelashes are
texture-only - their mesh already lives in the face model - so their textures
are wired onto the face's materials instead, and face paints are blended over
the face's skin at their opacity sliders. The character's own skin set loads
before any model so the face and body colour the neck from the same textures.

Colours are read into the scene *before* any model loads, because a material
bakes the scene colour it sees at import time; setting it afterwards leaves the
already-imported look untouched. Body proportions are applied last, once the
body has brought an armature into the scene to pose.
"""
from .translations import report as _report


import tempfile
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import bpy
from bpy_extras.io_utils import ImportHelper

from . import (
    accessories,
    aqm,
    char_colors,
    charfile,
    classes,
    face_controls,
    face_shape,
    game_normals,
    ice,
    import_aqm,
    import_fnp,
    import_model,
    live_skinning,
    objects,
    parts,
    proportions,
    scene_props,
    shape_sliders,
)
from .colors import ColorId
from .debug import debug_print
from .material import TextureSet
from .preferences import get_preferences
from .shaders import bodypaint, shader_1104, shader_1105
from .shaders.colorize import ShaderNodePso2SrgbDecode, ShaderNodePso2SrgbEncode
from .util import OperatorResult

# Character-file field suffix -> object-database getter, in load order. The
# body parts come first so the proportion pass has an armature to pose. The
# body slots are grouped so "Body / Outfit" can switch them off together.
_BODY_PARTS = (
    ("basewearPart", "get_basewear"),
    ("costumePart", "get_costumes"),
    ("outerwearPart", "get_outerwear"),
)
_HEAD_PARTS = (
    ("faceTypePart", "get_faces"),
    ("hairPart", "get_hair"),
    ("earsPart", "get_ears"),
    ("teethPart", "get_teeth"),
    ("hornPart", "get_horns"),
)

# Texture-only face parts: field suffix -> getter, the material name fragments
# to paint, and a fragment to skip. The eyelash shadow material carries the
# skin texture, not the eyelash one, so it is left alone.
_FACE_TEXTURE_PARTS = (
    ("eyePart", "get_eyes", ("eye_l", "eye_r", "tear_l", "tear_r"), None),
    ("leftEyePart", "get_eyes", ("eye_l", "tear_l"), None),
    ("eyebrowPart", "get_eyebrows", ("eyebrow",), None),
    ("eyelashPart", "get_eyelashes", ("eyelash",), "shadow"),
)

# Texture file suffix -> the image node that carries it, matching what the
# model importer wires for skin (Diffuse<-_d, Color Mask<-_m, ...).
_TEXTURE_NODES = {
    "d": "Diffuse",
    "m": "Color Mask",
    "s": "Multi Map",
    "n": "Normal Map",
    # the eye part's matcap, which the tears over the eyes read
    "v": shader_1105.ENV_MAP,
}

# Face paints: part-id field -> its opacity slider. The game layers the
# first over the skin and the second over that.
_FACE_PAINT_PARTS = (
    ("makeup1Part", "facePaint1Opacity"),
    ("makeup2Part", "facePaint2Opacity"),
)

# The opacity slider scales the paint's own alpha by (v + 127) / 127:
# nothing at -127, the paint as drawn at 0. Fitted against the face texture
# the game composited for a character with both paints at -106 (capture
# frame 16602): the eyeshadow fits best at 0.17 and the lipstick at 0.165,
# where the line gives 0.1654. An earlier curve through 0.73 at 0 was
# measured on frames while the colours here were still blended in linear
# space, which made every paint look weaker than its alpha. Above 0 the
# line goes on to 2 and the alpha saturates; that half is not measured.
_PAINT_FULL_AT = 127.0

# Where a face paint lands on the face texture. Its width matches the face
# texture's, so it covers the whole width, and it is an eighth as tall,
# sitting over the eyes. Measured against the game: a face UV of v 0.25 to
# 0.375 holds the eyeshadow, and the eye region of the face mesh (u 0.202
# to 0.781) lines up with the painted part of the texture (0.202 to 0.797)
# with no horizontal scaling at all.
_PAINT_ORIGIN_V = 0.25

# Eye size and iris size both scale the UVs the eye textures are sampled at,
# about the middle of the texture where the iris is drawn (its dark disc's
# centroid sits at 0.5000, 0.4937). A bigger scale samples a wider crop, so
# the iris draws smaller. Neither slider moves a bone, which is why reading
# the skeleton says they do nothing.
#
# The two ends are the CMX's eyeDict unkFloat0/unkFloat1, the same pair on
# every eye item in the game. Sweeping each slider in a running game and
# measuring the iris confirms them, the blend between, and that the two
# scales multiply:
#
#     eye size   iris size   iris width   scale(eye) * scale(iris)
#          0           0         56.5          1.0000  -> 56.3
#          0         127         67.5          0.8333  -> 67.5
#        127        -127         53.5          1.0417  -> 54.0
#        127         127         80.0          0.6944  -> 81.0
#
# Slider 0 landing on a scale of exactly 1.0 is what makes this the same
# neutral-anchored two-segment blend as every other slider: a straight line
# between the ends would put the pair at (0, 0) 5% smaller than measured.
_IRIS_UV_SCALE_MIN = 1.25
_IRIS_UV_SCALE_MAX = 0.8333333


def _face_paint_alpha(char: charfile.CharacterFile, suffix: str) -> float:
    """The blend a -127..127 opacity slider asks for, as 0..1."""
    for name in char:
        if name.split(".")[-1] == suffix:
            value = char[name]
            if not isinstance(value, int):
                continue
            value = max(-127, min(127, value))
            return (value + 127) / _PAINT_FULL_AT
    return 1.0


def _find_part_id(char: charfile.CharacterFile, suffix: str) -> int:
    """The part id stored under any of the ...Part fields ending in `suffix`.

    Part selections are spread across baseSLCT, baseSLCT2 and baseSLCTNGS
    depending on when NGS added them, so the block prefix is matched loosely.
    Returns 0 when the character has nothing in that slot.
    """
    for name in char:
        if name.split(".")[-1] == suffix:
            value = char[name]
            if isinstance(value, int):
                return value
    return 0


def _character_layers(char, db, data_path, include_body, loaded, missing):
    """Keep the selected skin, innerwear and paint images local to this import."""
    layers = bodypaint.CharacterLayers()
    cache = {}

    def read(suffix, getter, *, paint=False):
        part_id = _find_part_id(char, suffix)
        if not part_id:
            return None, []
        key = (getter, part_id)
        if key not in cache:
            item = next(iter(getter(part_id)), None)
            images = []
            if item is not None:
                images = import_model._import_images_from_object(item, data_path, True)
                images = [image for image in images if all(image.size)]
                for image in images:
                    image.use_fake_user = True
            cache[key] = item, images
        item, images = cache[key]
        label = f"{suffix}={part_id}"
        if not images:
            missing.append(label)
        elif not paint:
            loaded.append(label)
        return item, images

    _, layers.skin = read("skinTextureSet", db.get_skins)
    if not include_body:
        return layers

    _, layers.innerwear = read("innerwearPart", db.get_innerwear)
    layers.hide_innerwear = bool(
        _find_part_id(char, "hideInnerwear") or _find_part_id(char, "ngsVISI0") & 0x80
    )
    order = tuple(_find_part_id(char, f"priority{i}") for i in (1, 2, 3))
    if set(order) == {0, 1, 2}:
        layers.order = order

    for slot, suffix in enumerate(("bodyPaintPart", "bodyPaint2Part"), 1):
        # Both genders have an empty salon entry in the body paint table.
        if _find_part_id(char, suffix) in (0, 10000):
            continue
        item, images = read(suffix, db.get_bodypaint, paint=True)
        if not images:
            continue
        textures = TextureSet()
        for image in images:
            textures.add(image)
        if textures.diffuse is None:
            missing.append(f"{suffix}={item.id} (no diffuse)")
            continue
        loaded.append(f"{suffix}={item.id}")
        layers.paints[slot] = textures, item.get_color_map(), item.is_ngs
    return layers


def _model_part_selections(char: charfile.CharacterFile, include_body: bool):
    """Selected model slots, excluding an empty layering-wear outfit slot."""
    model_parts = _HEAD_PARTS + (_BODY_PARTS if include_body else ())
    basewear_id = _find_part_id(char, "basewearPart")
    for suffix, getter in model_parts:
        part_id = _find_part_id(char, suffix)
        if part_id <= 0:
            continue
        # Layering wear stores the outerwear selection in costumePart.
        # 20000/30000 denote no outerwear for T1/T2; they are not missing
        # costumes. Limit this to outfit slots with a selected basewear,
        # since 30000 is a valid ID for other parts (for example faces).
        if (
            suffix in {"costumePart", "outerwearPart"}
            and basewear_id > 0
            and part_id in {20000, 30000}
        ):
            continue
        yield suffix, getter, part_id


def _apply_part_figure(context, char, rig, figure, sliders):
    """Apply this part's shape after the body reset, before attaching accessories."""
    motion = aqm.parse_aqm(figure.data)
    targets = face_shape._blend(char, motion, "", sliders=sliders)
    if not targets:
        return
    _, names = import_aqm._get_bone_maps(rig)
    bones = [names[key.lower()] for key in targets if key.lower() in names]
    if not bones:
        return
    import_aqm.disconnect_bones(context, rig, bones)
    if any(rig.data.bones[name].use_connect for name in bones):
        raise ValueError(_report("Could not disconnect figure bones"))
    import_fnp.store_model_pose(rig)
    face_shape._pose(rig, targets, names, import_aqm.bone_correction(rig))
    record = {}
    for name in bones:
        bone = rig.pose.bones[name]
        record[name] = shape_sliders.pack_pieces(bone.scale, bone.location, bone.rotation_quaternion)
    rig[shape_sliders.PART_FIG_PROP] = record


def _lookup_model_part(db: objects.ObjectDatabase, getter: str, part_id: int):
    obj = next(iter(getattr(db, getter)(part_id)), None)
    # The saved outfit slot can name a real outerwear rather than a
    # classic costume. Keep exact costume matches first.
    if obj is None and getter == "get_costumes":
        obj = next(iter(db.get_outerwear(part_id)), None)
    return obj


def _load_part_images(
    obj: objects.CmxObjectBase, data_path: Path
) -> dict[str, bpy.types.Image]:
    """Load a texture-only part's images, keyed by their `_d/_m/...` suffix."""
    files = obj.get_files()
    if not files:
        return {}

    ice_path = import_model._get_ice_path(files[0], data_path, True)
    if ice_path is None or not ice_path.exists():
        return {}

    images: dict[str, bpy.types.Image] = {}
    with tempfile.TemporaryDirectory(prefix="pso2_char_") as tmp:
        for entry in ice.IceFile.load(ice_path).get_files():
            if not entry.name.lower().endswith(".dds"):
                continue
            out = Path(tmp) / entry.name
            out.write_bytes(entry.data)
            suffix = entry.name.rsplit("_", 1)[-1].split(".")[0].lower()
            image = bpy.data.images.load(str(out), check_existing=True)
            image.pack()  # the temp file is about to be removed
            # Only the diffuse and the eye's matcap are colour (the game
            # reads both as sRGB). The mask, multi and normal maps are data,
            # and read through the sRGB curve a mask at half strength paints
            # the iris at a fifth - which is what left the eyes near black.
            colour = suffix in ("d", "v")
            image.colorspace_settings.name = "sRGB" if colour else "Non-Color"
            images[suffix] = image

    return images


def _paint_face_textures(
    obj: objects.CmxObjectBase,
    data_path: Path,
    fragments: tuple[str, ...],
    skip: str | None,
    materials,
) -> bool:
    """Wire a texture-only part's images onto the face's materials.

    Eyes/brows/lashes ship as a bare set of `_d/_m/_s/_n` textures with no
    model, so the face model's matching materials are painted with them
    directly. Returns whether any image was placed.
    """
    images = _load_part_images(obj, data_path)
    if not images:
        return False

    painted = False
    for material in materials:
        name = material.name.lower()
        if not material.use_nodes:
            continue
        if skip and skip in name:
            continue
        if not any(fragment in name for fragment in fragments):
            continue

        for node in material.node_tree.nodes:
            if node.type != "TEX_IMAGE":
                continue
            for suffix, label in _TEXTURE_NODES.items():
                if node.label == label and suffix in images:
                    node.image = images[suffix]
                    painted = True

    return painted


def _find_slider(char: charfile.CharacterFile, name: str) -> int | None:
    """A top-level slider's value, whichever block this file keeps it in."""
    for field in char:
        if field.split(".")[-1] == name:
            value = char[field]
            if isinstance(value, int):
                return value
    return None


def _iris_uv_scale(value: int) -> float:
    """One eye slider's share of the UV scale."""
    value = max(-127, min(127, value))
    end = _IRIS_UV_SCALE_MAX if value >= 0 else _IRIS_UV_SCALE_MIN
    return 1.0 + (end - 1.0) * abs(value) / 127.0


def _eye_materials(materials) -> list[bpy.types.Material]:
    """The face's two eye materials, which the eye part's textures went on,
    and the tears over them, whose matcap the game scales with the iris."""
    return [
        m
        for m in materials
        if m.use_nodes
        and any(side in m.name for side in ("eye_l", "eye_r", "tear_l", "tear_r"))
    ]


def _scale_iris(material: bpy.types.Material, scale: float, pupil: int = 0) -> bool:
    """1104 scales each UV axis around the centre. 1105 uses their mean."""
    tree = material.node_tree
    textures = [n for n in tree.nodes if n.type == "TEX_IMAGE"]
    if not textures:
        return False

    mapping = tree.nodes.get(shader_1104.IRIS_SIZE)
    if mapping is None:
        uv_node = tree.nodes.new("ShaderNodeUVMap")
        uv_node.name = uv_node.label = shader_1104.IRIS_SIZE_UV
        uv_node.location = (min(t.location.x for t in textures) - 700, 0)

        mapping = tree.nodes.new("ShaderNodeMapping")
        mapping.name = mapping.label = shader_1104.IRIS_SIZE
        mapping.location = (uv_node.location.x + 250, 0)
        tree.links.new(uv_node.outputs["UV"], mapping.inputs["Vector"])

    # FacialEye.UVScaleL/R in character_param are (2.5, 0.9) and (0.9, 2.5).
    weight = min(1.0, abs(pupil) / 127.0)
    u, v = scale * (1 + 1.5 * weight), scale * (1 - 0.1 * weight)
    if "tear_" in material.name.lower():
        u = v = (u + v) * 0.5
    elif pupil > 0:
        u, v = v, u
    mapping.inputs["Scale"].default_value = (u, v, 1.0)
    mapping.inputs["Location"].default_value = (0.5 * (1 - u), 0.5 * (1 - v), 0.0)

    for tex in textures:
        if not tex.inputs["Vector"].links:
            tree.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
    return True


def _body_armature(armatures) -> bpy.types.Object | None:
    """The armature that is the whole character's skeleton, not a part's."""
    for obj in armatures:
        if obj.type == "ARMATURE" and any(
            bone.name.split("#")[0] == "body_root" for bone in obj.data.bones
        ):
            return obj
    return None


def _weight_deficit(obj: bpy.types.Object) -> list[float]:
    """How much of each vertex's skin weight never landed on a bone."""
    return [max(0.0, 1.0 - sum(g.weight for g in v.groups)) for v in obj.data.vertices]


def _root_share(obj: bpy.types.Object, root_name: str | None) -> list[float]:
    """Each vertex's weight that belongs to the part's root node.

    The FBX import dropped it, leaving a deficit; the native import keeps it
    on a bone of its own named after the part. Both mean the same thing.
    """
    root = obj.vertex_groups.get(root_name) if root_name else None
    shares = []
    for vertex in obj.data.vertices:
        total = 0.0
        on_root = 0.0
        for g in vertex.groups:
            total += g.weight
            if root is not None and g.group == root.index:
                on_root += g.weight
        shares.append(max(0.0, 1.0 - total) + on_root)
    return shares


# A mesh either rides the root node for a real share of its skin or not at
# all. Below this, the gap is the rounding a handful of vertices pick up
# from influences the import dropped for other reasons, and moving it onto
# a body bone would drag scattered vertices out of the face.
_ROOT_WEIGHT_FLOOR = 0.05

# How far the part's origin may sit from a body bone and still be taken for
# it. The neighbouring candidates are 4cm away, so this only has to absorb
# the wobble in where a part model is authored.
_ROOT_BONE_TOLERANCE = 0.02


def _bone_at(body: bpy.types.Object, point, tolerance: float):
    """The body bone resting at `point`, if one rests close enough to it."""
    best = None
    best_distance = tolerance
    for bone in body.data.bones:
        distance = ((body.matrix_world @ bone.head_local) - point).length
        if distance < best_distance:
            best, best_distance = bone, distance
    return best


def _add_proxy_bone(
    armature: bpy.types.Object, name: str, matrix, length: float
) -> None:
    """Give `armature` a bone standing in for a body bone.

    It takes the body bone's name so the proportion pass, which matches by
    name, drives it like any other, and its rest transform so the scales
    that pass writes mean the same thing on both. Everything about the
    body bone is passed in by value: switching an armature into edit mode
    re-points the Bone objects held on another armature, so a reference
    read afterwards names some unrelated bone.
    """
    previous = bpy.context.view_layer.objects.active
    if previous is not None and previous.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        edit_bones = armature.data.edit_bones
        if name in edit_bones:
            edit_bones.remove(edit_bones[name])
        edit_bone = edit_bones.new(name)
        edit_bone.head = (0.0, 0.0, 0.0)
        edit_bone.tail = (0.0, length, 0.0)
        edit_bone.matrix = matrix
        edit_bone.length = length
        edit_bone.use_deform = True
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
        bpy.context.view_layer.objects.active = previous


def _restore_root_node_weights(context, armatures) -> int:
    """Re-attach the skin weights the model's dropped root node carried.

    A part model's first node is not one of the part's own bones: it is
    the body bone the part hangs from, and for a face that is the neck.
    The importer folds that node into the armature object instead of
    keeping it as a bone, so the weights aimed at it have nowhere to land
    and are dropped - here, half the neck skirt's skin, and three quarters
    of it on some copies. Those vertices then ride the armature rigidly,
    holding the width the model was authored at while the body's neck
    shrinks under the sliders, which reads as a collar standing off the
    neck instead of as the neck itself.
    """
    body = _body_armature(armatures)
    if body is None:
        return 0

    by_armature: dict[bpy.types.Object, list[bpy.types.Object]] = {}
    for obj in context.scene.objects:
        if obj.type == "MESH" and obj.parent in armatures:
            by_armature.setdefault(obj.parent, []).append(obj)

    restored = 0
    for armature, meshes in by_armature.items():
        if armature == body:
            continue

        # The native import keeps the root node as a parentless bone named
        # after the part, and the weights arrive on it intact - but nothing
        # poses that bone, so they ride it as rigidly as they rode the
        # armature when the FBX import dropped them. Either way they belong
        # to the body bone the root rests on. Only the bone named after the
        # part is that node: under the FBX import the top bone is the part's
        # own head, whose weights must stay where they are.
        root = next(
            (
                b
                for b in armature.data.bones
                if b.parent is None
                and b.name.split("#")[0] == armature.name.split("#")[0]
            ),
            None,
        )
        root_name = root.name if root is not None else None
        anchor = (
            armature.matrix_world @ root.head_local
            if root is not None
            else armature.matrix_world.translation
        )

        needy = []
        for mesh in meshes:
            share = _root_share(mesh, root_name)
            if share and sum(share) / len(share) >= _ROOT_WEIGHT_FLOOR:
                needy.append((mesh, share))
        if not needy:
            continue

        bone = _bone_at(body, anchor, _ROOT_BONE_TOLERANCE)
        if bone is None:
            debug_print(
                f"No body bone under {armature.name}; left its root weights off"
            )
            continue

        name = bone.name
        matrix = (
            armature.matrix_world.inverted() @ body.matrix_world @ bone.matrix_local
        )
        _add_proxy_bone(armature, name, matrix, bone.length)
        # The game-weight skinning modes read the source palette, not these
        # vertex groups: point the root node at the proxy there too.
        live_skinning.map_root_node(armature, name)
        for mesh, share in needy:
            group = mesh.vertex_groups.get(name) or mesh.vertex_groups.new(name=name)
            root_group = mesh.vertex_groups.get(root_name) if root_name else None
            for index, weight in enumerate(share):
                if weight > 1e-4:
                    group.add([index], weight, "REPLACE")
                    if root_group is not None:
                        root_group.remove([index])
                    restored += 1

    return restored


# The face carries its neck as a skirt below the jaw, and ships one copy per
# body region a costume can cover, so that whichever region the outfit hides
# takes the neck with it. The copies are coincident - all four wrap the full
# 360 degrees over the same 7cm of height with the same 129cm2 of surface,
# differing only by ~2mm of radius and by vertex count - so drawing them all
# stacks their rims into visible steps under the chin.
_FACE_NECK_MESH_IDS = (
    parts.MeshId.BreastNeck,
    parts.MeshId.Front,
    parts.MeshId.Ornament1,
    parts.MeshId.Back,
)


def _is_face_mesh(obj: bpy.types.Object) -> bool:
    """Whether a mesh is part of a face model, by its [fc] skin material."""
    return any(m and "[fc]" in m.name for m in obj.data.materials)


def _keep_one_neck_variant(context) -> int:
    """Hide all but one of the face's interchangeable neck skirts.

    BreastNeck is the bare-skin copy and the one to keep: it is what shows
    with nothing covering the throat, which is the state we import into.

    A costume uses these same ids for its own breast, front, ornament and
    back pieces, where they are separate parts rather than copies, so this
    only ever looks at meshes wearing a face's [fc] material.
    """
    found: dict[parts.MeshId, list[bpy.types.Object]] = {}
    for obj in context.selected_objects:
        if obj.type != "MESH" or not _is_face_mesh(obj):
            continue
        try:
            mesh_id = parts.get_mesh_id(obj.name)
        except ValueError:
            continue
        if mesh_id in _FACE_NECK_MESH_IDS:
            found.setdefault(mesh_id, []).append(obj)

    if len(found) < 2:
        return 0

    keep = next(i for i in _FACE_NECK_MESH_IDS if i in found)
    hidden = 0
    for mesh_id, objects_ in found.items():
        if mesh_id == keep:
            continue
        for obj in objects_:
            obj.hide_viewport = True
            obj.hide_render = True
            hidden += 1
    return hidden


def _face_skin_materials(materials) -> list[bpy.types.Material]:
    """The face's skin materials, tagged [fc]: shader 1102 (T2) or 1101 (T1)."""
    return [
        m
        for m in materials
        if m.use_nodes
        and "[fc]" in m.name
        and ("(1102p" in m.name or "(1101p" in m.name)
    ]


def _clear_face_paint(material: bpy.types.Material) -> None:
    """Remove any face-paint layers a previous import left on the material."""
    tree = material.node_tree
    skin_group = tree.nodes.get("PSO2 NGS Skin")
    if skin_group is None:
        return

    # Walk the paint chain back to whatever originally fed the shader, so
    # the link can be put back once the paint nodes are gone.
    source = None
    if skin_group.inputs["Diffuse"].links:
        source = skin_group.inputs["Diffuse"].links[0].from_socket
        while source is not None and source.node.name.startswith("Face Paint"):
            upstream = next(
                (
                    s
                    for s in source.node.inputs
                    if s.name in ("A", "Color") and s.is_linked
                ),
                None,
            )
            source = upstream.links[0].from_socket if upstream else None

    # Takes the paint's UV and placement nodes with it - they share the
    # "Face Paint N" prefix.
    for node in list(tree.nodes):
        if node.name.startswith("Face Paint"):
            tree.nodes.remove(node)

    if source is not None:
        tree.links.new(source, skin_group.inputs["Diffuse"])


def _paint_rect(
    placement: tuple[float, float, float, float] | None,
    image: bpy.types.Image,
    face_image: bpy.types.Image | None,
) -> tuple[float, float, float, float] | None:
    """Where a paint sits on the face, as (u, v, u scale, v scale).

    The CMX rectangle is (u, v measured down from the top, width, height);
    Blender measures v up from the bottom. With no rectangle the paint is
    assumed to be a full-width band over the eyes, which is what every
    1024-wide paint is and what the eyeshadow this was worked out on reads
    out of the CMX anyway.
    """
    if placement is not None:
        u, v_from_top, width, height = placement
        return u, 1.0 - v_from_top - height, 1.0 / width, 1.0 / height

    if face_image and all(image.size) and all(face_image.size):
        return (
            0.0,
            _PAINT_ORIGIN_V,
            face_image.size[0] / image.size[0],
            face_image.size[1] / image.size[1],
        )
    return None


def _layer_face_paint(
    material: bpy.types.Material,
    image: bpy.types.Image,
    opacity: float,
    index: int,
    placement: tuple[float, float, float, float] | None = None,
    mask: bpy.types.Image | None = None,
    colors: tuple[ColorId, ColorId] | None = None,
) -> bool:
    """Blend one face paint over the skin, before the shader group.

    The game composites face paints onto the face texture, in slot order, at
    the file's opacity slider. The same blend goes between the skin colorize
    and the shader group here, factored by the paint's own alpha times that
    opacity. Like the rest of the compositing it runs in sRGB space.

    A paint whose CMX entry names colours is tinted by its mask first: red
    and green each blend towards one character colour, over the paint's own
    colour. The hair's scalp paint is black with a mask of about two thirds,
    so it lays the hair colour at two thirds strength over the head.

    A paint is not a whole face texture: it is a strip that covers a band
    of the face's UV space, an eighth of the texture's height over the
    eyes, at the texture's own resolution. Sampled with the face's UVs
    unchanged it stretches over the entire head, which puts eyeshadow on
    the cheeks and forehead - the shape a running game never draws there.
    """
    tree = material.node_tree
    skin_group = tree.nodes.get("PSO2 NGS Skin")
    if skin_group is None or not skin_group.inputs["Diffuse"].links:
        return False

    current = skin_group.inputs["Diffuse"].links[0].from_socket
    base_x, base_y = skin_group.location
    x = base_x - 900
    y = base_y + 300 + index * 350
    prefix = f"Face Paint {index}"

    def new(node_type: str, name: str, dx: float, dy: float = 0.0):
        node = tree.nodes.new(node_type)
        node.name = node.label = name
        node.location = (x + dx, y + dy)
        return node

    tex = new("ShaderNodeTexImage", prefix, 0)
    tex.image = image
    # Outside its band the paint must not draw at all, so no repeats.
    tex.extension = "CLIP"

    mask_tex = None
    if mask is not None and colors:
        mask_tex = new("ShaderNodeTexImage", f"{prefix} Mask", 0, -280)
        mask_tex.image = mask
        mask_tex.extension = "CLIP"

    face_texture = tree.nodes.get("Diffuse")
    face_image = face_texture.image if face_texture else None
    rect = _paint_rect(placement, image, face_image)
    if rect is not None:
        origin_u, origin_v, scale_u, scale_v = rect

        uv_node = new("ShaderNodeUVMap", f"{prefix} UV", -700)
        mapping = new("ShaderNodeMapping", f"{prefix} Placement", -450)
        mapping.inputs["Scale"].default_value = (scale_u, scale_v, 1.0)
        mapping.inputs["Location"].default_value = (
            -origin_u * scale_u,
            -origin_v * scale_v,
            0.0,
        )

        tree.links.new(uv_node.outputs["UV"], mapping.inputs["Vector"])
        tree.links.new(mapping.outputs["Vector"], tex.inputs["Vector"])
        if mask_tex is not None:
            tree.links.new(mapping.outputs["Vector"], mask_tex.inputs["Vector"])

    base = new(ShaderNodePso2SrgbEncode.__name__, f"{prefix} Base sRGB", 560, 200)
    tree.links.new(current, base.inputs["Color"])

    paint = new(ShaderNodePso2SrgbEncode.__name__, f"{prefix} sRGB", 320)
    tree.links.new(tex.outputs["Color"], paint.inputs["Color"])
    painted = paint.outputs["Color"]

    channels = tree.nodes.get("Colors")
    if mask_tex is not None and colors and channels is not None:
        split = new("ShaderNodeSeparateColor", f"{prefix} Mask RGB", 320, -280)
        split.mode = "RGB"
        tree.links.new(mask_tex.outputs["Color"], split.inputs["Color"])
        for step, (channel, color_id) in enumerate(
            zip(("Red", "Green"), colors, strict=True)
        ):
            if color_id == ColorId.UNUSED:
                continue
            encode = new(
                ShaderNodePso2SrgbEncode.__name__,
                f"{prefix} {channel} sRGB",
                320 + 160 * step,
                -520,
            )
            tree.links.new(channels.outputs[color_id.value - 1], encode.inputs["Color"])
            squeeze = new(
                "ShaderNodeVectorMath",
                f"{prefix} {channel} Range",
                480 + 160 * step,
                -520,
            )
            squeeze.operation = "MULTIPLY_ADD"
            squeeze.inputs[1].default_value = (0.99, 0.99, 0.99)
            squeeze.inputs[2].default_value = (0.005, 0.005, 0.005)
            tree.links.new(encode.outputs["Color"], squeeze.inputs[0])

            tint = new("ShaderNodeMix", f"{prefix} {channel}", 480 + 160 * step, -260)
            tint.data_type = "RGBA"
            tint.blend_type = "MIX"
            tint.clamp_factor = True
            tree.links.new(painted, tint.inputs["A"])
            tree.links.new(squeeze.outputs["Vector"], tint.inputs["B"])
            tree.links.new(split.outputs[channel], tint.inputs["Factor"])
            painted = tint.outputs["Result"]

    fac = new("ShaderNodeMath", f"{prefix} Opacity", 320, -120)
    fac.operation = "MULTIPLY"
    fac.use_clamp = True
    fac.inputs[1].default_value = opacity

    mix = new("ShaderNodeMix", f"{prefix} Mix", 800)
    mix.data_type = "RGBA"
    mix.blend_type = "MIX"
    mix.clamp_factor = True

    linear = new(ShaderNodePso2SrgbDecode.__name__, f"{prefix} Linear", 1040)

    tree.links.new(tex.outputs["Alpha"], fac.inputs[0])
    tree.links.new(fac.outputs["Value"], mix.inputs["Factor"])
    tree.links.new(base.outputs["Color"], mix.inputs["A"])
    tree.links.new(painted, mix.inputs["B"])
    tree.links.new(mix.outputs["Result"], linear.inputs["Color"])
    tree.links.new(linear.outputs["Color"], skin_group.inputs["Diffuse"])
    return True


@classes.register
class PSO2_OT_ImportCharacter(  # type: ignore https://github.com/nutti/fake-bpy-module/issues/376
    bpy.types.Operator, ImportHelper
):
    """Load a whole PSO2 character from a .fnp file: parts, colours and body shape"""

    bl_label = "Import Character (.fnp)"
    bl_idname = "pso2.import_character"
    bl_options = {"UNDO"}

    filename_ext = ".fnp"
    # A save is named [gender][race]p: f or m, then d/n/h/c for the four
    # races, and a trailing u where the body is not encrypted. Listing a
    # few by hand left the male ones invisible in the file dialog, so the
    # whole set is generated.
    filter_glob: bpy.props.StringProperty(
        default=";".join(
            f"*.{gender}{race}p{plain}"
            for gender in "fm"
            for race in "dnhc"
            for plain in ("", "u")
        ),
        options={"HIDDEN"},
    )

    import_colors: bpy.props.BoolProperty(
        name="Colours",
        description="Read the character's skin, hair, eye and outfit colours from the file",
        default=True, translation_context="PSO2Tools",
    )
    import_proportions: bpy.props.BoolProperty(
        name="Body Proportions",
        description="Pose the body's bones to the character's body-shape sliders",
        default=True, translation_context="PSO2Tools",
    )
    include_body: bpy.props.BoolProperty(
        name="Body / Outfit",
        description="Load the outfit, innerwear and both body paints in the saved layer order",
        default=True, translation_context="PSO2Tools",
    )
    include_accessories: bpy.props.BoolProperty(
        name="Accessories",
        description=(
            "Load the file's accessories onto their attach points, moved,"
            " turned and scaled by their sliders"
        ),
        default=True, translation_context="PSO2Tools",
    )
    expression: bpy.props.EnumProperty(
        name="Expression",
        description=(
            "Which of the file's expression presets the face rests in."
            " The character creator shows Natural"
        ),
        items=[
            (name, label, f"Pose the face with the file's {label} preset")
            for name, label in face_shape.EXPRESSIONS
        ],
        default=face_shape.DEFAULT_EXPRESSION, translation_context="PSO2Tools",
    )
    game_normals: bpy.props.BoolProperty(
        name="Game Normals",
        description=(
            "Turn the normals with the bones the way the game does, so the"
            " face's neck meets the body without a band (Blender 4.5 or later)"
        ),
        default=True, translation_context="PSO2Tools",
    )

    def draw(self, context):
        assert self.layout is not None
        self.layout.prop(self, "import_colors")
        self.layout.prop(self, "import_proportions")
        self.layout.prop(self, "include_body")
        self.layout.prop(self, "include_accessories")
        self.layout.prop(self, "expression")
        row = self.layout.row()
        row.enabled = game_normals.supported()
        row.prop(self, "game_normals")

    def execute(self, context) -> OperatorResult:
        path = Path(self.filepath)  # type: ignore

        try:
            char = charfile.CharacterFile.load(path)
        except (OSError, ValueError, KeyError) as ex:
            self.report({"ERROR"}, _report('{value0}: {value1}').format(value0=path.name,value1=ex))
            return {"CANCELLED"}

        data_path = get_preferences(context).get_pso2_data_path()
        existing = {obj.as_pointer() for obj in bpy.data.objects}

        # Colours first: a material bakes the scene colour it sees when it is
        # built, so they have to be in place before anything imports.
        if self.import_colors:
            char_colors.apply_to_scene(context, char)
            self._apply_muscularity(context, char)

        loaded: list[str] = []
        missing: list[str] = []
        figures = []
        options = import_model.ImportOptions(character_id=uuid4().hex)

        with closing(objects.ObjectDatabase(context)) as db:
            layers = _character_layers(
                char, db, data_path, self.include_body, loaded, missing
            )
            if self.import_colors:
                gloss = _find_slider(char, "skinGloss")
                if gloss is not None:
                    layers.skin_wet = max(-1.0, min(1.0, gloss / 127.0))
                layers.eyebrow_density = _find_slider(char, "eyebrowDensity") or 0
            for suffix, getter, part_id in _model_part_selections(
                char, self.include_body
            ):
                obj = _lookup_model_part(db, getter, part_id)
                if obj is None:
                    missing.append(f"{suffix}={part_id}")
                    continue
                sliders = face_shape.PART_SLIDERS.get(suffix)
                files = {} if self.import_proportions and sliders and obj.is_ngs else None
                import_model.import_object(
                    self, context, obj, high_quality=True, character_layers=layers,
                    figure_files=files, options=options,
                )
                if files:
                    figures.extend((rig, file, sliders) for rig, file in files.items())
                if suffix == "faceTypePart":
                    debug_print(
                        f"Face neck: hid {_keep_one_neck_variant(context)} spare copies"
                    )
                loaded.append(obj.name)

            character_armatures = [
                obj
                for obj in bpy.data.objects
                if obj.type == "ARMATURE" and obj.as_pointer() not in existing
            ]
            debug_print(
                f"Rewired {_restore_root_node_weights(context, character_armatures)} root-node weights"
            )
            context.view_layer.update()
            bind_world = {obj: obj.matrix_world.copy() for obj in character_armatures}
            face = next((obj for obj in character_armatures if face_controls.is_face(obj)), None)
            materials = face_controls.face_materials(face) if face else set()
            slots = accessories.read_slots(char)
            placed: list[accessories.Placed] = []
            if self.include_accessories and slots:
                placed = self._import_accessories(
                    context, db, slots, data_path, loaded, missing, options
                )

            for suffix, getter, fragments, skip in _FACE_TEXTURE_PARTS:
                part_id = _find_part_id(char, suffix)
                if part_id <= 0:
                    continue
                if suffix == "leftEyePart" and part_id == _find_part_id(char, "eyePart"):
                    continue
                obj = next(iter(getattr(db, getter)(part_id)), None)
                if obj is None:
                    missing.append(f"{suffix}={part_id}")
                    continue
                if _paint_face_textures(obj, data_path, fragments, skip, materials):
                    loaded.append(obj.name)
                else:
                    missing.append(f"{suffix}={part_id} (no face to paint)")

            face_materials = _face_skin_materials(materials)
            for material in face_materials:
                _clear_face_paint(material)

            paint_cmx = objects.get_facepaint_cmx(data_path.parent)
            paint_placement = paint_cmx.placement

            # The hairstyle's own paint goes on first: the game lays it over
            # the scalp in the hair's colours before any makeup.
            hair_id = _find_part_id(char, "hairPart")
            scalp_id = paint_cmx.scalp.get(hair_id)
            if scalp_id is not None:
                obj = next(iter(db.get_facepaint(scalp_id)), None)
                images = _load_part_images(obj, data_path) if obj else {}
                painted = "d" in images and [
                    m
                    for m in face_materials
                    if _layer_face_paint(
                        m,
                        images["d"],
                        1.0,
                        0,
                        paint_placement.get(scalp_id),
                        images.get("m"),
                        paint_cmx.colors.get(scalp_id),
                    )
                ]
                if painted:
                    loaded.append(obj.name)
                else:
                    missing.append(f"scalp paint {scalp_id} for hair {hair_id}")

            for layer, (part_field, opacity_field) in enumerate(
                _FACE_PAINT_PARTS, start=1
            ):
                part_id = _find_part_id(char, part_field)
                if part_id <= 0:
                    continue
                obj = next(iter(db.get_facepaint(part_id)), None)
                if obj is None:
                    missing.append(f"{part_field}={part_id}")
                    continue
                images = _load_part_images(obj, data_path)
                diffuse = images.get("d")
                opacity = _face_paint_alpha(char, opacity_field)
                placement = paint_placement.get(part_id)
                painted = diffuse is not None and [
                    m
                    for m in face_materials
                    if _layer_face_paint(
                        m,
                        diffuse,
                        opacity,
                        layer,
                        placement,
                        images.get("m"),
                        paint_cmx.colors.get(part_id),
                    )
                ]
                if painted:
                    loaded.append(obj.name)
                else:
                    missing.append(f"{part_field}={part_id} (no face to paint)")

        face_warning = ""
        if self.import_proportions:
            self._apply_proportions(context, char, character_armatures)
            for rig, figure, sliders in figures:
                try:
                    _apply_part_figure(context, char, rig, figure, sliders)
                except (ValueError, KeyError, aqm.AqmError) as error:
                    missing.append(f"{figure.name} ({error})")
            if figures:
                context.view_layer.update()
            if face:
                body = _body_armature(character_armatures)
                for part in character_armatures:
                    if part != face and part != body:
                        face_controls.bind_follower(face, part)
                try:
                    # Snapshot the post-body, pre-expression pose once.
                    face_controls.load(context, face, char, self.expression)
                    settings = getattr(face, face_controls.SETTINGS)
                    settings.source_name = path.name
                    if settings.expression != self.expression:
                        face_warning = _report("This file has no Custom 3. Using Natural.")
                except (ValueError, OSError, KeyError, aqm.AqmError) as error:
                    face_warning = str(error)
                    context.view_layer.update()
                    face_controls.sync_followers(context, face)

        if face and not getattr(face, face_controls.SETTINGS).loaded:
            # Preserve the independent UV options when proportions are off.
            iris = face_shape.slider(char, "<expr>.irisSize", self.expression)
            pupil = face_shape.slider(char, "<expr>.pupilShape", self.expression)
            eye_size = _find_slider(char, "eyeSize")
            if iris is not None or eye_size is not None or pupil is not None:
                scale = _iris_uv_scale(iris or 0) * _iris_uv_scale(eye_size or 0)
                for material in _eye_materials(materials):
                    _scale_iris(material, scale, pupil or 0)

        placement_issues: dict[str, list[int]] = {}
        if placed:
            self._place_accessories(
                context, placed, character_armatures, data_path, placement_issues, face, bind_world
            )

        if self.game_normals:
            added = game_normals.add_to(
                obj for obj in bpy.data.objects if obj.as_pointer() not in existing
            )
            debug_print(f"Game normals on {added} meshes")

        accessory_status = ""
        if slots:
            if self.include_accessories:
                accessory_status = " " + _report("Accessories {value0}/{value1}.").format(
                    value0=len(placed), value1=len(slots)
                )
            else:
                accessory_status = " " + _report("Accessories skipped (option off).")

        if missing:
            shown = ", ".join(missing[:6])
            more = "..." if len(missing) > 6 else ""
            message = (
                _report('Loaded {value0} parts; {value1} not found ({value2}{value3}).').format(value0=len(loaded),value1=len(missing),value2=shown,value3=more)
            )
        else:
            message = _report('Loaded {value0} parts.').format(value0=len(loaded))

        message += accessory_status
        for problem, numbers in placement_issues.items():
            slots_text = ", ".join(map(str, numbers))
            message += " " + _report("Slots {value0} ({value1}).").format(
                value0=slots_text, value1=problem
            )
        if face_warning:
            message += " " + face_warning
        level = "WARNING" if missing or placement_issues or face_warning else "INFO"
        self.report({level}, message)

        return {"FINISHED"}

    def _import_accessories(
        self,
        context,
        db: objects.ObjectDatabase,
        slots: list[accessories.Slot],
        data_path: Path,
        loaded: list[str],
        missing: list[str],
        options: import_model.ImportOptions,
    ) -> list[accessories.Placed]:
        """Bring in each accessory slot's model, coloured as the slot chose."""
        placed: list[accessories.Placed] = []
        for slot in slots:
            label = f"acc{slot.number}Part={slot.item_id}"
            item = next(iter(db.get_accessories(slot.item_id)), None)
            if item is None:
                missing.append(label)
                continue

            before = {obj.as_pointer() for obj in bpy.data.objects}
            import_model.import_object(
                self, context, accessories.with_tint(item, slot), high_quality=True, options=options
            )
            armature = next(
                (
                    obj
                    for obj in bpy.data.objects
                    if obj.type == "ARMATURE" and obj.as_pointer() not in before
                ),
                None,
            )
            if armature is None:
                # Auras, particles and the like are effects with no model.
                missing.append(f"{label} (no model)")
                continue

            placed.append(
                accessories.Placed(
                    slot=slot,
                    item=item,
                    armature=armature,
                    motion=accessories.adjust_motion(item, data_path),
                )
            )
            loaded.append(item.name)
        return placed

    def _place_accessories(
        self,
        context,
        placed: list[accessories.Placed],
        character_armatures: list[bpy.types.Object],
        data_path: Path,
        placement_issues: dict[str, list[int]],
        face,
        bind_world,
    ) -> None:
        """Hang the imported accessories on the posed character.

        This runs last so the bones they ride on already carry the body
        proportions and the face shape.
        """
        cmx = objects.get_accessory_cmx(data_path.parent)
        character = accessories.character_bones(character_armatures)
        for accessory in placed:
            entry = cmx.get(accessory.item.id)
            problems = accessories.place(
                context, accessory, entry.pairs if entry else (), character, bind_world
            )
            if face and entry and any(name == "all" for name, _ in entry.pairs):
                face_controls.bind_follower(face, accessory.armature, keep_offset=True)
            slot = accessory.slot
            debug_print(
                f"Accessory {slot.number} ({slot.item_id}) attach {slot.attach}"
                f" pos {slot.position} rot {slot.rotation} scale {slot.scale}"
                + (f": {', '.join(problems)}" if problems else "")
            )
            for problem in problems:
                placement_issues.setdefault(problem, []).append(slot.number)

    def _apply_muscularity(self, context, char: charfile.CharacterFile) -> None:
        """Set the scene's muscle blend to the character's muscle mass.

        The skin shaders mix their base and muscular texture sets by this
        value, so leaving it at the default renders every character at the
        same half-muscled skin regardless of the file.
        """
        try:
            muscle_mass = float(char["baseDOC.muscleMass"])
        except (KeyError, TypeError, ValueError):
            return

        value = max(0.0, min(1.0, muscle_mass / import_fnp._MUSCLE_MASS_MAX))
        try:
            setattr(context.scene, scene_props.MUSCULARITY, value)
        except (AttributeError, TypeError):
            debug_print("Could not set scene muscularity")

    def _apply_proportions(self, context, char: charfile.CharacterFile, armatures) -> None:
        """Pose every imported armature to the body-shape sliders.

        Each part keeps its own armature - body, head, hair, ears - and the
        proportion table matches by bone name, so it has to run on all of
        them. Posing only the body left the head at its bind size, which
        parted the neck; the shared spine/neck/head bones exist on the other
        armatures too, so the same pose keeps them lined up.
        """
        try:
            result = proportions.compute(char)
        except (OSError, KeyError, ValueError) as ex:
            debug_print("Could not compute proportions:", ex)
            return

        posed = 0
        for obj in armatures:
            if obj.type != "ARMATURE":
                continue
            summary = import_fnp.apply_proportions(obj, result["bones"])
            if summary["applied"]:
                posed += 1
                debug_print(f"Posed {obj.name} ({summary['applied']} bones)")

        debug_print(f"Applied proportions to {posed} armatures")
        self._attach_head_parts(context, armatures)

    def _attach_head_parts(self, context, armatures) -> None:
        """Move each head part's armature onto the posed body's head bone.

        Every part imports as its own armature, parked where the model was
        authored, but the body sliders move the head attach point. The game
        runs all the parts on one skeleton so they can never drift; here
        the face's neck skirt is alpha-faded over the body's neck, and the
        couple of centimetres of drift open a see-through ring where the
        fade has nothing behind it.
        """
        context.view_layer.update()

        body = None
        parts = []
        for obj in armatures:
            if obj.type != "ARMATURE":
                continue
            bases = {b.name.split("#")[0] for b in obj.pose.bones}
            if "body_root" in bases:
                body = obj
            else:
                parts.append(obj)
        if body is None or not parts:
            return

        head = next(
            (
                b
                for name in ("head", "neck2", "neck1")
                for b in body.pose.bones
                if b.name.split("#")[0] == name
            ),
            None,
        )
        if head is None:
            return
        target = body.matrix_world @ head.head

        moved = 0
        for obj in parts:
            root = next(
                (
                    b
                    for b in obj.pose.bones
                    if b.name.split("#")[0].rstrip("0123456789") == "head"
                ),
                None,
            )
            if root is None:
                continue
            current = obj.matrix_world @ root.head
            delta = target - current
            if delta.length > 1e-5:
                obj.matrix_world.translation += delta
                moved += 1

        debug_print(f"Attached {moved} head parts to {head.name}")
        self._follow_body_proxies(context, body, parts)

    def _follow_body_proxies(self, context, body, parts_armatures) -> None:
        """Put each part's stand-in body bones exactly where the body's are.

        The proxy bones _restore_root_node_weights adds carry the body bone's
        name, so the proportion pass scales them like the body's - but they
        hang in the part's armature, which is placed by the head. The neck
        sliders also move the neck against the head (a shorter neck puts it
        higher), so a proxy left at its rest offset sits below the real neck
        and the skirt riding it hangs low and long. The game skins those
        vertices to the body's own bone; copying its posed matrix does the
        same here.
        """
        for obj in parts_armatures:
            for pose_bone in obj.pose.bones:
                if pose_bone.parent is not None:
                    continue
                source = body.pose.bones.get(pose_bone.name)
                if source is None:
                    continue
                # Refresh before each write, so parent transforms are current.
                context.view_layer.update()
                pose_bone.matrix = (
                    obj.matrix_world.inverted() @ body.matrix_world @ source.matrix
                )
