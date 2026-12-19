"""Run in background Blender with PSO2 Tools enabled. No files are saved."""

import importlib
from types import SimpleNamespace

import bpy

assert bpy.app.background
prefix = next(
    addon.module
    for addon in bpy.context.preferences.addons
    if addon.module.split(".")[-1] == "pso2_tools"
)
cutout = importlib.import_module(prefix + ".outfit_cutout")
material = importlib.import_module(prefix + ".material")
shaders = importlib.import_module(prefix + ".shaders")
transparency = importlib.import_module(prefix + ".transparency")
model = material.ModelMaterials()
scene = bpy.context.scene


def texture(name, alpha):
    image = bpy.data.images.new(name, width=2, height=1, alpha=True)
    image.alpha_mode = "STRAIGHT"
    image.pixels[:] = (0.9, 0.7, 0.5, alpha, 0.1, 0.1, 0.1, 1.0)
    image.update()
    image.pack()
    return image


def build(image, blend="opaque", skin=False):
    sid, special, kind = ("1102", "rbd_sk", "skin") if skin else ("1100", "rbd", "base")
    target = bpy.data.materials.new(f"({sid}p,{sid}){{{blend}}}[{special}]Test@2@0")
    source = material.Material(
        shaders=[sid + "p", sid],
        blend_type=blend,
        special_type=special,
        textures=[f"pl_body_{kind}_diffuse.dds"],
    )
    model.materials[target.name] = source
    textures = material.MaterialTextures(default=material.TextureSet(diffuse=image))
    shaders.build_material(
        bpy.context, target, shaders.types.ShaderData(source, textures)
    )
    return target


def piece(mat, bone, *, distance=0.001, with_uv=True, invert=False):
    # Two disconnected patches of fabric. The first patch lies over a digit,
    # the second belongs to the sleeve and must remain solid.
    mesh = bpy.data.meshes.new("Patches")
    coords = [(i * 0.01, j * 0.01, distance) for i in range(4) for j in range(2)]
    mesh.from_pydata(coords, [], [(0, 2, 3, 1), (4, 6, 7, 5)])
    mesh.materials.append(mat)
    if with_uv:
        layer = mesh.uv_layers.new()
        for i, corner in enumerate(layer.uv):
            corner.vector = (0.25 if (i < 4) != invert else 0.75, 0.5)
    obj = bpy.data.objects.new("Piece", mesh)
    scene.collection.objects.link(obj)
    obj.vertex_groups.new(name=bone + "#1C0#0").add([0, 1, 2, 3], 1.0, "REPLACE")
    obj.vertex_groups.new(name="spine2").add([4, 5, 6, 7], 1.0, "REPLACE")
    return obj


def check(objects, expected=()):
    bpy.context.view_layer.update()
    cutout.apply(SimpleNamespace(children=objects), model)
    assert {obj for obj in objects if cutout.ATTRIBUTE in obj.data.attributes} == set(
        expected
    )


atlas = texture("Shared wardrobe atlas", 0.0)
packed = atlas.packed_file.data
outfit = build(atlas)
skin = piece(build(texture("Body", 1.0), skin=True), "l_finger_02", distance=0)
finger = piece(outfit, "l_finger_02")
toe = piece(outfit, "r_toe")
other = piece(outfit, "hip")
distant = piece(outfit, "l_hand", distance=0.2)
missing_uv = piece(outfit, "r_toe", with_uv=False)
reversed_uv = piece(outfit, "l_hand", invert=True)
solid = piece(build(texture("Solid black fabric", 1.0)), "r_toe")
partial = piece(build(texture("Fractional alpha", 0.45)), "r_toe")
unrelated = piece(build(atlas), "l_foot_alt")
model.materials[unrelated.active_material.name].special_type = "ac"
blended = [piece(build(atlas, name), "r_toe") for name in ("hollow", "blendalpha")]
unchanged = [
    other,
    distant,
    missing_uv,
    reversed_uv,
    solid,
    partial,
    unrelated,
    *blended,
]
tree = outfit.node_tree
before = len(tree.nodes)
check([finger, toe])
skin.hide_render = True
check([skin, finger, toe])
skin.hide_render = False
check([skin, *unchanged])
assert len(tree.nodes) == before
check([skin, finger, toe, *unchanged], [finger, toe])
count = len(tree.nodes)
assert count > before
for _ in range(2):
    check([skin, finger, toe, *unchanged], [finger, toe])
    transparency.connect(outfit)
    assert len(tree.nodes) == count
    assert tree.nodes["PSO2 Skin Under Fabric"].attribute_name == cutout.ATTRIBUTE
    assert (
        tree.nodes["PSO2 Fabric Coverage"].inputs[0].links[0].from_socket
        == (tree.nodes["Diffuse"].outputs["Alpha"])
    )
    control = tree.nodes["PSO2 Opacity / PSO2 NGS"]
    assert control.inputs[0].links[0].from_node.name == "PSO2 Limb Cutout"
    assert control.inputs[1].links[0].from_node.name == "PSO2 Fade"
    for obj in (finger, toe):
        values = obj.data.attributes[cutout.ATTRIBUTE].data
        assert [v.value for v in values] == [1.0] * 4 + [0.0] * 4
        assert obj.active_material == outfit
    assert all(
        "PSO2 Limb Cutout" not in obj.active_material.node_tree.nodes
        for obj in [skin, solid, partial, unrelated, *blended]
    )
    assert all(
        obj.active_material.node_tree.nodes["Diffuse"].outputs["Alpha"].is_linked
        for obj in blended
    )
    assert atlas.alpha_mode == "STRAIGHT" and atlas.packed_file.data == packed
    assert transparency.game_blend(outfit) == "opaque"
    assert outfit.pso2_opacity == 1.0
print("PASS limb proximity, UV mask, shared atlas, opacity and repeated setup")
