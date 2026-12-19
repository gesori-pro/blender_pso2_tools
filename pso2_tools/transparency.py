"""Material-local opacity controls and the game's per-blend-type alpha.

Texture alpha and all existing surface nodes are retained. Standard PSO2
alpha inputs get one driven multiplier; shared shader groups are not edited.

How NGS draws each blend type, read from a character-creator frame
(RenderDoc, demo client) and the 1100 shader family:

- opaque: G-buffer pass (1100g), texture alpha unused.
- hollow: G-buffer pass with a cutoff (1100ga): alpha below the AQP cutoff
  / 255 is discarded, the rest is opaque.
- blendalpha: drawn twice. First the G-buffer cutoff pass at a fixed 0.9931,
  so the solid part is lit and writes depth like any opaque surface; then,
  after lighting, the same mesh forward-shaded (1100) and blended
  src*a + dst*(1-a) with a = texture alpha * colour-filter alpha, depth
  test "greater" so only what lies in front of the solid part is blended.
- add: one forward pass after lighting, src*a + dst (eye tears in the
  captured frame: SrcAlpha/One, no depth write). The AQP's own source and
  destination factors are the D3D11 blend enums; a few accessories use
  One/One, which adds the colour whatever its alpha.
- modulate: Zero/SrcColor, dst * src: what is behind is tinted by the colour.

Blender gets one surface per object, so blendalpha becomes a Blended
material whose alpha is raised to 1 where the game's first pass keeps the
pixel. The game draws both faces and writes depth in its blended pass, so a
sleeve shows its front and back layers (two layers of the shirt's 0.68 read
as 0.9); transparency overlap keeps those layers in Blender too.
"""
from .translations import report as _report


import bpy

from . import classes, shadow_preview

OPACITY = "pso2_opacity"
SMOOTH = "pso2_smooth_alpha"
TAG = "pso2_opacity_control"
SOURCE_BLEND = "pso2_source_blend_type"
GAME_TAG = "pso2_game_alpha"
OUTPUT_TAG = "pso2_game_blend_output"
SOURCE_FACTORS = "pso2_source_blend_factors"
# D3D11_BLEND values as the AQP stores them
BLEND_ONE = 2
BLENDED_TYPES = ("blendalpha", "add", "modulate")

# The cutoff of blendalpha's G-buffer pass (u_BlendRate.w in the captured
# frame), independent of the AQP's own cutoff.
BLEND_CORE_CUTOFF = 0.9931


def register_properties():
    setattr(bpy.types.Material, OPACITY, bpy.props.FloatProperty(
        name="Opacity", description="Texture alpha multiplied by this opacity",
        min=0, max=1, default=1, subtype="FACTOR", translation_context="PSO2Tools"))
    setattr(bpy.types.Material, SMOOTH, bpy.props.BoolProperty(
        name="Continuous Alpha",
        description="Keep fractional texture alpha instead of the PSO2 alpha cutoff",
        default=False, translation_context="PSO2Tools"))


def game_blend(material):
    """The source blend type of a PSO2 material, or "" when unknown."""
    return str(material.get(SOURCE_BLEND, "")) if material else ""


def _uses_shader_to_rgb(tree, seen=None):
    seen = set() if seen is None else seen
    if tree is None or tree.name in seen:
        return False
    seen.add(tree.name)
    return any(n.bl_idname == "ShaderNodeShaderToRGB"
               or _uses_shader_to_rgb(getattr(n, "node_tree", None), seen)
               for n in tree.nodes)


def _blended_tree(tree):
    """A copy of a PSO2 group without Shader to RGB, for Blended materials.

    In a Blended material EEVEE renders the whole surface flat white as soon
    as any Shader to RGB is in the tree, even on a branch the game-shading
    switch leaves unused. That node only measures the sun's cast shadow for
    game shading (PSO2 Game Shadow), so the copy takes the sun as unshadowed
    there; Blender shading keeps its own shadows.
    """
    name = tree.name + " (Blended)"
    if copy := bpy.data.node_groups.get(name):
        return copy
    copy = tree.copy()
    copy.name = name
    for node in list(copy.nodes):
        inner = getattr(node, "node_tree", None)
        if node.bl_idname == "ShaderNodeShaderToRGB" or not _uses_shader_to_rgb(inner):
            continue
        for output in node.outputs:
            for link in list(output.links):
                lit = copy.nodes.new("ShaderNodeValue")
                lit.name = lit.label = "Unshadowed (Blended)"
                lit.outputs[0].default_value = 1.0
                lit.location = node.location
                copy.links.new(lit.outputs[0], link.to_socket)
        copy.nodes.remove(node)
    return copy


def source_factor(material):
    """The AQP's source blend factor (D3D11_BLEND), 5 (SrcAlpha) when unknown."""
    factors = material.get(SOURCE_FACTORS) if material else None
    return int(factors[0]) if factors else 5


def _forward_1100_tree(tree):
    """Use 1100 forward lighting for the fractional-alpha pass only.

    Solid core pixels retain the existing deferred lighting. This changes
    neither the source alpha graph nor the renderer's layer/depth policy.
    """
    if tree.get("pso2_1100_forward_v1"):
        return tree
    name = tree.name + " (1100 Forward v1)"
    if copy := bpy.data.node_groups.get(name):
        return copy
    copy = tree.copy()
    copy.name = name
    old = next((n for n in copy.nodes if n.bl_idname == "ShaderNodePso2GameLight"), None)
    emission = copy.nodes.get("Game Light")
    gi = next((n for n in copy.nodes if n.type == "GROUP_INPUT"), None)
    if old is None or emission is None or gi is None:
        bpy.data.node_groups.remove(copy)
        return tree
    forward = copy.nodes.new("ShaderNodePso2ForwardLight")
    forward.location = old.location
    for socket in old.inputs:
        target = forward.inputs.get(socket.name)
        if target is None:
            continue
        target.default_value = socket.default_value
        for link in socket.links:
            copy.links.new(link.from_socket, target)
    core = copy.nodes.new("ShaderNodeMath")
    core.operation = "GREATER_THAN"
    core.inputs[1].default_value = BLEND_CORE_CUTOFF - 1e-6
    copy.links.new(gi.outputs["Alpha"], core.inputs[0])
    mix = copy.nodes.new("ShaderNodeMixRGB")
    mix.label = "1100 forward / deferred solid core"
    copy.links.new(core.outputs[0], mix.inputs[0])
    copy.links.new(forward.outputs["Color"], mix.inputs[1])
    copy.links.new(old.outputs["Color"], mix.inputs[2])
    copy.links.new(mix.outputs[0], emission.inputs["Color"])
    copy["pso2_1100_forward_v1"] = True
    return copy


def apply_render_method(material):
    """Blended for what the game draws after lighting, over what is behind."""
    if game_blend(material) not in BLENDED_TYPES:
        return
    material.surface_render_method = "BLENDED"
    material.use_transparency_overlap = True
    for node in material.node_tree.nodes:
        tree = getattr(node, "node_tree", None)
        if node.bl_idname.startswith("ShaderNodePso2") and _uses_shader_to_rgb(tree):
            node.node_tree = _blended_tree(tree)
        if node.bl_idname == "ShaderNodePso2Ngs" and game_blend(material) == "blendalpha":
            node.node_tree = _forward_1100_tree(node.node_tree)


# The fade table of the 1100ga/1100ta shaders: a pixel survives while the
# colour-filter alpha (here: Opacity) is at least table[(x & 3) << 2 | (y & 3)] / 17.
FADE_TABLE = (1, 9, 3, 11, 13, 5, 15, 7, 4, 12, 2, 10, 16, 8, 14, 6)
# The table is stored as whole steps (1..16): the GPU keeps a float image at
# half precision, where 16/17 rounds above itself and dropped a pixel.
FADE_IMAGE = "PSO2 Fade Pattern 4x4 v2"
FADE_GROUP = "PSO2 Fade Pattern v3"


def _fade_image():
    image = bpy.data.images.get(FADE_IMAGE)
    if image is None:
        image = bpy.data.images.new(FADE_IMAGE, 4, 4, alpha=False, float_buffer=True)
        image.colorspace_settings.name = "Non-Color"
        pixels = []
        for row in range(4):          # Blender stores the bottom row first
            for column in range(4):
                value = float(FADE_TABLE[(column << 2) | row])
                pixels += [value, value, value, 1.0]
        image.pixels[:] = pixels
        image.pack()
    return image


def _fade_group(scene):
    """Opacity -> 1 where the game's screen pattern keeps the pixel, else 0.

    Pixels come from the window coordinate times the render resolution, so the
    pattern sits on pixels in renders and camera views; a viewport whose size
    differs from the render resolution shows it scaled.
    """
    group = bpy.data.node_groups.get(FADE_GROUP)
    if group is not None:
        return group
    group = bpy.data.node_groups.new(FADE_GROUP, "ShaderNodeTree")
    group.interface.new_socket("Opacity", in_out="INPUT", socket_type="NodeSocketFloat")
    group.interface.new_socket("Keep", in_out="OUTPUT", socket_type="NodeSocketFloat")
    n, l = group.nodes, group.links
    gi, go = n.new("NodeGroupInput"), n.new("NodeGroupOutput")
    coords = n.new("ShaderNodeTexCoord")
    # Pixel (x, y) counted from the top-left like the game's SV_Position:
    # window * (width, -height) + (0, height).
    size = n.new("ShaderNodeCombineXYZ")
    size.name = "Render Size"
    top = n.new("ShaderNodeCombineXYZ")
    top.name = "Render Top"
    for node, axis, prop, sign in ((size, "X", "resolution_x", ""), (size, "Y", "resolution_y", "-"),
                                   (top, "Y", "resolution_y", "")):
        curve = node.inputs[axis].driver_add("default_value")
        curve.driver.type = "SCRIPTED"
        curve.driver.expression = sign + "r * p / 100"
        for name, path in (("r", "render." + prop), ("p", "render.resolution_percentage")):
            var = curve.driver.variables.new()
            var.name = name
            var.targets[0].id_type = "SCENE"
            var.targets[0].id = scene
            var.targets[0].data_path = path
    pixel = n.new("ShaderNodeVectorMath"); pixel.operation = "MULTIPLY_ADD"
    whole = n.new("ShaderNodeVectorMath"); whole.operation = "FLOOR"
    cell = n.new("ShaderNodeVectorMath"); cell.operation = "WRAP"
    cell.inputs[1].default_value = (4, 4, 4); cell.inputs[2].default_value = (0, 0, 0)
    centre = n.new("ShaderNodeVectorMath"); centre.operation = "MULTIPLY_ADD"
    centre.inputs[1].default_value = (0.25, 0.25, 0.25); centre.inputs[2].default_value = (0.125, 0.125, 0)
    table = n.new("ShaderNodeTexImage")
    table.image = _fade_image(); table.interpolation = "Closest"; table.extension = "REPEAT"
    steps = n.new("ShaderNodeMath"); steps.operation = "MULTIPLY"
    steps.inputs[1].default_value = 17.0
    margin = n.new("ShaderNodeMath"); margin.operation = "SUBTRACT"
    keep = n.new("ShaderNodeMath"); keep.operation = "GREATER_THAN"
    keep.inputs[1].default_value = -1e-3
    l.new(coords.outputs["Window"], pixel.inputs[0]); l.new(size.outputs[0], pixel.inputs[1])
    l.new(top.outputs[0], pixel.inputs[2])
    l.new(pixel.outputs[0], whole.inputs[0]); l.new(whole.outputs[0], cell.inputs[0])
    l.new(cell.outputs[0], centre.inputs[0]); l.new(centre.outputs[0], table.inputs["Vector"])
    l.new(gi.outputs["Opacity"], steps.inputs[0]); l.new(steps.outputs[0], margin.inputs[0])
    l.new(table.outputs["Color"], margin.inputs[1])
    l.new(margin.outputs[0], keep.inputs[0]); l.new(keep.outputs[0], go.inputs["Keep"])
    return group


def _tagged(node, name, location):
    node.name = node.label = name
    node[GAME_TAG] = 1
    node.location = location
    return node


def _game_rules(material, tree, source, location):
    """The game's alpha for this blend type, and the factor the opacity
    control multiplies it by (None: keep the plain Opacity driver).

    Fading: the G-buffer passes cut the surface with the screen pattern
    while the blended pass multiplies its alpha. Continuous Alpha keeps the
    plain multiplication instead of the pattern.
    """
    from .shaders import builder

    blend = game_blend(material)
    x, y = location
    if blend == "add" and source_factor(material) == BLEND_ONE:
        # One/One: the colour is added whatever the texture alpha says.
        one = _tagged(tree.nodes.new("ShaderNodeValue"), "PSO2 Additive Source", (x - 180, y))
        one.outputs[0].default_value = 1.0
        return one.outputs[0], None
    if blend not in ("opaque", "hollow", "blendalpha"):
        return source, None
    opacity = _tagged(tree.nodes.new("ShaderNodeValue"), "PSO2 Opacity Value", (x - 540, y - 160))
    builder.add_driver(opacity.outputs[0], "default_value", "MATERIAL", material, OPACITY)
    pattern = _tagged(tree.nodes.new("ShaderNodeGroup"), "PSO2 Fade Pattern", (x - 360, y - 160))
    pattern.node_tree = _fade_group(bpy.context.scene)
    tree.links.new(opacity.outputs[0], pattern.inputs["Opacity"])
    if blend == "opaque":
        one = _tagged(tree.nodes.new("ShaderNodeValue"), "PSO2 Opaque Alpha", (x - 180, y))
        one.outputs[0].default_value = 1.0
        source = one.outputs[0]
    if blend == "blendalpha" and source is not None:
        core = _tagged(tree.nodes.new("ShaderNodeMath"), "PSO2 Solid Part", (x - 540, y))
        core.operation = "GREATER_THAN"
        # GREATER_THAN is strict; the game keeps alpha >= the cutoff.
        core.inputs[1].default_value = BLEND_CORE_CUTOFF - 1e-6
        kept = _tagged(tree.nodes.new("ShaderNodeMath"), "PSO2 Solid Part Kept", (x - 360, y))
        kept.operation = "MULTIPLY"
        soft = _tagged(tree.nodes.new("ShaderNodeMath"), "PSO2 Soft Part", (x - 360, y + 160))
        soft.operation = "MULTIPLY"
        both = _tagged(tree.nodes.new("ShaderNodeMath"), "PSO2 Blended Alpha", (x - 180, y))
        both.operation = "MAXIMUM"
        tree.links.new(source, core.inputs[0])
        tree.links.new(core.outputs[0], kept.inputs[0])
        tree.links.new(pattern.outputs["Keep"], kept.inputs[1])
        tree.links.new(source, soft.inputs[0])
        tree.links.new(opacity.outputs[0], soft.inputs[1])
        tree.links.new(kept.outputs[0], both.inputs[0])
        tree.links.new(soft.outputs[0], both.inputs[1])
        # Where the pattern removes the solid part, the blended pass fills it
        # with alpha * opacity: max(solid * keep, alpha * opacity).
        unit = _tagged(tree.nodes.new("ShaderNodeValue"), "PSO2 Opacity Applied", (x - 180, y - 160))
        unit.outputs[0].default_value = 1.0
        return both.outputs[0], unit.outputs[0]
    fade = _tagged(tree.nodes.new("ShaderNodeMix"), "PSO2 Fade", (x - 180, y - 160))
    fade.data_type = "FLOAT"
    builder.add_driver(fade.inputs["Factor"], "default_value", "MATERIAL", material, SMOOTH)
    tree.links.new(pattern.outputs["Keep"], fade.inputs["A"])
    tree.links.new(opacity.outputs[0], fade.inputs["B"])
    return source, fade.outputs["Result"]


def _texture_alpha(target):
    """The diffuse texture's alpha socket, for rebuilding an older rule set."""
    for node in target.id_data.nodes:
        if node.bl_idname == "ShaderNodeTexImage" and node.name == "Diffuse":
            return node.outputs["Alpha"]
    return None


def alpha_nodes(material):
    if not material or not material.use_nodes or not material.node_tree:
        return []
    return [node for node in material.node_tree.nodes
            if node.bl_idname.startswith("ShaderNodePso2")
            and "BSDF" in node.outputs and "Alpha" in node.inputs]


def _has_game_alpha(material):
    if game_blend(material) in ("add", "modulate"):
        return any(n.get(OUTPUT_TAG) == 1 for n in material.node_tree.nodes)
    if game_blend(material) not in ("opaque", "hollow", "blendalpha"):
        return True
    return any(n.get(GAME_TAG) == 1 and n.name.startswith("PSO2 Fade Pattern")
               for n in material.node_tree.nodes)


def is_connected(material):
    targets = alpha_nodes(material)
    return bool(targets) and all(
        node.inputs["Alpha"].links
        and node.inputs["Alpha"].links[0].from_node.get(TAG) == 1
        for node in targets) and _has_game_alpha(material)


def connect(material):
    """Idempotently connect only the material's PSO2 surface alpha sockets."""
    from . import scene_props
    from .shaders import attributes, builder

    targets = alpha_nodes(material)
    # Validate before changing any link. A hand-edited threshold must not be
    # overwritten under the assumption that it is the importer's driver.
    for node in targets:
        threshold = node.inputs.get("Alpha Threshold")
        if threshold is None:
            continue
        if threshold.is_linked:
            raise ValueError("Alpha Threshold has a custom link; retain or remove it explicitly")
        path = threshold.path_from_id("default_value")
        animation = material.node_tree.animation_data
        curve = next((f for f in animation.drivers if f.data_path == path), None) if animation else None
        if curve:
            expression = "".join(curve.driver.expression.split())
            expected = scene_props.ALPHA_THRESHOLD + "/255"
            known = {expected, expected + "*(1-" + SMOOTH + ")"}
            variables = tuple(curve.driver.variables)
            paths = {scene_props.ALPHA_THRESHOLD, SMOOTH}
            if (curve.driver.type != "SCRIPTED" or expression not in known
                    or not variables or not all(
                        variable.type == "SINGLE_PROP"
                        and variable.targets[0].id == material
                        and variable.targets[0].data_path in paths
                        for variable in variables)):
                raise ValueError("Alpha Threshold has a custom driver")
    tree = material.node_tree
    upgrade = not _has_game_alpha(material)
    for target in targets:
        socket = target.inputs["Alpha"]
        if upgrade and socket.links and socket.links[0].from_node.get(TAG) == 1:
            # Connected before the game's blend rules existed: put them in
            # front of the existing opacity control.
            control = socket.links[0].from_node
            for node in [n for n in tree.nodes if n.get(GAME_TAG) == 1]:
                tree.nodes.remove(node)   # an earlier, incomplete rule set
            source = (control.inputs[0].links[0].from_socket if control.inputs[0].links
                      else _texture_alpha(target))
            ruled, factor = _game_rules(material, tree, source,
                                        (control.location.x - 180, control.location.y))
            if ruled is not None and ruled is not source:
                tree.links.new(ruled, control.inputs[0])
            if factor is not None:
                tree.links.new(factor, control.inputs[1])
        if not socket.links or socket.links[0].from_node.get(TAG) != 1:
            original = socket.links[0].from_socket if socket.links else None
            original, factor = _game_rules(material, tree, original,
                                           (target.location.x - 360, target.location.y - 250))
            control = tree.nodes.new("ShaderNodeMath")
            control.name = "PSO2 Opacity / " + target.name
            control.label = "Texture Alpha × Opacity"
            control[TAG] = 1
            control.operation = "MULTIPLY"
            control.use_clamp = True
            control.location = (target.location.x - 180, target.location.y - 250)
            if original:
                tree.links.new(original, control.inputs[0])
            else:
                control.inputs[0].default_value = socket.default_value
            builder.add_driver(control.inputs[1], "default_value", "MATERIAL", material, OPACITY)
            if factor is not None:
                tree.links.new(factor, control.inputs[1])
            tree.links.new(control.outputs[0], socket)
        if threshold := target.inputs.get("Alpha Threshold"):
            attributes.add_alpha_threshold(threshold, material)
    _blend_output(material, targets)
    return len(targets)


def _blend_output(material, targets):
    """What add and modulate do to what is behind, at the material output.

    The surface already shows a * colour over (1 - a) of the background.
    Adding a transparent closure of a brings the background back to full,
    so the result is background + a * colour, the game's additive pass.
    Modulate replaces the surface with a transparent closure tinted by
    the texture colour: background * colour.
    """
    from .shaders import builder

    blend = game_blend(material)
    tree = material.node_tree
    if blend not in ("add", "modulate") or not targets:
        return
    if any(n.get(OUTPUT_TAG) == 1 for n in tree.nodes):
        return
    output = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeOutputMaterial"
                   and n.is_active_output), None)
    if output is None or not output.inputs["Surface"].links:
        return
    surface = output.inputs["Surface"].links[0].from_socket
    x, y = output.location
    output.location = (x + 400, y)

    def mark(node, name, location):
        node.name = node.label = name
        node[OUTPUT_TAG] = 1
        node.location = location
        return node

    clear = mark(tree.nodes.new("ShaderNodeBsdfTransparent"), "PSO2 Background Kept", (x, y - 160))
    if blend == "add":
        alpha = targets[0].inputs["Alpha"]
        if alpha.links:
            tree.links.new(alpha.links[0].from_socket, clear.inputs["Color"])
        else:
            value = alpha.default_value
            clear.inputs["Color"].default_value = (value, value, value, 1)
        added = mark(tree.nodes.new("ShaderNodeAddShader"), "PSO2 Additive", (x + 200, y))
        tree.links.new(surface, added.inputs[0])
        tree.links.new(clear.outputs["BSDF"], added.inputs[1])
        tree.links.new(added.outputs["Shader"], output.inputs["Surface"])
        return
    tint = mark(tree.nodes.new("ShaderNodeMix"), "PSO2 Modulate", (x - 200, y - 160))
    tint.data_type = "RGBA"
    colour_in = [i for i in tint.inputs if i.type == "RGBA"]
    colour_in[0].default_value = (1, 1, 1, 1)
    builder.add_driver(tint.inputs["Factor"], "default_value", "MATERIAL", material, OPACITY)
    diffuse = next((n for n in tree.nodes if n.bl_idname == "ShaderNodeTexImage"
                    and n.name == "Diffuse"), None)
    if diffuse:
        tree.links.new(diffuse.outputs["Color"], colour_in[1])
    tree.links.new(next(o for o in tint.outputs if o.type == "RGBA"), clear.inputs["Color"])
    tree.links.new(clear.outputs["BSDF"], output.inputs["Surface"])


@classes.register
class PSO2_OT_SetupTransparency(bpy.types.Operator):
    """Connect opacity controls to this material's existing PSO2 alpha inputs"""
    bl_idname = "pso2.setup_transparency"
    bl_label = "Enable Transparency Controls"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(alpha_nodes(context.material))

    def execute(self, context):
        material = context.material
        try:
            count = connect(material)
            if not count:
                raise ValueError("This shader has no supported surface alpha input")
        except ValueError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        apply_render_method(material)
        self.report({"INFO"}, _report('Transparency controls connected; use Material Preview or Rendered'))
        return {"FINISHED"}
