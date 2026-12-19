"""Composite selected salon paints on the existing skin and innerwear shaders."""

from dataclasses import dataclass, field

import bpy

from ..colors import ColorMapping
from ..material import TextureSet

from . import builder
from .colorize import ShaderNodePso2Colorize
from .colors import ShaderNodePso2Colorchannels


@dataclass
class CharacterLayers:
    skin: list[bpy.types.Image] = field(default_factory=list)
    innerwear: list[bpy.types.Image] = field(default_factory=list)
    paints: dict[int, tuple[TextureSet, ColorMapping, bool]] = field(default_factory=dict)
    order: tuple[int, ...] = (0, 1, 2)
    hide_innerwear: bool = False
    skin_wet: float | None = None
    eyebrow_density: int = 0


def apply_surface(tree, appearance: CharacterLayers, shader):
    """Apply salon material parameters only to this character's new nodes."""
    if appearance.skin_wet is not None:
        for node in tree.nodes:
            if node.bl_idname == "ShaderNodePso2NgsSkin":
                node.inputs["Skin Wet"].default_value = appearance.skin_wet

    if shader == "1108" and appearance.eyebrow_density:
        # 1108 applies saturate(alpha * (u_MatDiffuse.w + u_MatDiffuse.x))
        # before both the solid cutoff and the translucent pass.
        diffuse = tree.nodes["Diffuse"]
        alpha = diffuse.outputs["Alpha"]
        targets = [link.to_socket for link in alpha.links]
        density = tree.nodes.new("ShaderNodeMath")
        density.name = density.label = "Eyebrow Density"
        density.location = (diffuse.location.x + 300, diffuse.location.y + 100)
        density.operation = "MULTIPLY"
        density.use_clamp = True
        density.inputs[1].default_value = 1 + max(-100, min(100, appearance.eyebrow_density)) / 100
        tree.links.new(alpha, density.inputs[0])
        for target in targets:
            tree.links.new(density.outputs[0], target)


def mix_over_input(frame, target, color, factor, name, y):
    """Insert a mix into a connected shader input, preserving its upstream nodes."""
    if not target.is_linked:
        return
    previous = target.links[0].from_socket
    mix = frame.add_node(bpy.types.ShaderNodeMix, (24, y), name=name)
    mix.data_type = "RGBA" if target.type == "RGBA" else "FLOAT"
    frame.add_link(previous, mix.inputs["A"])
    frame.add_link(color, mix.inputs["B"])
    frame.add_link(factor, mix.inputs["Factor"])
    frame.add_link(mix.outputs["Result"], target)


def _paint_maps(frame, textures, colors, uv):
    maps = {}
    for index, (key, label) in enumerate(
        (
            ("diffuse", "Diffuse"),
            ("layer", "Layer"),
            ("mask", "Color Mask"),
            ("normal", "Normal Map"),
            ("multi", "Multi Map"),
        )
    ):
        image = getattr(textures, key)
        if image is None:
            continue
        node = frame.add_node(
            bpy.types.ShaderNodeTexImage,
            (0, -6 * index),
            name=f"{frame.frame.name} {label}",
        )
        node.image = image
        if uv is not None:
            frame.add_link(uv, node.inputs["Vector"])
        maps[key] = node

    color = maps["diffuse"].outputs["Color"]
    if "mask" in maps and colors.get_used_colors():
        tint = frame.add_node(ShaderNodePso2Colorize, (12, 0))
        channels = frame.add_node(ShaderNodePso2Colorchannels, (6, -9))
        frame.add_link(color, tint.inputs["Input"])
        frame.add_link(maps["mask"].outputs["Color"], tint.inputs["Mask RGB"])
        frame.add_link(maps["mask"].outputs["Alpha"], tint.inputs["Mask A"])
        for i, channel in enumerate(
            (colors.red, colors.green, colors.blue, colors.alpha), 1
        ):
            frame.add_color_link(channel, channels, tint.inputs[f"Color {i}"])
        tint.set_colors_used(colors)
        color = tint.outputs["Result"]

    alpha = maps["diffuse"].outputs["Alpha"]
    diffuse_factor = normal_factor = multi_factor = alpha
    if "layer" in maps:
        split = frame.add_node(bpy.types.ShaderNodeSeparateColor, (8, -5))
        frame.add_link(maps["layer"].outputs["Color"], split.inputs["Color"])
        # Preserve the three independent coverage maps. In particular, a
        # body highlight can have an almost empty albedo mask.
        diffuse_factor, normal_factor, multi_factor = split.outputs[:3]

    output = {"Diffuse": (color, diffuse_factor)}
    for key, rgb, alpha in (
        ("normal", "Normal", "Normal A"),
        ("multi", "Multi RGB", "Multi A"),
    ):
        if key in maps:
            factor = normal_factor if key == "normal" else multi_factor
            output[rgb] = maps[key].outputs["Color"], factor
            output[alpha] = maps[key].outputs["Alpha"], factor
    return output


def apply(tree, appearance: CharacterLayers, *, classic=False):
    nodes = tree.nodes
    if appearance.hide_innerwear:
        show = nodes["Innerwear Alpha" if classic else "Show Innerwear"]
        socket = show.inputs["Value"]
        if socket.is_linked:
            source = socket.links[0].from_socket
            visible = nodes.new("ShaderNodeMath")
            visible.operation = "MULTIPLY"
            visible.name = visible.label = "Salon Innerwear Visibility"
            visible.location = (show.location.x - 200, show.location.y - 200)
            visible.inputs[1].default_value = 0.0
            tree.links.new(source, visible.inputs[0])
            tree.links.new(visible.outputs[0], socket)
    # The saved list starts with the highest priority. Build from the skin up.
    above_inner = False
    uv = nodes["Innerwear UV Rescale"].outputs[1] if classic else None
    for depth, slot in enumerate(reversed(appearance.order)):
        if slot == 0:
            above_inner = True
            continue
        if slot not in appearance.paints:
            continue
        textures, colors, is_ngs = appearance.paints[slot]
        if textures.diffuse is None or is_ngs == classic:
            continue
        frame = builder.NodeTreeBuilder(tree).add_group(
            f"Body Paint {slot}", (-8, -62 - 48 * depth)
        )
        outputs = _paint_maps(frame, textures, colors, uv)
        if classic:
            _apply_classic(frame, outputs, above_inner)
            continue
        # The two BSDFs stay separate so skin scattering, opacity, and the
        # existing hide-innerwear control survive. A higher paint covers both.
        targets = [nodes["PSO2 NGS Skin"]]
        if above_inner:
            targets.append(nodes["PSO2 NGS"])
        for j, target in enumerate(targets):
            for i, (key, (source, factor)) in enumerate(outputs.items()):
                mix_over_input(
                    frame,
                    target.inputs[key],
                    source,
                    factor,
                    f"{frame.frame.name} {j} {key}",
                    -4 * (5 * j + i),
                )


def _apply_classic(frame, outputs, above_inner):
    nodes = frame.tree.nodes
    # The green channel delimits exposed skin on a classic clothing mesh.
    # Its diffuse already has a separate skin branch. The normal and multi
    # branches cover the whole outfit and need the additional skin mask.
    target = (
        nodes["Diffuse Mix"].inputs["B"]
        if above_inner
        else nodes["Skin Color"].inputs["A"]
    )
    color, factor = outputs["Diffuse"]
    mix_over_input(frame, target, color, factor, f"{frame.frame.name} Skin", 0)
    masks = {}
    for i, (key, mix_name, channel) in enumerate(
        (
            ("Normal", "Normal Map Mix", "Color"),
            ("Multi RGB", "Multi Map Mix", "Color"),
            ("Multi A", "Multi Map Mix", "Alpha"),
        )
    ):
        if key not in outputs:
            continue
        source, coverage = outputs[key]
        if coverage not in masks:
            mask = frame.add_node(bpy.types.ShaderNodeMath, (14, -12 - 4 * i))
            mask.operation = "MULTIPLY"
            frame.add_link(coverage, mask.inputs[0])
            frame.add_link(nodes["Multi Map RGB"].outputs["Green"], mask.inputs[1])
            masks[coverage] = mask.outputs[0]
        mix = nodes[mix_name]
        # Above innerwear the next stage is the final material. Below it,
        # the original innerwear mix continues to occlude the paint.
        target = (
            nodes["PSO2 Classic"].inputs[key]
            if above_inner
            else mix.inputs[f"{channel} 1"]
        )
        mix_over_input(
            frame,
            target,
            source,
            masks[coverage],
            f"{frame.frame.name} {key}",
            -5 * (i + 1),
        )
