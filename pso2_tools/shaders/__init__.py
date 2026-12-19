import bpy

from .. import scene_props
from . import (
    builder,
    shader_0100,
    shader_1100,
    shader_1101,
    shader_1102,
    shader_1103,
    shader_1104,
    shader_1105,
    shader_1107,
    shader_1108,
    shader_1109,
    shader_1110,
    shader_1117,
    types,
)


def build_material(
    context: bpy.types.Context,
    material: bpy.types.Material,
    data: types.ShaderData,
):
    if cls := _get_builder(data):
        bld = cls(material, data)
        bld.build(context)

    _update_material_settings(material, data)
    if cls and cls.render_method:
        material.surface_render_method = cls.render_method
    from .. import transparency

    material[transparency.SOURCE_BLEND] = data.material.blend_type
    material[transparency.SOURCE_FACTORS] = (
        data.material.source_alpha, data.material.dest_alpha)
    transparency.connect(material)
    transparency.apply_render_method(material)


def _update_material_settings(material: bpy.types.Material, data: types.ShaderData):
    setattr(material, scene_props.ALPHA_THRESHOLD, data.material.alpha_cutoff)

    # TODO: BLENDED looks better for models with translucent materials, but it
    # causes some meshes that are behind transparent meshes to not appear at all,
    # such as in Twilight Tenzan [Se]. Using DITHERED for everything for now,
    # since that doesn't have transparency ordering issues.
    material.surface_render_method = "DITHERED"

    if data.material.blend_type in ("add", "blendalpha", "hollow"):
        material.use_transparency_overlap = True
    else:
        material.use_transparency_overlap = False

    match data.material.two_sided:
        case 0:
            material.use_backface_culling = True

        case 1:
            material.use_backface_culling = False

        case 2:
            # Not sure what 2 means. Some models look wrong unless culling is on though.
            material.use_backface_culling = True


def _get_builder(data: types.ShaderData) -> type[builder.ShaderBuilder] | None:
    _, vertex = data.material.shaders
    shader_id = int(vertex)

    match shader_id:
        case 100:
            # Classic default
            return shader_0100.Shader0100

        # case 101:
        #     # Classic face
        #     return shader_0101.Shader0101

        case 1100:
            # NGS default
            return shader_1100.Shader1100

        case 1101:
            # NGS horn/teeth/anime face
            return shader_1101.Shader1101

        case 1102:
            # NGS skin
            return shader_1102.Shader1102

        case 1103:
            # NGS hair
            return shader_1103.Shader1103

        case 1104:
            # NGS eye
            return shader_1104.Shader1104

        case 1105:
            # NGS eye tear
            return shader_1105.Shader1105

        # case 1106:
        #     # NGS fur?
        #     return shader_1106.Shader1106

        case 1107:
            # NGS eyelash
            return shader_1107.Shader1107

        case 1108:
            # NGS eyebrow
            return shader_1108.Shader1108

        case 1109:
            # NGS ear?
            return shader_1109.Shader1109

        case 1110:
            # NGS default with decal
            return shader_1110.Shader1110

        case 1117:
            # NGS skin with decal
            return shader_1117.Shader1117

        case 1125:
            # NGS eyelash shadow: a black band with a soft alpha, cut from
            # the face's own texture set and laid under the upper lid. The
            # default builder's colour mix paints skin over the black, which
            # puts a brown film over the eyes; the face's multiply keeps it
            # a shadow.
            return shader_1101.Shader1101

        # case 1119:
        #     # NGS unknown (feathers?)
        #     return shader_1119.Shader1119

        # case 1124:
        #     # NGS ear hair?
        #     return shader_1124.Shader1124

        case x if x < 1000:
            return shader_0100.Shader0100

        case _:
            return shader_1100.Shader1100
