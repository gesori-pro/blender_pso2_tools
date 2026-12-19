import re

import bpy

from .. import classes, colors, material, scene_props, transparency

MAT_RE = re.compile(r"^\(\d+p,\d+\)")


@classes.register
class PSO2AppearancePanel(bpy.types.Panel):
    bl_idname = "OBJECT_PT_pso2_appearance"
    bl_label = "PSO2 Appearance"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "scene"

    @classmethod
    def poll(cls, context):
        return any(mat for mat in bpy.data.materials if MAT_RE.match(mat.name))

    def draw(self, context):
        assert self.layout is not None

        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop(context.scene, scene_props.HIDE_INNERWEAR)
        layout.prop(context.scene, scene_props.MUSCULARITY)

        header, body = layout.panel("PSO2_appearance_skin_repair", default_closed=True)
        header.label(text="Skin Material Repair", icon="MATERIAL", text_ctxt="PSO2Tools")
        if body:
            body.label(text="Select meshes with NGS body skin materials (1102).", text_ctxt="PSO2Tools")
            body.operator("pso2.check_skin_materials", icon="VIEWZOOM")
            body.operator("pso2.repair_skin_materials", icon="FILE_REFRESH")
            body.label(text="Original materials are kept as backups.", text_ctxt="PSO2Tools")

        header, body = layout.panel("PSO2_appearance_colors", default_closed=True)
        header.label(text="Colors", icon="COLOR", text_ctxt="PSO2Tools")
        if body:
            body.use_property_split = False

            grid = body.grid_flow(columns=3)

            for channel in colors.COLOR_CHANNELS.values():
                grid.prop(context.scene, channel.custom_property_name)

        header, body = layout.panel(
            "PSO2_appearance_game_lighting", default_closed=True
        )
        header.label(text="Game Lighting", icon="LIGHT_SUN", text_ctxt="PSO2Tools")
        if body:
            body.prop(context.scene, scene_props.GAME_SHADING)
            body.prop(context.scene, scene_props.EXPOSURE)
            body.prop(context.scene, scene_props.HEADLIGHT)
            body.prop(context.scene, scene_props.ENVIRONMENT_COLOR)
            body.operator("pso2.setup_game_lighting", icon="WORLD")

        # Everything above is applied at draw time, so a model taken out of
        # Blender loses it. Baking is where that gets frozen into textures.
        header, body = layout.panel("PSO2_appearance_bake", default_closed=True)
        header.label(text="Bake Textures", icon="TEXTURE", text_ctxt="PSO2Tools")
        if body:
            body.label(text="Bakes the selected objects' materials.", text_ctxt="PSO2Tools")
            body.operator("pso2.bake_textures", icon="RENDER_STILL")


@classes.register
class PSO2MaterialPanel(bpy.types.Panel):
    bl_idname = "OBJECT_PT_pso2_material"
    bl_label = "PSO2 Settings"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        # Show only for materials whose names match the expected form
        return bool(
            context.material and material.FBX_MATERIAL_RE.match(context.material.name)
        )

    def draw(self, context):
        assert self.layout is not None

        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        layout.prop(context.material, scene_props.ALPHA_THRESHOLD)

        box = layout.box()
        box.label(text='Transparency', icon="MATERIAL", text_ctxt="PSO2Tools")
        if not transparency.alpha_nodes(context.material):
            box.label(text='This shader handles its own alpha', text_ctxt="PSO2Tools")
            return
        if not transparency.is_connected(context.material):
            box.operator("pso2.setup_transparency", text='Enable Transparency Controls', text_ctxt="PSO2Tools")
            return
        box.prop(context.material, transparency.SMOOTH, text='Continuous Alpha', text_ctxt="PSO2Tools")
        box.prop(context.material, transparency.OPACITY, text='Opacity', text_ctxt="PSO2Tools")
        box.prop(context.material, "surface_render_method", text='EEVEE Render Method', text_ctxt="PSO2Tools")
        if context.material.surface_render_method == "BLENDED":
            box.prop(context.material, "use_transparency_overlap", text='Transparency Overlap', text_ctxt="PSO2Tools")
            box.label(text='If the material turns white, use Dithered', icon="INFO", text_ctxt="PSO2Tools")
        box.prop(context.material, "use_backface_culling", text='Backface Culling', text_ctxt="PSO2Tools")
        box.label(text='View in Material Preview or Rendered mode', text_ctxt="PSO2Tools")
