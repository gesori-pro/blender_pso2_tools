from pathlib import Path
from typing import cast

import bpy
from bpy_extras.io_utils import ExportHelper, axis_conversion, orientation_helper
from mathutils import Matrix

from . import classes, export_model


# https://github.com/nutti/fake-bpy-module/issues/376
@classes.register
@orientation_helper(axis_forward="-Z", axis_up="Y")  # type: ignore
class PSO2_OT_ExportAqp(bpy.types.Operator, ExportHelper):  # type: ignore
    """Write a PSO2 AQP file"""

    bl_label = "Export AQP"
    bl_idname = "pso2.export_aqp"
    bl_options = {"UNDO", "PRESET"}

    filename_ext = ".aqp"
    filter_glob: bpy.props.StringProperty(default="*.aqp", options={"HIDDEN"})

    game_version: bpy.props.EnumProperty(
        name="Game Version",
        items=[
            ("NGS", "NGS", "Export for PSO2 NGS"),
            ("CLASSIC", "Classic", "Export for PSO2 classic"),
        ],
        default="NGS", translation_context="PSO2Tools",
    )
    overwrite_aqn: bpy.props.BoolProperty(
        name="Overwrite .aqn",
        description="If a .aqn file with the same name exists, overwrite it",
        default=False, translation_context="PSO2Tools",
    )
    preserve_source: bpy.props.BoolProperty(
        name="Preserve original AQP",
        description="Keep the source layout, weights, materials and skeleton. Turn off to rebuild after structural edits",
        default=True, options={"SKIP_SAVE"}, translation_context="PSO2Tools",
    )
    model_lod: bpy.props.EnumProperty(
        name="Model LOD",
        items=[
            ("AUTO", "Each included LOD", "Write each included level as a separate AQP"),
            ("1", "LOD 1", ""), ("2", "LOD 2", ""), ("3", "LOD 3", ""),
        ],
        default="AUTO", options={"SKIP_SAVE"}, translation_context="PSO2Tools",
    )
    overwrite_lod_aqp: bpy.props.BoolProperty(
        name="Overwrite additional LOD files",
        description="Allow replacing other AQP levels beside the chosen file",
        default=False, options={"SKIP_SAVE"}, translation_context="PSO2Tools",
    )
    repack_model_ice: bpy.props.BoolProperty(
        name="Repack original ICE",
        description="Save a copy of the imported ICE beside the AQP. Replace only the exported AQP files and keep all embedded LODs",
        default=False, options={"SKIP_SAVE"}, translation_context="PSO2Tools",
    )
    overwrite_model_ice: bpy.props.BoolProperty(
        name="Overwrite previous ICE exports",
        description="Allow replacing a previously exported model ICE in the output folder",
        default=False, options={"SKIP_SAVE"}, translation_context="PSO2Tools",
    )
    repack_lod_ice: bpy.props.BoolProperty(
        name="Repack LOD 1-3 ICE files",
        description="Save three ICE files beside the AQP, replacing only the matching AQP in each original",
        default=False, options={"SKIP_SAVE"}, translation_context="PSO2Tools",
    )
    share_lod_mesh: bpy.props.BoolProperty(
        name="Use this mesh for all LODs",
        description="Replace distinct compatible LOD meshes with the edited model. Keep each LOD's internal name, AQN and textures",
        default=False, options={"SKIP_SAVE"}, translation_context="PSO2Tools",
    )
    overwrite_lod_ice: bpy.props.BoolProperty(
        name="Overwrite previous ICE exports",
        description="Allow replacing existing output files. The three source ICE files are always protected",
        default=False, options={"SKIP_SAVE"}, translation_context="PSO2Tools",
    )
    ignore_pose: bpy.props.BoolProperty(
        name="Ignore Pose",
        description=(
            "Export the skeleton at its rest pose. A body shape or an"
            " animation frame left in the pose is otherwise written into the"
            " model, and the file comes out the same size either way, so it"
            " is easy to miss. Turn this off to export exactly what is on"
            " screen"
        ),
        default=True, translation_context="PSO2Tools",
    )
    ignore_applied_shape: bpy.props.BoolProperty(
        name="Ignore Applied Shape",
        description=(
            "Export the model as it was before Apply Shape to Rest Pose."
            " That button writes the body shape into the mesh, and the game"
            " reshapes the skeleton by the character's own proportions on top"
            " of it, so a model exported afterwards comes out shaped twice."
            " Has no effect on a model that was never baked"
        ),
        default=True, translation_context="PSO2Tools",
    )

    use_selection: bpy.props.BoolProperty(
        name="Selected Objects",
        description="Export selected and visible objects only",
        default=False, translation_context="PSO2Tools",
    )
    use_visible: bpy.props.BoolProperty(
        name="Visible Objects", description="Export visible objects only", default=False, translation_context="PSO2Tools"
    )
    use_active_collection: bpy.props.BoolProperty(
        name="Active Collection",
        description="Export only objects from the active collection (and its children)",
        default=False, translation_context="PSO2Tools",
    )
    collection: bpy.props.StringProperty(
        name="Source Collection",
        description="Export only objects from this collection (and its children)",
        default="", translation_context="PSO2Tools",
    )
    global_scale: bpy.props.FloatProperty(
        name="Scale",
        description="Scale all data (Some importers do not support scaled armatures!)",
        min=0.001,
        max=1000.0,
        soft_min=0.01,
        soft_max=1000.0,
        default=1.0, translation_context="PSO2Tools",
    )
    apply_unit_scale: bpy.props.BoolProperty(
        name="Apply Unit",
        description="Take into account current Blender units settings (if unset, raw Blender Units values are used as-is)",
        default=True, translation_context="PSO2Tools",
    )
    apply_scale_options: bpy.props.EnumProperty(
        items=(
            (
                "FBX_SCALE_NONE",
                "All Local",
                "Apply custom scaling and units scaling to each object transformation, FBX scale remains at 1.0",
            ),
            (
                "FBX_SCALE_UNITS",
                "FBX Units Scale",
                "Apply custom scaling to each object transformation, and units scaling to FBX scale",
            ),
            (
                "FBX_SCALE_CUSTOM",
                "FBX Custom Scale",
                "Apply custom scaling to FBX scale, and units scaling to each object transformation",
            ),
            (
                "FBX_SCALE_ALL",
                "FBX All",
                "Apply custom scaling and units scaling to FBX scale",
            ),
        ),
        name="Apply Scalings",
        description="How to apply custom and units scalings in generated FBX file "
        "(Blender uses FBX scale to detect units on import, "
        "but many other applications do not handle the same way)", translation_context="PSO2Tools",
    )

    use_space_transform: bpy.props.BoolProperty(
        name="Use Space Transform",
        description="Apply global space transform to the object rotations. When disabled "
        "only the axis space is written to the file and all object transforms are left as-is",
        default=True, translation_context="PSO2Tools",
    )
    bake_space_transform: bpy.props.BoolProperty(
        name="Apply Transform",
        description="Bake space transform into object data, avoids getting unwanted rotations to objects when "
        "target space is not aligned with Blender's space "
        "(WARNING! experimental option, use at own risk, known to be broken with armatures/animations)",
        default=False, translation_context="PSO2Tools",
    )

    use_mesh_modifiers: bpy.props.BoolProperty(
        name="Apply Modifiers",
        description="Apply modifiers to mesh objects (except Armature ones)",
        default=True,
    )
    apply_shape_keys: bpy.props.BoolProperty(
        name="Apply Shape Keys",
        description=(
            "Write the current shape-key mix into the exported mesh."
            " The original mesh, shape keys and values stay editable."
            " AQP stores the resulting shape, not the shape keys themselves"
        ),
        default=True,
    )

    mesh_smooth_type: bpy.props.EnumProperty(
        name="Smoothing",
        items=(
            (
                "OFF",
                "Normals Only",
                "Export only normals instead of writing edge or face smoothing data",
            ),
            ("FACE", "Face", "Write face smoothing"),
            ("EDGE", "Edge", "Write edge smoothing"),
        ),
        description="Export smoothing information "
        "(prefer 'Normals Only' option if your target importer understand split normals)",
        default="OFF", translation_context="PSO2Tools",
    )

    use_subsurf: bpy.props.BoolProperty(
        name="Export Subdivision Surface",
        description="Export the last Catmull-Rom subdivision modifier as FBX subdivision "
        "(does not apply the modifier even if 'Apply Modifiers' is enabled)",
        default=False, translation_context="PSO2Tools",
    )
    use_mesh_edges: bpy.props.BoolProperty(
        name="Loose Edges",
        description="Export loose edges (as two-vertices polygons)",
        default=False, translation_context="PSO2Tools",
    )
    use_tspace: bpy.props.BoolProperty(
        name="Tangent Space",
        description="Add binormal and tangent vectors, together with normal they form the tangent space "
        "(will only work correctly with tris/quads only meshes!)",
        default=False, translation_context="PSO2Tools",
    )
    use_triangles: bpy.props.BoolProperty(
        name="Triangulate Faces",
        description="Convert all faces to triangles",
        default=True, translation_context="PSO2Tools",
    )
    add_leaf_bones: bpy.props.BoolProperty(
        name="Add Leaf Bones",
        description="Append a final bone to the end of each chain to specify last bone length "
        "(use this when you intend to edit the armature from exported data)",
        default=False, translation_context="PSO2Tools",
    )
    primary_bone_axis: bpy.props.EnumProperty(
        name="Primary Bone Axis",
        items=(
            ("X", "X Axis", ""),
            ("Y", "Y Axis", ""),
            ("Z", "Z Axis", ""),
            ("-X", "-X Axis", ""),
            ("-Y", "-Y Axis", ""),
            ("-Z", "-Z Axis", ""),
        ),
        default="X", translation_context="PSO2Tools",
    )
    secondary_bone_axis: bpy.props.EnumProperty(
        name="Secondary Bone Axis",
        items=(
            ("X", "X Axis", ""),
            ("Y", "Y Axis", ""),
            ("Z", "Z Axis", ""),
            ("-X", "-X Axis", ""),
            ("-Y", "-Y Axis", ""),
            ("-Z", "-Z Axis", ""),
        ),
        default="Y", translation_context="PSO2Tools",
    )
    use_armature_deform_only: bpy.props.BoolProperty(
        name="Only Deform Bones",
        description="Only write deforming bones (and non-deforming ones when they have deforming children)",
        default=False, translation_context="PSO2Tools",
    )
    armature_nodetype: bpy.props.EnumProperty(
        name="Armature FBXNode Type",
        items=(
            ("NULL", "Null", "'Null' FBX node, similar to Blender's Empty (default)"),
            (
                "ROOT",
                "Root",
                "'Root' FBX node, supposed to be the root of chains of bones...",
            ),
            (
                "LIMBNODE",
                "LimbNode",
                "'LimbNode' FBX node, a regular joint between two bones...",
            ),
        ),
        description="FBX type of node (object) used to represent Blender's armatures "
        "(use the Null type unless you experience issues with the other app, "
        "as other choices may not import back perfectly into Blender...)",
        default="NULL", translation_context="PSO2Tools",
    )
    bake_anim: bpy.props.BoolProperty(
        name="Baked Animation",
        description="Export baked keyframe animation",
        default=True, translation_context="PSO2Tools",
    )
    bake_anim_use_all_bones: bpy.props.BoolProperty(
        name="Key All Bones",
        description="Force exporting at least one key of animation for all bones "
        "(needed with some target applications, like UE4)",
        default=True, translation_context="PSO2Tools",
    )
    bake_anim_use_nla_strips: bpy.props.BoolProperty(
        name="NLA Strips",
        description="Export each non-muted NLA strip as a separated FBX's AnimStack, if any, "
        "instead of global scene animation",
        default=True, translation_context="PSO2Tools",
    )
    bake_anim_use_all_actions: bpy.props.BoolProperty(
        name="All Actions",
        description="Export each action as a separated FBX's AnimStack, instead of global scene animation "
        "(note that animated objects will get all actions compatible with them, "
        "others will get no animation at all)",
        default=True, translation_context="PSO2Tools",
    )
    bake_anim_force_startend_keying: bpy.props.BoolProperty(
        name="Force Start/End Keying",
        description="Always add a keyframe at start and end of actions for animated channels",
        default=True, translation_context="PSO2Tools",
    )
    bake_anim_step: bpy.props.FloatProperty(
        name="Sampling Rate",
        description="How often to evaluate animated values (in frames)",
        min=0.01,
        max=100.0,
        soft_min=0.1,
        soft_max=10.0,
        default=1.0, translation_context="PSO2Tools",
    )
    bake_anim_simplify_factor: bpy.props.FloatProperty(
        name="Simplify",
        description="How much to simplify baked values (0.0 to disable, the higher the more simplified)",
        min=0.0,
        max=100.0,  # No simplification to up to 10% of current magnitude tolerance.
        soft_min=0.0,
        soft_max=10.0,
        default=1.0, translation_context="PSO2Tools",  # default: min slope: 0.005, max frame step: 10.
    )
    batch_mode: bpy.props.StringProperty(
        name="Batch Mode",
        default="OFF",
        options={"HIDDEN"}, translation_context="PSO2Tools",
    )
    use_metadata: bpy.props.BoolProperty(
        name="Use Metadata",
        default=True,
        options={"HIDDEN"}, translation_context="PSO2Tools",
    )

    rigid: bpy.props.BoolProperty(
        name="Rigid", description="Export as a rigid model", default=False, translation_context="PSO2Tools"
    )

    override_bounding_radius: bpy.props.BoolProperty(
        name="Set Bounding Radius",
        description=(
            "Write the culling radius yourself instead of keeping the one"
            " measured off the mesh. A measured radius only covers the bind"
            " pose, so a model can blink out once an animation swings a limb"
            " past it. The game's own body models use -10"
        ),
        default=False, translation_context="PSO2Tools",
    )
    bounding_radius: bpy.props.FloatProperty(
        name="Bounding Radius",
        description=(
            "Radius to write. -10 is what the game ships on player bodies."
            " A larger positive value keeps the model on screen longer"
        ),
        default=export_model.GAME_BOUNDING_RADIUS,
        soft_min=-10.0,
        soft_max=10.0, translation_context="PSO2Tools",
    )

    def draw(self, context):
        assert self.layout is not None
        assert context.space_data is not None

        layout = self.layout
        layout.use_property_split = True
        layout.use_property_decorate = False

        is_file_browser = context.space_data.type == "FILE_BROWSER"

        from . import static_aqp

        if static_aqp.in_scope(context, self) and not self.repack_model_ice:
            layout.label(text="Static map - preserve original AQP", text_ctxt="PSO2Tools", icon="MESH_GRID")
            layout.prop(self, "game_version")
            export_panel_include(layout, self, is_file_browser)
            layout.prop(self, "global_scale")
            layout.prop(self, "apply_shape_keys")
            layout.prop(self, "use_mesh_modifiers")
            layout.prop(self, "override_bounding_radius")
            if self.override_bounding_radius:
                layout.prop(self, "bounding_radius")
            box = layout.box()
            box.use_property_split = False
            if static_aqp.has_ice_source(context, self):
                box.prop(self, "repack_lod_ice")
                if self.repack_lod_ice:
                    box.label(text="Choose a folder separate from the source ICE files.", text_ctxt="PSO2Tools", icon="INFO")
                    box.prop(self, "share_lod_mesh")
                    if self.share_lod_mesh:
                        box.label(text="All distances will use the same geometry.", text_ctxt="PSO2Tools", icon="INFO")
                    box.prop(self, "overwrite_lod_ice")
            else:
                box.label(text="Import a map ICE to repack LODs.", text_ctxt="PSO2Tools", icon="INFO")
            return

        from . import model_source

        imported = [obj[model_source.SOURCE] for obj in static_aqp._scope(context, self)
                    if obj.get(model_source.SOURCE)]
        if self.repack_model_ice or (self.preserve_source and any(s.get("ice_path") for s in imported)):
            box = layout.box()
            box.use_property_split = False
            box.prop(self, "repack_model_ice")
            if self.repack_model_ice:
                box.label(text="Choose a folder separate from the source ICE files.", text_ctxt="PSO2Tools", icon="INFO")
                box.label(text="Only AQP files change. The original AQN and textures are kept.", text_ctxt="PSO2Tools")
                box.prop(self, "overwrite_model_ice")
        if imported:
            if not self.repack_model_ice:
                layout.prop(self, "preserve_source")
            layout.prop(self, "model_lod")
            if self.model_lod == "AUTO":
                layout.prop(self, "overwrite_lod_aqp")
            if self.preserve_source:
                layout.label(text="Original format and skeleton", text_ctxt="PSO2Tools", icon="INFO")
                if not self.repack_model_ice:
                    layout.prop(self, "overwrite_aqn")
                layout.prop(self, "ignore_applied_shape")
                export_panel_include(layout, self, is_file_browser)
                layout.prop(self, "global_scale")
                layout.prop(self, "apply_shape_keys")
                layout.prop(self, "use_mesh_modifiers")
                layout.prop(self, "override_bounding_radius")
                if self.override_bounding_radius:
                    layout.prop(self, "bounding_radius")
                return
        export_panel_main(layout, self)
        export_panel_include(layout, self, is_file_browser)
        export_panel_transform(layout, self)
        export_panel_geometry(layout, self)
        export_panel_armature(layout, self)
        export_panel_animation(layout, self)

    def execute(self, context):
        if not self.filepath:  # type: ignore
            raise ValueError("filepath not set")

        path = Path(self.filepath)  # type: ignore

        global_matrix = (
            axis_conversion(to_forward=self.axis_forward, to_up=self.axis_up).to_4x4()  # type: ignore
            if self.use_space_transform
            else Matrix()
        )

        options = cast(
            "export_model.ExportOptions",
            self.as_keywords(
                ignore=(
                    "check_existing",
                    "filter_glob",
                    "filepath",
                    "version",
                    "overwrite_aqn",
                    "ignore_pose",
                    "ignore_applied_shape",
                )
            ),
        )
        options["global_matrix"] = global_matrix

        options["ignore_pose"] = self.ignore_pose
        options["ignore_applied_shape"] = self.ignore_applied_shape
        try:
            return export_model.export(
                self, context, path, is_ngs=self.game_version == "NGS",
                overwrite_aqn=self.overwrite_aqn, options=options,
            )
        except RuntimeError as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}


def export_panel_main(layout: bpy.types.UILayout, operator):
    layout.prop(operator, "overwrite_aqn")
    layout.prop(operator, "game_version")
    layout.prop(operator, "ignore_pose")
    layout.prop(operator, "ignore_applied_shape")


def export_panel_include(layout: bpy.types.UILayout, operator, is_file_browser: bool):
    if not is_file_browser:
        return

    header, body = layout.panel("PSO2_export_include", default_closed=False)
    header.label(text="Include", text_ctxt="PSO2Tools")
    if body:
        sublayout = body.column(heading="Limit to")
        sublayout.prop(operator, "use_selection")
        sublayout.prop(operator, "use_visible")
        sublayout.prop(operator, "use_active_collection")


def export_panel_transform(layout: bpy.types.UILayout, operator):
    header, body = layout.panel("PSO2_export_transform", default_closed=True)
    header.label(text="Transform", text_ctxt="PSO2Tools")
    if body:
        body.prop(operator, "global_scale")
        body.prop(operator, "apply_scale_options")

        body.prop(operator, "axis_forward")
        body.prop(operator, "axis_up")

        body.prop(operator, "apply_unit_scale")
        body.prop(operator, "use_space_transform")
        row = body.row()
        row.prop(operator, "bake_space_transform")
        row.label(text="", icon="ERROR")


def export_panel_geometry(layout: bpy.types.UILayout, operator):
    header, body = layout.panel("PSO2_export_geometry", default_closed=False)
    header.label(text="Geometry", text_ctxt="PSO2Tools")
    if body:
        body.prop(operator, "apply_shape_keys")
        body.prop(operator, "mesh_smooth_type")
        body.prop(operator, "use_subsurf")
        body.prop(operator, "use_mesh_modifiers")
        body.prop(operator, "use_mesh_edges")
        body.prop(operator, "use_triangles")
        sub = body.row()
        # ~ sub.enabled = operator.mesh_smooth_type in {'OFF'}
        sub.prop(operator, "use_tspace")

        body.separator()
        body.prop(operator, "override_bounding_radius")
        sub = body.row()
        sub.enabled = operator.override_bounding_radius
        sub.prop(operator, "bounding_radius")


def export_panel_armature(layout: bpy.types.UILayout, operator):
    header, body = layout.panel("PSO2_export_armature", default_closed=True)
    header.label(text="Armature", text_ctxt="PSO2Tools")
    if body:
        body.prop(operator, "primary_bone_axis")
        body.prop(operator, "secondary_bone_axis")
        body.prop(operator, "armature_nodetype")
        body.prop(operator, "use_armature_deform_only")
        body.prop(operator, "add_leaf_bones")
        body.prop(operator, "rigid")


def export_panel_animation(layout: bpy.types.UILayout, operator):
    header, body = layout.panel("PSO2_export_bake_animation", default_closed=True)
    header.use_property_split = False
    header.prop(operator, "bake_anim", text="")
    header.label(text="Animation", text_ctxt="PSO2Tools")
    if body:
        body.enabled = operator.bake_anim
        body.prop(operator, "bake_anim_use_all_bones")
        body.prop(operator, "bake_anim_use_nla_strips")
        body.prop(operator, "bake_anim_use_all_actions")
        body.prop(operator, "bake_anim_force_startend_keying")
        body.prop(operator, "bake_anim_step")
        body.prop(operator, "bake_anim_simplify_factor")
        body.prop(operator, "bake_anim_simplify_factor")
