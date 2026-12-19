"""
PSO2 Tools Blender addon
"""

# ruff: noqa: E402
import bpy

bl_info = {
    "name": "PSO2 Tools",
    "version": (2, 10, 1),
    "blender": (4, 4, 0),
    "category": "Import-Export",
}

if "reloader" in locals():
    import importlib

    # ruff: disable[F821]
    importlib.reload(reloader)
    reloader.reload_addon(__name__)  # type: ignore
    # ruff: enable[F821]

from . import (
    classes,
    dotnet,
    export_aqm,
    export_aqp,
    face_controls,
    import_aqm,
    import_aqp,
    import_fnp,
    import_ice,
    import_search,
    operators,
    scene_props,
    shape_sliders,
    translations,
)

# Import the feature modules so their operators and panels are registered.
from . import bake_rest as bake_rest
from . import accessory_fig as accessory_fig
from . import bake_textures as bake_textures
from . import game_scene as game_scene
from . import game_skinning as game_skinning
from . import native_skinning as native_skinning
from . import live_skinning as live_skinning
from . import cloth_auto as cloth_auto
from . import cloth_colliders as cloth_colliders
from . import transparency as transparency
from . import bone_pipeline as bone_pipeline
from . import import_character as import_character
from . import import_shape_adjust as import_shape_adjust
from . import reloader as reloader
from .panels import appearance as appearance
from .panels import face as face
from .panels import mesh as mesh
from .panels import ornaments as ornaments
from .panels import shape_adjust as shape_adjust
from .paths import ADDON_PATH


def register():
    dotnet.load()

    translations.register()

    classes.bpy_register()
    bpy.types.TOPBAR_MT_file_import.prepend(menu_func_import)
    bpy.types.TOPBAR_MT_file_export.prepend(menu_func_export)
    bpy.types.VIEW3D_MT_edit_armature_names.append(operators.rename_bones.menu_func)
    bpy.types.VIEW3D_MT_pose.append(accessory_fig.menu_func_pose)

    scene_props.add_custom_properties()
    face_controls.add_properties()
    shape_sliders.add_scene_property()
    live_skinning.register_handlers()
    cloth_colliders.register_handlers()


def unregister():
    cloth_colliders.unregister_handlers()
    live_skinning.unregister_handlers()
    # TODO: unload pythonnet when the extension is disabled.
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export)
    bpy.types.VIEW3D_MT_edit_armature_names.remove(operators.rename_bones.menu_func)
    bpy.types.VIEW3D_MT_pose.remove(accessory_fig.menu_func_pose)
    face_controls.remove_properties()
    classes.bpy_unregister()
    translations.unregister()


def menu_func_import(self: bpy.types.Operator, context: bpy.types.Context):
    assert self.layout is not None

    self.layout.operator(
        import_search.PSO2_OT_ModelSearch.bl_idname, text="PSO2 Model Search", text_ctxt="PSO2Tools"
    )
    self.layout.operator(import_aqp.PSO2_OT_ImportAqp.bl_idname, text="PSO2 AQP (.aqp)", text_ctxt="PSO2Tools")
    self.layout.operator(
        import_ice.PSO2_OT_ImportIce.bl_idname, text="PSO2 ICE Archive", text_ctxt="PSO2Tools"
    )
    self.layout.operator(import_aqm.PSO2_OT_ImportAqm.bl_idname, text="PSO2 AQM (.aqm)", text_ctxt="PSO2Tools")
    self.layout.operator(
        import_fnp.PSO2_OT_ImportFnp.bl_idname,
        # every body type: (male/female) x (human/newman/cast/deuman)
        text="PSO2 Character (.fnp/.mhp/...)", text_ctxt="PSO2Tools",
    )
    self.layout.operator(
        import_character.PSO2_OT_ImportCharacter.bl_idname,
        text="PSO2 Character - Full, with face (.fnp)", text_ctxt="PSO2Tools",
    )
    # Shape adjusts are reached from Scene > PSO2 Appearance > Shape Adjust,
    # where the sliders and the rest-pose bake live. The operator stays
    # registered, so F3 search still finds "Import Shape Adjust".
    self.layout.separator()


def menu_func_export(self: bpy.types.Operator, context: bpy.types.Context):
    assert self.layout is not None

    self.layout.operator(export_aqp.PSO2_OT_ExportAqp.bl_idname, text="PSO2 AQP (.aqp)", text_ctxt="PSO2Tools")
    self.layout.operator(export_aqm.PSO2_OT_ExportAqm.bl_idname, text="PSO2 AQM (.aqm)", text_ctxt="PSO2Tools")
    self.layout.operator(
        shape_sliders.PSO2_OT_ExportShapeAdjust.bl_idname,
        text="PSO2 Shape Adjust (_sa.aqm)", text_ctxt="PSO2Tools",
    )
    self.layout.separator()


if ADDON_PATH.is_symlink():
    from . import watcher

    if "watch" in locals():
        watch.reset()  # noqa: F821 # type: ignore
    else:
        watch = watcher.FileWatcher(bpy.ops.script.reload)
        watch.start()
