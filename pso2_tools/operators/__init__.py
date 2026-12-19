from . import rename_bones as rename_bones

import bpy
from bpy_extras.io_utils import ImportHelper

from .. import classes, material
from ..translations import report as tr


@classes.register
class PSO2_OT_check_skin_materials(bpy.types.Operator):
    """Check the selected meshes' NGS body skin without changing materials"""

    bl_idname = 'pso2.check_skin_materials'
    bl_label = 'Check Skin Materials'

    @classmethod
    def poll(cls, context):
        return bool(material.selected_body_skin_slots(context.selected_objects))

    def execute(self, context):
        materials = dict.fromkeys(mat for _, _, mat in
                                 material.selected_body_skin_slots(context.selected_objects))
        issues = {mat.name: material.skin_material_issues(mat) for mat in materials}
        for name, messages in issues.items():
            for message in messages:
                self.report({'WARNING'}, f'{name}: {tr(message)}')
        if not any(issues.values()):
            self.report({'INFO'}, tr('Selected skin materials passed the checks'))
        return {'FINISHED'}


@classes.register
class PSO2_OT_repair_skin_materials(bpy.types.Operator, ImportHelper):
    """Rebuild selected body skin materials from ICE; keep originals as backups"""

    bl_idname = 'pso2.repair_skin_materials'
    bl_label = 'Restore Skin from ICE'
    bl_options = {'REGISTER', 'UNDO'}

    # Game ICE archives usually have extensionless hash names.
    filter_glob: bpy.props.StringProperty(default='*', options={'HIDDEN'})

    @classmethod
    def poll(cls, context):
        return (context.mode == 'OBJECT'
                and bool(material.selected_body_skin_slots(context.selected_objects)))

    def draw(self, context):
        self.layout.label(text='Selected body skin materials will be rebuilt.', text_ctxt='PSO2Tools')
        self.layout.label(text='Original materials are kept as backups.', text_ctxt='PSO2Tools')

    def execute(self, context):
        try:
            repaired = material.repair_body_skin(context, context.selected_objects, self.filepath)
        except Exception as error:
            # .NET ICE errors are not Python OSError subclasses. The repair
            # function rolls back staged datablocks before errors reach the UI.
            self.report({'ERROR'}, tr('Skin repair failed: {reason}').format(reason=error))
            return {'CANCELLED'}
        self.report({'INFO'}, tr('Restored {count} skin materials; originals kept as backups').format(count=len(repaired)))
        return {'FINISHED'}
