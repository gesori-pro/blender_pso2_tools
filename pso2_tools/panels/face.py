from ..translations import status as _status
import bpy

from .. import classes, face_controls


@classes.register
class PSO2FacePanel(bpy.types.Panel):
    bl_idname = "OBJECT_PT_pso2_face_customization"
    bl_label = "PSO2 Face Customization"
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "scene"

    @classmethod
    def poll(cls, context):
        return face_controls.selected_face(context) is not None

    def draw(self, context):
        layout = self.layout
        armature = face_controls.selected_face(context)
        settings = getattr(armature, face_controls.SETTINGS)
        layout.label(text=armature.name, icon="ARMATURE_DATA")
        layout.operator("pso2.load_face_customization", icon="FILE_FOLDER")
        if not settings.loaded:
            layout.label(text="Uses this face model's own game-data motion.", text_ctxt="PSO2Tools")
            return
        layout.label(text=settings.source_name)
        layout.prop(settings, "expression")
        if face_controls.ORIGINAL in armature:
            layout.operator("pso2.restore_expression", icon="LOOP_BACK")
        layout.label(text=_status(settings.status), icon="INFO", translate=False)
        source = armature.get(face_controls.SOURCE, {})
        available = armature.get(face_controls.AVAILABLE, {})
        directions = armature.get(face_controls.DIRECTIONS, {})
        if settings.expression + ".lipSyncStrength" in source and available.get(face_controls.LIP_SYNC):
            layout.prop(settings, "vowel_preview")
        row = layout.row(align=True)
        row.operator("pso2.reset_face_customization")
        row.operator("pso2.clear_face_customization")
        header, body = layout.panel("pso2_face_limitations", default_closed=True)
        header.label(text="Scope / Limitations", icon="INFO", text_ctxt="PSO2Tools")
        if body:
            body.label(
                text="Static selected face rig only; vertex weights stay unchanged.", text_ctxt="PSO2Tools"
            )
            body.label(text="Linked teeth and eyelashes follow the face.", text_ctxt="PSO2Tools")
            body.label(text="Lip sync affects the vowel preview only.", text_ctxt="PSO2Tools")
            body.label(text="Character-file export is not provided here.", text_ctxt="PSO2Tools")
        for group in dict.fromkeys(item[2] for item in face_controls.CONTROLS):
            controls = [
                item for item in face_controls.CONTROLS
                if item[2] == group
                and face_controls._field(item[1], settings.expression) in source
            ]
            if not controls:
                continue
            header, body = layout.panel(f"pso2_face_{group}", default_closed=True)
            header.label(text=group, text_ctxt="PSO2Tools")
            if not body:
                continue
            if not any(available.get(item[1], True) for item in controls):
                body.label(text="No deformation in this face motion.", icon="INFO", text_ctxt="PSO2Tools")
            for key, field, _, _, minimum in controls:
                row = body.row()
                row.enabled = available.get(field, True)
                row.prop(settings, key, slider=True)
                if minimum < 0 and directions.get(field) in (1, 2):
                    row.label(text="-127 … 0" if directions[field] == 1 else "0 … 127")
