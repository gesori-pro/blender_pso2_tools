from pathlib import Path

import bpy
from bpy_extras.io_utils import ImportHelper

from . import classes, import_model, import_props
from .util import OperatorResult


@classes.register
class PSO2_OT_ImportAqp(  # type: ignore https://github.com/nutti/fake-bpy-module/issues/376
    bpy.types.Operator, import_props.CommonImportProps, ImportHelper
):
    """Load a PSO2 AQP file"""

    bl_label = "Import AQP"
    bl_idname = "pso2.import_aqp"
    bl_options = {"UNDO", "PRESET"}

    filter_glob: bpy.props.StringProperty(default="*.aqp", options={"HIDDEN"})
    embedded_lod: bpy.props.IntProperty(
        name="LOD inside AQP", default=1, min=1, max=3, options={"SKIP_SAVE"},
        translation_context="PSO2Tools",
    )

    def draw(self, context):
        assert self.layout is not None

        self.layout.prop(self, "embedded_lod")
        self.draw_import_props_panel(self.layout)

    def execute(self, context) -> OperatorResult:
        path = Path(self.filepath)  # type: ignore

        return import_model.import_aqp_file(
            self, context, path, fbx_options=self.get_options()
        )

    def invoke(self, context, event):  # type: ignore https://github.com/nutti/fake-bpy-module/issues/376
        return self.invoke_popup(context)
