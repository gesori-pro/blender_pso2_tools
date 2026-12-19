"""Check a fresh Blender locale, registered RNA and a real model import.

Usage: blender --background --python this_file -- <evidence-dir> <locale>
Set PSO2_TEST_AQP to pl_rbd_218620_bw.aqp with its AQN and FLTD beside it.
No GUI window, preferences file or blend file is saved.
"""
from pathlib import Path
import hashlib
import importlib
import os
import json
import sys
import traceback

import bpy

ROOT = Path(sys.argv[sys.argv.index("--") + 1])
LOCALE = sys.argv[sys.argv.index("--") + 2]
PREFIX = "bl_ext.user_default.pso2_tools."
tr = importlib.import_module(PREFIX + "translations")
addon = importlib.import_module(PREFIX.rstrip("."))
report = {"locale": LOCALE, "success": False}


class Reports:
    def report(self, level, message):
        print(level, message, flush=True)


class MenuLayout:
    def __init__(self):
        self.labels = []

    def operator(self, operator, *, text, text_ctxt, **kwargs):
        self.labels.append(bpy.app.translations.pgettext_iface(text, text_ctxt))

    def separator(self):
        pass


try:
    view = bpy.context.preferences.view
    view.language = LOCALE
    view.use_translate_interface = True
    view.use_translate_tooltips = True
    view.use_translate_reports = True
    catalog = tr.catalog(LOCALE)
    for message in ("Game Skinning", "Transparency", "Import AQP", "Body Proportions"):
        assert tr.iface(message) == catalog[message], (LOCALE, message, tr.iface(message))
    assert tr.report("No target armature") == catalog["No target armature"]
    assert tr.status("FLTD 33 / 51 particles / Scene inputs") == catalog[
        "FLTD 33 / {count} particles / Scene inputs"].format(count=51)
    op = bpy.ops.pso2.import_aqp.get_rna_type()
    assert op.translation_context == tr.CONTEXT, op.translation_context
    assert tr.iface(op.description) == catalog[op.description]
    prop = bpy.types.Material.bl_rna.properties["pso2_opacity"]
    assert prop.translation_context == tr.CONTEXT
    assert tr.iface(prop.description) == catalog[prop.description]
    layout = MenuLayout()
    addon.menu_func_import(type("Menu", (), {"layout": layout})(), bpy.context)
    assert catalog["PSO2 Model Search"] in layout.labels
    view.use_translate_interface = False
    assert tr.iface("Game Skinning") == "Game Skinning"
    view.use_translate_interface = True
    tr.unregister()
    assert tr.iface("Game Skinning") == "Game Skinning"
    tr.register()
    assert tr.iface("Game Skinning") == catalog["Game Skinning"]

    # Fresh creation in every locale also exercises localized built-in nodes.
    importer = importlib.import_module(PREFIX + "import_model")
    objects = importlib.import_module(PREFIX + "objects_aqp")
    live = importlib.import_module(PREFIX + "live_skinning")
    source = Path(os.environ["PSO2_TEST_AQP"])
    result = importer._import_models(
        Reports(), bpy.context, [objects.AqpDataFileSource(source)],
        options={"automatic_bone_orientation": False,
                 "primary_bone_axis": "X", "secondary_bone_axis": "Y",
                 "automatic_cloth_physics": True})
    assert result == {"FINISHED"}, result
    rig = next(o for o in bpy.context.scene.objects
               if o.type == "ARMATURE" and o.get(live.SOURCE))
    raw = live._read_text(rig[live.SOURCE])
    assert raw["native_template"]["source_aqn_euler_order"] == "XZY"
    assert rig.get(live.MODE) == "NATIVE_INPUTS"
    assert not rig.get(live.ERROR), rig.get(live.ERROR)
    assert raw["node_names"][0] == "pl_rbd_218620_bw"
    signature = hashlib.sha256(json.dumps({key: raw[key] for key in (
        "node_names", "inverse_bind", "meshes")}, sort_keys=True).encode()).hexdigest()
    report.update(success=True, menu_labels=layout.labels,
                  translated_panel=tr.iface("Game Skinning"),
                  registered_rna_context=op.translation_context,
                  source_identity_sha256=signature, source_nodes=len(raw["node_names"]),
                  meshes=len(raw["meshes"]), skin_mode=rig.get(live.MODE),
                  translation_toggle_verified=True, unregister_verified=True)
except BaseException:
    report["error"] = traceback.format_exc()
    raise
finally:
    (ROOT / ("blender-locale-" + LOCALE + ".json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
