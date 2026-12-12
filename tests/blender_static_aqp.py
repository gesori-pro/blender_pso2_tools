"""Background Blender, PSO2 Tools enabled: -P tests/blender_static_aqp.py -- <map.aqp or ICE> [...]

Use multi-mesh NGS build parts. Inputs are never overwritten.
"""
import hashlib
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import bmesh
import bpy
from AquaModelLibrary.Data.PSO2.Aqua import AquaPackage

from bl_ext.user_default.pso2_tools import ice, static_aqp


def check(path, target):
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    if path.suffix.lower() == ".aqp":
        raw = path.read_bytes()
        result = bpy.ops.pso2.import_aqp(filepath=str(path))
    else:
        raw = next(ice.IceFile.load(path).glob("*.aqp")).data
        result = bpy.ops.pso2.import_ice(filepath=str(path))
    assert result == {"FINISHED"}
    original = AquaPackage(raw).models[0]
    meshes = sorted((o for o in bpy.context.scene.objects if o.type == "MESH"),
                    key=lambda o: o[static_aqp.INDEX])
    assert len(meshes) == original.objc.meshCount > 1

    def export(**settings):
        assert bpy.ops.pso2.export_aqp(filepath=str(target), **settings) == {"FINISHED"}
        assert not target.with_suffix(".aqn").exists()
        data = target.read_bytes()
        assert data[16:48] == raw[16:48]
        model = AquaPackage(data).models[0]
        assert (model.objc.type, model.objc.unkMeshValue, model.objc.largetsVtxl) == (0x20C34, 0x49, 48)
        assert [list(s.tstaTexIDs) for s in model.tsetList] == [list(s.tstaTexIDs) for s in original.tsetList]
        assert [t.texName.GetString() for t in model.texfList] == [t.texName.GetString() for t in original.texfList]
        assert [r.alphaCutoff for r in model.rendList] == [r.alphaCutoff for r in original.rendList]
        return model

    def blocked(**settings):
        before = target.read_bytes()
        try:
            result = bpy.ops.pso2.export_aqp(filepath=str(target), **settings)
        except RuntimeError as exc:
            # Blender turns report({'ERROR'}, ...) into a Python exception.
            assert "Traceback" not in str(exc), exc
        else:
            assert result == {"CANCELLED"}
        assert target.read_bytes() == before

    export()
    assert target.read_bytes() == raw
    export(use_mesh_modifiers=False)
    assert target.read_bytes() == raw
    print("IDENTICAL", path, hashlib.sha256(raw).hexdigest(), flush=True)
    blocked(game_version="CLASSIC")
    extra = bpy.data.objects.new("Unrelated", bpy.data.meshes.new("Other"))
    bpy.context.collection.objects.link(extra)
    blocked()
    bpy.data.objects.remove(extra, do_unlink=True)

    for item in meshes:
        if static_aqp.COPIES in item.data.attributes:
            bpy.ops.object.select_all(action="DESELECT")
            item.select_set(True)
            corner = item.data.uv_layers[0].uv[0].vector
            old_u = corner.x
            corner.x = 0.25
            duplicates = export(use_selection=True)
            assert duplicates.objc.totalStripFaces == original.strips[item[static_aqp.INDEX]].triIdCount
            item.data.uv_layers[0].uv[0].vector.x = old_u

    obj = meshes[0]
    obj.name = "Translated part"
    obj.location.x += 0.375
    moved = export()
    assert static_aqp._bindings(moved) == static_aqp._bindings(original)
    for i in range(len(meshes)):
        before = static_aqp._packed(original, i).copy()
        if i == 0:
            before["position"][:, 0] += 0.375
        assert before.tobytes() == static_aqp._packed(moved, i).tobytes()
        assert list(original.strips[i].triStrips) == list(moved.strips[i].triStrips)

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    obj.data.uv_layers[0].uv[0].vector.x = 0.125
    single = export(use_selection=True, overwrite_aqn=True)
    assert single.objc.meshCount == 1
    assert single.objc.totalStripFaces == len(obj.data.loops)
    v = single.vtxlList[0]
    assert v.vertColor2s.Count == v.vertColors.Count == v.vertPositions.Count
    assert v.uv1ListNGS[single.strips[0].triStrips[0]][0] == 4096
    obj.data.uv_layers[0].uv[0].vector.x = 1.5
    blocked(use_selection=True)
    obj.data.uv_layers[0].uv[0].vector.x = 0.125

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[-1]], context="FACES")
    bm.to_mesh(obj.data)
    bm.free()
    bpy.data.objects.remove(meshes[1], do_unlink=True)
    edited = export()
    assert edited.objc.meshCount == len(meshes) - 1
    assert edited.objc.totalStripFaces == original.objc.totalStripFaces - original.strips[1].triIdCount - 3
    assert static_aqp._bindings(edited) == [b for i, b in enumerate(static_aqp._bindings(original)) if i != 1]
    assert edited.objc.totalVTXLCount == sum(v.vertPositions.Count for v in edited.vtxlList)
    obj[static_aqp.SOURCE]["sha256"] = "invalid"
    blocked()
    print("PASS", path, "meshes", original.objc.meshCount, "triangles", original.objc.totalStripFaces // 3, flush=True)


assert bpy.app.background
paths = [Path(arg) for arg in sys.argv[sys.argv.index("--") + 1:]]
assert paths
with NamedTemporaryFile(suffix=".aqp", delete=False) as f:
    destination = Path(f.name)
try:
    for source in paths:
        check(source, destination)
finally:
    destination.unlink(missing_ok=True)
