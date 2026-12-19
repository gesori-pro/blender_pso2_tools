"""Run in a background Blender with PSO2 Tools enabled and factory startup data."""

from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from AquaModelLibrary.Data.PSO2.Aqua import AquaPackage
from AquaModelLibrary.Data.PSO2.Aqua import AquaObject
from AquaModelLibrary.Data.PSO2.Aqua.AquaObjectData import VSET, VTXE, VTXL
from System.Numerics import Vector2, Vector3

from bl_ext.user_default.pso2_tools.export_model import strip_padded_uvs


def triangle(name, channels):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh.materials.append(bpy.data.materials.new(f"(1100p,1100){{opaque}}{name}@0@0"))
    for slot, uv in enumerate(channels, 1):
        layer = mesh.uv_layers.new(name=f"UVChannel_{slot}", do_init=False)
        layer.uv.foreach_set("vector", uv * 3)
    return obj


def check_export(path, version):
    assert bpy.ops.pso2.export_aqp(
        filepath=str(path), game_version=version, use_selection=True, rigid=True
    ) == {"FINISHED"}
    model = AquaPackage(path.read_bytes()).models[0]
    assert model.objc.type == (0xC33 if version == "NGS" else 0xC2A)
    assert sum(strip.GetTriangles().Count for strip in model.strips) == 2
    if version == "CLASSIC":
        assert all(p.tag == 0x2100 and p.psetFaceCount == s.triIdCount
                   for p, s in zip(model.psetList, model.strips, strict=True))
    assert model.vsetList.Count == 2
    sizes = [layout.GetVTXESize() for layout in model.vtxeList]
    assert model.objc.largetsVtxl == max(sizes)
    kinds = set()
    for i, vset in enumerate(model.vsetList):
        layout = model.vtxeList[vset.vtxeCount if model.IsNGS else i]
        if model.IsNGS:
            assert vset.vertDataSize == max(sizes)
        else:
            assert vset.vertDataSize == sizes[i]
            assert vset.vtxeCount == layout.vertDataTypes.Count
        fields = {e.dataType for e in layout.vertDataTypes}
        data = model.vtxlList[i]
        assert data.vertPositions.Count == 3
        if 0x22 in fields:
            kinds.add("padded")
            assert not fields.intersection((0x11, 0x12, 0x13))
            for slot, code in enumerate(range(0x22, 0x26), 5):
                assert code in fields
                pairs = getattr(data, f"vert0x{code:x}")
                expected = (int(slot / 16 * 32767), int((1 - slot / 16) * 32767))
                assert len(pairs) == 3 and all(tuple(p) == expected for p in pairs)
            assert data.uv1List.Count == 3
            assert all(v.X == 0.25 and v.Y == 0.75 for v in data.uv1List)
        else:
            kinds.add("dense")
            assert 0x11 in fields and len(data.uv2List) == 3
            assert all(v.X == 0.5 and v.Y == 0.5 for v in data.uv2List)
    assert kinds == {"padded", "dense"}


def check_classic_layout():
    # AssimpAquaConvertFull in the bundled AML creates an NGS VSET even
    # with Classic materials. Exercise the element-count form explicitly.
    model = AquaObject()
    objc = model.objc
    objc.type = 0xC2A
    model.objc = objc
    for uv in (Vector2.Zero, Vector2.One):
        data = VTXL()
        data.vertPositions.Add(Vector3.Zero)
        data.uv2List.Add(uv)
        layout, size = VTXE.ConstructFromVTXL(data, 0)
        vset = VSET()
        vset.vtxeCount = layout.vertDataTypes.Count
        vset.vertDataSize = size
        model.vtxlList.Add(data)
        model.vtxeList.Add(layout)
        model.vsetList.Add(vset)
    assert not model.IsNGS
    assert strip_padded_uvs(model) == 1
    assert [vs.vtxeCount for vs in model.vsetList] == [1, 2]
    assert [vs.vertDataSize for vs in model.vsetList] == [12, 20]
    assert model.objc.largetsVtxl == 20
    assert strip_padded_uvs(model) == 0


bpy.ops.object.select_all(action="DESELECT")
# Assimp flips V, so these three placeholders become (0, 0) in VTXL.
body = triangle("Padded", [(0.25, 0.25)] + [(0, 1)] * 3
                + [(slot / 16, slot / 16) for slot in range(5, 9)])
other = triangle("Dense", [(0.25, 0.25), (0.5, 0.5)])
for obj in (body, other):
    obj.select_set(True)
bpy.context.view_layer.objects.active = body
with TemporaryDirectory() as directory:
    for version in ("NGS", "CLASSIC"):
        check_export(Path(directory) / f"uv_{version}.aqp", version)
check_classic_layout()
print("Both export settings passed UV readback; Classic VSET metadata passed")
