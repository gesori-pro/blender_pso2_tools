"""Run in background Blender with the extension enabled.

-- <existing scratch folder> <ICE> [more ICEs...]
Use a set of single-model player archives and a hair archive with separate LODs.
"""
import hashlib
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import bpy
import numpy as np
from AquaModelLibrary.Data.PSO2.Aqua import AquaNode, AquaPackage
from bl_ext.user_default.pso2_tools import ice, model_source as ms


def blocked(path, **settings):
    try:
        result = bpy.ops.pso2.export_aqp(filepath=str(path), **settings)
    except RuntimeError as exc:
        assert "Traceback" not in str(exc), exc
    else:
        assert result == {"CANCELLED"}


def select(objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def exercise(folder, path, check_failure):
    before = hashlib.sha256(path.read_bytes()).digest()
    members = {f.name: f.data for f in ice.IceFile.load(path).get_files()
               if f.name.endswith((".aqp", ".aqn"))}
    old = set(bpy.context.scene.objects)
    assert bpy.ops.pso2.import_ice(filepath=str(path)) == {"FINISHED"}
    meshes = [o for o in bpy.context.scene.objects if o not in old and o.type == "MESH"]
    select(meshes)
    target = folder / (uuid4().hex[:12] + ".aqp")
    settings = {"use_selection": True, "overwrite_lod_aqp": True, "overwrite_aqn": True}
    plans = list(ms.jobs(meshes, target, settings))
    files = [f for p, _, _ in plans for f in (p, p.with_suffix(".aqn"))]
    assert all(not f.exists() and not f.is_symlink() for f in files)
    try:
        def save():
            assert bpy.ops.pso2.export_aqp(filepath=str(target), **settings) == {"FINISHED"}

        save()
        for out, _, src in plans:
            assert out.read_bytes() == members[src["name"]]
            assert out.with_suffix(".aqn").read_bytes() == members[src["name"][:-1] + "n"]
        if len(plans) > 1:
            blocked(target, use_selection=True)
        for obj in meshes:
            obj.location.x += .125
        bpy.context.view_layer.update()
        save()
        for out, _, src in plans:
            original = members[src["name"]]
            result = out.read_bytes()
            assert original != result
            assert out.with_suffix(".aqn").read_bytes() == members[src["name"][:-1] + "n"]
            old_pkg, new_pkg = AquaPackage(original), AquaPackage(result)
            # Check the bulk interop path against independent field reads.
            vertices = old_pkg.models[0].vtxlList[0]
            xyz = np.array([(p.X, p.Y, p.Z) for p in vertices.vertPositions], dtype="<f4")
            assert ms._positions(vertices).tobytes() == xyz.tobytes()
            assert bytes(ice.managed_bytes(memoryview(original))) == original
            assert old_pkg.models.Count == new_pkg.models.Count
            for a, b in zip(old_pkg.models, new_pkg.models, strict=True):
                # The last element is the vertex position digest.
                assert ms.signature(a)[:-1] == ms.signature(b)[:-1]
            for start, end in list(ms._entries(old_pkg))[1:]:
                assert original[start:end] == result[start:end]
        if check_failure:
            # Simulate overlapping face groups on the same rotated vertex
            # stream. A second visit must not rotate normals twice.
            apply_part = ms._patch

            def visit_twice(*args):
                apply_part(*args)
                apply_part(*args)

            for obj in meshes:
                obj.rotation_euler.z += .125
            bpy.context.view_layer.update()
            save()
            saved = [f.read_bytes() for f in files]
            with patch.object(ms, "_patch", side_effect=visit_twice):
                save()
            assert saved == [f.read_bytes() for f in files]
            with patch.object(ms, "signature", side_effect=[("invalid",), ("different",)]):
                blocked(target, **settings)
            assert saved == [f.read_bytes() for f in files]
            rename = Path.rename

            def fail_last(tmp, dest):
                if dest == files[-1]:
                    raise OSError("test failure on last staged file")
                return rename(tmp, dest)

            with patch.object(Path, "rename", fail_last):
                blocked(target, **settings)
            assert saved == [f.read_bytes() for f in files]

        # Rebuild a single accessory with other rigs and same-name materials
        # remaining in the scene, with the mesh alone selected.
        if len(plans) == 1 and plans[0][2]["name"].startswith(("pl_rac_", "pl_ah_")):
            src = plans[0][2]
            model = AquaPackage(src["aqp"]).models[0]
            settings.update(preserve_source=False, game_version="NGS" if model.IsNGS else "CLASSIC")
            save()
            exported = AquaPackage(target.read_bytes()).models[0]
            assert exported.IsNGS == model.IsNGS
            nodes = AquaNode(target.with_suffix(".aqn").read_bytes())
            expected = AquaNode(src["aqn"])
            assert [nodes.GetNodeName(i) for i in range(nodes.nodeList.Count)] == [
                expected.GetNodeName(i) for i in range(expected.nodeList.Count)]
            assert {t.texName.GetString() for t in exported.texfList} == {
                t.texName.GetString() for t in model.texfList}
            if not model.IsNGS:
                assert not exported.bonePalette.Count
                for vertices in exported.vtxlList:
                    assert 0 < vertices.bonePalette.Count <= 16
                    assert all(max(ids) < vertices.bonePalette.Count for ids in vertices.vertWeightIndices)
        print("PASS", path.name, [src["name"] for _, _, src in plans], flush=True)
    finally:
        for f in files:
            f.unlink(missing_ok=True)
    assert hashlib.sha256(path.read_bytes()).digest() == before


assert bpy.app.background
folder, *paths = [Path(arg) for arg in sys.argv[sys.argv.index("--") + 1:]]
assert folder.is_dir() and paths
for index, path in enumerate(paths):
    exercise(folder, path, index == 0)
