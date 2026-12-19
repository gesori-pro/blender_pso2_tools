"""Background Blender with PSO2 Tools enabled, -- <existing scratch folder> <player ICE> ..."""
import hashlib
import struct
import sys
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import bpy
from AquaModelLibrary.Data.PSO2.Aqua import AquaPackage
from bl_ext.user_default.pso2_tools import ice, model_ice, model_source as ms, static_ice


def entries(path):
    archive = ice.load_archive(path)
    return [(g, i, n, bytes(raw)) for g, i, n, raw in static_ice._entries(archive)]


def verify(original, output, replacements):
    updated = []
    for before, after in zip(original, entries(output), strict=True):
        assert before[:3] == after[:3]
        _, _, name, raw = before
        if name not in replacements:
            assert before == after, name
            continue
        payload = replacements[name].read_bytes()
        offset = struct.unpack_from("<I", raw, 12)[0]
        assert after[3] == raw[:offset] + payload
        assert raw != after[3]
        old = raw[offset:]
        a, b = AquaPackage(old), AquaPackage(payload)
        assert a.models.Count == b.models.Count
        # Exactly the imported internal level was edited.
        assert sum(old[s:e] != payload[s:e] for s, e in ms._entries(a)) == 1
        updated.append(name)
    assert set(updated) == set(replacements)


def check(folder, path, failures):
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    original = entries(path)
    assert bpy.ops.pso2.import_ice(filepath=str(path)) == {"FINISHED"}
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    target = folder / (uuid4().hex[:12] + ".aqp")
    archive = folder / path.name
    plans = list(ms.jobs(meshes, target, {}))
    outputs = {src["name"]: dest for dest, _, src in plans}
    assert all(src["ice_sha256"] == before and Path(src["ice_path"]) == path for _, _, src in plans)
    touched = [archive, *outputs.values(), *(p.with_suffix(".aqn") for p in outputs.values())]
    assert folder.resolve() != path.parent.resolve()
    assert all(not p.exists() and not p.is_symlink() for p in touched)
    leftovers = set(folder.glob(".pso2-*.tmp"))

    def export(**overrides):
        settings = {"repack_model_ice": True, "overwrite_lod_aqp": True, "overwrite_model_ice": True}
        return bpy.ops.pso2.export_aqp(filepath=str(target), **(settings | overrides))

    def blocked(**overrides):
        saved = {f: model_ice.digest(f) if f.exists() else None for f in touched}
        try:
            result = export(**overrides)
        except RuntimeError as exc:
            assert "Traceback" not in str(exc), exc
        else:
            assert result == {"CANCELLED"}
        assert saved == {f: model_ice.digest(f) if f.exists() else None for f in touched}
        assert set(folder.glob(".pso2-*.tmp")) == leftovers

    try:
        assert export(overwrite_model_ice=False) == {"FINISHED"}
        assert archive.read_bytes() == path.read_bytes()
        assert not any(p.with_suffix(".aqn").exists() for p in outputs.values())
        node = target.with_suffix(".aqn")
        node.write_bytes(b"unrelated loose AQN")
        for obj in meshes:
            obj.location.x += .125
        bpy.context.view_layer.update()
        if failures:
            blocked(overwrite_model_ice=False)
            blocked(preserve_source=False)
            source = plans[0][2]
            recorded = source["ice_path"]
            del source["ice_path"]
            blocked()
            source["ice_path"] = recorded
            source["ice_sha256"] = "0" * 64
            blocked()
            source["ice_sha256"] = before
            # Reject corruption after packing, then simulate the final rename failing.
            with patch.object(static_ice, "_fingerprint", side_effect=[["good"], ["bad"]]):
                blocked()
            rename = Path.rename

            def fail_archive(tmp, dest):
                if dest.resolve() == archive.resolve():
                    raise OSError("test failure publishing ICE")
                return rename(tmp, dest)

            with patch.object(Path, "rename", fail_archive):
                blocked()
        assert export(overwrite_aqn=True) == {"FINISHED"}
        verify(original, archive, outputs)
        if len(outputs) > 1:
            # A single separate LOD must leave the other AQP files intact.
            assert export(model_lod="2") == {"FINISHED"}
            selected = next(n for n in outputs if n.endswith("_l2.aqp"))
            verify(original, archive, {selected: target})
        elif AquaPackage(plans[0][2]["aqp"]).models.Count > 1:
            assert export(model_lod="1") == {"FINISHED"}
            verify(original, archive, outputs)
        assert node.read_bytes() == b"unrelated loose AQN"
        print("PASS", path.name, len(original), list(outputs), flush=True)
    finally:
        for p in touched:
            p.unlink(missing_ok=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert set(folder.glob(".pso2-*.tmp")) == leftovers


assert bpy.app.background
scratch, *archives = [Path(a).absolute() for a in sys.argv[sys.argv.index("--") + 1:]]
assert scratch.is_dir() and archives
for i, source_ice in enumerate(archives):
    check(scratch, source_ice, i == 0)
