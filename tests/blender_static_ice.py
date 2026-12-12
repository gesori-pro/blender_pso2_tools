"""Headless Blender: -P tests/blender_static_ice.py -- [--distinct] <existing scratch folder> <ICE> [...]

Use a different output folder with no matching ICE names. No directories are created.
Use --distinct for compatible vanilla LODs with different geometry.
"""
import hashlib
import stat
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

import bpy

from bl_ext.user_default.pso2_tools import ice, static_aqp, static_ice


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def contents(path):
    archive = ice.IceFile.load(path)
    return [[(e.name, hashlib.sha256(e.data).hexdigest()) for e in group]
            for group in (archive.group_one, archive.group_two)]


def check(path, folder, full, distinct):
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    assert bpy.ops.pso2.import_ice(filepath=str(path)) == {"FINISHED"}
    obj = next(o for o in bpy.context.scene.objects if o.type == "MESH")
    source = obj[static_aqp.SOURCE]
    assert source["ice_path"] == str(path)
    member = source["ice_member"]
    inputs = static_ice._lod_paths(path, member)
    outputs = [folder / p.name for p in inputs]
    assert len(set(outputs)) == 3 and path in inputs
    assert all(not p.exists() and not p.is_symlink() for p in outputs)
    originals = [digest(p) for p in inputs]
    leftovers = set(folder.glob(".pso2-*.tmp"))
    with NamedTemporaryFile(dir=folder, suffix=".aqp", delete=False) as stream:
        target = Path(stream.name)

    def export(dest=target, **kwargs):
        return bpy.ops.pso2.export_aqp(filepath=str(dest), repack_lod_ice=True, **kwargs)

    def blocked(dest=target, **kwargs):
        before = {p: digest(p) if p.exists() else None for p in [*outputs, target, dest]}
        try:
            result = export(dest, **kwargs)
        except RuntimeError as exc:
            assert "Traceback" not in str(exc), exc
        else:
            assert result == {"CANCELLED"}
        assert before == {p: digest(p) if p.exists() else None for p in before}
        assert set(folder.glob(".pso2-*.tmp")) == leftovers

    try:
        if distinct:
            blocked()
            source["ice_path"] = str(next(p for p in inputs if p != path))
            blocked(share_lod_mesh=True)
            source["ice_path"] = str(path)
            if full:
                with patch.object(static_ice, "_dependencies", side_effect=[(b"A",), (b"B",)]):
                    blocked(share_lod_mesh=True)
        elif full:
            assert bpy.ops.pso2.export_aqp(filepath=str(target)) == {"FINISHED"}
            assert all(not p.exists() for p in outputs)
            assert export() == {"FINISHED"}
            assert target.read_bytes() == source["aqp"]
            assert [digest(p) for p in outputs] == originals
            blocked()
            source["ice_path"] = str(outputs[0])
            blocked(overwrite_lod_ice=True)
            source["ice_path"] = str(path)
            with patch.object(static_ice, "_lod_paths", return_value=[*inputs[:2], folder / target.stem]):
                blocked(overwrite_lod_ice=True)
            # The third slot has a valid file but the wrong LOD. Two staged
            # ICEs have already been built and must be discarded.
            with patch.object(static_ice, "_lod_paths", return_value=[*inputs[:2], inputs[0]]):
                blocked(overwrite_lod_ice=True)
            source["ice_path"] = ""
            blocked(overwrite_lod_ice=True)
            source["ice_path"] = str(path)

        obj.location.x += 0.375
        assert export(overwrite_lod_ice=full, overwrite_aqn=True, share_lod_mesh=distinct) == {"FINISHED"}
        assert not target.with_suffix(".aqn").exists()
        result = digest(target)
        assert result != source["sha256"]
        counts = []
        for old, new in zip(inputs, outputs, strict=True):
            expected = contents(old)
            old_hash = source["sha256"]
            new_hash = result
            if distinct:
                raw = next(ice.IceFile.load(old).glob(member)).data
                edited = target.read_bytes()
                old_hash = hashlib.sha256(raw).hexdigest()
                new_hash = hashlib.sha256(edited[:16] + raw[16:48] + edited[48:]).hexdigest()
            matches = [g for g in expected if (member, old_hash) in g]
            assert len(matches) == 1
            group = matches[0]
            group[group.index((member, old_hash))] = (member, new_hash)
            assert contents(new) == expected
            counts.append(sum(map(len, expected)))
        if full:
            obj.location.x += 0.125
            for protected in (outputs[1], target):
                mode = protected.stat().st_mode
                protected.chmod(stat.S_IREAD)
                try:
                    blocked(overwrite_lod_ice=True, share_lod_mesh=distinct)
                finally:
                    protected.chmod(mode)
        print("LOD PASS", member, "input", path, "entries", counts, "edited AQP", result, flush=True)
    finally:
        for p in [*outputs, target]:
            p.unlink(missing_ok=True)
    assert [digest(p) for p in inputs] == originals
    assert set(folder.glob(".pso2-*.tmp")) == leftovers


assert bpy.app.background
args = sys.argv[sys.argv.index("--") + 1:]
distinct = args[0] == "--distinct"
scratch, *files = [Path(a).absolute() for a in (args[1:] if distinct else args)]
assert files and scratch.is_dir()
for idx, filename in enumerate(files):
    check(filename, scratch, idx == 0, distinct)
