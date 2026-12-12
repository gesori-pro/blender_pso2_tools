"""Repack three independent NGS build-part ICEs using one edited model."""
import hashlib
import re
import shutil
import stat
import struct
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import ice
from .translations import report as _report

_SOURCE = "Import a map ICE to repack LODs."
_LOCATION = "Cannot identify the source LOD. Keep the original ICE hash or the ob_*_l1.ice style name."
_MISSING = "Missing LOD {lod} source ICE at {path}."
_MISMATCH = "LOD {lod} does not match the imported map AQP or its LOD markers. Check {path}."
_SEPARATE = "Choose a folder separate from the source ICE files."
_EXISTS = "ICE output already exists. Enable overwrite or choose another folder. File {path}"
_VERIFY = "Verification failed for {path}. No files were published."
_READ_ONLY = "Cannot overwrite {path}. Check write access or choose a different folder."
_DISTINCT = "LOD {lod} has a different AQP. Enable 'Use this mesh for all LODs' to replace compatible meshes."


def _lod_paths(path: Path, member: str) -> list[Path]:
    """Derive all siblings from the member ID, including in multi-part mod folders."""
    if not path.is_absolute() or not re.fullmatch(r"ob_[0-9]{4}_[0-9]{4}\.aqp", member.lower()):
        raise ValueError(_report(_LOCATION))
    stem = Path(member).stem.lower()
    names = [f"{stem}_l{i}.ice" for i in (1, 2, 3)]
    hashes = [hashlib.md5(f"object/map_object/{n}".encode()).hexdigest() for n in names]
    if path.name.lower() in names:
        return [path.with_name(n) for n in names]

    suffix = path.suffix if path.suffix.lower() == ".ice" else ""
    for h in hashes:
        if path.name.lower() == h + suffix.lower():
            return [path.with_name(d + suffix) for d in hashes]
        if path.name.lower() == h[2:] + suffix.lower():
            # The game splits off two digits. Mod Manager usually flattens them.
            if path.parent.name.lower() == h[:2] and not all(
                (path.parent / (d[2:] + suffix)).is_file() for d in hashes
            ):
                return [path.parent.parent / d[:2] / (d[2:] + suffix) for d in hashes]
            return [path.with_name(d[2:] + suffix) for d in hashes]
    raise ValueError(_report(_LOCATION))


def _dependencies(entries, stem, lod):
    """Compare payloads only. The LOD suffix changes the ICE entry headers."""
    names = (f"{stem}.aqn", f"{stem}_l{lod}.aqn", f"{stem}_l{lod}.txl")
    result = []
    for name in names:
        found = [entry for _, _, n, entry in entries if n.lower() == name]
        if len(found) != 1:
            return None
        result.append(hashlib.sha256(ice.IceDataFile.from_byte_array(found[0]).data).digest())
    return tuple(result)


def _compatible(original, sibling, stem, imported_lod, lod):
    """Allow different geometry only for matching static map models."""
    from AquaModelLibrary.Data.PSO2.Aqua import AquaPackage

    from . import static_aqp

    for raw, level in ((original, imported_lod), (sibling, lod)):
        name = raw[16:48].split(b"\0", 1)[0].lower()
        if not raw.startswith(b"afp\0") or name != f"{stem}_l{level}.aqo".encode():
            return False
    a = static_aqp._validate(AquaPackage(ice.managed_bytes(original)))
    b = static_aqp._validate(AquaPackage(ice.managed_bytes(sibling)))
    return (static_aqp._materials(a) == static_aqp._materials(b)
            and set(static_aqp._bindings(a)) == set(static_aqp._bindings(b)))


def _entries(archive):
    from Zamboni import IceFile

    for group_id, group in enumerate((archive.groupOneFiles, archive.groupTwoFiles)):
        for index, entry in enumerate(group):
            yield group_id, index, IceFile.getFileName(entry), entry


def _fingerprint(archive):
    """Include the member envelopes, group boundaries and ordering in readback."""
    from System.Security.Cryptography import SHA256

    return [(g, i, name, bytes(SHA256.HashData(entry)))
            for g, i, name, entry in _entries(archive)]


def _pack_one(path, lod, member, original, data, staged, *, imported_lod, share_mesh, dependencies):
    from System import UInt32
    from System.IO import File
    from Zamboni.IceFileFormats import IceHeaderStructures

    def mismatch():
        return ValueError(_report(_MISMATCH).format(lod=lod, path=path))

    with path.open("rb") as stream:
        header = stream.read(0x150)
    # Only NGS ICE v4 has the group layout and packing flags used below.
    if (len(header) != 0x150 or header[:4] != b"ICE\0"
            or struct.unpack_from("<I", header, 8)[0] != 4
            or struct.unpack_from("<II", header, 0x18) != (8, path.stat().st_size)):
        raise mismatch()
    compress = any(struct.unpack_from("<I", header, pos)[0] for pos in (0x124, 0x134))
    archive = ice.load_archive(path)
    entries = list(_entries(archive))
    matches = [(g, i, entry) for g, i, name, entry in entries if name == member]
    stem = Path(member).stem.lower()
    markers = {name.lower() for _, _, name, _ in entries
               if re.fullmatch(rf"{stem}_l[0-9]+\.(aqn|txl)", name.lower())}
    if (len(matches) != 1 or not markers
            or any(not name.startswith(f"{stem}_l{lod}.") for name in markers)):
        raise mismatch()
    group_id, index, entry = matches[0]
    current = ice.IceDataFile.from_byte_array(entry).data
    if lod == imported_lod:
        # The source used to edit the model must still be exactly the one imported.
        if current != original:
            raise mismatch()
        if share_mesh:
            dependencies = _dependencies(entries, stem, lod)
    elif current != original:
        if not share_mesh:
            raise ValueError(_report(_DISTINCT).format(lod=lod))
        if (not dependencies or _dependencies(entries, stem, lod) != dependencies
                or not _compatible(original, current, stem, imported_lod, lod)):
            raise mismatch()
        # The package size and all mesh data come from the edited AQP. Keep
        # this archive's own 32-byte AQO name, e.g. ob_6100_0064_l3.aqo.
        data = data[:16] + current[16:48] + data[48:]

    if data == current:
        expected = _fingerprint(archive)
        shutil.copyfile(path, staged)
    else:
        envelope = IceHeaderStructures.IceFileHeader(member, UInt32(len(data)))
        group = (archive.groupOneFiles, archive.groupTwoFiles)[group_id]
        group[index] = ice.managed_bytes(bytes(envelope.GetBytes()) + data)
        # Zamboni can adjust entry size fields in place during packing.
        expected = _fingerprint(archive)
        File.WriteAllBytes(str(staged), archive.getRawData(compress, True))

    check = ice.load_archive(staged)
    actual = (check.groupOneFiles, check.groupTwoFiles)[group_id]
    if (_fingerprint(check) != expected
            or ice.IceDataFile.from_byte_array(actual[index]).data != data):
        raise ValueError(_report(_VERIFY).format(path=path))
    return dependencies


def _temporary(folder):
    with NamedTemporaryFile(dir=folder, prefix=".pso2-", suffix=".tmp", delete=False) as f:
        return Path(f.name)


def _check_output(target, overwrite):
    if target.is_symlink():
        raise ValueError(_report(_SEPARATE))
    if not target.exists():
        return
    if not overwrite and target.suffix.lower() != ".aqp":
        raise FileExistsError(_report(_EXISTS).format(path=target))
    if not target.is_file() or not target.stat().st_mode & stat.S_IWRITE:
        raise PermissionError(_report(_READ_ONLY).format(path=target))
    # Check Windows ACLs and file locks without truncating the destination.
    try:
        with target.open("r+b"):
            pass
    except OSError as exc:
        raise PermissionError(_report(_READ_ONLY).format(path=target)) from exc


def _publish(pairs, overwrite):
    """Keep previous outputs available for rollback until all renames succeed."""
    for _, target in pairs:
        _check_output(target, overwrite)
    backups = []
    with ExitStack() as rollback:
        for staged, target in pairs:
            existed = target.exists()
            if existed:
                backup = _temporary(target.parent)
                try:
                    target.replace(backup)
                except OSError:
                    backup.unlink(missing_ok=True)
                    raise
                backups.append(backup)
                rollback.callback(backup.replace, target)
            staged.rename(target)
            if not existed:
                rollback.callback(target.unlink, missing_ok=True)
        rollback.pop_all()
    # All renames committed. Cleanup errors must not report the export
    # as cancelled, and one locked backup must not prevent cleaning the rest.
    leftover = []
    for backup in backups:
        try:
            backup.unlink(missing_ok=True)
        except OSError:
            leftover.append(backup)
    return leftover


def export(source, path: Path, data: bytes, overwrite=False, *, share_mesh=False):
    if not source.get("ice_path") or not source.get("ice_member"):
        raise ValueError(_report(_SOURCE))
    member = source["ice_member"]
    imported = Path(source["ice_path"])
    inputs = _lod_paths(imported, member)
    if imported not in inputs:
        raise ValueError(_report(_LOCATION))
    imported_lod = inputs.index(imported) + 1
    outputs = [path.parent / p.name for p in inputs]
    if (path.suffix.lower() != ".aqp"
            or any(part.lower() in {"win32reboot", "win32reboot_na"}
                   for part in path.parent.resolve().parts)):
        raise ValueError(_report(_SEPARATE))
    for lod, original in enumerate(inputs, 1):
        if not original.is_file():
            raise ValueError(_report(_MISSING).format(lod=lod, path=original))
    for target in [*outputs, path]:
        if target.exists() and any(target.samefile(p) for p in inputs):
            raise ValueError(_report(_SEPARATE))
        _check_output(target, overwrite)

    with ExitStack() as cleanup:
        pairs = []
        for target in [*outputs, path]:
            staged = _temporary(path.parent)
            cleanup.callback(staged.unlink, missing_ok=True)
            pairs.append((staged, target))
        aqp = pairs[-1][0]
        aqp.write_bytes(data)
        if aqp.read_bytes() != data:
            raise ValueError(_report(_VERIFY).format(path=path))
        original_data = source["aqp"]
        # Inspect the imported LOD first, even when the user started at L2 or L3.
        dependencies = None
        for lod in sorted((1, 2, 3), key=lambda level: level != imported_lod):
            dependencies = _pack_one(
                inputs[lod - 1], lod, member, original_data, data, pairs[lod - 1][0],
                imported_lod=imported_lod, share_mesh=share_mesh, dependencies=dependencies,
            )
        leftover = _publish(pairs, overwrite)
        cleanup.pop_all()
        return leftover
