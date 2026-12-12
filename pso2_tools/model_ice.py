"""Replace only selected AQP payloads in one imported player ICE."""
import hashlib
import shutil
import struct
from pathlib import Path

from . import ice, static_ice
from .translations import report as _report

_SOURCE = "Reimport one original model ICE and enable Preserve original AQP to repack it."
_CHANGED = "The source ICE is missing or has changed. Reimport {path}."
_FORMAT = "Unsupported ICE layout in {path}. No files were replaced."
_MEMBER = "Cannot uniquely match the original AQP or AQN for {name} in the source ICE."


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def destination(sources, targets, overwrite):
    """Reject aliases before any output is staged, even with overwrite enabled."""
    if not sources or len(sources) != len(targets):
        raise ValueError(_report(_SOURCE))
    origins = {(s.get("ice_path"), s.get("ice_sha256"), s.get("batch")) for s in sources}
    if len(origins) != 1 or not all(next(iter(origins))):
        raise ValueError(_report(_SOURCE))
    path = Path(sources[0]["ice_path"])
    if not path.is_absolute() or not path.is_file():
        raise ValueError(_report(_CHANGED).format(path=path))
    folder = targets[0].parent.resolve()
    name = path.name if path.suffix.lower() in {"", ".ice"} else path.name + ".ice"
    output = targets[0].parent / name
    live_dirs = {"win32", "win32_na", "win32reboot", "win32reboot_na"}
    if (folder == path.parent.resolve()
            or any(p.name.lower() in live_dirs and p.parent.name.lower() == "data"
                   for p in (folder, *folder.parents))):
        raise ValueError(_report(static_ice._SEPARATE))
    for target in [*targets, output]:
        if target.parent.resolve() != folder or (target.exists() and target.samefile(path)):
            raise ValueError(_report(static_ice._SEPARATE))
        static_ice._check_output(target, overwrite)
    return output


def _compression(path):
    with path.open("rb") as stream:
        header = stream.read(0x150)
    if (len(header) != 0x150 or header[:4] != b"ICE\0"
            or struct.unpack_from("<I", header, 8)[0] != 4):
        raise ValueError(_report(_FORMAT).format(path=path))
    flags, total = struct.unpack_from("<II", header, 0x18)
    groups = [struct.unpack_from("<II", header, offset) for offset in (0x120, 0x130)]
    compressed = any(packed for _, packed in groups)
    # Zamboni writes the two v4 groups. Don't discard trailing groups or
    # change a legacy compression scheme it cannot reproduce.
    if (flags not in (0, 8) or (compressed and flags != 8) or total != path.stat().st_size
            or total != len(header) + sum(packed or raw for raw, packed in groups)):
        raise ValueError(_report(_FORMAT).format(path=path))
    return compressed


def pack(sources, outputs, staged):
    """Keep original envelopes, ordering, and every unselected member byte-for-byte."""
    from System.IO import File

    path = Path(sources[0]["ice_path"])
    if digest(path) != sources[0]["ice_sha256"]:
        raise ValueError(_report(_CHANGED).format(path=path))
    compress = _compression(path)
    archive = ice.load_archive(path)
    entries = list(static_ice._entries(archive))
    replaced = {}
    changed = False
    for source, (_, (data, skeleton, _)) in zip(sources, outputs, strict=True):
        name = source["name"]
        original = source["aqp"]
        matches = [entry for _, _, n, entry in entries if n.casefold() == name.casefold()]
        if (len(matches) != 1 or name.casefold() in replaced or len(data) != len(original)
                or skeleton != source.get("aqn")):
            raise ValueError(_report(_MEMBER).format(name=name))
        if skeleton is not None:
            node = Path(name).with_suffix(".aqn").name.casefold()
            nodes = [entry for _, _, n, entry in entries if n.casefold() == node]
            if len(nodes) != 1 or ice.IceDataFile.from_byte_array(nodes[0]).data != skeleton:
                raise ValueError(_report(_MEMBER).format(name=name))
        # The archive belongs to this export. Patch its existing byte[] in
        # place so the member header and padding stay intact.
        raw = memoryview(matches[0]).cast("B")
        offset = struct.unpack_from("<I", raw, 12)[0]
        if offset < 16 or raw[offset:] != original:
            raise ValueError(_report(_MEMBER).format(name=name))
        replaced[name.casefold()] = data
        if data != original:
            raw[offset:] = data
            changed = True

    # The packer can modify size fields while writing. Snapshot the full
    # member hashes before it runs and compare against a fresh readback.
    expected = static_ice._fingerprint(archive)
    if changed:
        File.WriteAllBytes(str(staged), archive.getRawData(compress, True))
    else:
        shutil.copyfile(path, staged)
    if digest(path) != sources[0]["ice_sha256"]:
        raise ValueError(_report(_CHANGED).format(path=path))
    if _compression(staged) != compress:
        raise ValueError(_report(static_ice._VERIFY).format(path=path))
    check = ice.load_archive(staged)
    actual = {n.casefold(): ice.IceDataFile.from_byte_array(e).data
              for _, _, n, e in static_ice._entries(check) if n.casefold() in replaced}
    if actual != replaced or static_ice._fingerprint(check) != expected:
        raise ValueError(_report(static_ice._VERIFY).format(path=path))
