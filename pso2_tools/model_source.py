"""Edit original AQP vertex streams without rebuilding material or skin tables."""
import hashlib
import re
import struct
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path

import bpy
import numpy as np

from .ice import managed_bytes
from .static_aqp import _array, _bindings, _materials
from .translations import report as _report

SOURCE = "pso2_model_source"
INDEX = "pso2_model_part"
RIG = "pso2_model_rig"
MATERIAL = "pso2_model_material"
BASIS = "pso2_model_basis"
_VERIFY = "AQP or AQN verification failed for {name}. No files were replaced."
_REBUILD = "Cannot preserve {name}. Check the original meshes, weights, UV seams and rig, or disable Preserve original AQP to rebuild."
_MIXED = "Choose one model or LOD family. Use Selected Objects to limit the export."
_LOD = re.compile(r"_l([123])$", re.I)
_UV_CODES = (16, 17, 18, 19, 34, 35, 36, 37)


def _invalid(name):
    return ValueError(_report(_REBUILD).format(name=name))


def vertex_map(model):
    """Map post-split VTXL indices to the original VSET and vertex index."""
    counts = Counter(x.vsetIndex for x in model.meshList)
    result = []
    for i, mesh in enumerate(model.meshList):
        v = mesh.vsetIndex
        if v < 0 or v >= model.vtxlList.Count or mesh.psetIndex < 0:
            return None
        if model.IsNGS and counts[v] > 1:
            if i >= model.strips.Count:
                return None
            # AML's splitVSETPerMesh visits strips in mesh order.
            ids = np.asarray(model.strips[i].triStrips.ToArray())
            _, first = np.unique(ids, return_index=True)
            indices = ids[np.sort(first)]
        else:
            indices = np.arange(model.vtxlList[v].vertPositions.Count)
        result.append((v, indices))
    return result


def _geometry(mesh):
    digest = hashlib.sha256()
    digest.update(_array(mesh.loops, "vertex_index", 1, np.int32))
    digest.update(_array(mesh.polygons, "loop_start", 1, np.int32))
    digest.update(_array(mesh.polygons, "material_index", 1, np.int32))
    for color in mesh.color_attributes:
        digest.update(_array(color.data, "color", 4))
    return digest.hexdigest()


def _weights(obj):
    digest = hashlib.sha256()
    # The same group numbers with reordered group names are different weights.
    for group in obj.vertex_groups:
        digest.update(group.name.encode() + b"\0")
    for v in obj.data.vertices:
        for g in v.groups:
            digest.update(struct.pack("<IIf", v.index, g.group, g.weight))
    return digest.hexdigest()


def _bones(rig):
    if not rig:
        return ""
    digest = hashlib.sha256()
    for b in rig.data.bones:
        digest.update((b.name + "\0" + (b.parent.name if b.parent else "") + "\0").encode())
        digest.update(np.asarray(b.matrix_local, dtype="<f4").tobytes())
    return digest.hexdigest()


def _uv_hash(layer):
    return hashlib.sha256(_array(layer.uv, "vector", 2)).hexdigest()


def _positions(vtxl):
    """Read the dense System.Numerics.Vector3 array in one interop call."""
    from System import Array, Single
    from System.Numerics import Vector3
    from System.Runtime.InteropServices import GCHandle, GCHandleType, Marshal

    points = vtxl.vertPositions.ToArray()
    if not isinstance(points, Array[Vector3]) or Marshal.SizeOf[Vector3]() != 12:
        return np.array([(p.X, p.Y, p.Z) for p in points], dtype="<f4")
    floats = Array.CreateInstance(Single, 3 * len(points))
    if len(points):
        handle = GCHandle.Alloc(points, GCHandleType.Pinned)
        try:
            Marshal.Copy(handle.AddrOfPinnedObject(), floats, 0, len(floats))
        finally:
            handle.Free()
    return np.frombuffer(floats, dtype=np.float32).reshape(-1, 3)


def _parts(model, mapping):
    if mapping is None or len(mapping) != model.meshList.Count:
        return
    for i, (v, indices) in enumerate(mapping):
        mesh = model.meshList[i]
        pos = _positions(model.vtxlList[mesh.vsetIndex])
        strip = model.strips[mesh.psetIndex]
        groups = list(strip.faceGroups) or [strip.triIdCount]
        for j, count in enumerate(groups):
            if not count:
                continue
            subset = slice(None)
            if len(groups) > 1:
                group = strip.GetTrianglesFaceGroup(j, True)
                if group.vertexMappingList is not None:
                    subset = np.asarray(group.vertexMappingList.ToArray())
            yield model.GetMeshName(i, True, j), v, indices[subset], pos[subset]


def capture(operator, context, model, mapping, name, aqp, aqn, batch, level, *, ice_path=None, ice_hash=None):
    """One persistent Blender ID per original file, also for embedded ICE members."""
    objects = [o for o in context.selected_objects if o.type == "MESH"]
    if not objects:
        return
    source = bpy.data.texts.new("PSO2 model - " + name)
    source.use_fake_user = False
    source["name"] = name
    source["batch"] = batch
    source["level"] = level
    if ice_path and ice_hash:
        source["ice_path"] = str(ice_path)
        source["ice_sha256"] = ice_hash
    for key, data in (("aqp", aqp), ("aqn", aqn)):
        if data:
            source[key] = bytes(data)
            source[key + "_sha"] = hashlib.sha256(data).hexdigest()
    for obj in objects:
        obj[SOURCE] = source
        obj[INDEX] = -1

    context.view_layer.update()
    by_name = {re.sub(r"\.\d{3,}$", "", obj.name): obj for obj in objects}
    try:
        for part, (key, v, ids, pos) in enumerate(_parts(model, mapping)):
            obj = by_name.pop(key)
            mesh = obj.data
            if (len(mesh.materials) > 1 or len(ids) != len(pos)
                    or not np.array_equal(pos, _array(mesh.vertices, "co", 3))):
                raise _invalid(name)
            rig = obj.find_armature()
            if rig:
                obj[RIG] = rig
                if "bones" not in source:
                    source["bones"] = _bones(rig)
            if mesh.materials and mesh.materials[0]:
                obj[MATERIAL] = mesh.materials[0]
            obj[INDEX] = part
            obj[BASIS] = np.asarray(obj.matrix_world).ravel().tolist()
            # Store mappings on the source, not editable per-vertex float attributes.
            source[str(part)] = {
                "vset": v, "ids": ids.astype("<u4").tobytes(),
                "geometry": _geometry(mesh), "weights": _weights(obj),
                "uv": ",".join(_uv_hash(layer) for layer in mesh.uv_layers),
                "uv_names": ",".join(layer.name for layer in mesh.uv_layers),
            }
        if by_name or len(objects) != len({o[INDEX] for o in objects}):
            raise _invalid(name)
        source["count"] = len(objects)
    except (KeyError, IndexError, ValueError, TypeError):
        operator.report({"WARNING"}, str(_invalid(name)))


def jobs(objects, path, options):
    """Never combine unrelated imported models or feed multiple LOD rigs to FBX."""
    if path.suffix.lower() != ".aqp":
        raise _invalid(path.name)
    groups = defaultdict(list)
    for obj in objects:
        source = obj.get(SOURCE)
        if INDEX in obj and not source:
            raise _invalid(obj.name)
        groups[source].append(obj)
    lod = options.get("model_lod", "AUTO")
    if not groups:
        raise ValueError(_report(_MIXED))
    if None in groups:
        if len(groups) != 1 and options.get("preserve_source", True):
            raise ValueError(_report(_MIXED))
        if lod != "AUTO" or len(groups) > 2:
            raise ValueError(_report(_MIXED))
        yield path, objects, None
        return
    levels = {}
    family = set()
    for source, parts in groups.items():
        stem = Path(source["name"]).stem
        family.add((source["batch"], _LOD.sub("", stem).casefold()))
        match = _LOD.search(stem)
        level = match[1] if match else str(source["level"])
        if len(family) != 1 or level in levels:
            raise ValueError(_report(_MIXED))
        levels[level] = (parts, source)
    if lod != "AUTO":
        if lod not in levels:
            raise ValueError(_report("LOD {lod} is not in the export selection.").format(lod=lod))
        levels = {lod: levels[lod]}
    for level, (parts, source) in sorted(levels.items()):
        target = path
        if len(levels) > 1:
            stem = _LOD.sub("", path.stem)
            target = path.with_name(stem + ("" if level == "1" else "_l" + level) + ".aqp")
            if target != path and target.exists() and not options.get("overwrite_lod_aqp"):
                raise FileExistsError(_report("Additional LOD file already exists at {path}.").format(path=target))
        yield target, parts, source


@contextmanager
def _geometry_view(context, obj, apply):
    # The game skinning modifier replaces "position" with its live preview.
    # Always start from the editable bind mesh, including for Classic.
    if not apply:
        yield obj.data
        return
    preview = []
    others = False
    for mod in obj.modifiers:
        if not mod.show_viewport:
            continue
        if mod.type == "ARMATURE" or (mod.type == "NODES" and mod.node_group
                                     and mod.node_group.get("pso2_affine_skinning")):
            preview.append(mod)
        else:
            others = True
    if not others and obj.data.shape_keys is None:
        yield obj.data
        return
    try:
        for mod in preview:
            mod.show_viewport = False
        yield obj.evaluated_get(context.evaluated_depsgraph_get()).data
    finally:
        for mod in preview:
            mod.show_viewport = True
        context.view_layer.update()


def _entries(package):
    start = 16
    for entry in package.afpEnvelopes:
        end = start + entry.totalSize
        if Path(str(entry.fileName.GetString())).suffix.lower() in {".aqo", ".aqp", ".tro", ".trp"}:
            yield start, end
        start = end


def _streams(data, model, start):
    # AFP header + first directory entry + NIFL header. Validate all native
    # addresses against the decoded positions before writing a single vertex.
    rel = start + 0x50
    if (data[:4] != b"afp\0" or data[rel-32:rel-28] != b"NIFL" or data[rel:rel+4] != b"REL0"):
        raise _invalid("AQP")
    header = rel + struct.unpack_from("<I", data, rel + 8)[0]
    if struct.unpack_from("<I", data, header)[0] != model.objc.type:
        raise _invalid("OBJC")
    streams = []
    offset = rel + model.objc.vtxlStartOffset
    for i, vs in enumerate(model.vsetList):
        stride = model.objc.largetsVtxl if model.IsNGS else vs.vertDataSize
        if not model.IsNGS:
            offset = rel + vs.vtxlOffset
        layout = model.vtxeList[vs.vtxeCount if model.IsNGS else i]
        fields = {}
        for e in layout.vertDataTypes:
            if e.dataType not in (0, 2, 32, 33, *_UV_CODES):
                continue
            kind = {2: ("<f4", 2), 3: ("<f4", 3), 12: ("<i2", 2),
                    14: ("<i2", 2), 15: ("<i2", 3), 18: ("<f2", 2)}.get(e.structVariation)
            if kind is None:
                continue
            dtype, width = kind
            if not 0 <= e.relativeAddress <= stride - width * np.dtype(dtype).itemsize:
                raise _invalid("VTXE")
            fields[e.dataType] = np.ndarray(
                (vs.vtxlCount, width), dtype, data, offset + e.relativeAddress,
                strides=(stride, np.dtype(dtype).itemsize),
            )
        if (0 not in fields or fields[0].dtype != np.float32
                or not np.array_equal(fields[0], _positions(model.vtxlList[i]))):
            raise _invalid("VTXL")
        streams.append(fields)
        offset += stride * vs.vtxlCount
    return header, streams


def _patch(context, obj, record, streams, writes, bind_directions, options):
    if obj.mode == "EDIT":
        obj.update_from_editmode()
    material = obj.material_slots[0].material if obj.material_slots else None
    original = obj.get(MATERIAL)
    if material != original:
        from .material import FBX_MATERIAL_RE

        # Blender copies keep both saved shader and texture registers.
        if (not material or not original or not original.get("pso2_material_name")
                or original.get("pso2_material_name") != material.get("pso2_material_name")
                or original.get("pso2_tsta") != material.get("pso2_tsta")
                or (FBX_MATERIAL_RE.fullmatch(material.name)
                    and re.sub(r"\.\d{3,}$", "", material.name)
                    != re.sub(r"\.\d{3,}$", "", original["pso2_material_name"]))):
            raise _invalid(obj.name)
    if (len(obj.material_slots) > 1 or obj.get(RIG) != obj.find_armature()
            or record["weights"] != _weights(obj)):
        raise _invalid(obj.name)
    ids = np.frombuffer(record["ids"], dtype="<u4")
    vset = record["vset"]
    fields = streams[vset]

    def write(key, indices, values):
        if key not in fields or fields[key].shape[1] != values.shape[1] or not np.isfinite(values).all():
            raise _invalid(obj.name)
        channel = fields[key]
        if channel.dtype == np.int16:
            if np.any(np.abs(values) > 1.00004):
                raise _invalid(obj.name)
            values = np.rint(values.clip(-1, 1) * 32767)
        values = values.astype(channel.dtype)
        if not np.isfinite(values).all():
            raise _invalid(obj.name)
        # A shared native vertex cannot have two different loop UVs, or
        # move in different directions in two of the split Blender meshes.
        if (vset, key) not in writes:
            writes[vset, key] = np.zeros(len(channel), dtype=bool)
        seen = writes[vset, key]
        used = seen[indices]
        if not np.array_equal(channel[indices[used]], values[used]):
            raise _invalid(obj.name)
        channel[indices] = values
        if not np.array_equal(channel[indices], values):
            raise _invalid(obj.name)
        seen[indices] = True

    basis = np.asarray(obj[BASIS]).reshape(4, 4)
    world = np.asarray(obj.matrix_world)
    transform = np.eye(4) if np.array_equal(basis, world) else np.linalg.solve(basis, world)
    transform[:3] *= options.get("global_scale", 1.0)
    linear = transform[:3, :3]
    if not np.isfinite(transform).all() or np.linalg.det(linear) <= 1e-12:
        raise _invalid(obj.name)
    with _geometry_view(context, obj, options.get("use_mesh_modifiers", True)) as mesh:
        hashes = record["uv"].split(",") if record["uv"] else []
        if (len(mesh.vertices) != len(ids) or record["geometry"] != _geometry(mesh)
                or len(mesh.uv_layers) != len(hashes)
                or ",".join(layer.name for layer in mesh.uv_layers) != record["uv_names"]):
            raise _invalid(obj.name)
        pos = _array(mesh.vertices, "co", 3)
        if not np.array_equal(transform, np.eye(4)):
            pos = pos @ linear.T + transform[:3, 3]
        write(0, ids, pos)
        if not np.allclose(linear, np.eye(3), atol=1e-7, rtol=0):
            for key in (2, 32, 33):
                if key not in fields:
                    continue
                matrix = np.linalg.inv(linear).T if key == 2 else linear
                # Different face groups can refer to the same native vertex.
                # Always rotate its original normal or tangent exactly once.
                if (vset, key) not in bind_directions:
                    bind_directions[vset, key] = fields[key].copy()
                directions = bind_directions[vset, key][ids] @ matrix.T
                norm = np.linalg.norm(directions, axis=1, keepdims=True)
                write(key, ids, directions / np.where(norm > 0, norm, 1))
        for i, layer in enumerate(mesh.uv_layers):
            if _uv_hash(layer) == hashes[i]:
                continue
            uv = _array(layer.uv, "vector", 2)
            uv[:, 1] = 1 - uv[:, 1]
            corners = _array(mesh.loops, "vertex_index", 1, np.int32).ravel()
            match = re.fullmatch("UVChannel_([1-8])", layer.name)
            if not match:
                raise _invalid(obj.name)
            write(_UV_CODES[int(match[1]) - 1], ids[corners], uv)


def signature(model, positions=None):
    """Compare persisted data rather than in-memory object identities."""
    coordinates = []
    for i, vertices in enumerate(model.vtxlList):
        xyz = positions[i][0] if positions else _positions(vertices)
        if not len(xyz) or not np.isfinite(xyz).all():
            raise _invalid("VTXL")
        coordinates.append(hashlib.sha256(xyz.tobytes()).digest())
    return (
        model.objc.type, _bindings(model), _materials(model), tuple(model.bonePalette),
        [(v.vertPositions.Count, tuple(v.bonePalette)) for v in model.vtxlList],
        [(s.format0xC31, np.asarray(s.triStrips.ToArray()).tobytes()) for s in model.strips],
        coordinates,
    )


def skeleton_signature(sk):
    return ([(str(sk.GetNodeName(i)), n.parentId, n.boneShort1, n.boneShort2,
              tuple(getattr(getattr(n, row), axis) for row in ("m1", "m2", "m3", "m4") for axis in "XYZW"))
             for i, n in enumerate(sk.nodeList)],
            [(str(n.boneName.GetString()), n.parentId) for n in sk.nodoList])


def original_package(source, parts, *, single=False):
    from AquaModelLibrary.Data.PSO2.Aqua import AquaPackage

    name = source["name"]
    original, skeleton = source["aqp"], source.get("aqn")
    if (hashlib.sha256(original).hexdigest() != source["aqp_sha"]
            or (skeleton and hashlib.sha256(skeleton).hexdigest() != source["aqn_sha"])
            or sorted(o[INDEX] for o in parts) != list(range(source.get("count", 0)))):
        raise _invalid(name)
    package = AquaPackage(managed_bytes(original))
    if single and package.models.Count != 1:
        raise _invalid(name)
    return package


def encode(context, source, parts, rig, options):
    name = source["name"]
    if _bones(rig) != source.get("bones", ""):
        raise _invalid(name)
    package = original_package(source, parts)
    original, skeleton = source["aqp"], source.get("aqn")
    entries = list(_entries(package))
    level = source["level"] - 1
    if len(entries) != package.models.Count or not 0 <= level < len(entries):
        raise _invalid(name)
    model = package.models[level]
    start, end = entries[level]
    data = bytearray(original)
    header, streams = _streams(data, model, start)
    writes = {}
    bind_directions = {}
    for obj in parts:
        _patch(context, obj, source[str(obj[INDEX])], streams, writes, bind_directions, options)
    # OBJC stores the two centres and half extents at 0x6c, 0x80 and
    # 0x90. Keep reserved words and game-specific negative radius sentinels.
    bounds = header + 0x6C
    radius = model.objc.bounds.boundingRadius
    if struct.unpack_from("<f", data, bounds + 16)[0] != radius:
        raise _invalid(name)
    if any(not np.array_equal(s[0], _positions(model.vtxlList[i])) for i, s in enumerate(streams)):
        points = np.concatenate([s[0] for s in streams]).astype(np.float64)
        low, high = points.min(axis=0), points.max(axis=0)
        center = (low + high) / 2
        for off in (0, 20):
            struct.pack_into("<3f", data, bounds + off, *center)
        struct.pack_into("<3f", data, bounds + 36, *((high - low) / 2))
        if radius >= 0:
            radius = float(np.linalg.norm(points - center, axis=1).max())
    if options.get("override_bounding_radius"):
        radius = options["bounding_radius"]
    struct.pack_into("<f", data, bounds + 16, radius)
    if data[:start+48] != original[:start+48] or data[end:] != original[end:]:
        raise _invalid(name)
    expected = [signature(m, streams if i == level else None) for i, m in enumerate(package.models)]
    # An explicit single-level export can also extract an embedded AQO.
    # AUTO keeps its siblings, padding and directory byte for byte.
    if (len(entries) > 1 and options.get("model_lod", "AUTO") != "AUTO"
            and not options.get("repack_model_ice") and not _LOD.search(Path(name).stem)):
        data = data[:16] + data[start:end]
        struct.pack_into("<I", data, 4, 1)
        expected = [expected[level]]
    return bytes(data), skeleton, expected


def publish(outputs, overwrite, *, ice_sources=None, overwrite_ice=False):
    """Read all staged packages and skeletons before replacing any destination."""
    from AquaModelLibrary.Data.PSO2.Aqua import AquaNode, AquaPackage
    from . import model_ice, static_ice

    pairs = []
    if ice_sources is not None:
        archive_path = model_ice.destination(ice_sources, [path for path, _ in outputs], overwrite_ice)
    with ExitStack() as cleanup:
        def temporary(target):
            tmp = static_ice._temporary(target.parent)
            cleanup.callback(tmp.unlink, missing_ok=True)
            pairs.append((tmp, target))
            return tmp

        def stage(target, payload):
            tmp = temporary(target)
            tmp.write_bytes(payload)
            content = tmp.read_bytes()
            if content != payload:
                raise ValueError(_report(_VERIFY).format(name=target.name))
            return content

        for target, (data, skeleton, expected) in outputs:
            pkg = AquaPackage(managed_bytes(stage(target, data)))
            if (not pkg.models.Count or [signature(m) for m in pkg.models] != expected
                    or not pkg.models[0].meshList.Count):
                raise ValueError(_report(_VERIFY).format(name=target.name))
            if skeleton:
                sk = AquaNode(managed_bytes(skeleton))
                # AQP-only repacking never reads or writes loose AQN files.
                if ice_sources is None:
                    node = target.with_suffix(".aqn")
                    if node.exists() and not overwrite:
                        other = node.read_bytes()
                        if other != skeleton and skeleton_signature(AquaNode(managed_bytes(other))) != skeleton_signature(sk):
                            raise ValueError(_report("The existing AQN does not match {name}.").format(name=target.name))
                    else:
                        other = stage(node, skeleton)
                        if skeleton_signature(AquaNode(managed_bytes(other))) != skeleton_signature(sk):
                            raise ValueError(_report(_VERIFY).format(name=node.name))
                for model in pkg.models:
                    palettes = [model.bonePalette] if model.IsNGS else [v.bonePalette for v in model.vtxlList]
                    if any(i >= sk.nodeList.Count for palette in palettes for i in palette):
                        raise ValueError(_report(_VERIFY).format(name=target.name))
        if ice_sources is not None:
            model_ice.pack(ice_sources, outputs, temporary(archive_path))
        return static_ice._publish(pairs, overwrite=ice_sources is None or overwrite_ice)
