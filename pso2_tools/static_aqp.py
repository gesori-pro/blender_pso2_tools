"""Lossless import/export for the packed, rigid NGS build-part layout.

FBX is only the editable view. Assimp's generic model writer replaces OBJC,
VTXE and the material tables, even when nothing was edited. Keep a single
source AQP per import, including when the source was an ICE member.
"""
import hashlib
import re
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile

import bpy
import numpy as np

from .ice import managed_bytes
from .translations import report as _report

SOURCE = "pso2_static_source"
INDEX = "pso2_static_index"
MATERIAL = "pso2_static_material"
BASIS = "pso2_static_basis"
CORNERS = "pso2_static_corners"
VERTEX = ".pso2_static_vertex"
COPIES = ".pso2_static_extra_faces"

# (semantic, storage, offset) in the single shared VTXE.
_LAYOUT = (
    (0, 3, 0), (2, 15, 12), (33, 15, 20), (32, 15, 28),
    (3, 5, 36), (4, 5, 40), (16, 14, 44),
)
_VERTEX = np.dtype([
    ("position", "<f4", 3), ("normal", "<i2", 4), ("binormal", "<i2", 4),
    ("tangent", "<i2", 4), ("colors", "u1", 8), ("uv", "<i2", 2),
])

_REIMPORT = "Missing static map data. Reimport the original AQP or ICE before exporting."
_UNSUPPORTED = "This static map layout cannot be exported safely."
_MIXED = "Export meshes from one static map AQP at a time."
_MATERIAL = "Keep the original material and one UV map per static mesh. Check {name}."
_INVALID = "Check the geometry and UV range of static mesh {name}."
_VERIFY = "Static AQP verification failed. The destination was not changed."


def is_build_part(model):
    h = model.objc
    return (h.type, h.unkMeshValue, h.largetsVtxl) == (0x20C34, 0x49, 48)


def _validate(package):
    if package.models.Count != 1 or package.motions.Count or package.tpns.Count:
        raise ValueError(_report(_UNSUPPORTED))
    model = package.models[0]
    h = model.objc
    if (not is_build_part(model) or h.vtxeCount != 1 or h.bonePaletteOffset
            or h.unrmOffset or h.mesh2Count or h.pset2Count or h.globalStrip3Offset
            or not h.meshCount or not h.meshCount == h.vsetCount == h.psetCount):
        raise ValueError(_report(_UNSUPPORTED))
    layout = model.vtxeList[0]
    if tuple((v.dataType, v.structVariation, v.relativeAddress)
             for v in layout.vertDataTypes) != _LAYOUT:
        raise ValueError(_report(_UNSUPPORTED))

    vertices = indices = 0
    for i, mesh in enumerate(model.meshList):
        vs, ps, strip = model.vsetList[i], model.psetList[i], model.strips[i]
        if (mesh.vsetIndex != i or mesh.psetIndex != i or vs.vtxeCount
                or vs.vertDataSize != _VERTEX.itemsize or vs.edgeVertsCount
                or vs.vtxlStartVert != vertices or ps.stripStartCount != indices
                or vs.vtxlCount != model.vtxlList[i].vertPositions.Count
                or not 0 < vs.vtxlCount <= 65535
                or not ps.psetFaceCount or ps.psetFaceCount % 3
                or not strip.format0xC31 or list(strip.faceGroups) != [ps.psetFaceCount]
                or strip.triStrips.Count != ps.psetFaceCount
                or np.max(np.asarray(strip.triStrips.ToArray())) >= vs.vtxlCount
                or not 0 <= mesh.tsetIndex < h.tsetCount
                or not 0 <= mesh.mateIndex < h.mateCount
                or not 0 <= mesh.rendIndex < h.rendCount
                or not 0 <= mesh.shadIndex < h.shadCount):
            raise ValueError(_report(_UNSUPPORTED))
        vertices += vs.vtxlCount
        indices += ps.psetFaceCount
    if (vertices, indices) != (h.totalVTXLCount, h.totalStripFaces):
        raise ValueError(_report(_VERIFY))
    return model


def _array(collection, key, width, dtype=np.float32):
    data = np.empty(len(collection) * width, dtype=dtype)
    collection.foreach_get(key, data)
    return data.reshape(-1, width)


def _corners(mesh):
    """Hash the FBX view. Blender may discard duplicate faces on import."""
    digest = hashlib.sha256()
    digest.update(_array(mesh.loops, "vertex_index", 1, np.int32))
    digest.update(_array(mesh.polygons, "loop_start", 1, np.int32))
    digest.update(_array(mesh.uv_layers[0].uv, "vector", 2))
    digest.update(_array(mesh.corner_normals, "vector", 3))
    return digest.hexdigest()


def _packed(model, i):
    packed = model.vtxlList[i].GetBytes(model.vtxeList[0], _VERTEX.itemsize)
    return np.frombuffer(bytes(packed), _VERTEX)


def _remember_duplicates(mesh, strip):
    # The room's mesh 24 contains 180 repeated triangles that disappear in
    # FBX. Associate their multiplicity with the surviving Blender faces so
    # a UV edit retains them and deleting a face removes all of its copies.
    if len(mesh.loops) == strip.triStrips.Count:
        return
    faces = np.asarray(strip.triStrips.ToArray()).reshape(-1, 3)
    counts = Counter(map(tuple, faces))
    extra = np.array([counts[tuple(p.vertices)] - 1 for p in mesh.polygons], dtype=np.int32)
    if np.any(extra < 0) or extra.sum() + len(extra) != len(faces):
        raise ValueError(_report(_UNSUPPORTED))
    layer = mesh.attributes.new(COPIES, "INT", "FACE")
    layer.data.foreach_set("value", extra)


def capture(operator, context, package, name, data, source_ice=None):
    objects = [o for o in context.selected_objects if o.type == "MESH"]
    # A failed mapping must never make this look like a generic character.
    for obj in objects:
        obj[INDEX] = -1
    try:
        model = _validate(package)
        expected = {model.GetMeshName(i, True, 0): i for i in range(model.meshList.Count)}
        context.view_layer.update()
        for obj in objects:
            key = re.sub(r"\.\d{3,}$", "", obj.name)
            i = expected.pop(key, None)
            mesh = obj.data
            if (i is None or len(mesh.uv_layers) != 1 or len(mesh.materials) != 1
                    or not np.array_equal(_array(mesh.vertices, "co", 3),
                                          _packed(model, i)["position"])):
                raise ValueError(_report(_UNSUPPORTED))
            _remember_duplicates(mesh, model.strips[i])
            obj[INDEX] = i
        if expected:
            raise ValueError(_report(_UNSUPPORTED))
    except ValueError as exc:
        operator.report({"WARNING"}, str(exc))
        return

    # An ID link survives object/text renames, Save As and append. Raw bytes
    # live once on the Text ID, not as a multi-megabyte line in the editor.
    source = bpy.data.texts.new("PSO2 static - " + name)
    source.use_fake_user = False
    source["aqp"] = bytes(data)
    source["sha256"] = hashlib.sha256(data).hexdigest()
    if source_ice is not None:
        source["ice_path"] = str(source_ice)
        source["ice_member"] = name
    for obj in objects:
        mesh = obj.data
        obj[SOURCE] = source
        obj[MATERIAL] = mesh.materials[0]
        obj[BASIS] = np.asarray(obj.matrix_world).ravel().tolist()
        obj[CORNERS] = _corners(mesh)
        # Preserve both native colour channels across face/vertex deletion.
        ids = mesh.attributes.new(VERTEX, "INT", "POINT")
        ids.data.foreach_set("value", np.arange(len(mesh.vertices), dtype=np.int32))


def _meshes(context, options):
    if options.get("use_active_collection"):
        objects = context.view_layer.active_layer_collection.collection.all_objects
    elif collection := options.get("collection"):
        selected_collection = bpy.data.collections.get((collection, None))
        if selected_collection is None:
            return iter(())
        objects = selected_collection.all_objects
    elif options.get("use_selection"):
        objects = context.selected_objects or []
    else:
        objects = context.view_layer.objects
    selected = set(context.selected_objects or []) if options.get("use_selection") else None
    return (o for o in objects if o.type == "MESH"
            and (selected is None or o in selected)
            and (not options.get("use_visible") or o.visible_get()))


def _scope(context, operator):
    options = {key: getattr(operator, key) for key in
               ("collection", "use_active_collection", "use_selection", "use_visible")}
    return _meshes(context, options)


def in_scope(context, operator):
    return any(INDEX in obj for obj in _scope(context, operator))


def has_ice_source(context, operator):
    return any(obj.get(SOURCE) and obj[SOURCE].get("ice_path")
               for obj in _scope(context, operator))


def _old_import(obj):
    # A pre-fix FBX import has no shader/secondary colour data to recover.
    return (obj.parent is not None and obj.parent.type == "EMPTY"
            and obj.parent.name.lower().startswith("ob_6100_")
            and obj.name.startswith("mesh[") and "#0#0#0" in obj.name)


def _direction(vectors, matrix):
    result = vectors @ matrix.T
    if not np.isfinite(result).all():
        raise ValueError(_report(_VERIFY))
    length = np.linalg.norm(result, axis=1, keepdims=True)
    result /= np.where(length > 0, length, 1)
    return np.rint(result * 32767).astype("<i2")


def _rebuild(mesh, original, positions, linear):
    """Split only at actual loop discontinuities. Never weld distinct vertices."""
    mesh.calc_loop_triangles()
    mesh.calc_tangents(uvmap=mesh.uv_layers[0].name)
    loops = _array(mesh.loop_triangles, "loops", 3, np.int32)
    if np.linalg.det(linear) < 0:
        loops = loops[:, ::-1]
    loops = loops.ravel()
    vertices = _array(mesh.loops, "vertex_index", 1, np.int32).ravel()[loops]
    uv = _array(mesh.uv_layers[0].uv, "vector", 2)[loops]
    uv[:, 1] = 1 - uv[:, 1]
    if (not np.isfinite(uv).all() or np.abs(uv).max() > 1.00004
            or VERTEX not in mesh.attributes):
        raise ValueError(_report(_INVALID).format(name=mesh.name))
    ids = _array(mesh.attributes[VERTEX].data, "value", 1, np.int32).ravel()[vertices]
    if ids.min() < 0 or ids.max() >= len(original):
        raise ValueError(_report(_INVALID).format(name=mesh.name))
    records = original[ids]
    records["position"] = positions[vertices]
    records["uv"] = np.rint(uv.clip(-1, 1) * 32767).astype("<i2")
    records["normal"][:, :3] = _direction(
        _array(mesh.corner_normals, "vector", 3)[loops], np.linalg.inv(linear).T
    )
    for field in ("tangent", "bitangent"):
        key = "binormal" if field == "bitangent" else field
        records[key][:, :3] = _direction(_array(mesh.loops, field, 3)[loops], linear)

    # Include the original Blender point in the key, even for coincident seams.
    keys = np.column_stack((vertices, records.view("<i4").reshape(len(records), -1)))
    _, first, indices = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    if len(first) > 65535:
        raise ValueError(_report("Static mesh {name} exceeds 65,535 vertices. Split it first.").format(name=mesh.name))
    indices = indices.reshape(-1, 3).astype("<u2")
    if COPIES in mesh.attributes:
        extra = _array(mesh.attributes[COPIES].data, "value", 1, np.int32).ravel()
        polygons = _array(mesh.loop_triangles, "polygon_index", 1, np.int32).ravel()
        if extra.min() < 0 or extra.max() > 65535:
            raise ValueError(_report(_INVALID).format(name=mesh.name))
        indices = np.repeat(indices, 1 + extra[polygons], axis=0)
    return records[first], indices.ravel()


def _part(obj, mesh, original, indices, scale):
    # With modifiers disabled the mesh is original but the world transform
    # still comes from the dependency graph. Compare original IDs in both cases.
    material = obj.original.get(MATERIAL)
    if (len(mesh.uv_layers) != 1 or len(mesh.materials) != 1 or not obj.material_slots
            or not material or not obj.material_slots[0].material or not mesh.materials[0]
            or obj.material_slots[0].material.original != material
            or mesh.materials[0].original != material):
        raise ValueError(_report(_MATERIAL).format(name=obj.name))
    # The FBX importer keeps source positions in local space and its axis
    # conversion on a parent. Only apply changes since import, including
    # movement of that parent. Never bake the import rotation a second time.
    basis = np.asarray(obj[BASIS]).reshape(4, 4)
    world = np.asarray(obj.matrix_world)
    transform = np.eye(4) if np.array_equal(basis, world) else np.linalg.solve(basis, world)
    transform[:3] *= scale
    linear = transform[:3, :3]
    if not np.isfinite(transform).all() or abs(np.linalg.det(linear)) < 1e-12:
        raise ValueError(_report(_INVALID).format(name=obj.name))
    positions = _array(mesh.vertices, "co", 3)
    if not np.array_equal(transform, np.eye(4)):
        positions = (positions @ linear.T + transform[:3, 3]).astype("<f4")
    if not np.isfinite(positions).all():
        raise ValueError(_report(_INVALID).format(name=obj.name))
    if len(original) != len(positions) or obj[CORNERS] != _corners(mesh):
        return _rebuild(mesh, original, positions, linear)

    if (np.array_equal(linear, np.eye(3))
            and np.array_equal(positions, original["position"])):
        return original, indices
    records = original.copy()
    records["position"] = positions
    if not np.allclose(linear, np.eye(3), atol=1e-7, rtol=0):
        for field in ("normal", "tangent", "binormal"):
            matrix = np.linalg.inv(linear).T if field == "normal" else linear
            records[field][:, :3] = _direction(original[field][:, :3], matrix)
        if np.linalg.det(linear) < 0:
            indices = indices.reshape(-1, 3)[:, ::-1].flatten()
    return records, indices


def _vertex_list(records, layout):
    from AquaModelLibrary.Data.PSO2.Aqua.AquaObjectData import VTXL
    from AquaModelLibrary.Helpers.Readers import BufferedStreamReaderBE
    from System.IO import MemoryStream

    stream = MemoryStream(managed_bytes(records))
    reader = BufferedStreamReaderBE[MemoryStream](stream)
    try:
        return VTXL(reader, layout, len(records), _VERTEX.itemsize)
    finally:
        reader.Dispose()
        stream.Dispose()


def _bounds(bounds, points):
    from System.Numerics import Vector3

    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    bounds.modelCenter = bounds.modelCenter2 = Vector3(*center.tolist())
    bounds.halfExtents = Vector3(*((high - low) / 2).tolist())
    bounds.boundingRadius = float(np.linalg.norm(points - center, axis=1).max())
    return bounds


def _write_parts(model, parts, options):
    from AquaModelLibrary.Data.PSO2.Aqua.AquaObjectData import StripData
    from System import Array, UInt16

    templates = [(model.meshList[i], model.vsetList[i], model.psetList[i])
                 for i, _, _ in parts]
    for table in (model.meshList, model.vsetList, model.psetList, model.vtxlList, model.strips):
        table.Clear()
    vertices = indices = 0
    for j, ((_, records, faces), (me, vs, ps)) in enumerate(zip(parts, templates, strict=True)):
        vs.vtxlStartVert, vs.vtxlCount = vertices, len(records)
        ps.stripStartCount, ps.psetFaceCount = indices, len(faces)
        me.vsetIndex = me.psetIndex = j
        strip = StripData()
        strip.format0xC31 = True
        strip.triIdCount = len(faces)
        strip.faceGroups.Add(len(faces))
        strip.triStrips.AddRange(Array[UInt16](faces.tolist()))
        model.strips.Add(strip)
        model.vtxlList.Add(_vertex_list(records, model.vtxeList[0]))
        model.meshList.Add(me)
        model.vsetList.Add(vs)
        model.psetList.Add(ps)
        vertices += len(records)
        indices += len(faces)
    h = model.objc
    h.totalVTXLCount, h.totalStripFaces = vertices, indices
    h.meshCount = h.vsetCount = h.psetCount = len(parts)
    points = np.concatenate([p["position"] for _, p, _ in parts]).astype(np.float64)
    bounds = _bounds(h.bounds, points)
    if options.get("override_bounding_radius"):
        bounds.boundingRadius = options["bounding_radius"]
    h.bounds = bounds
    model.objc = h


def _bindings(model):
    return [(m.mateIndex, m.rendIndex, m.shadIndex, m.tsetIndex,
             m.baseMeshNodeId, m.baseMeshDummyId) for m in model.meshList]


def _materials(model):
    return (
        [(s.unk0, s.pixelShader.GetString(), s.vertexShader.GetString()) for s in model.shadList],
        [(r.twosided, r.alphaCutoff, r.sourceAlpha, r.destinationAlpha) for r in model.rendList],
        [tuple(t.tstaTexIDs) for t in model.tsetList],
        [(s.texName.GetString(), s.texUsageOrder, s.modelUVSet) for s in model.tstaList],
        [t.texName.GetString() for t in model.texfList],
    )


def _encode(context, objects, source, options):
    from AquaModelLibrary.Data.PSO2.Aqua import AquaPackage

    raw = source.get("aqp")
    if (not isinstance(raw, bytes) or not raw.startswith(b"afp\0")
            or hashlib.sha256(raw).hexdigest() != source.get("sha256")):
        raise ValueError(_report(_REIMPORT))
    package = AquaPackage(managed_bytes(raw))
    model = _validate(package)
    for obj in objects:
        if obj.mode == "EDIT":
            obj.update_from_editmode()
    graph = context.evaluated_depsgraph_get()
    parts = []
    unchanged = not options.get("override_bounding_radius")
    for obj in sorted(objects, key=lambda o: o[INDEX]):
        i = obj[INDEX]
        if not 0 <= i < model.meshList.Count or BASIS not in obj or CORNERS not in obj:
            raise ValueError(_report(_REIMPORT))
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.data if options.get("use_mesh_modifiers", True) else obj.data
        if not mesh.polygons:
            continue
        original = _packed(model, i)
        faces = np.asarray(model.strips[i].triStrips.ToArray()).copy()
        records, indices = _part(evaluated, mesh, original, faces, options.get("global_scale", 1.0))
        unchanged = unchanged and i == len(parts) and records is original and indices is faces
        parts.append((i, records, indices))
    if not parts:
        raise ValueError(_report(_MIXED))
    if unchanged and len(parts) == model.meshList.Count:
        return raw, len(parts)

    bindings, materials = _bindings(model), _materials(model)
    _write_parts(model, parts, options)
    # Keep the internal .aqo name even if the user exports to a test name.
    result = bytearray(package.GetPackageBytes("static.aqp"))
    result[16:48] = raw[16:48]
    data = bytes(result)
    check = _validate(AquaPackage(managed_bytes(data)))
    if (_bindings(check) != [bindings[i] for i, _, _ in parts]
            or _materials(check) != materials):
        raise ValueError(_report(_VERIFY))
    for j, (_, records, indices) in enumerate(parts):
        if (records.tobytes() != _packed(check, j).tobytes()
                or not np.array_equal(indices, np.asarray(check.strips[j].triStrips.ToArray()))):
            raise ValueError(_report(_VERIFY))
    return data, len(parts)


def try_export(operator, context, path, is_ngs, options):
    """Return None only for ordinary objects, never on a failed map export."""
    objects = list(_meshes(context, options))
    tagged = [obj for obj in objects if INDEX in obj or SOURCE in obj]
    repack = options.get("repack_lod_ice", False)
    if repack and not tagged:
        operator.report({"ERROR"}, _report("Import a map ICE to repack LODs."))
        return {"CANCELLED"}
    if not objects and any(INDEX in obj for obj in context.scene.objects):
        operator.report({"ERROR"}, _report(_MIXED))
        return {"CANCELLED"}
    if not tagged and not any(_old_import(obj) for obj in objects):
        return None
    from System import Exception as DotNetError

    try:
        if not tagged or any(not obj.get(SOURCE) or INDEX not in obj for obj in tagged):
            raise ValueError(_report(_REIMPORT))
        sources = {o[SOURCE] for o in tagged}
        if len(sources) != 1 or len(objects) != len(tagged):
            raise ValueError(_report(_MIXED))
        if not is_ngs:
            raise ValueError(_report("Static maps require the NGS export setting."))
        source = sources.pop()
        data, count = _encode(context, objects, source, options)
        if repack:
            from . import static_ice

            leftover = static_ice.export(
                source, path, data,
                overwrite=options.get("overwrite_lod_ice", False),
                share_mesh=options.get("share_lod_mesh", False),
            )
            operator.report({"INFO"}, _report("Saved the AQP and verified LOD 1-3 ICE files in {folder}.").format(folder=path.parent))
            for backup in leftover:
                operator.report({"WARNING"}, _report("Export succeeded. Could not remove backup {path}.").format(path=backup))
            return {"FINISHED"}
        temp = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                stream.write(data)
            if temp.read_bytes() != data:
                raise ValueError(_report(_VERIFY))
            temp.replace(path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
    except (ValueError, RuntimeError, OSError, IndexError, np.linalg.LinAlgError, DotNetError) as exc:
        operator.report({"ERROR"}, str(exc))
        return {"CANCELLED"}
    operator.report({"INFO"}, _report("Exported {count} static map meshes with the original AQP layout.").format(count=count))
    return {"FINISHED"}
