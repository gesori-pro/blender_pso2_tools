import json
import os
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict, cast, get_type_hints

import bpy

from . import (
    aqm,
    colors,
    datafile,
    dotnet,
    fbx_wrapper,
    ice,
    import_fnp,
    import_model_native,
    material,
    objects,
    objects_aqp,
    scene_props,
    shaders,
    shape_sliders,
)
from .debug import debug_pprint, debug_print
from .preferences import get_preferences
from .util import OperatorResult


class FbxImportOptions(TypedDict, total=False):
    use_manual_orientation: bool
    axis_forward: str
    axis_up: str
    global_scale: float
    bake_space_transform: bool
    use_custom_normals: bool
    use_image_search: bool
    use_alpha_decals: bool
    decal_offset: float
    use_anim: bool
    anim_offset: float
    use_subsurf: bool
    use_custom_props: bool
    use_custom_props_enum_as_string: bool
    ignore_leaf_bones: bool
    force_connect_children: bool
    automatic_bone_orientation: bool
    primary_bone_axis: str
    secondary_bone_axis: str
    use_prepost_rot: bool
    colors_type: str


class ImportOptions(FbxImportOptions, total=False):
    include_tangent_binormal: bool
    apply_shape_adjust: bool
    colors: dict[str, colors.Color]


def import_object(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    obj: objects.CmxObjectBase,
    high_quality=True,
    options: ImportOptions | None = None,
):
    debug_print("Importing object:", obj.name)

    data_path = get_preferences(context).get_pso2_data_path()

    files = obj.get_files()
    ice_files = [
        ice.IceFile.load(p)
        for f in files
        if (p := _get_ice_path(f, data_path, high_quality))
    ]

    kwargs = _get_import_kwargs(obj)

    return _import_models(
        operator,
        context,
        ice_files,
        high_quality=high_quality,
        options=options,
        **kwargs,
    )


def import_ice_file(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    path: Path,
    options: ImportOptions | None = None,
):
    debug_print("Importing ICE:", path.name)

    file_hash = path.name
    high_quality = True
    kwargs = {}

    # TODO: if this fails, check the ICE file for an AQP and use guess_aqp_object()
    with closing(objects.ObjectDatabase(context)) as db:
        if obj := next(db.get_all(file_hash=file_hash), None):
            debug_print(
                f'Found matching hash. Importing with options from "{obj.name}"'
            )
            kwargs = _get_import_kwargs(obj)

            if isinstance(obj, objects.CmxObjectWithFile):
                high_quality = file_hash == obj.file.ex.hash

    return _import_models(
        operator,
        context,
        [ice.IceFile.load(path)],
        options=options,
        high_quality=high_quality,
        **kwargs,
    )


def import_aqp_file(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    path: Path,
    fbx_options: ImportOptions | None = None,
):
    debug_print("Importing AQP:", path.name)

    kwargs = {}

    if obj := objects_aqp.guess_aqp_object(path.name, context):
        debug_print(f'Found matching object. Importing with options from "{obj.name}"')
        kwargs = _get_import_kwargs(obj)

    return _import_models(
        operator,
        context,
        [objects_aqp.AqpDataFileSource(path)],
        options=fbx_options,
        high_quality=True,
        **kwargs,
    )


def _get_import_kwargs(obj: objects.CmxObjectBase):
    color_map = obj.get_color_map()
    uv_map = None
    uv_map_2 = None

    if isinstance(obj, objects.CmxBodyObject):
        uv_map = _get_uv_map(obj)
        uv_map_2 = _get_uv_map_2(obj)

    return {
        "use_t2_skin": obj.is_t2,
        "color_map": color_map,
        "uv_map": uv_map,
        "uv_map_2": uv_map_2,
    }


@dataclass
class ModelFiles:
    texture_files: list[datafile.DataFile] = field(default_factory=list)
    model_files: list[datafile.DataFile] = field(default_factory=list)
    node_files: list[datafile.DataFile] = field(default_factory=list)
    shape_files: list[datafile.DataFile] = field(default_factory=list)


def collect_model_files(sources: Iterable[datafile.DataFileSource]):
    result = ModelFiles()

    for source in sources:
        result.model_files.extend(source.glob("*.aqp"))
        result.node_files.extend(source.glob("*.aqn"))
        result.texture_files.extend(source.glob("*.dds"))
        # Outfits carry their own body shape next to the model. The game
        # always poses the body with it, so a scene that skips it is a
        # different body than the one on screen - measured at 3.7 cm across
        # the hips on one outfit, enough to sink a hand into the thigh.
        result.shape_files.extend(source.glob("*_sa.aqm"))

    return result


def _import_models(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    sources: Iterable[datafile.DataFileSource],
    options: ImportOptions | None = None,
    high_quality=True,
    use_t2_skin=False,
    color_map: colors.ColorMapping | None = None,
    uv_map: material.UVMapping | None = None,
    uv_map_2: material.UVMapping | None = None,
) -> OperatorResult:
    debug_print(f"Import: {high_quality=} {use_t2_skin=} {color_map=}")
    debug_print(f"Options: {options=}")

    files = collect_model_files(sources)

    original_mat_keys = set(bpy.data.materials.keys())
    materials: list[material.Material] = []

    # Which armature each model brought in, so an outfit's shape adjust goes
    # onto the body it belongs to and not onto whatever was imported last.
    armatures: dict[str, bpy.types.Object] = {}

    for model in files.model_files:
        debug_print("Importing", model.name)
        name = model.name.removesuffix(".aqp")
        aqn = next(
            (f for f in files.node_files if f.name.removesuffix(".aqn") == name), None
        )

        result, new_materials = _import_aqp(
            operator,
            context,
            model,
            aqn,
            options=options,
        )
        if "FINISHED" not in result:
            return result

        for obj in context.selected_objects or []:
            if obj.type == "ARMATURE":
                armatures[name] = obj
                break

        materials.extend(new_materials)

    if options is None or options.get("apply_shape_adjust", True):
        _apply_shape_adjust(operator, context, files.shape_files, armatures)

    new_mat_keys = set(bpy.data.materials.keys()).difference(original_mat_keys)

    model_materials = material.ModelMaterials(
        materials={
            key: mat
            for key in new_mat_keys
            if (mat := material.find_material(key, materials))
        },
        textures=[import_data_image(tex) for tex in files.texture_files],
    )

    if options and (import_colors := options.get("colors")):
        _set_scene_colors(context, import_colors)

    # Collect extra textures that are not part of the model but are used by it.
    if model_materials.has_skin_material:
        model_materials.skin_textures = material.find_textures("rbd", "sk")
        if not model_materials.skin_textures:
            model_materials.skin_textures = _import_skin_textures(
                context, high_quality, use_t2_skin
            )

        if not model_materials.has_linked_inner_textures:
            model_materials.extra_textures.extend(material.find_textures("rbd", "iw"))

    if model_materials.has_eye_material:
        model_materials.extra_textures.extend(material.find_textures("rey"))

    if model_materials.has_eyebrow_material:
        model_materials.extra_textures.extend(material.find_textures("reb"))

    if model_materials.has_eyelash_material:
        model_materials.extra_textures.extend(material.find_textures("res"))

    if model_materials.has_decal_texture:
        model_materials.extra_textures.extend(material.find_textures("bp"))

    # An innerwear item is textures with no model, so this import builds no
    # material of its own - the set goes onto the skin materials the body
    # already brought in. Only for model-less imports: an outfit that carries
    # linked innerwear dresses its own body when its materials are built, and
    # should not restyle every other body in the scene.
    if not files.model_files and (
        inner_count := material.update_innerwear_slots(model_materials.textures)
    ):
        operator.report(
            {"INFO"}, f"Applied innerwear textures to {inner_count} materials"
        )
    # Classic layering wear paints the body and inner layers into the same
    # material, so those textures have to come along; with no innerwear
    # chosen the blank set stands in, or the skin areas render black.
    if model_materials.has_classic_default_material:
        model_materials.extra_textures.extend(material.find_textures("bd"))

        if inner := material.find_textures("iw"):
            model_materials.extra_textures.extend(inner)
        else:
            model_materials.extra_textures.extend(
                _import_classic_skin_textures(context, use_t2_skin)
            )

    _delete_empty_images()
    model_materials.discard_removed_images()

    debug_print("IMPORT MATERIALS:")
    debug_pprint(model_materials.materials)

    for key, mat in model_materials.materials.items():
        data = shaders.types.ShaderData(
            material=mat,
            textures=model_materials.get_textures(mat),
            color_map=color_map or colors.ColorMapping(),
            uv_map=uv_map,
            uv_map_2=uv_map_2,
        )
        shaders.build_material(context, bpy.data.materials[key], data)

        # The texture register list rides on the material so the exporter
        # can write the game's texture names back. The Blender node tree
        # only holds the images that were actually found, which for a face
        # is none of the eye, eyelash or eyebrow textures.
        if mat.tsta_data:
            bpy.data.materials[key]["pso2_tsta"] = json.dumps(mat.tsta_data)

    return {"FINISHED"}


def _apply_shape_adjust(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    shape_files: list[datafile.DataFile],
    armatures: dict[str, bpy.types.Object],
) -> None:
    """Pose the freshly imported body with the outfit's shape adjust.

    Only one file is applied: the sliders hold a single shape, so a second
    would replace the first rather than add to it. The one that names a
    model imported here wins, since that is the body it describes.
    """
    if not shape_files:
        return

    shape = next(
        (f for f in shape_files if f.name.removesuffix("_sa.aqm") in armatures),
        shape_files[0],
    )
    armature = armatures.get(shape.name.removesuffix("_sa.aqm"))

    try:
        motion = aqm.parse_aqm(shape.data)
    except aqm.AqmError as ex:
        operator.report({"WARNING"}, f"{shape.name}: {ex}")
        return

    loaded = shape_sliders.load_shape_adjust(context, motion, shape.name, armature)
    if loaded is None:
        return

    debug_print(
        f"Applied {shape.name}: {loaded['applied']} bones,"
        f" {loaded['carried']} kept for export"
    )


def _set_scene_colors(
    context: bpy.types.Context, import_colors: dict[str, colors.Color]
):
    for key, value in import_colors.items():
        setattr(context.scene, key, value)


def _get_ice_path(filename: objects.CmxFileName, data_path: Path, high_quality: bool):
    if high_quality and (path := filename.ex.path(data_path)):
        return path

    if path := filename.path(data_path):
        return path

    return None


def _delete_empty_images():
    for image in bpy.data.images.values():
        if image and image.size[0] == 0 and image.size[1] == 0:  # type: ignore
            bpy.data.images.remove(image)


def import_data_image(data: datafile.DataFile):
    with TemporaryDirectory() as tempdir:
        tempfile = Path(tempdir) / data.name

        with tempfile.open("wb") as f:
            f.write(data.data)

        return import_image(tempfile)


def import_image(path: Path):
    image = bpy.data.images.load(str(path))
    image.pack()

    if image.colorspace_settings:
        if material.texture_has_parts(image.name, "d"):
            # Diffuse texture
            image.colorspace_settings.is_data = False
            image.colorspace_settings.name = "sRGB"  # type: ignore
        else:
            # Data textures (normal map, etc.)
            image.colorspace_settings.is_data = True
            image.colorspace_settings.name = "Non-Color"  # type: ignore

    return image


def _add_missing_material(model, name: str) -> bool:
    """Give a model one MATE entry if it shipped with none.

    Accessories old enough to predate NGS can carry an empty material list
    while their meshes still point at material 0. Both FixHollowMatNaming and
    GetUniqueMaterials index that list without checking, so the import throws
    inside the library before anything reaches Blender. One neutral entry is
    enough for both to run; the textures come from the TSTA registers, which
    these models do have.
    """
    if model.mateList.Count:
        return False

    from AquaModelLibrary.Data.PSO2.Aqua import AquaObject
    from AquaModelLibrary.Data.PSO2.Aqua.AquaObjectData.Intermediary import (
        GenericMaterial,
    )

    # Let AML supply MATE defaults. GenerateMaterial also creates shaders,
    # render state and textures, so run it on a scratch object and copy only
    # the missing MATE. The source model's existing tables must survive.
    generic = GenericMaterial()
    generic.matName = name
    generic.blendType = "opaque"
    scratch = AquaObject()
    scratch.GenerateMaterial(generic)
    model.mateList.Add(scratch.mateList[0])

    objc = model.objc
    objc.mateCount = model.mateList.Count
    model.objc = objc
    return True


def _fill_null_vertex_lists(model) -> int:
    """Give a model's vertex buffers empty lists where they have none.

    A .aqp old enough to predate NGS can leave a VTXL list field null rather
    than empty - edgeVerts on the accessories seen so far. The library clones
    the object before exporting it and its clone walks every list, so one null
    throws ArgumentNullException and the import dies with nothing to show for
    it. Filling them in costs nothing and leaves newer models untouched.
    """
    from System import Activator

    filled = 0
    for index in range(model.vtxlList.Count):
        vtxl = model.vtxlList[index]
        changed = False
        for member in vtxl.GetType().GetFields():
            if member.GetValue(vtxl) is not None:
                continue
            field_type = member.FieldType
            if not field_type.IsGenericType:
                continue
            member.SetValue(vtxl, Activator.CreateInstance(field_type))
            filled += 1
            changed = True
        if changed:
            model.vtxlList[index] = vtxl
    return filled


def _import_aqp(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    aqp: Path | datafile.DataFile,
    aqn: Path | datafile.DataFile | None,
    options: ImportOptions | None = None,
) -> tuple[OperatorResult, list[material.Material]]:
    from AquaModelLibrary.Data.PSO2.Aqua import AquaNode, AquaPackage
    from System.Collections.Generic import List

    options = options or {}

    if isinstance(aqp, Path):
        aqp_data = aqp.read_bytes()
        aqp_name = aqp.name
    else:
        aqp_data = aqp.data
        aqp_name = aqp.name

    package = AquaPackage(aqp_data)
    model = package.models[0]

    # TODO: for linked outerwear, just get the material info from the model
    # but don't import the model.

    if aqn is not None:
        aqn_data = aqn.read_bytes() if isinstance(aqn, Path) else aqn.data
        skeleton = AquaNode(aqn_data)
    else:
        skeleton = AquaNode.GenerateBasicAQN()

    # AML handles the format threshold and returns unchanged for classic models.
    model.splitVSETPerMesh()

    # FixHollowMatNaming names materials after the textures they use, and reads
    # the MATE entry each mesh points at to do it. Models old enough to predate
    # NGS can carry no MATE list at all while their meshes still hold a
    # mateIndex of 0, and the library indexes that list without checking, so
    # the call throws and takes the whole import with it. There is nothing to
    # rename when the list is empty; the FBX exporter invents names from the
    # texture registers either way.
    if _add_missing_material(model, Path(aqp_name).stem):
        debug_print("Synthesized a MATE entry for a model that shipped without one")

    model.FixHollowMatNaming()

    if filled := _fill_null_vertex_lists(model):
        debug_print(f"Filled {filled} null vertex list(s) on an old-format model")

    if _use_native_import():
        result, bone_axes = _convert_native(
            operator, context, model, skeleton, aqp_name, options
        )
    else:
        result, bone_axes = _convert_through_fbx(
            operator, context, model, skeleton, aqp_name, options
        )

    if result != {"FINISHED"}:
        return (result, [])

    if context.selected_objects is None:
        raise TypeError()

    # The import does not leave the skeleton at its rest pose - the
    # fingertip bones arrive with real transforms on them. Recording that
    # as the baseline gives export somewhere to put the pose back to, and
    # tells a body shape loaded later apart from what was always there.
    for obj in context.selected_objects:
        if obj.type == "ARMATURE":
            obj[scene_props.BONE_AXES] = bone_axes
            import_fnp.store_model_pose(obj)

    # Automatic Bone Orientation points every bone at its children, so
    # the rest pose stops being the skeleton the game has - measured
    # 111 cm off at the worst node. Nothing downstream can undo it, so
    # say so at the point it happens.
    if bone_axes == "AUTO":
        operator.report(
            {"WARNING"},
            "Imported with Automatic Bone Orientation. The bones no"
            " longer match the game's skeleton, so a motion exported"
            " from this armature will carry the wrong bone lengths."
            " Re-import with that option off before posing.",
        )

    if get_preferences(context).hide_armature:
        for obj in context.selected_objects:
            if obj.type == "ARMATURE":
                obj.hide_set(True)

    for obj in context.selected_objects:
        debug_print(obj.type, obj.name)

    # Python.NET hands the filled list back as a second return value; the
    # one passed in stays empty.
    generic_materials, mesh_mat_mapping = model.GetUniqueMaterials(List[int]())

    materials = [
        material.Material.from_generic_material(mat) for mat in generic_materials
    ]
    _attach_tsta_data(model, mesh_mat_mapping, materials)

    # Save metadata on the imported datablocks before a user can rename or
    # duplicate them. This also covers direct AQP imports without shader builds.
    for obj in context.selected_objects:
        if obj.type != "MESH":
            continue
        for slot in obj.material_slots:
            if (mat := slot.material) is not None:
                material.remember_material_name(mat)
                source = material.find_material(mat.name, materials)
                if source and source.tsta_data:
                    mat["pso2_tsta"] = json.dumps(source.tsta_data)

    from . import stage_model

    stage_model.remember(aqp_data, context.selected_objects)
    return {"FINISHED"}, materials


def _use_native_import() -> bool:
    """Whether to build the Blender scene without the FBX intermediate.

    Windows keeps the FBX pipeline it has always used; everywhere else the
    C++/CLI FBX bridge cannot exist, so the native importer is the only
    path. Setting PSO2_TOOLS_NATIVE_IMPORT=1 forces the native path on
    Windows too, for comparing the two.
    """
    if os.environ.get("PSO2_TOOLS_NATIVE_IMPORT") == "1":
        return True

    return not dotnet.has_fbx_converter()


def _convert_native(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    model,
    skeleton,
    aqp_name: str,
    options: ImportOptions,
) -> tuple[OperatorResult, str]:
    if not dotnet.has_interop():
        operator.report(
            {"ERROR"},
            "pso2_tools/bin is missing Pso2Tools.Interop.dll, which the"
            " model importer needs on this platform. Rebuild it with"
            " scripts/build_bin.py.",
        )
        return ({"CANCELLED"}, scene_props.DEFAULT_BONE_AXES)

    result = cast(
        "OperatorResult",
        import_model_native.import_model(
            operator, context, model, skeleton, aqp_name, options
        ),
    )

    # The native importer always builds PSO2's X,Y bone convention; the
    # FBX importer's axis options do not apply to it.
    return result, scene_props.DEFAULT_BONE_AXES


def _convert_through_fbx(
    operator: bpy.types.Operator,
    context: bpy.types.Context,
    model,
    skeleton,
    aqp_name: str,
    options: ImportOptions,
) -> tuple[OperatorResult, str]:
    from AquaModelLibrary.Core.General import FbxExporterNative
    from AquaModelLibrary.Data.PSO2.Aqua import AquaMotion
    from AquaModelLibrary.Data.Utility import CoordSystem
    from System.Collections.Generic import List
    from System.Numerics import Matrix4x4

    # TODO: support importing motion files
    aqms = List[AquaMotion]()
    aqm_names = List[str]()
    instance_transforms = List[Matrix4x4]()

    fbx_options = _get_fbx_options(options)

    # Record how the bones were oriented on the way in. Motion keys are
    # in PSO2's own axes, so importing one has to undo this rotation.
    #
    # The fallbacks have to be io_scene_fbx's own, not this add-on's
    # preferred X,Y: a caller that leaves the axes out gets the FBX
    # importer's defaults, and recording anything else describes a rig
    # that was never built. That mismatch does not fail - it quietly
    # rotates every motion key, and the model comes out with its limbs
    # stretched away from the body.
    if fbx_options.get("automatic_bone_orientation", False):
        bone_axes = "AUTO"
    else:
        bone_axes = "{},{}".format(
            fbx_options["primary_bone_axis"],
            fbx_options["secondary_bone_axis"],
        )

    with TemporaryDirectory() as tempdir:
        fbxfile = Path(tempdir) / Path(aqp_name).with_suffix(".fbx")

        FbxExporterNative.ExportToFile(
            aqo=model,
            aqn=skeleton,
            aqmList=aqms,
            destinationFilePath=str(fbxfile),
            aqmNameList=aqm_names,
            instanceTransforms=instance_transforms,  # type: ignore
            includeMetadata=True,
            coordSystem=int(CoordSystem.OpenGL),
            excludeTangentBinormal=not options.get("include_tangent_binormal", False),
        )

        result = cast(
            "OperatorResult",
            fbx_wrapper.load(
                operator,
                context,
                filepath=str(fbxfile),
                **fbx_options,
            ),
        )

    if (
        result == {"FINISHED"}
        and context.selected_objects is not None
        and (removed := _strip_zero_uv_layers(context.selected_objects))
    ):
        debug_print(f"Removed {removed} zero-filled UV layers")

    return result, bone_axes


def _attach_tsta_data(model, mesh_mat_mapping, materials: list) -> None:
    """Copy each material's texture register list off the source model.

    GenericMaterial reduces the textures to their names, but the game varies
    the rest of the TSTA entry per texture - a mask is tagged 150 where a
    diffuse is 23, an environment map sits on UV set -1 - and the FBX a
    model travels through on export has nowhere to carry any of that. Keep
    the whole entry with the material so the exporter can write it back.
    """
    from AquaModelLibrary.Data.PSO2.Aqua import AquaObject
    from System import ArgumentOutOfRangeException

    for mesh_index in range(mesh_mat_mapping.Count):
        mat_index = mesh_mat_mapping[mesh_index]
        if mat_index < 0 or mat_index >= len(materials):
            continue
        if materials[mat_index].tsta_data:
            continue
        if mesh_index >= model.meshList.Count:
            continue

        mesh = model.meshList[mesh_index]
        if not 0 <= mesh.tsetIndex < model.tsetList.Count:
            continue

        try:
            textures = AquaObject.GetTexListTSTAs(model, mesh.tsetIndex)
        except ArgumentOutOfRangeException:
            # AML skips -1 but throws on other invalid IDs. Keep the old
            # tolerant import behavior for damaged sets without editing the
            # original table. Valid models always use AML's ordered lookup.
            textures = [
                model.tstaList[index]
                for index in model.tsetList[mesh.tsetIndex].tstaTexIDs
                if 0 <= index < model.tstaList.Count
            ]
        materials[mat_index].tsta_data = [
            {
                "name": str(tsta.texName.GetString()),
                "tag": int(tsta.tag),
                "usage": int(tsta.texUsageOrder),
                "uv": int(tsta.modelUVSet),
                "i3": int(tsta.unkInt3),
                "i4": int(tsta.unkInt4),
                "i5": int(tsta.unkInt5),
                "vector": [
                    float(tsta.unkVector0.X),
                    float(tsta.unkVector0.Y),
                    float(tsta.unkVector0.Z),
                ],
                "floats": [float(getattr(tsta, f"unkFloat{i}")) for i in range(5)],
            }
            for tsta in textures
        ]


def _strip_zero_uv_layers(objects) -> int:
    """Drop the padding UV layers the AQP-to-FBX conversion invents.

    The conversion always writes eight UV channels, filling the ones the
    model does not have with zeros. Imported as-is they ride back out on
    the next export as real uv2-uv4 blocks: a face that shipped with one
    UV set grows four, and the file half again in size. Only trailing zero
    channels can be removed: an empty channel before a used channel must
    stay, or the FBX exporter renumbers the later channel on the next export.
    The first channel stays no matter what.
    """
    import array

    removed = 0
    for obj in objects:
        if obj.type != "MESH":
            continue
        mesh_data = obj.data
        for index in range(len(mesh_data.uv_layers) - 1, 0, -1):
            layer = mesh_data.uv_layers[index]
            count = len(layer.data)
            if not count:
                mesh_data.uv_layers.remove(layer)
                removed += 1
                continue
            buffer = array.array("f", [0.0]) * (count * 2)
            layer.data.foreach_get("uv", buffer)
            if all(abs(value) < 1e-9 for value in buffer):
                mesh_data.uv_layers.remove(layer)
                removed += 1
            else:
                break

    return removed


def _import_images_from_object(
    obj: objects.CmxObjectBase, data_path: Path, high_quality=False
):
    files = obj.get_files()
    ice_files = [
        ice.IceFile.load(p)
        for f in files
        if (p := _get_ice_path(f, data_path, high_quality))
    ]

    skin_textures = collect_model_files(ice_files).texture_files

    return [import_data_image(tex) for tex in skin_textures]


def _import_skin_textures(
    context: bpy.types.Context,
    high_quality: bool,
    use_t2_skin: bool,
    skin_id: int | None = None,
) -> list[bpy.types.Image]:
    """Load a skin's textures into the file, by id or the preference default.

    The character import passes the file's skinTextureSet so the face and
    body take their skin from the same set; without an id this falls back
    to the preference default for the body type.
    """
    preferences = get_preferences(context)
    data_path = preferences.get_pso2_data_path()

    if skin_id is None:
        skin_id = int(
            preferences.default_skin_t2 if use_t2_skin else preferences.default_skin_t1
        )

    with closing(objects.ObjectDatabase(context)) as db:
        result = db.get_skins(item_id=skin_id)

    if not result:
        return []

    return _import_images_from_object(result[0], data_path, high_quality)


def _import_classic_skin_textures(
    context: bpy.types.Context, use_t2_skin: bool
) -> list[bpy.types.Image]:
    preferences = get_preferences(context)
    data_path = preferences.get_pso2_data_path()

    skin_id = 30000 if use_t2_skin else 20000

    with closing(objects.ObjectDatabase(context)) as db:
        result = db.get_innerwear(item_id=skin_id)

    if not result:
        return []

    return _import_images_from_object(result[0], data_path)


def _get_uv_map(obj: objects.CmxBodyObject):
    match (obj.is_ngs, obj.object_type):
        case True, objects.ObjectType.CAST_ARMS:
            return material.NGS_CAST_ARMS_UV
        case True, objects.ObjectType.CAST_BODY:
            return material.NGS_CAST_BODY_UV
        case True, objects.ObjectType.CAST_LEGS:
            return material.NGS_CAST_LEGS_UV

        case False, objects.ObjectType.CAST_ARMS:
            return material.CLASSIC_CAST_ARMS_UV
        case False, objects.ObjectType.CAST_BODY:
            return material.CLASSIC_CAST_BODY_UV
        case False, objects.ObjectType.CAST_LEGS:
            return material.CLASSIC_CAST_LEGS_UV
        case False, objects.ObjectType.OUTERWEAR:
            return material.CLASSIC_OUTERWEAR_UV

        case _:
            return None


# PSO2 nodes run down their own +X, and so do the bones in the FBX built
# from an AQP, so that is what the importer is asked for and what every
# motion this add-on reads or writes assumes. io_scene_fbx would default
# to Y instead, so a caller that left the axes out silently got a rig no
# motion here can pose - limbs stretched away from the body - while the
# armature still claimed to be X,Y.
_BONE_AXIS_DEFAULTS: FbxImportOptions = {
    "automatic_bone_orientation": False,
    "primary_bone_axis": "X",
    "secondary_bone_axis": "Y",
}


def _get_uv_map_2(obj: objects.CmxBodyObject):
    if obj.is_ngs:
        return None

    if (
        obj.object_type == objects.ObjectType.BASEWEAR
        and objects.is_classic_layering_wear(obj.id)
    ):
        return material.CLASSIC_LAYERED_INNERWEAR_UV

    return None


def _get_fbx_options(options: ImportOptions):
    result = FbxImportOptions(**_BONE_AXIS_DEFAULTS)

    for key in get_type_hints(FbxImportOptions):
        if key in options:
            result[key] = options[key]

    return result
