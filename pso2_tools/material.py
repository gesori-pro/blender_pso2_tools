import itertools
import re
import typing
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache

import bpy

from . import util

if typing.TYPE_CHECKING:
    from AquaModelLibrary.Data.PSO2.Aqua.AquaObjectData.Intermediary import (
        GenericMaterial,
    )
    from System.Numerics import Vector4

Vector4 = tuple[float, float, float, float]


def to_vec4(v: "Vector4") -> "Vector4":
    return (float(v.X), float(v.Y), float(v.Z), float(v.W))


@dataclass
class UVMapping:
    from_u_min: float = 0
    from_u_max: float = 1
    to_u_min: float = 0
    to_u_max: float = 1


NGS_CAST_ARMS_UV = UVMapping(from_u_max=1 / 3, to_u_max=2 / 3)
NGS_CAST_BODY_UV = UVMapping(from_u_min=1 / 3, from_u_max=2 / 3, to_u_max=2 / 3)
NGS_CAST_LEGS_UV = UVMapping(from_u_min=2 / 3, to_u_max=2 / 3)

CLASSIC_CAST_ARMS_UV = NGS_CAST_LEGS_UV
CLASSIC_CAST_BODY_UV = NGS_CAST_BODY_UV
CLASSIC_CAST_LEGS_UV = NGS_CAST_ARMS_UV
CLASSIC_LAYERED_INNERWEAR_UV = UVMapping(from_u_max=1 / 2)
CLASSIC_OUTERWEAR_UV = UVMapping(from_u_min=1 / 2)


@dataclass
class Material:
    textures: list[str] = field(default_factory=list)
    uv_sets: list[int] = field(default_factory=list)
    shaders: list[str] = field(default_factory=list)
    blend_type: str = ""
    special_type: str = ""
    name: str = ""
    two_sided: int = 0
    alpha_cutoff: int = 0
    source_alpha: int = 5
    dest_alpha: int = 6

    diffuse_rgba: Vector4 = field(default=(1, 1, 1, 1))
    unknown_rgba_0: Vector4 = field(default=(0.9, 0.9, 0.9, 1))
    srgba: Vector4 = field(default=(0, 0, 0, 1))
    unknown_rgba_1: Vector4 = field(default=(0, 0, 0, 1))

    reserved_0: int = 0
    unknown_float_0: float = 8
    unknown_float_1: float = 1
    unknown_int_0: int = 100
    unknown_int_1: int = 0

    # The texture register list as it appears in the source model, one dict
    # per texture. GenericMaterial only surfaces the names, but the game
    # varies the other TSTA fields per texture (a mask carries tag 150 where
    # a diffuse carries 23), so the whole entry has to ride along for an
    # export to reproduce it.
    tsta_data: list[dict] = field(default_factory=list)

    @classmethod
    def from_generic_material(
        cls,
        mat: "GenericMaterial",
    ):
        return cls(
            textures=[str(x) for x in mat.texNames] if mat.texNames else [],
            uv_sets=[int(x) for x in mat.texUVSets] if mat.texUVSets else [],
            shaders=[str(x) for x in mat.shaderNames] if mat.shaderNames else [],
            blend_type=str(mat.blendType or ""),
            special_type=str(mat.specialType or ""),
            name=str(mat.matName or ""),
            two_sided=int(mat.twoSided),
            alpha_cutoff=int(mat.alphaCutoff),
            source_alpha=int(mat.srcAlpha),
            dest_alpha=int(mat.destAlpha),
            diffuse_rgba=to_vec4(mat.diffuseRGBA),
            unknown_rgba_0=to_vec4(mat.unkRGBA0),
            srgba=to_vec4(mat._sRGBA),
            unknown_rgba_1=to_vec4(mat.unkRGBA1),
            reserved_0=int(mat.reserve0),
            unknown_float_0=float(mat.unkFloat0),
            unknown_float_1=float(mat.unkFloat1),
            unknown_int_0=int(mat.unkInt0),
            unknown_int_1=int(mat.unkInt1),
        )


@dataclass
class TextureSet:
    alpha: bpy.types.Image | None = None  # a
    diffuse: bpy.types.Image | None = None  # d
    layer: bpy.types.Image | None = None  # l
    mask: bpy.types.Image | None = None  # m
    normal: bpy.types.Image | None = None  # n
    multi: bpy.types.Image | None = None  # s
    env: bpy.types.Image | None = None  # v
    # Not sure what these are yet
    texture_c: bpy.types.Image | None = None
    texture_k: bpy.types.Image | None = None
    texture_g: bpy.types.Image | None = None
    texture_o: bpy.types.Image | None = None
    texture_p: bpy.types.Image | None = None

    def __or__(self, other: "TextureSet"):
        return TextureSet(
            alpha=self.alpha or other.alpha,
            diffuse=self.diffuse or other.diffuse,
            layer=self.layer or other.layer,
            mask=self.mask or other.mask,
            normal=self.normal or other.normal,
            multi=self.multi or other.multi,
            env=self.env or other.env,
            texture_c=self.texture_c or other.texture_c,
            texture_k=self.texture_k or other.texture_k,
            texture_g=self.texture_g or other.texture_g,
            texture_o=self.texture_o or other.texture_o,
            texture_p=self.texture_p or other.texture_p,
        )

    def add(self, tex: bpy.types.Image):
        parts = tex.name.partition(".")[0].split("_")
        if "a" in parts:
            self.alpha = tex
        elif "d" in parts:
            self.diffuse = tex
        elif "l" in parts:
            self.layer = tex
        elif "m" in parts:
            self.mask = tex
        elif "n" in parts:
            self.normal = tex
        elif "s" in parts:
            self.multi = tex
        elif "v" in parts:
            self.env = tex
        elif "c" in parts:
            self.texture_c = tex
        elif "k" in parts:
            self.texture_k = tex
        elif "g" in parts:
            self.texture_g = tex
        elif "o" in parts:
            self.texture_o = tex
        elif "p" in parts:
            self.texture_p = tex


@dataclass
class MaterialTextures:
    default: TextureSet = field(default_factory=TextureSet)
    inner: TextureSet = field(default_factory=TextureSet)
    skin_0: TextureSet = field(default_factory=TextureSet)
    skin_1: TextureSet = field(default_factory=TextureSet)
    decal: TextureSet = field(default_factory=TextureSet)

    def __or__(self, other: "MaterialTextures"):
        return MaterialTextures(
            default=self.default | other.default,
            inner=self.inner | other.inner,
            skin_0=self.skin_0 | other.skin_0,
            skin_1=self.skin_1 | other.skin_1,
            decal=self.decal | other.decal,
        )


FBX_MATERIAL_RE = re.compile(
    r"""^
    \((?P<shaders>[\w,]+)\)
    \{(?P<blend_type>\w+)\}
    (?:\[(?P<special_type>\w+)\])?
    (?P<name>[^@]*)
    (?:@(?P<two_sided>\d+))?
    (?:@(?P<alpha_cutoff>\d+))?
    (?:\..{3}|\(.*\))? # .001 or (1) suffix
    $""",
    re.VERBOSE,
)


def remember_material_name(mat: bpy.types.Material) -> None:
    """Keep AML's import metadata when the user later renames or copies a material."""
    if FBX_MATERIAL_RE.fullmatch(mat.name):
        mat["pso2_material_name"] = mat.name


def get_export_material_name(mat: bpy.types.Material) -> str:
    """Give AML an encoded name without changing the Blender datablock's name.

    Explicit metadata in the current name takes precedence over the saved
    import name. A plain rename uses the saved metadata and a short, unique
    name so AML's delimiter parser and fixed-size name field stay unambiguous.
    """
    if FBX_MATERIAL_RE.fullmatch(mat.name):
        return mat.name
    saved = mat.get("pso2_material_name", "")
    match = FBX_MATERIAL_RE.fullmatch(saved) if isinstance(saved, str) else None
    if match is None:
        raise ValueError(
            f"Material '{mat.name}' has no saved PSO2 shader metadata. "
            "Re-import its source material, duplicate it and assign the copy, "
            "or restore its original PSO2 material name before exporting."
        )
    start, end = match.span("name")
    return saved[:start] + f"pso2_mat_{mat.session_uid:x}" + saved[end:]


@lru_cache(maxsize=1024)
def _material_name_data(key: str):
    """Decode the FBX metadata with the same parser AML uses on export.

    The regex only checks for an encoded name. Cache plain Python values,
    not CLR objects or Blender datablocks, across meshes sharing a material.
    """
    if not FBX_MATERIAL_RE.fullmatch(key):
        return None
    from AquaModelLibrary.Data.PSO2.Aqua import AquaObject
    from System import String
    from System.Collections.Generic import List

    name, shaders, blend, special, two_sided, cutoff = AquaObject.GetMaterialNameData(
        key, List[String]()
    )
    return (
        str(name),
        tuple(str(shader) for shader in shaders),
        str(blend or ""),
        str(special or ""),
        int(two_sided),
        int(cutoff),
    )


def find_material(key: str, materials: Iterable[Material]):
    data = _material_name_data(key)
    if data is None:
        return None
    name, shaders, blend_type, special_type, two_sided, alpha_cutoff = data

    def is_match(mat: Material):
        return (
            mat.name == name
            and mat.blend_type == blend_type
            and mat.special_type == special_type
            and mat.two_sided == two_sided
            and mat.alpha_cutoff == alpha_cutoff
            and tuple(mat.shaders) == shaders
        )

    return next((m for m in materials if is_match(m)), None)


def texture_has_parts(name: str, parts: str | Iterable[str]):
    """
    Get whether a texture name contains all of the given underscore-delimited parts.
    """
    if isinstance(parts, str):
        parts = [parts]

    split_name = name.partition(".")[0].split("_")

    return all(part in split_name for part in parts)


def _named_images(images: Iterable[bpy.types.Image]):
    """Yield readable textures, excluding removed RNA and missing image data."""
    for image in images:
        try:
            name = image.name
            width, height = image.size
        except ReferenceError:
            continue
        # Missing external images can keep their names in a saved blend.
        # They must not suppress loading the default skin during import.
        if width == 0 or height == 0:
            continue
        yield image, name


def find_textures(*parts: str, images: Iterable[bpy.types.Image] | None = None):
    if images is None:
        images = bpy.data.images

    return [
        img for img, name in _named_images(images) if texture_has_parts(name, parts)
    ]


def find_texture(*parts: str, images: Iterable[bpy.types.Image] | None = None):
    if result := find_textures(*parts, images=images):
        return result[0]
    return None


def body_skin_material(mat: bpy.types.Material) -> Material | None:
    """Only body shader 1102: never reinterpret face, clothing or decal UVs."""
    match = FBX_MATERIAL_RE.fullmatch(mat.name)
    if not match or match['shaders'].split(',') != ['1102p', '1102']:
        return None
    if match['special_type'] != 'rbd_sk':
        return None
    from . import scene_props

    return Material(
        shaders=['1102p', '1102'], name=match['name'], special_type='rbd_sk',
        blend_type=match['blend_type'], two_sided=int(match['two_sided'] or 0),
        alpha_cutoff=int(mat.get(scene_props.ALPHA_THRESHOLD,
                                int(match['alpha_cutoff'] or 0))),
    )


def selected_body_skin_slots(objects):
    """Object slots, not mesh datablocks: shared meshes must stay isolated."""
    return [(obj, index, slot.material)
            for obj in objects if obj.type == 'MESH' and obj.is_editable
            for index, slot in enumerate(obj.material_slots)
            if slot.material and body_skin_material(slot.material)]


def skin_material_issues(mat: bpy.types.Material) -> list[str]:
    """Read-only diagnostics. Messages are source strings for translation."""
    from .translations import report as tr

    if not body_skin_material(mat):
        return []
    nodes = mat.node_tree.nodes if mat.use_nodes and mat.node_tree else []
    issues = []
    if not any(n.bl_idname == 'ShaderNodePso2NgsSkin' for n in nodes):
        issues.append(tr('PSO2 skin shader is missing or has been replaced'))
    for node in nodes:
        if (node.type == 'BSDF_PRINCIPLED' and not node.inputs['Metallic'].is_linked
                and node.inputs['Metallic'].default_value >= 0.99):
            issues.append(tr('Skin Metallic is set to 1'))
            break
    for name in ('Diffuse', 'Color Mask', 'Normal Map', 'Multi Map',
                 'Diffuse Muscle', 'Color Mask Muscle', 'Normal Map Muscle', 'Multi Map Muscle'):
        node = next((n for n in nodes if n.name == name and n.type == 'TEX_IMAGE'), None)
        if node is None or node.image is None or not all(node.image.size):
            issues.append(tr('Missing skin texture: {name}').format(name=name))
        elif not node.image.packed_file:
            issues.append(tr('Skin texture is external: {name}').format(name=node.image.name))
        elif not any(socket.is_linked for socket in node.outputs):
            issues.append(tr('Skin texture is disconnected: {name}').format(name=name))
    return issues


def repair_body_skin(context, objects, filepath):
    """Rebuild copies, then switch only selected object slots after validation.

    ICE parsing and image loading reuse the importer. No geometry or source
    material is edited. A failed build cannot leave half-rebuilt materials.
    """
    from pathlib import Path

    from . import ice, import_model, shaders, transparency
    from .translations import report as tr

    slots = selected_body_skin_slots(objects)
    if not slots:
        raise ValueError(tr('Select a mesh with an NGS body skin material (1102)'))
    archive = ice.IceFile.load(filepath)
    pattern = re.compile(r'^pl_rbd_(\d+)_sk_([dmns])\.dds$', re.IGNORECASE)
    sets = {}
    for entry in archive.get_files():
        if match := pattern.fullmatch(entry.name):
            bucket = sets.setdefault(int(match[1]), {})
            if match[2].lower() in bucket:
                raise ValueError(tr('Duplicate skin textures in ICE'))
            bucket[match[2].lower()] = entry
    ids = sorted(sets)
    if (len(ids) not in (1, 2) or any(set(sets[i]) != set('dmns') for i in ids)
            or (len(ids) == 2 and (ids[0] % 2 or ids[1] != ids[0] + 1))):
        raise ValueError(tr('Choose an ICE with one complete skin set or a base/muscle pair (d, m, n, s)'))

    staged = {}
    before_images = set(bpy.data.images)
    try:
        textures = []
        for skin_id in ids:
            tex = TextureSet()
            for kind, entry in sets[skin_id].items():
                image = import_model.import_data_image(entry)
                if not all(image.size) or not image.packed_file:
                    raise ValueError(tr('Skin texture could not be loaded and packed'))
                setattr(tex, {'d': 'diffuse', 'm': 'mask', 'n': 'normal', 's': 'multi'}[kind], image)
            textures.append(tex)
        for original in dict.fromkeys(mat for _, _, mat in slots):
            data = body_skin_material(original)
            assert data is not None
            # Keep the actual render factors where the original importer saved them.
            factors = original.get(transparency.SOURCE_FACTORS)
            if factors is not None and len(factors) == 2:
                data.source_alpha, data.dest_alpha = map(int, factors)
            inner = TextureSet()
            if original.node_tree:
                for name, kind in _INNERWEAR_SLOTS.items():
                    node = original.node_tree.nodes.get(name)
                    if node and node.type == 'TEX_IMAGE' and node.image:
                        if not all(node.image.size):
                            raise ValueError(tr('Existing innerwear texture is missing; restore it before repairing skin'))
                        setattr(inner, {'d': 'diffuse', 'm': 'mask', 's': 'multi',
                                        'n': 'normal', 'l': 'layer'}[kind], node.image)
            copy = original.copy()
            copy.use_fake_user = False
            staged[original] = copy
            # Copies must not carry drivers targeting the old material's sockets.
            if copy.node_tree:
                copy.node_tree.animation_data_clear()
            shaders.build_material(context, copy, shaders.types.ShaderData(
                material=data, textures=MaterialTextures(
                    skin_0=textures[0], skin_1=textures[-1], inner=inner)))
            copy['pso2_skin_repair_source'] = str(Path(filepath))
            copy['pso2_skin_repair_original'] = original.name
            if skin_material_issues(copy):
                raise ValueError(tr('Rebuilt skin material did not pass validation'))
    except Exception:
        for copy in staged.values():
            bpy.data.materials.remove(copy)
        for image in set(bpy.data.images) - before_images:
            if image.users == 0:
                bpy.data.images.remove(image)
        raise

    # All expensive/fallible work is complete before changing any assignments.
    for original in staged:
        original.use_fake_user = True
    for obj, index, original in slots:
        slot = obj.material_slots[index]
        slot.link = 'OBJECT'
        slot.material = staged[original]
    return staged


# The texture nodes a skin material reserves for innerwear, by the names the
# shader builders give them, and the name part that fills each one.
_INNERWEAR_SLOTS = {
    "Innerwear Diffuse": "d",
    "Innerwear Color Mask": "m",
    "Innerwear Multi Map": "s",
    "Innerwear Normal Map": "n",
    "Layer": "l",
}


def update_innerwear_slots(images: Iterable[bpy.types.Image]) -> int:
    """Point every built material's innerwear nodes at this innerwear set.

    A material only picks its innerwear textures up while it is being
    built, so importing an innerwear item after the body did nothing you
    could see: the textures loaded, but the slots on the existing skin
    materials stayed empty, and with no Layer mask the innerwear shader
    mixes in at zero. Returns how many materials were re-pointed.
    """
    found = {
        node_name: find_texture("iw", part, images=images)
        for node_name, part in _INNERWEAR_SLOTS.items()
    }
    if not any(found.values()):
        return 0

    updated = 0
    for mat in bpy.data.materials:
        if not mat.use_nodes or mat.node_tree is None:
            continue
        # The face is the skin shader too, so it has the nodes, but its
        # UVs live in the face texture's space: a body innerwear set read
        # there paints a white band around the neck. The game gives the
        # face material no innerwear registers, so leave it bare.
        if "[fc]" in mat.name:
            continue
        nodes = mat.node_tree.nodes
        if "Innerwear Diffuse" not in nodes:
            continue
        changed = False
        for node_name, image in found.items():
            node = nodes.get(node_name)
            if node is not None and image is not None and node.image is not image:
                node.image = image
                changed = True
        if changed:
            updated += 1
    return updated


@dataclass
class ModelMaterials:
    materials: dict[str, Material] = field(default_factory=dict)
    textures: list[bpy.types.Image] = field(default_factory=list)

    # Textures loaded from skin object
    skin_textures: list[bpy.types.Image] = field(default_factory=list)

    # Extra textures loaded from previously-loaded objects
    extra_textures: list[bpy.types.Image] = field(default_factory=list)

    def discard_removed_images(self):
        """Refresh cached texture lists after Blender removes empty images."""
        self.textures = find_textures(images=self.textures)
        self.skin_textures = find_textures(images=self.skin_textures)
        self.extra_textures = find_textures(images=self.extra_textures)

    @property
    def is_ngs(self):
        return any(int(m.shaders[1]) >= 1000 for m in self.materials.values())

    @property
    def has_skin_material(self):
        return self.has_material_shader(1102)

    @property
    def has_eye_material(self):
        return self.has_material_shader(1104) or self.has_material_shader(1105)

    @property
    def has_eyelash_material(self):
        return self.has_material_shader(1107)

    @property
    def has_eyebrow_material(self):
        return self.has_material_shader(1108)

    @property
    def has_classic_default_material(self):
        return self.has_material_shader(100)

    @property
    def has_decal_texture(self):
        return self.has_material_texture("pl_body_decal.dds")

    @property
    def has_linked_inner_textures(self):
        return bool(find_textures("rba", images=self.textures))

    def has_material_texture(self, texture_name: str):
        return any(texture_name in m.textures for m in self.materials.values())

    def has_material_shader(self, shader_id: int):
        pixel = f"{shader_id:04d}p"
        vertex = f"{shader_id:04d}"
        return any(m.shaders == [pixel, vertex] for m in self.materials.values())

    def get_textures(self, material: Material):
        result = MaterialTextures()

        for tex in material.textures:
            result |= self._get_texture_set(tex)

        return result

    def _get_texture_by_name(self, name: str):
        candidates = itertools.chain(
            self.textures, self.skin_textures, self.extra_textures
        )
        return next(
            (
                img
                for img, image_name in _named_images(candidates)
                if util.remove_blender_suffix(image_name) == name
            ),
            None,
        )

    def _get_texture_set(self, name: str):
        def find(*parts: str, images=None):
            """Get the first texture with the given parts"""
            if images is None:
                images = self.textures
            return find_texture(*parts, images=images)

        def find_extra(*parts: str):
            """Get the first extra texture with the given parts"""
            return find(*parts, images=self.extra_textures)

        def find_skin(*parts: str, index=0):
            """Get the skin texture with the given parts and index 0 or 1"""
            result = find_textures(*parts, images=self.skin_textures)
            result = sorted(result, key=lambda img: img.name)
            try:
                return result[index]
            except IndexError:
                return None

        def find_alt(alts: Iterable[Iterable[str]], part: str):
            """Equivalent to find(*alts[0], part) or find(*alts[1], part) or ..."""
            for alt in alts:
                if result := find(*alt, part):
                    return result
            return None

        is_ngs = self.is_ngs
        r = MaterialTextures()

        match name:
            # NGS basewear/cast part
            case "pl_body_base_diffuse.dds" | "pl_body_base_mask.dds":
                r.default.diffuse = find_alt(_NGS_BODY_PARTS, "d")
                r.default.mask = find("rbd", "bw", "m") or find_alt(
                    _NGS_BODY_PARTS, "l"
                )
            case "pl_body_base_multi.dds":
                r.default.multi = find_alt(_NGS_BODY_PARTS, "s")
            case "pl_body_base_normal.dds":
                r.default.normal = find_alt(_NGS_BODY_PARTS, "n")
            case (
                "pl_body_base_subnormal_01.dds"
                | "pl_body_base_subnormal_02.dds"
                | "pl_body_base_subnormal_03.dds"
            ):
                pass

            # Classic basewear/cast part
            case "pl_body_diffuse.dds":
                r.default.diffuse = find_alt(_CLASSIC_BODY_PARTS, "d")
                r.default.mask = find_alt(_CLASSIC_BODY_PARTS, "m")
                r.default.layer = find_alt(_CLASSIC_BODY_PARTS, "l")
                r.inner.diffuse = find_extra("bd", "iw", "d")
                r.inner.mask = find_extra("bd", "iw", "m")
            case "pl_body_multi.dds":
                r.default.multi = find_alt(_CLASSIC_BODY_PARTS, "s")
                r.inner.multi = find_extra("bd", "iw", "s")
            case "pl_body_normal.dds":
                r.default.normal = find_alt(_CLASSIC_BODY_PARTS, "n")
                r.inner.normal = find_extra("bd", "iw", "n")
            case "pl_body_decal.dds":
                r.decal.diffuse = find_extra("bp", "d")

            # NGS outerwear
            case "pl_body_outer_diffuse.dds":
                r.default.diffuse = find("rbd", "ow", "d")
            case "pl_body_outer_multi.dds":
                r.default.multi = find("rbd", "ow", "s")
            case "pl_body_outer_normal.dds":
                r.default.normal = find("rbd", "ow", "n")
            case "pl_body_outer_mask.dds":
                r.default.mask = find("rbd", "ow", "m")
            case (
                "pl_body_outer_subnormal_01.dds"
                | "pl_body_outer_subnormal_02.dds"
                | "pl_body_outer_subnormal_03.dds"
            ):
                pass

            # NGS skin/innerwear
            case "pl_body_skin_diffuse.dds":
                r.skin_0.diffuse = find_skin("rbd", "sk", "d", index=0)
                r.skin_1.diffuse = find_skin("rbd", "sk", "d", index=1)
                r.inner.diffuse = find("rba", "d") or find_extra("rbd", "iw", "d")
                r.inner.layer = find("rba", "l") or find_extra("rbd", "iw", "l")
            case "pl_body_skin_multi.dds":
                r.skin_0.multi = find_skin("rbd", "sk", "s", index=0)
                r.skin_1.multi = find_skin("rbd", "sk", "s", index=1)
                r.inner.multi = find("rba", "s") or find_extra("rbd", "iw", "s")
            case "pl_body_skin_normal.dds":
                r.skin_0.normal = find_skin("rbd", "sk", "n", index=0)
                r.skin_1.normal = find_skin("rbd", "sk", "n", index=1)
                r.inner.normal = find("rba", "n") or find_extra("rbd", "iw", "n")
            case "pl_body_skin_mask01.dds":
                r.skin_0.mask = find_skin("rbd", "sk", "m", index=0)
                r.skin_1.mask = find_skin("rbd", "sk", "m", index=1)
                r.inner.mask = find("rba", "m") or find_extra("rbd", "iw", "m")
            case (
                "pl_body_skin_subnormal_01.dds"
                | "pl_body_skin_subnormal_02.dds"
                | "pl_body_skin_subnormal_03.dds"
            ):
                pass

            # NGS/classic face
            case "pl_face_diffuse.dds":
                r.default.diffuse = find("rhd", "d") or find("hd", "d")
                r.default.mask = find("rhd", "m") or find("hd", "m")
                if not is_ngs:
                    r.default.layer = find("rhd", "l") or find("hd", "l")
                    # TODO: no separate materials for eyelashes ("hr", "fa") or
                    # eyebrows ("hb", "fa"). Are these baked into the face texture?
            case "pl_face_multi.dds":
                r.default.multi = find("rhd", "s") or find("hd", "s")
            case "pl_face_normal.dds":
                r.default.normal = find("rhd", "n") or find("hd", "n")
            case (
                "pl_face_2normal01.dds"
                | "pl_face_2normal02.dds"
                | "pl_face_2normal03.dds"
                | "pl_face_mask01.dds"
            ):
                pass

            # NGS eye
            case "pl_leye_diffuse.dds" | "pl_reye_diffuse.dds":
                r.default.diffuse = find_extra("rey", "d")
                r.default.mask = find_extra("rey", "m")
            case "pl_leye_multi.dds" | "pl_reye_multi.dds":
                r.default.multi = find_extra("rey", "s")
            case "pl_leye_normal.dds" | "pl_reye_normal.dds":
                r.default.normal = find_extra("rey", "n")
            case "pl_leye_env.dds" | "pl_reye_env.dds":
                r.default.env = find_extra("rey", "v")

            # Classic eye
            case "pl_eye_diffuse.dds":
                r.default.diffuse = find_extra("ey", "d")
                r.default.mask = find_extra("ey", "m")
            case "pl_eye_multi.dds":
                r.default.multi = find_extra("ey", "s")
            case "pl_eye_env.dds":
                r.default.env = find_extra("ey", "e")  # TODO: is this correct?

            # NGS eyelash
            case "pl_eyelash_diffuse.dds":
                r.default.diffuse = find_extra("res", "d")
            case "pl_eyelash_multi.dds":
                r.default.multi = find_extra("res", "s")
            case "pl_eyelash_normal.dds":
                r.default.normal = find_extra("res", "n")
            case "pl_eyelash_mask.dds":
                r.default.mask = find_extra("res", "m")

            # NGS eyebrow
            case "pl_eyebrow_diffuse.dds":
                r.default.diffuse = find_extra("reb", "d")
            case "pl_eyebrow_multi.dds":
                r.default.multi = find_extra("reb", "s")
            case "pl_eyebrow_normal.dds":
                r.default.normal = find_extra("reb", "n")
            case "pl_eyebrow_mask.dds":
                r.default.mask = find_extra("reb", "m")

            # NGS/classic hair
            case "pl_hair_alpha.dds":
                r.default.alpha = find("rhr", "a")
            case "pl_hair_diffuse.dds":
                r.default.diffuse = find("rhr", "d") or find("hr", "d")
                r.default.mask = find("rhr", "m") or find("hr", "m")
                if not is_ngs:
                    r.default.texture_k = find("hr", "k")
            case "pl_hair_multi.dds" | "pl_hair_specular.dds":
                r.default.multi = find("rhr", "s") or find("hr", "s")
            case "pl_hair_normal.dds":
                r.default.normal = find("rhr", "n") or find("hr", "n")
            case "pl_hair_mask.dds":
                r.default.mask = find("rhr", "m")
            case "pl_hair_noise.dds":
                pass
            case (
                "pl_hair_parts_subnormal_01.dds"
                | "pl_hair_parts_subnormal_02.dds"
                | "pl_hair_parts_subnormal_03.dds"
            ):
                pass

            # NGS ears
            case "pl_ears_diffuse.dds":
                r.default.diffuse = find("rea", "d")
                r.default.mask = find("rea", "m")
            case "pl_ears_multi.dds":
                r.default.multi = find("rea", "s")
            case "pl_ears_normal.dds":
                r.default.normal = find("rea", "n")
            case "pl_ears_mask01.dds":
                r.default.mask = find("rea", "m")
            case (
                "pl_ears_2normal01.dds"
                | "pl_ears_2normal02.dds"
                | "pl_ears_2normal03.dds"
            ):
                pass

            # NGS teeth
            case "pl_dental_diffuse.dds":
                r.default.diffuse = find("rdt", "d")
            case "pl_dental_multi.dds":
                r.default.multi = find("rdt", "s")
            case "pl_dental_normal.dds":
                r.default.normal = find("rdt", "n")
            # TODO: teeth have a mask texture, but it's not used in the material?

            case _:
                if img := self._get_texture_by_name(name):
                    r.default.add(img)

        return r


_NGS_CAST_PARTS = [
    ["rbd", "rm"],  # Cast arms
    ["rbd", "bd"],  # Cast body
    ["rbd", "lg"],  # Cast legs
]

_NGS_BODY_PARTS = [
    ["rbd", "bw"],  # Basewear
    *_NGS_CAST_PARTS,
]

_CLASSIC_BODY_PARTS = [
    ["bd", "bw"],  # Basewear
    ["bd", "fu"],  # Female Costume
    ["bd", "mu"],  # Male Costume
    ["bd", "ow"],  # Outerwear
    ["rm"],  # Cast arms
    ["tr"],  # Cast body
    ["lg"],  # Cast legs
]
