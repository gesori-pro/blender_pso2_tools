"""Edit a model's FLTD collision shapes in the viewport and write them back.

Each collider of the stored FLTD source gets sphere handles (empties) that
follow the bone the game binds it to, using the same frames the cloth preview
feeds the solver. Moving or scaling a handle and pressing Apply rewrites the
shape's floats in the stored FLTD; the preview then rebuilds from it. A shape
is switched off the way the game does it: its bone-name pointer is aimed at a
name no resource has (the last letter of its own name), so 28BFE30 resolves
node -1 and the shape is skipped. Export repacks the edited FLTD into a copy of
the model's ICE with Zamboni.

Editable: spheres (file kinds 0/1: centre, radius), one-bone capsules (3/4:
centre moves the segment, axis kept; radius) and two-bone capsules (7: both
end points and end radii). Other kinds can only be switched on/off.
"""

import base64
import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
import time

import bpy
import numpy as np
from mathutils import Matrix

from . import classes, cloth_assets, cloth_auto, import_aqm, live_skinning
from .native_cloth_initialization import _File

HANDLE = 'pso2_collider_handle'      # "<rig name>|<record>|<slot>"
COLLECTION = 'PSO2 Collider Handles'
ORIGINAL = 'original_b64'
KIND_LABEL = {0: 'inner sphere', 1: 'sphere', 3: 'capsule', 4: 'inner capsule', 5: 'plane',
              6: 'sector', 7: 'two-bone capsule', 8: 'box'}


# --- FLTD records ---------------------------------------------------------

def _name(file, pointer):
    start = file.base + pointer
    end = file.data.find(b'\0', start, min(start + 512, len(file.data)))
    return file.data[start:end].decode('utf8', 'replace') if end >= 0 else ''


def read_records(raw):
    """Every collision shape in file order: entry offset, kind, options,
    name pointer slots, names and the 16 raw floats."""
    file = _File(raw)
    main_count = file.data[file.header + 1]
    main = file.pointer(file.header + 4, main_count * 20)
    out = []
    for group in range(main_count):
        offset = main + group * 20
        part, _roots, shape_count, _bits = file.data[offset:offset + 4]
        if not shape_count:
            continue
        start = file.pointer(offset + 8, shape_count * 92)
        for i in range(shape_count):
            entry = start + i * 92
            kind, _filters, _, options = file.data[entry:entry + 4]
            slots = [entry + 68]
            if file.data[entry + 84]:
                slots.append(file.pointer(entry + 80, 4))
            out.append(dict(part=part, index=i, entry=entry, kind=kind, options=options, slots=slots,
                            names=[_name(file, file.u32(s)) for s in slots],
                            values=list(struct.unpack_from('<16f', file.data, entry + 4))))
    return out


def _signs(record):
    if record['kind'] in (6, 8):        # mirrored while building, not in the floats
        return np.ones(3)
    return np.array([-1.0 if record['options'] & bit else 1.0 for bit in (0x20, 0x40, 0x80)])


def handle_specs(record):
    """[(binding slot, point in bone space, radius)] in game (unmirrored) space."""
    v, s, k = np.array(record['values'], 'f8'), _signs(record), record['kind']
    if k in (0, 1):
        return [(0, v[0:3] * s, v[3])]
    if k in (3, 4):
        return [(0, (v[0:3] + v[3:6] / 2) * s, v[6])]
    if k == 7:
        return [(0, v[5:8] * s, v[1]), (1, v[8:11] * s, v[2])]
    return []


def set_handle(record, slot, point, radius):
    """Write one handle back into record['values'] (game space -> file floats)."""
    v, s, k = record['values'], _signs(record), record['kind']
    p = np.asarray(point, 'f8') * s
    if k in (0, 1):
        v[0:3], v[3] = p.tolist(), float(radius)
    elif k in (3, 4):
        half = np.array(v[3:6], 'f8') / 2
        v[0:3], v[6] = (p - half).tolist(), float(radius)
    elif k == 7:
        lo = 5 if slot == 0 else 8
        v[lo:lo + 3] = p.tolist()
        v[1 + slot] = float(radius)


def local_mode(record):
    return bool(record['options'] & 7)


# --- stored source --------------------------------------------------------

def _text(rig):
    text = bpy.data.texts.get(rig.get(cloth_assets.SOURCE_KEY, ''))
    if text is None:
        raise ValueError('This armature has no stored FLTD source')
    return text


def payload(rig):
    return json.loads(_text(rig).as_string())


def current_raw(rig):
    return cloth_assets.restore_file(payload(rig))


def original_raw(rig):
    data = payload(rig)
    return base64.b64decode(data[ORIGINAL]) if ORIGINAL in data else cloth_assets.restore_file(data)


def store_raw(rig, raw):
    data = payload(rig)
    data.setdefault(ORIGINAL, data['source_b64'])
    data.update(source_b64=base64.b64encode(raw).decode('ascii'),
                sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
    text = _text(rig)
    text.clear()
    text.write(json.dumps(data, separators=(',', ':')))
    reset_cloth(rig)


def reset_cloth(rig):
    live_skinning._CLOTH_DRIVERS.pop(rig.as_pointer(), None)
    live_skinning._CACHE.pop(('pose', rig.as_pointer()), None)
    if rig.get(cloth_auto.AUTO):
        live_skinning.update_rig(rig, bpy.context.scene, bpy.context.evaluated_depsgraph_get(), force=True)


def write_records(raw, records):
    out = bytearray(raw)
    for r in records:
        struct.pack_into('<16f', out, r['entry'] + 4, *r['values'])
    return bytes(out)


# --- frames ---------------------------------------------------------------

def _driver(rig):
    driver = live_skinning._CLOTH_DRIVERS.get(rig.as_pointer())
    return driver if driver is not None and hasattr(driver, 'related_worlds') else None


def bone_frame(rig, name):
    """Blender world matrix of the frame the solver places this bone's shapes
    in (model-space native rows -> world), or None without a running preview
    or when no resource has the bone."""
    driver = _driver(rig)
    if driver is None or not name:
        return None
    data = live_skinning._read_text(rig[live_skinning.PROFILE])
    rows = None
    names = list(data['node_names'])
    if name in names and getattr(driver, 'last_output', None) is not None:
        rows = np.asarray(driver.last_output, 'f8')[names.index(name)]
    else:
        for bank, bank_names in sorted((getattr(driver, 'related_bank', None) or {}).items()):
            if name in bank_names and bank in driver.related_worlds:
                rows = np.asarray(driver.related_worlds[bank], 'f8')[list(bank_names).index(name)]
                break
    if rows is None:
        return None
    model = np.asarray(data.get('model_transform', np.eye(4)), 'f8')
    return Matrix((np.asarray(rig.matrix_world, 'f8') @ model @ rows.T).tolist())


def handle_matrix(base, point, radius, local):
    if local:
        return base @ Matrix.Translation(point) @ Matrix.Diagonal((radius, radius, radius, 1))
    _loc, rot, _scale = base.decompose()
    return Matrix.LocRotScale(base @ Matrix.Translation(point).translation, rot, (radius,) * 3)


def read_handle(base, matrix, local):
    if local:
        m = base.inverted() @ matrix
        return np.array(m.translation), float(np.mean(m.to_scale()))
    return np.array(base.inverted() @ matrix.translation), float(np.mean(matrix.to_scale()))


# --- handles --------------------------------------------------------------

def _handles(rig):
    prefix = rig.name + '|'
    return [o for o in bpy.data.objects if str(o.get(HANDLE, '')).startswith(prefix)]


def _key(obj):
    rig, record, slot = obj[HANDLE].rsplit('|', 2)
    return rig, int(record), int(slot)


def build_handles(rig, context):
    remove_handles(rig)
    coll = bpy.data.collections.get(COLLECTION)
    if coll is None:
        coll = bpy.data.collections.new(COLLECTION)
        context.scene.collection.children.link(coll)
    current, original = read_records(current_raw(rig)), read_records(original_raw(rig))
    made = 0
    for i, (rec, orig) in enumerate(zip(current, original, strict=True)):
        for slot, point, radius in handle_specs(rec):
            bone = orig['names'][slot] if slot < len(orig['names']) else ''
            off = rec['names'] != orig['names']
            obj = bpy.data.objects.new(f"COL {i:02d}.{slot} {bone}{' (off)' if off else ''}", None)
            obj.empty_display_type = 'SPHERE'
            obj.empty_display_size = 1.0
            obj.show_in_front = True
            obj[HANDLE] = f'{rig.name}|{i}|{slot}'
            obj['pso2_collider_bone'] = bone
            obj['pso2_collider_point'] = [float(x) for x in point]
            obj['pso2_collider_radius'] = float(radius)
            coll.objects.link(obj)
            made += 1
    sync_handles(rig, move=True)
    return made


def remove_handles(rig):
    for obj in _handles(rig):
        bpy.data.objects.remove(obj, do_unlink=True)


def sync_handles(rig, move=False):
    """Read user edits (relative to the frame each handle was last placed in)
    into its stored point/radius, then re-place handles whose frame moved."""
    records = None
    for obj in _handles(rig):
        _rig, index, _slot = _key(obj)
        if records is None:
            records = read_records(original_raw(rig))
        if index >= len(records):
            continue
        local = local_mode(records[index])
        old = obj.get('pso2_collider_base')
        if old is not None:
            base_old = Matrix(np.reshape(old, (4, 4)).tolist())
            if abs(base_old.determinant()) > 1e-12:
                point, radius = read_handle(base_old, obj.matrix_world, local)
                obj['pso2_collider_point'] = [float(x) for x in point]
                obj['pso2_collider_radius'] = radius
        base = bone_frame(rig, obj['pso2_collider_bone'])
        if base is None:
            continue
        flat = [v for row in base for v in row]
        if move or old is None or max(abs(a - b) for a, b in zip(flat, old, strict=True)) > 1e-7:
            obj.matrix_world = handle_matrix(base, obj['pso2_collider_point'],
                                             obj['pso2_collider_radius'], local)
            obj['pso2_collider_base'] = flat


_BUSY = False


def _on_update(scene, depsgraph=None):
    global _BUSY
    if _BUSY:
        return
    _BUSY = True
    try:
        rigs = {o[HANDLE].rsplit('|', 2)[0] for o in bpy.data.objects if o.get(HANDLE)}
        for name in rigs:
            rig = bpy.data.objects.get(name)
            if rig is not None and _driver(rig) is not None:
                sync_handles(rig)
    except (ValueError, KeyError, TypeError, IndexError):
        pass
    finally:
        _BUSY = False


def register_handlers():
    for handlers in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.frame_change_post):
        if _on_update not in handlers:
            handlers.append(_on_update)


def unregister_handlers():
    for handlers in (bpy.app.handlers.depsgraph_update_post, bpy.app.handlers.frame_change_post):
        if _on_update in handlers:
            handlers.remove(_on_update)


def apply_handles(rig):
    sync_handles(rig)
    raw = current_raw(rig)
    records = read_records(raw)
    for obj in _handles(rig):
        _rig, index, slot = _key(obj)
        if index >= len(records):
            continue
        specs = {s: (p, r) for s, p, r in handle_specs(records[index])}
        if slot not in specs:
            continue
        point, radius = np.array(obj['pso2_collider_point']), float(obj['pso2_collider_radius'])
        # Placing and reading a handle back costs ~1e-7; untouched shapes keep their exact bytes.
        if np.abs(point - specs[slot][0]).max() < 1e-5 and abs(radius - specs[slot][1]) < 1e-5:
            continue
        set_handle(records[index], slot, point, radius)
    store_raw(rig, write_records(raw, records))


def toggle(rig, index):
    raw = bytearray(current_raw(rig))
    current, original = read_records(bytes(raw)), read_records(original_raw(rig))
    rec, orig = current[index], original[index]
    if rec['names'] != orig['names']:
        for slot in rec['slots']:
            struct.pack_into('<I', raw, slot, struct.unpack_from('<I', original_raw(rig), slot)[0])
    else:
        # Last letter of its own name: no bone is called that, so the game
        # (and the preview) resolve nothing and skip the shape.
        pointer = struct.unpack_from('<I', raw, rec['slots'][0])[0]
        struct.pack_into('<I', raw, rec['slots'][0], pointer + max(len(orig['names'][0]) - 1, 0))
    store_raw(rig, bytes(raw))


# --- ICE export -----------------------------------------------------------

def export_ice(rig, source_ice, out_dir, zamboni):
    from . import ice
    name = payload(rig)['file_name']
    raw = current_raw(rig)
    src = ice.IceFile.load(source_ice)
    groups = {'group1': {f.name: bytes(f.data) for f in src.group_one},
              'group2': {f.name: bytes(f.data) for f in src.group_two}}
    if not any(name in g for g in groups.values()):
        raise ValueError(f'{os.path.basename(source_ice)} has no {name}')
    base = os.path.basename(source_ice).split('.')[0]
    work = tempfile.mkdtemp(prefix='z')    # Zamboni fails silently on long paths
    try:
        ext = os.path.join(work, base + '_ext')
        for group, files in groups.items():
            os.makedirs(os.path.join(ext, group))
            for fname, data in files.items():
                with open(os.path.join(ext, group, fname), 'wb') as fh:
                    fh.write(raw if fname == name else data)
        # Zamboni names the result after the folder and ignores -outName's file name.
        subprocess.run([zamboni, '-pack', '-outName', os.path.join(work, 'x.ice'), ext],
                       cwd=os.path.dirname(zamboni), capture_output=True, timeout=300)
        packed = ext + '.ice'
        if not os.path.isfile(packed):
            raise ValueError('Zamboni produced no ICE')
        check = ice.IceFile.load(packed)
        got = {f.name: bytes(f.data) for f in list(check.group_one) + list(check.group_two)}
        want = {**groups['group1'], **groups['group2'], name: raw}
        if got != want:
            raise ValueError('Repacked ICE does not read back as written')
        os.makedirs(out_dir, exist_ok=True)
        target = os.path.join(out_dir, base)
        backup = None
        if os.path.exists(target):
            backup = os.path.join(tempfile.gettempdir(), 'pso2tools_ice_backup',
                                  time.strftime('%Y%m%d_%H%M%S_') + base)
            os.makedirs(os.path.dirname(backup), exist_ok=True)
            shutil.copy2(target, backup)
        shutil.copy2(packed, target)
        return target, backup
    finally:
        shutil.rmtree(work, ignore_errors=True)


# --- operators and panel --------------------------------------------------

def _rig(context):
    rig = import_aqm._find_target_armature(context)
    if rig is None:
        obj = context.object
        if obj is not None and obj.get(HANDLE):
            rig = bpy.data.objects.get(obj[HANDLE].rsplit('|', 2)[0])
    return rig if rig is not None and rig.get(cloth_assets.SOURCE_KEY) else None


class _RigOperator:
    @classmethod
    def poll(cls, context):
        return _rig(context) is not None

    def run(self, context, func):
        try:
            message = func(_rig(context))
        except (ValueError, KeyError, TypeError, IndexError, OSError, subprocess.SubprocessError) as error:
            self.report({'ERROR'}, str(error))
            return {'CANCELLED'}
        if message:
            self.report({'INFO'}, message)
        return {'FINISHED'}


@classes.register
class PSO2_OT_ColliderHandles(_RigOperator, bpy.types.Operator):
    """Show or remove viewport handles for this model's FLTD collision shapes"""
    bl_idname = 'pso2.collider_handles'
    bl_label = 'Collider Handles'
    bl_options = {'UNDO'}
    show: bpy.props.BoolProperty(default=True)

    def execute(self, context):
        def go(rig):
            if not self.show:
                remove_handles(rig)
                return None
            return f'{build_handles(rig, context)} handles'
        return self.run(context, go)


@classes.register
class PSO2_OT_ColliderApply(_RigOperator, bpy.types.Operator):
    """Write the handles' positions and sizes into the stored FLTD and rebuild the cloth preview"""
    bl_idname = 'pso2.collider_apply'
    bl_label = 'Apply Colliders'
    bl_options = {'UNDO'}

    def execute(self, context):
        return self.run(context, apply_handles)


@classes.register
class PSO2_OT_ColliderToggle(_RigOperator, bpy.types.Operator):
    """Switch one collision shape off or back on (as the game does for a bone it cannot find)"""
    bl_idname = 'pso2.collider_toggle'
    bl_label = 'Toggle Collider'
    bl_options = {'UNDO'}
    index: bpy.props.IntProperty()

    def execute(self, context):
        def go(rig):
            toggle(rig, self.index)
            if _handles(rig):
                build_handles(rig, context)
        return self.run(context, go)


@classes.register
class PSO2_OT_ColliderRevert(_RigOperator, bpy.types.Operator):
    """Restore the FLTD as imported"""
    bl_idname = 'pso2.collider_revert'
    bl_label = 'Revert Colliders'
    bl_options = {'UNDO'}

    def execute(self, context):
        def go(rig):
            store_raw(rig, original_raw(rig))
            if _handles(rig):
                build_handles(rig, context)
        return self.run(context, go)


@classes.register
class PSO2_OT_ColliderExportIce(_RigOperator, bpy.types.Operator):
    """Repack the edited FLTD into a copy of the model's ICE and save it in a folder"""
    bl_idname = 'pso2.collider_export_ice'
    bl_label = 'Export Edited ICE'
    source_ice: bpy.props.StringProperty(name='Source ICE', subtype='FILE_PATH')
    output_dir: bpy.props.StringProperty(name='Output Folder', subtype='DIR_PATH')
    zamboni: bpy.props.StringProperty(name='Zamboni.exe', subtype='FILE_PATH')

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=520)

    def execute(self, context):
        def go(rig):
            source = bpy.path.abspath(self.source_ice)
            out = bpy.path.abspath(self.output_dir)
            if not os.path.isfile(source) or not out or not os.path.isfile(self.zamboni):
                raise ValueError('Set the source ICE, output folder and Zamboni.exe')
            target, backup = export_ice(rig, source, out, self.zamboni)
            return f'Saved {target}' + (f' (previous copy: {backup})' if backup else '')
        return self.run(context, go)


@classes.register
class PSO2CollidersPanel(bpy.types.Panel):
    bl_idname = 'VIEW3D_PT_pso2_cloth_colliders'
    bl_label = 'Cloth Colliders'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'PSO2'
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        return _rig(context) is not None

    def draw(self, context):
        layout = self.layout
        rig = _rig(context)
        try:
            current, original = read_records(current_raw(rig)), read_records(original_raw(rig))
        except (ValueError, KeyError, struct.error) as error:
            layout.label(text=str(error), icon='ERROR')
            return
        layout.label(text=rig.name, icon='ARMATURE_DATA', translate=False)
        if _driver(rig) is None:
            layout.label(text='Enable FLTD Physics to place handles', icon='INFO')
        row = layout.row(align=True)
        row.operator('pso2.collider_handles', text='Show Handles').show = True
        row.operator('pso2.collider_handles', text='Remove').show = False
        col = layout.column(align=True)
        for i, (rec, orig) in enumerate(zip(current, original, strict=True)):
            on = rec['names'] == orig['names']
            r = col.row(align=True)
            op = r.operator('pso2.collider_toggle', text='', icon='CHECKBOX_HLT' if on else 'CHECKBOX_DEHLT',
                            depress=on)
            op.index = i
            names = ' > '.join(orig['names'])
            r.label(text=f"{i:02d} p{rec['part']} {KIND_LABEL.get(rec['kind'], rec['kind'])}: {names}",
                    translate=False)
        row = layout.row(align=True)
        row.operator('pso2.collider_apply', text='Apply to Physics', icon='CHECKMARK')
        row.operator('pso2.collider_revert', text='Revert', icon='LOOP_BACK')
        layout.operator('pso2.collider_export_ice', text='Export Edited ICE...', icon='EXPORT')
