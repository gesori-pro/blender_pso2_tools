"""UV cleanup regression tests, using real Blender mesh data when bpy is available.

Run with Python for an invalidating-collection double, or with bpy 4.4 for
the actual mesh API. No scenes or .blend files are loaded, changed or saved.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

try:
    import bpy
except ModuleNotFoundError as error:
    if error.name != "bpy":
        raise
    bpy = None


def load_cleanup():
    # Avoid importing the add-on and its unrelated .NET/FBX dependencies.
    source = Path(__file__).resolve().parents[1] / "pso2_tools/import_model.py"
    parsed = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    function = next(
        node
        for node in parsed.body
        if isinstance(node, ast.FunctionDef) and node.name == "_strip_zero_uv_layers"
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {}
    exec(compile(module, str(source), "exec"), namespace)
    return namespace[function.name]


cleanup = load_cleanup()


class UVLayerReference:
    """A handle invalidated by any removal, as with reallocated RNA data."""

    def __init__(self, owner, record):
        self.owner = owner
        self.record = record
        self.generation = owner.generation

    def check_current(self):
        if self.generation != self.owner.generation:
            raise RuntimeError(f"UV map '{self.record['name']}' not found")

    @property
    def name(self):
        self.check_current()
        return self.record["name"]

    @property
    def data(self):
        self.check_current()
        return self

    def __len__(self):
        return len(self.record["uv"]) // 2

    def foreach_get(self, attribute, buffer):
        self.check_current()
        assert attribute == "uv"
        for index, value in enumerate(self.record["uv"]):
            buffer[index] = value


class InvalidatingUVLayers:
    def __init__(self, records):
        self.records = records
        self.generation = 0

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return UVLayerReference(self, self.records[index])

    def remove(self, layer):
        layer.check_current()
        self.records.remove(layer.record)
        self.generation += 1


class UVLayerCleanupTests(unittest.TestCase):
    def setUp(self):
        self.meshes = []

    def tearDown(self):
        if bpy is not None:
            for mesh in self.meshes:
                bpy.data.meshes.remove(mesh)

    def make_mesh(self, channels, *, empty=False):
        count = 0 if empty else 3
        if bpy is not None:
            mesh = bpy.data.meshes.new("PSO2 UV cleanup regression")
            self.meshes.append(mesh)
            if not empty:
                mesh.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
            for index, value in enumerate(channels, start=1):
                layer = mesh.uv_layers.new(name=f"UVChannel_{index}", do_init=False)
                if count:
                    layer.data.foreach_set("uv", [value, -value] * count)
            return mesh
        records = [
            {"name": f"UVChannel_{index}", "uv": [value, -value] * count}
            for index, value in enumerate(channels, start=1)
        ]
        return SimpleNamespace(uv_layers=InvalidatingUVLayers(records))

    def snapshot(self, mesh):
        import array

        result = []
        for layer in mesh.uv_layers:
            buffer = array.array("f", [0.0]) * (len(layer.data) * 2)
            layer.data.foreach_get("uv", buffer)
            result.append((layer.name, tuple(buffer)))
        return result

    def test_removes_seven_padding_channels_without_stale_references(self):
        mesh = self.make_mesh([0.25] + [0.0] * 7)
        first = self.snapshot(mesh)[0]
        self.assertEqual(cleanup([SimpleNamespace(type="MESH", data=mesh)]), 7)
        self.assertEqual(self.snapshot(mesh), [first])

    def test_preserves_populated_channels_and_order_between_zero_channels(self):
        mesh = self.make_mesh([0.0, 0.0, 0.25, 0.0, 0.5, 0.0, 0.0, 0.75])
        before = self.snapshot(mesh)
        self.assertEqual(cleanup([SimpleNamespace(type="MESH", data=mesh)]), 0)
        self.assertEqual(self.snapshot(mesh), before)

    def test_first_channel_stays_even_when_every_channel_is_zero(self):
        mesh = self.make_mesh([0.0] * 8)
        first = self.snapshot(mesh)[0]
        self.assertEqual(cleanup([SimpleNamespace(type="MESH", data=mesh)]), 7)
        self.assertEqual(self.snapshot(mesh), [first])

    def test_empty_mesh_keeps_first_channel(self):
        mesh = self.make_mesh([0.0] * 8, empty=True)
        self.assertEqual(cleanup([SimpleNamespace(type="MESH", data=mesh)]), 7)
        self.assertEqual(self.snapshot(mesh), [("UVChannel_1", ())])

    def test_zero_or_single_channel_is_unchanged(self):
        for channels in ([], [0.0], [0.25]):
            with self.subTest(channels=channels):
                mesh = self.make_mesh(channels)
                before = self.snapshot(mesh)
                self.assertEqual(cleanup([SimpleNamespace(type="MESH", data=mesh)]), 0)
                self.assertEqual(self.snapshot(mesh), before)

    def test_existing_near_zero_tolerance_is_preserved(self):
        mesh = self.make_mesh([0.0, 1e-10, 1e-8, -1e-8, -1e-10])
        before = self.snapshot(mesh)
        self.assertEqual(cleanup([SimpleNamespace(type="MESH", data=mesh)]), 1)
        self.assertEqual(self.snapshot(mesh), before[:4])

    def test_non_mesh_objects_are_ignored(self):
        self.assertEqual(
            cleanup([SimpleNamespace(type="ARMATURE"), SimpleNamespace(type="EMPTY")]),
            0,
        )

    def test_shared_mesh_and_repeated_cleanup_are_safe(self):
        mesh = self.make_mesh([0.25] + [0.0] * 7)
        objects = [SimpleNamespace(type="MESH", data=mesh) for _ in range(2)]
        self.assertEqual(cleanup(objects), 7)
        after = self.snapshot(mesh)
        self.assertEqual(cleanup(objects), 0)
        self.assertEqual(self.snapshot(mesh), after)

    def test_populated_uv_layers_are_not_changed(self):
        mesh = self.make_mesh([0.125 * index for index in range(1, 9)])
        before = self.snapshot(mesh)
        self.assertEqual(cleanup([SimpleNamespace(type="MESH", data=mesh)]), 0)
        self.assertEqual(self.snapshot(mesh), before)


if __name__ == "__main__":
    print(
        "UV cleanup backend:",
        bpy.app.version_string if bpy is not None else "invalidating RNA double",
        flush=True,
    )
    unittest.main()
