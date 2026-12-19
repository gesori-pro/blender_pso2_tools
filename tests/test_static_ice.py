"""ICE path and publish tests, without loading bpy, the CLR or game files."""
import importlib
import stat
import sys
import types
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

# Give relative imports a package without executing the Blender entry point.
package = types.ModuleType("_lod_tests")
package.__path__ = [str(Path(__file__).parents[1] / "pso2_tools")]
with patch.dict(sys.modules, {package.__name__: package}):
    lod = importlib.import_module("_lod_tests.static_ice")
lod._report = str

MEMBER = "ob_6100_0064.aqp"
HASHES = ("897831911e2f4a33f8943f8d080f3bd0", "c31b3c2ac6a24abdd154566d20d1df8b",
          "358b9e8afea52c45e88e823999d9e2a5")


class LodTests(unittest.TestCase):
    def setUp(self):
        self.cleanup = ExitStack()
        self.addCleanup(self.cleanup.close)

    def temp(self, value):
        with NamedTemporaryFile(delete=False) as f:
            path = Path(f.name)
            self.cleanup.callback(path.unlink, missing_ok=True)
            f.write(value)
        return path

    def test_find_all_siblings_from_any_lod(self):
        base = Path.cwd() / "example"
        for paths in (
            [base / h[2:] for h in HASHES],
            [base / h for h in HASHES],
            [base / (h[2:] + ".ice") for h in HASHES],
            [base / h[:2] / h[2:] for h in HASHES],
            [base / f"ob_6100_0064_l{i}.ice" for i in (1, 2, 3)],
        ):
            for p in paths:
                with self.subTest(ice=p):
                    self.assertEqual(lod._lod_paths(p, MEMBER), paths)

    def test_reject_ambiguous_or_unrelated_source(self):
        base = Path.cwd()
        for name, member in (("random.ice", MEMBER), ("ob_6100_0064_l4.ice", MEMBER),
                             (HASHES[0][2:], "ob_6100_0420.aqp"),
                             (HASHES[0][2:], "../" + MEMBER)):
            with self.assertRaises(ValueError):
                lod._lod_paths(base / name, member)

    def test_read_only_output_blocks_all_renames(self):
        pairs = [(self.temp(b"edited"), self.temp(b"before")) for _ in range(4)]
        protected = pairs[-1][1]
        self.cleanup.callback(protected.chmod, stat.S_IREAD | stat.S_IWRITE)
        protected.chmod(stat.S_IREAD)
        with patch.object(lod, "_temporary") as backup:
            with self.assertRaises(PermissionError):
                lod._publish(pairs, True)
            backup.assert_not_called()
        self.assertTrue(all(t.read_bytes() == b"before" for _, t in pairs))

    def test_cleanup_error_after_commit_leaves_only_the_locked_backup(self):
        pairs = [(self.temp(b"edited"), self.temp(bytes([i]))) for i in range(4)]
        backups = [self.temp(b"") for _ in pairs]
        unlink = Path.unlink

        def remove(path, **kwargs):
            if path == backups[1]:
                raise PermissionError("locked")
            unlink(path, **kwargs)

        with patch.object(lod, "_temporary", side_effect=backups), patch.object(Path, "unlink", remove):
            self.assertEqual(lod._publish(pairs, True), [backups[1]])
        self.assertTrue(all(t.read_bytes() == b"edited" for _, t in pairs))
        self.assertEqual([p for p in backups if p.exists()], [backups[1]])
        self.assertEqual(backups[1].read_bytes(), bytes([1]))

    def test_failed_rename_restores_previous_outputs_and_removes_new_ones(self):
        pairs = [(self.temp(b"edited"), self.temp(bytes([i]))) for i in range(4)]
        pairs[1][1].unlink()  # LOD 2 would be a new output
        pairs[2][0].unlink()  # simulate failure publishing LOD 3
        with self.assertRaises(FileNotFoundError):
            lod._publish(pairs, True)
        self.assertEqual(pairs[0][1].read_bytes(), bytes([0]))
        self.assertFalse(pairs[1][1].exists())
        self.assertEqual(pairs[2][1].read_bytes(), bytes([2]))
        self.assertEqual(pairs[3][1].read_bytes(), bytes([3]))
