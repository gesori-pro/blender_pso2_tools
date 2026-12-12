"""Source and destination guards without requiring Blender or an ICE library."""
import importlib
import struct
import sys
import types
import unittest
from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest.mock import patch

package = types.ModuleType("_player_ice_tests")
package.__path__ = [str(Path(__file__).parents[1] / "pso2_tools")]
with patch.dict(sys.modules, {package.__name__: package}):
    player = importlib.import_module("_player_ice_tests.model_ice")
player._report = player.static_ice._report = str


class PlayerIceTests(unittest.TestCase):
    def setUp(self):
        with NamedTemporaryFile(delete=False, suffix=".ice") as stream:
            self.path = Path(stream.name)
        self.addCleanup(self.path.unlink, missing_ok=True)
        self.source = {"ice_path": str(self.path), "ice_sha256": "sha", "batch": "one"}
        self.target = Path.cwd() / (self.path.stem + ".aqp")

    def test_filename_and_grouping(self):
        targets = [self.target, self.target.with_stem(self.target.stem + "_l2")]
        self.assertEqual(player.destination([self.source] * 2, targets, False),
                         self.target.parent / self.path.name)
        for key in self.source:
            with self.subTest(key=key), self.assertRaises(ValueError):
                player.destination([self.source, {**self.source, key: "other"}], targets, True)

    def test_original_directory_protected_even_when_overwriting(self):
        with self.assertRaises(ValueError):
            player.destination([self.source], [self.path.with_suffix(".aqp")], True)

    def test_block_game_data_paths(self):
        for parts in (("data", "win32"), ("data", "win32reboot", "a0")):
            with self.subTest(parts=parts), self.assertRaises(ValueError):
                player.destination([self.source], [Path.cwd().joinpath(*parts, "x.aqp")], True)

    def test_missing_source_and_standalone_aqp(self):
        self.path.unlink()
        for src in (self.source, {}):
            with self.assertRaises(ValueError):
                player.destination([src], [self.target], True)

    def test_reject_unhandled_version_compression_and_extra_data(self):
        def check(version=4, flags=8, packed=0, extra=0):
            raw = bytearray(0x150 + (packed or 48) + extra)
            raw[:4] = b"ICE\0"
            struct.pack_into("<I", raw, 8, version)
            struct.pack_into("<II", raw, 0x18, flags, len(raw))
            struct.pack_into("<II", raw, 0x130, 48, packed)
            self.path.write_bytes(raw)
            return player._compression(self.path)

        self.assertFalse(check())
        self.assertTrue(check(packed=32))
        for overrides in ({"version": 5}, {"flags": 1}, {"flags": 0, "packed": 32}, {"extra": 8}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                check(**overrides)
