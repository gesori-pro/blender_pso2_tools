import fnmatch
import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import datafile


def managed_bytes(data):
    """Copy a contiguous buffer into a byte[] without Python.NET boxing each byte."""
    from System import Array, Byte

    view = memoryview(data).cast("B")
    result = Array.CreateInstance(Byte, len(view))
    memoryview(result).cast("B")[:] = view
    return result


def load_archive(path: Path | str):
    """Read the raw ICE groups without requesting write access to the source."""
    from System.IO import FileAccess, FileMode, FileShare, FileStream
    from Zamboni import IceFile as InternalIceFile

    stream = FileStream(str(path), FileMode.Open, FileAccess.Read, FileShare.Read)
    try:
        return InternalIceFile.LoadIceFile(stream)
    finally:
        stream.Close()


@dataclass
class IceDataFile:
    name: str
    data: bytes

    @classmethod
    def from_byte_array(cls, array: Sequence[int]):
        from AquaModelLibrary.Helpers.Ice import IceMethods
        from Zamboni import IceFile as InternalIceFile

        name = InternalIceFile.getFileName(array)
        return IceDataFile(name=name, data=bytes(IceMethods.RemoveIceEnvelope(array)))


class IceFile:
    group_one: list[IceDataFile]
    group_two: list[IceDataFile]

    @classmethod
    def load(cls, path: Path | str):
        archive = load_archive(path)
        return cls(
            [IceDataFile.from_byte_array(f) for f in archive.groupOneFiles],
            [IceDataFile.from_byte_array(f) for f in archive.groupTwoFiles],
        )

    def __init__(
        self,
        group_one: list[IceDataFile] | None = None,
        group_two: list[IceDataFile] | None = None,
    ):
        self.group_one = group_one or []
        self.group_two = group_two or []

    def get_files(self) -> Iterable[datafile.DataFile]:
        return itertools.chain(self.group_one, self.group_two)

    def glob(self, pattern: str) -> Iterable[datafile.DataFile]:
        return (f for f in self.get_files() if fnmatch.fnmatch(f.name, pattern))
