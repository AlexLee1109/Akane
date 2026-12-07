"""Read the architecture from a local GGUF without opening a native model."""

import os
from pathlib import Path


_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_STRING = 8
_ARRAY = 9
_METADATA_BYTES = 64 * 1024 * 1024
_METADATA_FIELDS = 4096
_STRING_ARRAY_ITEMS = 2_000_000


def gguf_architecture(path: Path) -> str:
    with path.open('rb') as stream:
        header = stream.read(8)
        if len(header) != 8 or header[:4] != b'GGUF':
            raise ValueError('invalid GGUF header')
        version = int.from_bytes(header[4:], 'little')
        if version not in (2, 3):
            raise ValueError(f'unsupported GGUF version {version} (expected 2 or 3)')

        remaining = min(os.fstat(stream.fileno()).st_size - len(header), _METADATA_BYTES)

        def consume(size):
            nonlocal remaining
            if size > remaining:
                raise ValueError('truncated GGUF metadata or metadata beyond the inspection limit')
            remaining -= size

        def read(size):
            consume(size)
            value = stream.read(size)
            if len(value) != size:
                raise ValueError('truncated GGUF metadata')
            return value

        def integer(size):
            return int.from_bytes(read(size), 'little')

        def skip(size):
            consume(size)
            stream.seek(size, os.SEEK_CUR)

        read(8)  # Tensor count. The tensor table and payload are outside this preflight.
        fields = integer(8)
        if fields > _METADATA_FIELDS:
            raise ValueError('GGUF metadata field count exceeds the inspection limit')
        architecture = None
        string_items_left = _STRING_ARRAY_ITEMS
        for _ in range(fields):
            key_size = integer(8)
            if not 0 < key_size <= 65535:
                raise ValueError('malformed GGUF metadata key length')
            key = read(key_size)
            if not key.isascii():
                raise ValueError('malformed GGUF metadata key')
            kind = integer(4)
            if key == b'general.architecture':
                if architecture is not None or kind != _STRING:
                    raise ValueError('malformed general.architecture GGUF metadata')
                size = integer(8)
                if not 0 < size <= 128:
                    raise ValueError('malformed general.architecture GGUF metadata')
                value = read(size)
                if not value.isascii():
                    raise ValueError('malformed general.architecture GGUF metadata')
                architecture = value.decode('ascii')
                if not architecture.isprintable() or any(char.isspace() for char in architecture):
                    raise ValueError('malformed general.architecture GGUF metadata')
            elif kind == _STRING:
                skip(integer(8))
            elif kind == _ARRAY:
                item_kind, count = integer(4), integer(8)
                if item_kind in _SCALAR_SIZE:
                    skip(count * _SCALAR_SIZE[item_kind])
                elif item_kind == _STRING:
                    if count > string_items_left:
                        raise ValueError('GGUF metadata string array exceeds the inspection limit')
                    string_items_left -= count
                    if count > remaining // 8:
                        raise ValueError('truncated GGUF string array metadata')
                    for _ in range(count):
                        skip(integer(8))
                else:
                    raise ValueError('unsupported GGUF metadata array type')
            elif kind in _SCALAR_SIZE:
                skip(_SCALAR_SIZE[kind])
            else:
                raise ValueError('unsupported GGUF metadata type')

        if architecture is None:
            raise ValueError('missing general.architecture GGUF metadata')
        return architecture
