"""GGUF metadata fixtures for controlled startup and evaluation runs."""

from struct import pack


def metadata_only_gguf(architecture: str, *, version: int = 3, file_type: int | None = None) -> bytes:
    key = b'general.architecture'
    value = architecture.encode('ascii')
    fields = pack('<Q', len(key)) + key + pack('<IQ', 8, len(value)) + value
    if file_type is None:
        return pack('<4sIQQ', b'GGUF', version, 0, 1) + fields
    key = b'general.file_type'
    quantization = pack('<Q', len(key)) + key + pack('<II', 4, file_type)
    return pack('<4sIQQ', b'GGUF', version, 0, 2) + quantization + fields
