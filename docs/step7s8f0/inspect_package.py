"""Read only installed binding defaults, library identities and GGUF directory entries."""
import ctypes
import hashlib
import inspect
import json
from pathlib import Path
import struct

import llama_cpp as lc
from llama_cpp import llama_cpp as api


def directory(path):
    with path.open("rb") as fp:
        def read(fmt):
            return struct.unpack("<" + fmt, fp.read(struct.calcsize("<" + fmt)))[0]

        def string():
            length = read("Q")
            assert length <= 2**20
            return fp.read(length).decode()

        def skip(t):
            if t == 8:
                fp.seek(read("Q"), 1)
            elif t == 9:
                item, count = read("I"), read("Q")
                assert count < 2**22 and item != 9
                if item == 8:
                    for _ in range(count):
                        skip(item)
                else:
                    fp.seek(width[item] * count, 1)
            else:
                fp.seek(width[t], 1)

        width = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
        assert fp.read(4) == b"GGUF" and read("I") == 3
        tensors, fields = read("Q"), read("Q")
        assert tensors < 100000 and fields < 4096
        alignment = 32
        for _ in range(fields):
            key, t = string(), read("I")
            if key == "general.alignment":
                assert t == 4
                alignment = read("I")
            else:
                skip(t)
        entries = []
        for _ in range(tensors):
            name, ndim = string(), read("I")
            assert 1 <= ndim <= 4
            shape = [read("Q") for _ in range(ndim)]
            entries.append(dict(name=name, shape=shape, type=read("I"), offset=read("Q")))
        end = fp.tell()
        base = (end + alignment - 1) // alignment * alignment
        entries.sort(key=lambda e: e["offset"])
        size = path.stat().st_size
        for i, e in enumerate(entries):
            start = base + e["offset"]
            stop = size if i + 1 == len(entries) else base + entries[i + 1]["offset"]
            assert start < stop <= size
            e.update(file_start=start, span_including_padding=stop-start)
        return dict(file_bytes=size, tensors=tensors, directory_end=end, data_offset=base,
                    embeddings=[e for e in entries if "token_embd" in e["name"]],
                    max_span=max(e["span_including_padding"] for e in entries))


def inspect_package():
    lib = api._lib
    root = Path(lib._name).parent
    info = dict(binding=lc.__version__, mmap=api.llama_supports_mmap(),
                lazy_default=api.llama_model_default_params().lazy_mode,
                lazy_on=api.LLAMA_LAZY_MODE_ON,
                named_constructor_arg="lazy_mode" in inspect.signature(lc.Llama).parameters,
                swa_full_default=api.llama_context_default_params().swa_full,
                libraries={name:hashlib.sha256((root/name).read_bytes()).hexdigest()
                           for name in ("libllama.dylib", "libggml-base.dylib", "libggml-metal.dylib")})
    for name in ("ggml_commit", "ggml_version"):
        func = getattr(lib, name)
        func.restype = ctypes.c_char_p
        info[name] = func().decode()
    return dict(wheel=info, models={p.name:directory(p) for p in sorted(Path("models").glob("*.gguf"))})


if __name__ == "__main__":
    print(json.dumps(inspect_package(), indent=2))
