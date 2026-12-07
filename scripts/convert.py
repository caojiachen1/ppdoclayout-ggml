#!/usr/bin/env python
"""Convert PP-DocLayoutV3 safetensors -> GGUF (F32, BN folded into convs).

Tensor renaming produces compact names (<64 chars, ggml limit).
Conv+BN pairs are folded: w' = w * g/sqrt(v+eps), b' = beta - g*m/sqrt(v+eps).

The rename table lives in rust/ppdoclayout-cuda/src/renames_v3.tsv so that the
loader and this script cannot drift apart.
"""
import re
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open
import gguf

SRC = "PP-DocLayoutV3_safetensors/model.safetensors"
DST = "model-f32.gguf"
BN_EPS = 1e-5
RENAMES_TSV = (
    Path(__file__).resolve().parent.parent
    / "rust"
    / "ppdoclayout-cuda"
    / "src"
    / "renames_v3.tsv"
)


def load_renames(path=RENAMES_TSV):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        pat, rep = line.split("\t")
        # the Rust table spells captures as ${n}; re.sub wants \n
        rows.append((pat, re.sub(r"\$\{(\d)\}", r"\\\1", rep)))
    return rows


RENAMES = load_renames()


def rename(prefix: str) -> str:
    for pat, rep in RENAMES:
        if re.match(pat, prefix):
            return re.sub(pat, rep, prefix)
    raise KeyError(f"no rename rule for: {prefix}")


def main():
    f = safe_open(SRC, "np")
    keys = set(f.keys())

    # group by module prefix (strip last component: weight/bias/running_*)
    modules = {}
    for k in keys:
        prefix, leaf = k.rsplit(".", 1)
        modules.setdefault(prefix, {})[leaf] = k

    out = {}  # new_name -> np.array
    consumed = set()

    # 1) conv + BN folding. BN module has running_mean.
    for prefix, leaves in sorted(modules.items()):
        if "running_mean" not in leaves:
            continue
        # locate sibling conv module
        for conv_suffix, bn_suffix in ((".convolution", ".normalization"),
                                       (".conv", ".norm"),
                                       (".0", ".1")):
            if prefix.endswith(bn_suffix):
                conv_prefix = prefix[: -len(bn_suffix)] + conv_suffix
                if conv_prefix in modules:
                    break
        else:
            raise KeyError(f"BN without conv: {prefix}")
        unit = prefix[: -len(bn_suffix)]
        w = f.get_tensor(modules[conv_prefix]["weight"]).astype(np.float64)
        g = f.get_tensor(leaves["weight"]).astype(np.float64)
        b = f.get_tensor(leaves["bias"]).astype(np.float64)
        m = f.get_tensor(leaves["running_mean"]).astype(np.float64)
        v = f.get_tensor(leaves["running_var"]).astype(np.float64)
        scale = g / np.sqrt(v + BN_EPS)
        w_f = (w * scale[:, None, None, None]).astype(np.float32)
        b_f = (b - m * scale).astype(np.float32)
        name = rename(unit)
        out[name + ".weight"] = w_f
        out[name + ".bias"] = b_f
        for kk in leaves.values():
            consumed.add(kk)
        for kk in modules[conv_prefix].values():
            consumed.add(kk)

    # 2) everything else verbatim (skip denoising embed, training-only)
    for k in sorted(keys - consumed):
        if k.startswith("model.denoising_class_embed"):
            continue
        prefix, leaf = k.rsplit(".", 1)
        name = rename(prefix) + "." + leaf
        out[name] = f.get_tensor(k).astype(np.float32)

    for n in out:
        assert len(n) < 64, f"name too long: {n}"

    w = gguf.GGUFWriter(DST, "pp-doclayout-v3")
    w.add_description("PP-DocLayoutV3 F32, BN folded")
    w.add_uint32("ppdlv3.d_model", 256)
    w.add_uint32("ppdlv3.decoder_layers", 6)
    w.add_uint32("ppdlv3.num_queries", 300)
    w.add_uint32("ppdlv3.num_classes", 25)
    for name in sorted(out):
        w.add_tensor(name, np.ascontiguousarray(out[name]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {DST}: {len(out)} tensors")


if __name__ == "__main__":
    main()
