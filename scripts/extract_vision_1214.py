#!/usr/bin/env python3
"""Pure-stdlib extractor for DeepSeek-V4.1-Flash-1214 vision + aligner + image delimiter weights (~971 MB).

Copies the exact raw safetensors bytes for all 266 `vision.*`, `aligner.*`, and `image_*` tensors
from the 477 GiB official checkpoint into a single compact `vision_1214.safetensors` bundle suitable
for mounting into the isolated `ds1214-vision` sidecar container.
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Path to official DeepSeek-V4.1-Flash-1214 checkpoint")
    ap.add_argument("--dst", required=True, help="Output directory for compact vision checkpoint")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    shutil.copytree(src / "inference", dst / "inference")
    shutil.copy2(src / "config.json", dst / "config.json")

    idx = json.loads((src / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    want = sorted(k for k in idx if k.startswith(("vision.", "aligner.", "image_")))

    entries = {}
    blobs = []
    offset = 0
    for shard in sorted({idx[k] for k in want}):
        with (src / shard).open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_base = 8 + hdr_len
            for k in want:
                if idx[k] != shard:
                    continue
                info = hdr[k]
                s, e = info["data_offsets"]
                f.seek(data_base + s)
                raw = f.read(e - s)
                entries[k] = {
                    "dtype": info["dtype"],
                    "shape": info["shape"],
                    "data_offsets": [offset, offset + len(raw)],
                }
                blobs.append(raw)
                offset += len(raw)

    out_name = "vision_1214.safetensors"
    hdr_bytes = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    with (dst / out_name).open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for b in blobs:
            f.write(b)

    (dst / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"source": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "vision_only": True},
                "weight_map": {k: out_name for k in want},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Packed {len(entries)} 1214 vision tensors -> {dst / out_name} ({(dst / out_name).stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
