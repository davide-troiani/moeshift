#!/usr/bin/env python3
"""Universal GGUF -> CoreML MLProgram INT8 exporter for Apple Neural Engine (ANE) prefill.

Uses only Apple's public CoreML / MIL APIs (no private _ANEClient APIs):
- Per-channel symmetric INT8 (`constexpr_affine_dequantize`, axis=0) + 1x1 `conv`,
  verified 100% ANE placement via MLComputePlan on Apple M4.
- Dense transformers (Qwen3, Llama, Mistral, Gemma, ...): attention projections +
  fused SwiGLU FFN (`blk.{il}.ffn_fused`).
- MoE models (Qwen4, Qwen3-MoE, ...): static dense projections + fused shared expert
  (`blk.{il}.shexp_fused`) executed asynchronously on ANE during SSD expert reads.

Note: Apple's `aned` enforces a ~120-140 active MLModel limit per process. By default
`--include-kv` is disabled so 36-40 layer models stay comfortably within 108-120 bundles.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import numpy as np

logging.getLogger("coremltools").setLevel(logging.ERROR)
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # type: ignore

_ct_lock = threading.Lock()


def find_shards(first_shard: Path) -> list[Path]:
    m = re.match(r"^(.*)-(\d+)-of-(\d+)(\.gguf)$", first_shard.name)
    if not m:
        return [first_shard]
    prefix, _, total_s, ext = m.groups()
    total = int(total_s)
    width = len(total_s)
    return [first_shard.parent / f"{prefix}-{i:0{width}d}-of-{total_s}{ext}" for i in range(1, total + 1)]


def dequant_to_f32(tensor: gguf.ReaderTensor) -> np.ndarray:
    """Dequantize any GGUF tensor into a float32 numpy array of shape (m, k) or (k,)."""
    ttype = tensor.tensor_type
    tname = ttype.name
    raw = np.ascontiguousarray(tensor.data).view(np.uint8)
    if len(tensor.shape) == 1:
        if tname == "F32":
            return raw.view(np.float32).copy()
        if tname == "F16":
            return raw.view(np.float16).astype(np.float32)
        if tname == "BF16":
            return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return gguf.quants.dequantize(tensor.data, ttype).astype(np.float32).reshape(-1)
    k, m = int(tensor.shape[0]), int(tensor.shape[1])
    if tname == "F32":
        return raw.view(np.float32).reshape(m, k).copy()
    if tname == "F16":
        return raw.view(np.float16).astype(np.float32).reshape(m, k)
    if tname == "BF16":
        return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(m, k)
    arr = gguf.quants.dequantize(tensor.data, ttype)
    return np.asarray(arr, dtype=np.float32).reshape(m, k)


def quantize_pc_int8(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-channel INT8 quantization (axis=0) with FP16 scales."""
    m, k = w_f32.shape
    max_abs = np.max(np.abs(w_f32), axis=1)
    scales_f32 = np.maximum(max_abs / 127.0, 1e-8)
    scales_f16 = scales_f32.astype(np.float16)
    scales_eff = scales_f16.astype(np.float32)[:, None]
    q = np.clip(np.round(w_f32 / scales_eff), -127, 127).astype(np.int8)
    return q.reshape(m, k, 1, 1), scales_f16


def _compile_pkg(pkg: Path, out_dir: Path) -> None:
    try:
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", str(pkg), str(out_dir)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
    finally:
        shutil.rmtree(pkg, ignore_errors=True)


def compile_single_proj(name: str, w_f32: np.ndarray, tile: int, out_dir: Path) -> dict:
    c_out, c_in = w_f32.shape
    q, s = quantize_pc_int8(w_f32)
    safe = name.replace("/", "_")
    pkg = out_dir / f"{safe}.mlpackage"
    compiled = out_dir / f"{safe}.mlmodelc"

    with _ct_lock:
        @mb.program(
            input_specs=[mb.TensorSpec(shape=(1, c_in, 1, tile), dtype=types.fp16)],
            opset_version=ct.target.iOS18,
        )
        def prog(x):
            w = mb.constexpr_affine_dequantize(quantized_data=q, zero_point=np.int8(0), scale=s, axis=0)
            return mb.conv(x=x, weight=w, pad_type="valid", name="y")

        mlmodel = ct.convert(
            prog,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
        )
        if pkg.exists():
            shutil.rmtree(pkg)
        if compiled.exists():
            shutil.rmtree(compiled)
        mlmodel.save(str(pkg))

    _compile_pkg(pkg, out_dir)
    return {
        "name": name,
        "kind": "mul_mat",
        "c_in": c_in,
        "c_out": c_out,
        "tile": tile,
        "model": compiled.name,
    }


def compile_fused_ffn(il: int, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, tile: int, out_dir: Path) -> dict:
    """Fused dense SwiGLU FFN on ANE: down(silu(gate(x)) * up(x))."""
    d_ff, d_model = w_gate.shape
    qg, sg = quantize_pc_int8(w_gate)
    qu, su = quantize_pc_int8(w_up)
    qd, sd = quantize_pc_int8(w_down)
    name = f"blk.{il}.ffn_fused"
    pkg = out_dir / f"{name}.mlpackage"
    compiled = out_dir / f"{name}.mlmodelc"

    with _ct_lock:
        @mb.program(
            input_specs=[mb.TensorSpec(shape=(1, d_model, 1, tile), dtype=types.fp16)],
            opset_version=ct.target.iOS18,
        )
        def prog(x):
            wg = mb.constexpr_affine_dequantize(quantized_data=qg, zero_point=np.int8(0), scale=sg, axis=0)
            wu = mb.constexpr_affine_dequantize(quantized_data=qu, zero_point=np.int8(0), scale=su, axis=0)
            wd = mb.constexpr_affine_dequantize(quantized_data=qd, zero_point=np.int8(0), scale=sd, axis=0)
            g = mb.conv(x=x, weight=wg, pad_type="valid")
            u = mb.conv(x=x, weight=wu, pad_type="valid")
            h = mb.mul(x=mb.silu(x=g), y=u)
            return mb.conv(x=h, weight=wd, pad_type="valid", name="y")

        mlmodel = ct.convert(
            prog,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
        )
        if pkg.exists():
            shutil.rmtree(pkg)
        if compiled.exists():
            shutil.rmtree(compiled)
        mlmodel.save(str(pkg))

    _compile_pkg(pkg, out_dir)
    return {
        "name": name,
        "kind": "ffn_fused",
        "layer": il,
        "c_in": d_model,
        "c_out": d_model,
        "d_ff": d_ff,
        "tile": tile,
        "model": compiled.name,
    }


def compile_fused_shexp(il: int, w_gate: np.ndarray, w_up: np.ndarray, w_down: np.ndarray, w_sg: np.ndarray, tile: int, out_dir: Path) -> dict:
    """Fused MoE shared expert on ANE: sigmoid(sg(x)) * down(silu(gate(x)) * up(x))."""
    d_ff, d_model = w_gate.shape
    qg, sg = quantize_pc_int8(w_gate)
    qu, su = quantize_pc_int8(w_up)
    qd, sd = quantize_pc_int8(w_down)
    w_sg_f16 = w_sg.reshape(1, d_model, 1, 1).astype(np.float16)
    name = f"blk.{il}.shexp_fused"
    pkg = out_dir / f"{name}.mlpackage"
    compiled = out_dir / f"{name}.mlmodelc"

    with _ct_lock:
        @mb.program(
            input_specs=[mb.TensorSpec(shape=(1, d_model, 1, tile), dtype=types.fp16)],
            opset_version=ct.target.iOS18,
        )
        def prog(x):
            wg = mb.constexpr_affine_dequantize(quantized_data=qg, zero_point=np.int8(0), scale=sg, axis=0)
            wu = mb.constexpr_affine_dequantize(quantized_data=qu, zero_point=np.int8(0), scale=su, axis=0)
            wd = mb.constexpr_affine_dequantize(quantized_data=qd, zero_point=np.int8(0), scale=sd, axis=0)
            g = mb.conv(x=x, weight=wg, pad_type="valid")
            u = mb.conv(x=x, weight=wu, pad_type="valid")
            h = mb.mul(x=mb.silu(x=g), y=u)
            d = mb.conv(x=h, weight=wd, pad_type="valid")
            gate_s = mb.sigmoid(x=mb.conv(x=x, weight=w_sg_f16, pad_type="valid"))
            return mb.mul(x=d, y=gate_s, name="y")

        mlmodel = ct.convert(
            prog,
            convert_to="mlprogram",
            minimum_deployment_target=ct.target.iOS18,
            compute_precision=ct.precision.FLOAT16,
        )
        if pkg.exists():
            shutil.rmtree(pkg)
        if compiled.exists():
            shutil.rmtree(compiled)
        mlmodel.save(str(pkg))

    _compile_pkg(pkg, out_dir)
    return {
        "name": name,
        "kind": "shexp_fused",
        "layer": il,
        "c_in": d_model,
        "c_out": d_model,
        "d_ff": d_ff,
        "tile": tile,
        "model": compiled.name,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Export GGUF dense projections and fused FFN/shared experts to CoreML INT8 for ANE prefill.")
    ap.add_argument("--model", type=Path, required=True, help="Path to GGUF model (or first shard).")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for .mlmodelc bundles and manifest.json.")
    ap.add_argument("--tile", type=int, default=1024, help="Fixed token tile width for ANE execution (default: 1024).")
    ap.add_argument("--workers", type=int, default=6, help="Parallel coremlcompiler workers (default: 6).")
    ap.add_argument("--include-kv", action="store_true", help="Also export attn_k and attn_v (watch the ~120-model aned limit).")
    ap.add_argument("--max-layer", type=int, default=40, help="Skip layers >= max-layer (default: 40, skips Qwen4 MTP blk.40).")
    args = ap.parse_args()

    out_dir = args.out_dir.expanduser()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    proj_suffixes = [".attn_qkv_gate.weight", ".attn_q.weight", ".ssm_out.weight", ".attn_output.weight"]
    if args.include_kv:
        proj_suffixes.extend([".attn_k.weight", ".attn_v.weight"])

    ffn_parts: dict[int, dict[str, np.ndarray]] = {}
    shexp_parts: dict[int, dict[str, np.ndarray]] = {}
    proj_jobs: list[tuple[str, np.ndarray]] = []

    t0 = time.perf_counter()
    for shard in find_shards(args.model.expanduser()):
        print(f"Reading {shard.name}...", flush=True)
        reader = gguf.GGUFReader(str(shard))
        for t in reader.tensors:
            m_blk = re.match(r"^blk\.(\d+)\.", t.name)
            if not m_blk:
                continue
            il = int(m_blk.group(1))
            if il >= args.max_layer:
                continue
            if any(t.name.endswith(s) for s in proj_suffixes):
                proj_jobs.append((t.name, dequant_to_f32(t)))
                continue
            m_ffn = re.match(r"^blk\.(\d+)\.(ffn_gate|ffn_up|ffn_down)\.weight$", t.name)
            if m_ffn:
                ffn_parts.setdefault(il, {})[m_ffn.group(2)] = dequant_to_f32(t)
                continue
            m_sh = re.match(r"^blk\.(\d+)\.(ffn_gate_shexp|ffn_up_shexp|ffn_down_shexp|ffn_gate_inp_shexp)\.weight$", t.name)
            if m_sh:
                shexp_parts.setdefault(il, {})[m_sh.group(2)] = dequant_to_f32(t)

    print(
        f"Extracted {len(proj_jobs)} projections + {len(ffn_parts)} dense FFNs + {len(shexp_parts)} shared experts "
        f"in {time.perf_counter()-t0:.1f}s. Compiling CoreML INT8 bundles...",
        flush=True,
    )
    t1 = time.perf_counter()
    entries = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(compile_single_proj, name, w, args.tile, out_dir) for name, w in proj_jobs]
        for il, parts in sorted(ffn_parts.items()):
            if len(parts) == 3:
                futs.append(
                    pool.submit(
                        compile_fused_ffn,
                        il,
                        parts["ffn_gate"],
                        parts["ffn_up"],
                        parts["ffn_down"],
                        args.tile,
                        out_dir,
                    )
                )
        for il, parts in sorted(shexp_parts.items()):
            if len(parts) == 4:
                futs.append(
                    pool.submit(
                        compile_fused_shexp,
                        il,
                        parts["ffn_gate_shexp"],
                        parts["ffn_up_shexp"],
                        parts["ffn_down_shexp"],
                        parts["ffn_gate_inp_shexp"],
                        args.tile,
                        out_dir,
                    )
                )
        total_jobs = len(futs)
        for idx, fut in enumerate(as_completed(futs), 1):
            entries.append(fut.result())
            if idx % 20 == 0 or idx == total_jobs:
                print(f"  [{idx}/{total_jobs}] compiled ({time.perf_counter()-t1:.1f}s)", flush=True)

    entries.sort(key=lambda e: e["name"])
    total_bytes = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    manifest = {
        "version": 2,
        "quant": "int8_per_channel",
        "tile": args.tile,
        "source": str(args.model.expanduser().name),
        "models": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done: {len(entries)} INT8 bundles ({total_bytes/1e9:.2f} GB) in {out_dir} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
