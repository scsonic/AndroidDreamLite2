#!/usr/bin/env python3
"""
ASFT (Android-Optimized Streaming Format for Tensors) — DreamLite2 Converter
----------------------------------------------------------------------------
1. Text Encoder: Qwen3.5-0.8B-Q8_0.gguf -> qwen3.5-0.8b-q8.asft ("ASFTQ35T", W8A16 streaming)
2. DiT Backbone: DreamLite2-mobile safetensors -> dreamlite2-mobile-fp16.asft ("ASFTDL2D", W16A16 streaming)
3. Tiny VAE    : TAEF2 safetensors -> taef2-fp16.asft ("ASFTFVAE", FP16)
"""
import argparse
import os
import struct
import time
import numpy as np

PAGE = 4096
ALIGN64 = 64


def align_up(x: int, a: int) -> int:
    return (x + a - 1) // a * a


def pad_to(f, align: int):
    pos = f.tell()
    rem = pos % align
    if rem:
        f.write(b"\x00" * (align - rem))


def unpack_gguf_q8_0(raw_bytes: np.ndarray, oc: int, ic: int):
    """Lossless unpack of GGUF Q8_0 (34 bytes per 32 weights: 2B fp16 scale + 32B int8)
       into contiguous:
         q: int8  [oc, ic]
         s: fp16  [oc, ic // 32]
    """
    nb = ic // 32
    b = np.ascontiguousarray(raw_bytes).view(np.uint8).reshape(oc, nb, 34)
    s = np.ascontiguousarray(b[:, :, :2].copy().view(np.float16)[..., 0])  # [oc, nb] fp16
    q = np.ascontiguousarray(b[:, :, 2:].view(np.int8).reshape(oc, ic))    # [oc, ic] int8
    return q, s


def convert_qwen35_te(gguf_path: str, out_path: str):
    import gguf
    t0 = time.time()
    print(f"[Q35TE] Reading {gguf_path} ...")
    r = gguf.GGUFReader(gguf_path)
    gt = {t.name: t for t in r.tensors}

    VOCAB = 248320
    NUM_LAYERS = 24
    DIM = 1024
    MLP = 3584
    NUM_HEADS = 8
    KV_HEADS = 2
    HEAD_DIM = 256
    ROTARY_DIM = 64
    LIN_KH = 16
    LIN_KD = 128
    LIN_VH = 16
    LIN_VD = 128
    LIN_CK = 4
    RMS_EPS = 1e-6
    ROPE_THETA = 10000000.0
    EMBED_ROW_BYTES = DIM + (DIM // 32) * 2  # 1088 bytes/row

    full_attn_mask = 0
    for li in range(NUM_LAYERS):
        if f"blk.{li}.attn_q.weight" in gt:
            full_attn_mask |= (1 << li)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "wb") as f:
        # Reserve 4KB header
        f.write(b"\x00" * PAGE)

        # 1. Row-wise Q8_0 token embeddings: each row = [1024] int8 + [32] fp16 = 1088 bytes
        embed_offset = f.tell()
        emb_t = gt["token_embd.weight"]
        emb_q, emb_s = unpack_gguf_q8_0(emb_t.data, VOCAB, DIM)
        row_packed = np.empty((VOCAB, EMBED_ROW_BYTES), dtype=np.uint8)
        row_packed[:, :DIM] = emb_q.view(np.uint8)
        row_packed[:, DIM:] = emb_s.view(np.uint8).reshape(VOCAB, (DIM // 32) * 2)
        f.write(row_packed.tobytes())
        del emb_q, emb_s, row_packed

        pad_to(f, ALIGN64)
        final_norm_offset = f.tell()
        fn_w = gguf.quants.dequantize(gt["output_norm.weight"].data, gt["output_norm.weight"].tensor_type).astype(np.float32)
        f.write(np.ascontiguousarray(fn_w).tobytes())

        pad_to(f, PAGE)
        layers_offset = f.tell()

        layer_file_offsets = [0] * 32
        layer_blob_sizes = [0] * 32

        for li in range(NUM_LAYERS):
            pad_to(f, PAGE)
            blob_start = f.tell()
            layer_file_offsets[li] = blob_start
            is_full = 1 if ((full_attn_mask >> li) & 1) else 0

            # Build per-layer tensor list: (name, dtype, shape4, raw_bytes)
            # dtype: 0=fp32, 1=fp16, 2=int8
            items = []

            def add_f32(short_name: str, gguf_name: str):
                t = gt[gguf_name]
                arr = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
                sh = list(reversed([int(x) for x in t.shape]))
                arr = np.ascontiguousarray(arr.reshape(sh))
                sh4 = (sh + [1, 1, 1, 1])[:4]
                items.append((short_name, 0, len(sh), sh4, arr.tobytes()))

            def add_q8(short_base: str, gguf_name: str):
                t = gt[gguf_name]
                ic, oc = int(t.shape[0]), int(t.shape[1])
                q, s = unpack_gguf_q8_0(t.data, oc, ic)
                items.append((short_base + ".q", 2, 2, [oc, ic, 1, 1], q.tobytes()))
                items.append((short_base + ".s", 1, 2, [oc, ic // 32, 1, 1], s.tobytes()))

            add_f32("attn_norm", f"blk.{li}.attn_norm.weight")
            add_f32("ffn_norm", f"blk.{li}.post_attention_norm.weight")

            if is_full:
                add_f32("attn_q_norm", f"blk.{li}.attn_q_norm.weight")
                add_f32("attn_k_norm", f"blk.{li}.attn_k_norm.weight")
                add_q8("attn_q", f"blk.{li}.attn_q.weight")
                add_q8("attn_k", f"blk.{li}.attn_k.weight")
                add_q8("attn_v", f"blk.{li}.attn_v.weight")
                add_q8("attn_output", f"blk.{li}.attn_output.weight")
            else:
                add_f32("ssm_conv1d", f"blk.{li}.ssm_conv1d.weight")
                add_f32("ssm_a", f"blk.{li}.ssm_a")
                add_f32("ssm_dt_bias", f"blk.{li}.ssm_dt.bias")
                add_f32("ssm_norm", f"blk.{li}.ssm_norm.weight")
                add_q8("attn_qkv", f"blk.{li}.attn_qkv.weight")
                add_q8("attn_gate", f"blk.{li}.attn_gate.weight")
                add_q8("ssm_alpha", f"blk.{li}.ssm_alpha.weight")
                add_q8("ssm_beta", f"blk.{li}.ssm_beta.weight")
                add_q8("ssm_out", f"blk.{li}.ssm_out.weight")

            add_q8("ffn_gate", f"blk.{li}.ffn_gate.weight")
            add_q8("ffn_up", f"blk.{li}.ffn_up.weight")
            add_q8("ffn_down", f"blk.{li}.ffn_down.weight")

            assert len(items) <= 24, f"Too many tensors in layer {li}: {len(items)}"

            # Write 4KB sub-header placeholder, then tensor data
            cur_rel = PAGE
            descs = []
            for name, dtype, ndim, sh4, raw in items:
                cur_rel = align_up(cur_rel, ALIGN64)
                descs.append((name, dtype, ndim, sh4, cur_rel, len(raw)))
                cur_rel += len(raw)

            # Pack Q35LayerSubHeader
            sub_hdr = bytearray(PAGE)
            struct.pack_into("<IIII", sub_hdr, 0, li, is_full, len(descs), 0)
            off_ptr = 16
            for name, dtype, ndim, sh4, rel_off, nbytes in descs:
                nb = name.encode("ascii")[:39]
                struct.pack_into("<40sIIIIIIQQ", sub_hdr, off_ptr,
                                 nb, dtype, ndim, sh4[0], sh4[1], sh4[2], sh4[3], rel_off, nbytes)
                off_ptr += 80
            f.write(sub_hdr)

            for (_, _, _, _, raw), (_, _, _, _, rel_off, _) in zip(items, descs):
                pad_len = (blob_start + rel_off) - f.tell()
                if pad_len > 0:
                    f.write(b"\x00" * pad_len)
                f.write(raw)

            pad_to(f, PAGE)
            layer_blob_sizes[li] = f.tell() - blob_start

        # Write Q35FileHeader at offset 0
        hdr = bytearray(PAGE)
        struct.pack_into(
            "<8sIIIIIIIIIIIIIIIffQQQQ32Q32Q",
            hdr, 0,
            b"ASFTQ35T", 1,
            VOCAB, NUM_LAYERS, full_attn_mask, DIM, MLP,
            NUM_HEADS, KV_HEADS, HEAD_DIM, ROTARY_DIM,
            LIN_KH, LIN_KD, LIN_VH, LIN_VD, LIN_CK,
            RMS_EPS, ROPE_THETA,
            embed_offset, EMBED_ROW_BYTES, final_norm_offset, layers_offset,
            *layer_file_offsets, *layer_blob_sizes
        )
        f.seek(0)
        f.write(hdr)

    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[Q35TE] Wrote {out_path} ({sz_mb:.1f} MiB) in {time.time() - t0:.1f}s")


def quantize_f32_to_q8(w_f32: np.ndarray):
    """Per-32 symmetric INT8 quantization:
       w ≈ q * scale  (q in [-127..127])
       q: int8   [oc, ic]
       s: fp16   [oc, ic // 32]
    """
    oc, ic = w_f32.shape
    nb = ic // 32
    wb = w_f32.reshape(oc, nb, 32)
    amax = np.max(np.abs(wb), axis=-1)
    scale = (amax / 127.0).astype(np.float32)
    inv_s = np.where(scale > 1e-12, 1.0 / scale, 0.0)
    q = np.clip(np.round(wb * inv_s[..., None]), -127, 127).astype(np.int8).reshape(oc, ic)
    return np.ascontiguousarray(q), np.ascontiguousarray(scale.astype(np.float16))


def convert_dl2_dit(st_path: str, out_path: str, quant_q8: bool = False):
    import torch
    from safetensors import safe_open

    t0 = time.time()
    prec_str = "W8A16 (Q8_0)" if quant_q8 else "W16A16 (FP16)"
    print(f"[DL2DiT] Reading {st_path} ({prec_str}) ...")
    with safe_open(st_path, framework="pt", device="cpu") as sf:
        keys = list(sf.keys())

        def get_f32(k):
            return np.ascontiguousarray(sf.get_tensor(k).float().numpy(), dtype=np.float32)

        def get_f16(k):
            return np.ascontiguousarray(sf.get_tensor(k).half().numpy(), dtype=np.float16)

        # Ordered 20 layers: full_before[0..1], middle[0..15], full_after[0..1]
        layer_prefixes = (
            [f"full_attention_blocks_before.{i}" for i in range(2)] +
            [f"transformer_blocks.{i}" for i in range(16)] +
            [f"full_attention_blocks_after.{i}" for i in range(2)]
        )
        layer_prefix_set = set(layer_prefixes)
        full_attn_mask = (1 << 0) | (1 << 1) | (1 << 18) | (1 << 19)

        global_keys = sorted(
            k for k in keys
            if not any(k.startswith(p + ".") for p in layer_prefix_set)
        )

        # Layer tensor specs matching Dl2LayerTensor enum (22 tensors)
        # dtype tag: 0 = fp32, 1 = linear weight (fp16 for v1, packed q[N,K] int8 + s[N,K/32] fp16 for v2)
        LAYER_SPECS = [
            ("scale_shift_table",      0),
            ("attn1.norm_q.weight",    0),
            ("attn1.norm_k.weight",    0),
            ("attn1.to_q.weight",      1),
            ("attn1.to_k.weight",      1),
            ("attn1.to_v.weight",      1),
            ("attn1.to_out.0.weight",  1),
            ("attn1.to_out.0.bias",    0),
            ("attn2.norm_q.weight",    0),
            ("attn2.norm_k.weight",    0),
            ("attn2.to_q.weight",      1),
            ("attn2.to_q.bias",        0),
            ("attn2.to_k.weight",      1),
            ("attn2.to_k.bias",        0),
            ("attn2.to_v.weight",      1),
            ("attn2.to_v.bias",        0),
            ("attn2.to_out.0.weight",  1),
            ("attn2.to_out.0.bias",    0),
            ("ff.fc1.weight",          1),
            ("ff.fc1.bias",            0),
            ("ff.fc2.weight",          1),
            ("ff.fc2.bias",            0),
        ]

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(b"\x00" * PAGE)

            global_toc_offset = f.tell()
            toc_bytes = align_up(len(global_keys) * 136, PAGE)
            f.write(b"\x00" * toc_bytes)

            global_data_offset = f.tell()
            global_entries = []
            for k in global_keys:
                pad_to(f, ALIGN64)
                off = f.tell()
                is_weight_mat = (k.endswith(".weight") and "norm" not in k and "dwconv" not in k)
                if is_weight_mat:
                    arr = get_f16(k)
                    dtype = 1
                else:
                    arr = get_f32(k)
                    dtype = 0
                raw = arr.tobytes()
                f.write(raw)
                sh4 = (list(arr.shape) + [1, 1, 1, 1])[:4]
                global_entries.append((k, dtype, arr.ndim, sh4, off, len(raw)))
            global_data_bytes = f.tell() - global_data_offset

            pad_to(f, PAGE)
            layers_offset = f.tell()

            layer_offsets = [0] * len(LAYER_SPECS)
            cur = 0
            p0 = layer_prefixes[0]
            for idx, (suffix, dtype) in enumerate(LAYER_SPECS):
                cur = align_up(cur, ALIGN64)
                layer_offsets[idx] = cur
                t = sf.get_tensor(f"{p0}.{suffix}")
                if dtype == 1 and quant_q8:
                    oc, ic = t.shape[0], t.shape[1]
                    nbytes = align_up(oc * ic, ALIGN64) + oc * (ic // 32) * 2
                elif dtype == 1:
                    nbytes = t.numel() * 2
                else:
                    nbytes = t.numel() * 4
                cur += nbytes
            layer_stride = align_up(cur, PAGE)

            for li, pref in enumerate(layer_prefixes):
                blob_start = layers_offset + li * layer_stride
                f.seek(blob_start)
                f.write(b"\x00" * layer_stride)
                for idx, (suffix, dtype) in enumerate(LAYER_SPECS):
                    k = f"{pref}.{suffix}"
                    f.seek(blob_start + layer_offsets[idx])
                    if dtype == 1 and quant_q8:
                        w = get_f32(k)
                        q, s = quantize_f32_to_q8(w)
                        f.write(q.tobytes())
                        pad_q = align_up(q.nbytes, ALIGN64) - q.nbytes
                        if pad_q:
                            f.write(b"\x00" * pad_q)
                        f.write(s.tobytes())
                    elif dtype == 1:
                        f.write(get_f16(k).tobytes())
                    else:
                        f.write(get_f32(k).tobytes())

            f.seek(global_toc_offset)
            for name, dtype, ndim, sh4, off, nbytes in global_entries:
                nb = name.encode("ascii")[:95]
                f.write(struct.pack("<96sIIIIIIQQ", nb, dtype, ndim, sh4[0], sh4[1], sh4[2], sh4[3], off, nbytes))

            hdr = bytearray(PAGE)
            version = 2 if quant_q8 else 1
            struct.pack_into(
                "<8s21I3fI5Q22Q",
                hdr, 0,
                b"ASFTDL2D", version,
                20, full_attn_mask,
                1152, 36, 32, 16, 72, 2880,
                32, 32, 384, 3, 3, 3, 7, 1024, 10,
                4, 6, 6,
                10000.0, 1e-6, 1.0,
                len(global_entries),
                global_toc_offset, global_data_offset, global_data_bytes,
                layers_offset, layer_stride,
                *layer_offsets
            )
            f.seek(0)
            f.write(hdr)

    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[DL2DiT] Wrote {out_path} ({prec_str}, {sz_mb:.1f} MiB, stride={layer_stride/1048576:.2f} MiB/layer) in {time.time() - t0:.1f}s")


def convert_taef2(st_path: str, out_path: str):
    from safetensors import safe_open

    t0 = time.time()
    print(f"[TAEF2] Reading {st_path} ...")
    with safe_open(st_path, framework="pt", device="cpu") as sf:
        keys = sorted(sf.keys())
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "wb") as f:
            f.write(b"\x00" * PAGE)
            toc_offset = f.tell()
            toc_bytes = align_up(len(keys) * 136, PAGE)
            f.write(b"\x00" * toc_bytes)
            data_offset = f.tell()

            entries = []
            for k in keys:
                pad_to(f, ALIGN64)
                off = f.tell()
                t = sf.get_tensor(k)
                if k.endswith(".weight") and t.ndim == 4:
                    arr = np.ascontiguousarray(t.half().numpy(), dtype=np.float16)
                    dtype = 1
                else:
                    arr = np.ascontiguousarray(t.float().numpy(), dtype=np.float32)
                    dtype = 0
                raw = arr.tobytes()
                f.write(raw)
                sh4 = (list(arr.shape) + [1, 1, 1, 1])[:4]
                entries.append((k, dtype, arr.ndim, sh4, off, len(raw)))

            f.seek(toc_offset)
            for name, dtype, ndim, sh4, off, nbytes in entries:
                nb = name.encode("ascii")[:95]
                f.write(struct.pack("<96sIIIIIIQQ", nb, dtype, ndim, sh4[0], sh4[1], sh4[2], sh4[3], off, nbytes))

            hdr = bytearray(PAGE)
            struct.pack_into("<8sIIIIIfQQ", hdr, 0,
                             b"ASFTFVAE", 1, len(entries), 64, 32, 4, 1e-6, toc_offset, data_offset)
            f.seek(0)
            f.write(hdr)

    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[TAEF2] Wrote {out_path} ({sz_mb:.1f} MiB, {len(entries)} tensors) in {time.time() - t0:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qwen35-gguf", help="Path to Qwen3.5-0.8B-Q8_0.gguf")
    ap.add_argument("--dit-st", help="Path to DreamLite2-mobile transformer safetensors")
    ap.add_argument("--dit-q8", action="store_true", help="Also export W8A16 (Q8_0) DiT as dreamlite2-mobile-q8.asft")
    ap.add_argument("--vae-st", help="Path to DreamLite2-mobile TAEF2 safetensors")
    ap.add_argument("--out-dir", default="models_asft")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.qwen35_gguf:
        convert_qwen35_te(args.qwen35_gguf, os.path.join(args.out_dir, "qwen3.5-0.8b-q8.asft"))
    if args.dit_st:
        if args.dit_q8:
            convert_dl2_dit(args.dit_st, os.path.join(args.out_dir, "dreamlite2-mobile-q8.asft"), quant_q8=True)
        else:
            convert_dl2_dit(args.dit_st, os.path.join(args.out_dir, "dreamlite2-mobile-fp16.asft"), quant_q8=False)
    if args.vae_st:
        convert_taef2(args.vae_st, os.path.join(args.out_dir, "taef2-fp16.asft"))


if __name__ == "__main__":
    main()
