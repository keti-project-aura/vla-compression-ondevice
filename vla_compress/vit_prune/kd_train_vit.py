"""Standalone ViT-feature KD: distill teacher (25L ViT) -> student (12L ViT).

Runs entirely in the inference venv (HF trust_remote_code models, validated).
Only the vision_backbone is involved: KD target = connector output embed [N,2560]
(depends on images only). Teacher frozen (bf16, no_grad); student vision_backbone
trainable (fp32). Data = LIBERO parquet (images embedded as bytes), no lerobot/video.
"""

import argparse
import glob
import io
import json
import random
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

TEACHER = "./work/.hf_cache/hub/models--allenai--MolmoAct2-LIBERO/snapshots/0d24a92bd1faf321ef497c3bbd5681af97c65aa2"
DATA_GLOB = "./work/.hf_cache/hub/datasets--allenai--MolmoAct2-LIBERO-Dataset/snapshots/*/data/*/*.parquet"
DEV = "cuda:0"
DEPTH, TAPS, TEACHER_VIT_RUN = (
    12,
    (-1, -4),
    25,
)  # taps abs [11,8] align warm-start to teacher [24,~17] (teacher taps 24,18)
PROC_TEXT = "What action should the robot take to accomplish the task? <image> <image>"


def patch_bf16():
    import importlib.util

    spec = importlib.util.spec_from_file_location("pm", str(Path(__file__).resolve().parents[2] / "benchmark" / "profile_molmoact2.py"))
    pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pm)
    pm.patch_modeling_for_bf16(TEACHER)


KEEP = None  # optional explicit ViT keep-set (e.g. SNR-based); overrides strided
FFN_DIM = None  # optional ViT FFN intermediate_size override (width pruning)


def build_student_vit12():
    """Warm-started 12L-ViT student. Returns model with vision_backbone in fp32 (trainable),
    rest bf16 frozen (rest is never run for ViT KD anyway)."""
    cfg = AutoConfig.from_pretrained(TEACHER, trust_remote_code=True)
    cfg.vit_config.num_hidden_layers = DEPTH
    if FFN_DIM:
        cfg.vit_config.intermediate_size = FFN_DIM
    cfg.adapter_config.vit_layers = list(TAPS)
    student = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True, dtype=torch.float32)
    from safetensors.torch import load_file

    idx = json.load(open(Path(TEACHER) / "model.safetensors.index.json"))
    tsd = {}
    for s in sorted(set(idx["weight_map"].values())):
        tsd.update(load_file(Path(TEACHER) / s))
    src = KEEP if KEEP is not None else [round(i * (TEACHER_VIT_RUN - 1) / (DEPTH - 1)) for i in range(DEPTH)]
    print(
        f"[student] resblock map ({'SNR keep-set' if KEEP is not None else 'strided'}):",
        list(enumerate(src)),
        flush=True,
    )
    rb = re.compile(r"(model\.vision_backbone\.image_vit\.transformer\.resblocks\.)(\d+)(\..*)")
    new = {}
    copied = skipped = 0
    for k, v in student.state_dict().items():
        m = rb.match(k)
        srck = f"{m.group(1)}{src[int(m.group(2))]}{m.group(3)}" if m else k
        if srck in tsd and tsd[srck].shape == v.shape:
            new[k] = tsd[srck].clone()
            copied += 1
        else:
            skipped += 1
    miss, unexp = student.load_state_dict(new, strict=False)
    print(
        f"[student] warm-start copied={copied} skipped={skipped} missing={len(miss)} unexpected={len(unexp)}",
        flush=True,
    )
    del tsd
    return student


def load_models():
    patch_bf16()
    proc = AutoProcessor.from_pretrained(TEACHER, trust_remote_code=True, extra_special_tokens={})
    teacher = (
        AutoModelForImageTextToText.from_pretrained(TEACHER, trust_remote_code=True, dtype=torch.bfloat16)
        .to(DEV)
        .eval()
    )
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = build_student_vit12()
    # keep whole student bf16 except vision_backbone -> fp32 trainable
    student = student.to(torch.bfloat16)
    student.model.vision_backbone.to(torch.float32)
    student = student.to(DEV).eval()
    for p in student.parameters():
        p.requires_grad_(False)
    for p in student.model.vision_backbone.parameters():
        p.requires_grad_(True)
    n_train = sum(p.numel() for p in student.model.vision_backbone.parameters() if p.requires_grad)
    print(
        f"[models] teacher+student on {DEV}; trainable (student ViT+connector) = {n_train / 1e6:.1f}M",
        flush=True,
    )
    return proc, teacher, student


def vis_embed(model, pv, ppi, vb_dtype):
    """pv:(B,2,729,588) ppi:(B,392,4) -> embed [N,2560] from vision_backbone."""
    vb = model.model.vision_backbone
    return vb(pv.to(vb_dtype), ppi)


def data_iter(proc, batch_size, max_files=None, seed=0):
    files = sorted(glob.glob(DATA_GLOB))
    if max_files:
        files = files[:max_files]
    assert files, f"no parquet at {DATA_GLOB}"
    rng = random.Random(seed)
    while True:
        rng.shuffle(files)
        for fp in files:
            tbl = pq.read_table(fp, columns=["observation.images.image", "observation.images.wrist_image"])
            front = tbl.column("observation.images.image").to_pylist()
            wrist = tbl.column("observation.images.wrist_image").to_pylist()
            order = list(range(len(front)))
            rng.shuffle(order)
            buf_pv, buf_ppi = [], []
            for i in order:
                try:
                    f_img = Image.open(io.BytesIO(front[i]["bytes"])).convert("RGB")
                    w_img = Image.open(io.BytesIO(wrist[i]["bytes"])).convert("RGB")
                except Exception:
                    continue
                out = proc(text=PROC_TEXT, images=[f_img, w_img], return_tensors="pt")
                pv = out["pixel_values"]  # (2,729,588)
                ppi = out["image_token_pooling"]  # (392,4)
                buf_pv.append(pv)
                buf_ppi.append(ppi)
                if len(buf_pv) == batch_size:
                    yield torch.stack(buf_pv), torch.stack(buf_ppi)
                    buf_pv, buf_ppi = [], []


def kd_loss(s, t):
    t = t.float().detach()
    s = s.float()
    # relative MSE: embeds are "massive activations" (~1e2-1e3), raw MSE ~1e5 would swamp cosine
    rel_mse = F.mse_loss(s, t) / (t.pow(2).mean() + 1e-6)
    cos = 1.0 - F.cosine_similarity(s, t, dim=-1).mean()
    return rel_mse + cos, rel_mse.item(), cos.item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max_files", type=int, default=None, help="limit parquet files (smoke)")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_every", type=int, default=500)
    ap.add_argument("--depth", type=int, default=12, help="student ViT depth")
    ap.add_argument("--keep_json", default=None, help="vit_snr_result.json -> keep<depth> (SNR keep-set)")
    ap.add_argument(
        "--init_vb",
        default=None,
        help="vision_backbone.pt to init student vb (e.g. merge-init) instead of drop warm-start",
    )
    ap.add_argument(
        "--ffn_dim", type=int, default=None, help="ViT FFN intermediate_size override (width pruning)"
    )
    ap.add_argument("--save", default=None)
    args = ap.parse_args()
    global DEPTH, KEEP, FFN_DIM
    DEPTH = args.depth
    FFN_DIM = args.ffn_dim
    if args.keep_json:
        KEEP = json.load(open(args.keep_json))[f"keep{DEPTH}"]
        assert len(KEEP) == DEPTH, f"keep {len(KEEP)} != {DEPTH}"
    if args.save is None:
        args.save = f"./work/student_vit{DEPTH}_kd"

    proc, teacher, student = load_models()
    if args.init_vb:
        vb_sd = torch.load(args.init_vb, map_location="cpu")
        vbm = student.model.vision_backbone.state_dict()
        vb_f = {k: v for k, v in vb_sd.items() if k in vbm and v.shape == vbm[k].shape}
        student.model.vision_backbone.load_state_dict(vb_f, strict=False)
        student.model.vision_backbone.to(torch.float32).to(DEV)
        print(f"[init] vision_backbone re-initialized from {args.init_vb} ({len(vb_f)} tensors)", flush=True)
    vb_t_dtype = next(teacher.model.vision_backbone.parameters()).dtype
    opt = torch.optim.AdamW(
        [p for p in student.model.vision_backbone.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.0,
    )

    it = data_iter(proc, args.batch_size, max_files=args.max_files)
    # baseline (untrained) cos on first batch
    pv, ppi = next(it)
    pv = pv.to(DEV)
    ppi = ppi.to(DEV)
    with torch.inference_mode():
        t0 = vis_embed(teacher, pv, ppi, vb_t_dtype)
    student.model.vision_backbone.train()
    t_start = time.perf_counter()
    params = [p for p in student.model.vision_backbone.parameters() if p.requires_grad]
    import math

    def lr_at(step):
        if step <= args.warmup:
            return args.lr * step / max(1, args.warmup)
        prog = (step - args.warmup) / max(1, args.steps - args.warmup)  # 0->1
        return args.lr * (
            0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
        )  # cosine decay to 0.1*lr

    best_cos = 0.0
    for step in range(1, args.steps + 1):
        lr = lr_at(step)
        for g in opt.param_groups:
            g["lr"] = lr
        pv, ppi = next(it)
        pv = pv.to(DEV)
        ppi = ppi.to(DEV)
        with torch.no_grad():
            t_emb = vis_embed(teacher, pv, ppi, vb_t_dtype)
        s_emb = vis_embed(student, pv, ppi, torch.float32)
        loss, mse, cosd = kd_loss(s_emb, t_emb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(params, args.clip)
        opt.step()
        cur_cos = 1 - cosd
        if step % args.log_every == 0 or step == 1:
            dt = (time.perf_counter() - t_start) / step
            print(
                f"step {step:4d}  loss {loss.item():.5f}  relmse {mse:.4f}  cos {cur_cos:.5f}  gnorm {gnorm:.2f}  lr {lr:.1e}  {dt * 1000:.0f}ms/step",
                flush=True,
            )
        if step % args.save_every == 0 or step == args.steps:
            _save(student, args.save, "vision_backbone.pt")
        if cur_cos > best_cos and step > args.warmup:
            best_cos = cur_cos
            _save(student, args.save, "vision_backbone_best.pt")
    print(f"[done] best train-batch cos {best_cos:.5f}", flush=True)


def _save(student, out, name):
    Path(out).mkdir(parents=True, exist_ok=True)
    vb_sd = {k: v.detach().cpu() for k, v in student.model.vision_backbone.state_dict().items()}
    torch.save(vb_sd, Path(out) / name)


if __name__ == "__main__":
    main()
