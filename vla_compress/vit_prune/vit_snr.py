"""Per-ViT-layer importance for pruning (SNR + Block-Influence) on the teacher ViT (25 resblocks).
SNR_i(dB) = 10*log10( E||in||^2 / E||out-in||^2 ) : HIGH = layer barely changes signal = redundant = prunable.
BI_i      = 1 - mean cos(in, out)                 : LOW  = redundant.
Outputs ranking + KEEP-sets (protect early/final) for target ViT depths.
"""

from pathlib import Path
import argparse
import glob
import io
import json
import random

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

T = "./work/.hf_cache/hub/models--allenai--MolmoAct2-LIBERO/snapshots/0d24a92bd1faf321ef497c3bbd5681af97c65aa2"
DS = "./work/.hf_cache/hub/datasets--allenai--MolmoAct2-LIBERO-Dataset/snapshots"
DEV = "cuda:0"


def patch():
    import importlib.util

    s = importlib.util.spec_from_file_location("pm", str(Path(__file__).resolve().parents[2] / "benchmark" / "profile_molmoact2.py"))
    pm = importlib.util.module_from_spec(s)
    s.loader.exec_module(pm)
    pm.patch_modeling_for_bf16(T)
    return pm


def tasks():
    tp = glob.glob(f"{DS}/*/meta/tasks.parquet")
    if not tp:
        return {}
    t = pq.read_table(tp[0]).to_pydict()
    if "task_index" in t and "task" in t:
        return {int(i): s for i, s in zip(t["task_index"], t["task"])}
    return {i: s for i, s in enumerate(t.get("task", []))}


def frames(n, seed=0):
    files = sorted(glob.glob(f"{DS}/*/data/*/*.parquet"))
    rng = random.Random(seed)
    rng.shuffle(files)
    tm = tasks()
    out = []
    for fp in files:
        t = pq.read_table(
            fp,
            columns=[
                "observation.images.image",
                "observation.images.wrist_image",
                "observation.state",
                "task_index",
            ],
        ).to_pydict()
        idx = list(range(len(t["task_index"])))
        rng.shuffle(idx)
        for i in idx[:3]:
            try:
                f_img = Image.open(io.BytesIO(t["observation.images.image"][i]["bytes"])).convert("RGB")
                w_img = Image.open(io.BytesIO(t["observation.images.wrist_image"][i]["bytes"])).convert("RGB")
            except Exception:
                continue
            out.append(
                (
                    [f_img, w_img],
                    tm.get(int(t["task_index"][i]), "complete the task"),
                    np.asarray(t["observation.state"][i], dtype=np.float32),
                )
            )
            if len(out) >= n:
                return out
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--targets", default="12,10,8")
    args = ap.parse_args()
    pm = patch()
    proc = AutoProcessor.from_pretrained(T, trust_remote_code=True, extra_special_tokens={})
    m = (
        AutoModelForImageTextToText.from_pretrained(T, trust_remote_code=True, dtype=torch.bfloat16)
        .to(DEV)
        .eval()
    )
    tgt = next(m.parameters()).dtype
    m._move_inputs_to_device = lambda inp, dev: {
        k: (
            v.to(dev).to(tgt)
            if torch.is_tensor(v) and v.is_floating_point()
            else (v.to(dev) if torch.is_tensor(v) else v)
        )
        for k, v in inp.items()
    }

    blocks = m.model.vision_backbone.image_vit.transformer.resblocks
    N = len(blocks)
    cap = {}
    snr_acc = {i: [] for i in range(N)}
    bi_acc = {i: [] for i in range(N)}

    def mk(i):
        def pre(mod, a):
            cap[i] = a[0] if a else None

        def post(mod, a, out):
            hin = cap.get(i)
            hout = out[0] if isinstance(out, (tuple, list)) else out
            if torch.is_tensor(hin) and torch.is_tensor(hout):
                x = hin.float().reshape(-1, hin.shape[-1])
                y = hout.float().reshape(-1, hout.shape[-1])
                d = y - x
                sig = (x.pow(2).sum(-1)).mean().item()
                noise = (d.pow(2).sum(-1)).mean().item()
                snr_acc[i].append(10.0 * np.log10(sig / max(noise, 1e-9)))
                bi_acc[i].append(1.0 - torch.nn.functional.cosine_similarity(x, y, dim=-1).mean().item())

        return pre, post

    hs = []
    for i in range(N):
        pre, post = mk(i)
        hs.append(blocks[i].register_forward_pre_hook(pre))
        hs.append(blocks[i].register_forward_hook(post))

    data = frames(args.n)
    print(f"[vit-snr] {len(data)} LIBERO frames, {N} ViT layers")
    for imgs, task, state in data:
        g = torch.Generator(device=DEV).manual_seed(0)
        with torch.inference_mode():
            m.predict_action(
                processor=proc,
                images=imgs,
                task=task,
                state=state,
                norm_tag="libero",
                inference_action_mode="continuous",
                enable_depth_reasoning=False,
                num_steps=1,
                normalize_language=True,
                enable_cuda_graph=False,
                generator=g,
            )
    for h in hs:
        h.remove()
    snr = np.array([np.mean(snr_acc[i]) for i in range(N)])
    bi = np.array([np.mean(bi_acc[i]) for i in range(N)])
    print("\n=== per-ViT-layer (SNR high=redundant=prunable; BI low=redundant) ===")
    order = np.argsort(-snr)  # descending SNR: most redundant first
    for i in range(N):
        tag = "  <- redundant (high SNR)" if i in order[:10] else ""
        print(f"  L{i:2d}: SNR {snr[i]:6.2f} dB   BI {bi[i]:.4f}{tag}")

    def keep_set(target, pe=1, pf=1):
        protected = set(range(pe)) | set(range(N - pf, N))
        # drop the highest-SNR (most redundant) non-protected layers
        cand = [i for i in np.argsort(-snr) if i not in protected]
        drop = set(cand[: N - target])
        return sorted(i for i in range(N) if i not in drop)

    res = {"snr": snr.tolist(), "bi": bi.tolist()}
    for tstr in args.targets.split(","):
        tt = int(tstr)
        ks = keep_set(tt)
        res[f"keep{tt}"] = ks
        strided = [round(i * (N - 1) / (tt - 1)) for i in range(tt)]
        print(f"\n=== KEEP {tt} (SNR-based, protect end1): {ks}")
        print(f"    strided baseline was:            {strided}")
    json.dump(res, open("./work/vit_snr_result.json", "w"))
    print("\n[saved] ./work/vit_snr_result.json")


if __name__ == "__main__":
    main()
