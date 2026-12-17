"""WIDTH pruning of the ViT FFN (new axis, composes with depth prune):
keep10 depth prune + per-layer FFN channel pruning 4304 -> ffn_dim.
Channel importance = activation-aware (AWQ-style): E[|GELU(w1 x)_c|] * ||w2[:,c]||_2
measured on LIBERO frames through the TEACHER. FFN is ~65% of block FLOPs, so a 40% cut
=> ~26% per-block compute reduction on top of depth pruning.
"""

import argparse
import importlib.util
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

spec = importlib.util.spec_from_file_location("kdt", str(Path(__file__).resolve().parent / "kd_train_vit.py"))
if spec is None or spec.loader is None:
    raise ImportError("Could not load kd_train_vit.py")
kdt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kdt)

TEACHER = kdt.TEACHER
VIT_TAPS = (-1, -4)
DEV = "cuda:0"
AUX = [
    "norm_stats.json",
    "processor_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "modeling_molmoact2.py",
    "configuration_molmoact2.py",
    "processing_molmoact2.py",
    "image_processing_molmoact2.py",
    "video_processing_molmoact2.py",
    "inference.py",
]


def channel_importance(keep, n_batches=3):
    """E[|act_c|] per FFN channel for each kept teacher layer, activation-aware weighted."""
    kdt.patch_bf16()
    proc = AutoProcessor.from_pretrained(TEACHER, trust_remote_code=True, extra_special_tokens={})
    m = (
        AutoModelForImageTextToText.from_pretrained(TEACHER, trust_remote_code=True, dtype=torch.bfloat16)
        .to(DEV)
        .eval()
    )
    vb = m.model.vision_backbone
    blocks = vb.image_vit.transformer.resblocks
    act = torch.nn.functional.gelu  # tanh approx close enough for ranking
    acc = dict.fromkeys(keep)
    cnt = dict.fromkeys(keep, 0)
    hooks = []

    def mk(l):
        def h(mod, a, out):
            v = act(out.float(), approximate="tanh").abs().mean(dim=(0, 1))  # [4304]
            acc[l] = v if acc[l] is None else acc[l] + v
            cnt[l] += 1

        return h

    for l in keep:
        hooks.append(blocks[l].feed_forward.w1.register_forward_hook(mk(l)))
    it = kdt.data_iter(proc, 16, max_files=20)
    dt = next(vb.parameters()).dtype
    with torch.inference_mode():
        for _ in range(n_batches):
            pv, ppi = next(it)
            vb(pv.to(DEV).to(dt), ppi.to(DEV))
    for h in hooks:
        h.remove()
    imp = {}
    for l in keep:
        w2 = blocks[l].feed_forward.w2.weight.float()  # [1152, 4304]
        imp[l] = (acc[l] / cnt[l]) * w2.norm(dim=0)  # activation * output-weight norm
    del m
    torch.cuda.empty_cache()
    return {l: v.cpu() for l, v in imp.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vit_depth", type=int, default=10)
    ap.add_argument("--ffn_dim", type=int, default=2560)
    ap.add_argument("--keep_json", default="./work/vit_snr_result.json")
    ap.add_argument("--vb", default=None, help="KD'd vision_backbone.pt to overlay")
    ap.add_argument("--save_vb", default=None, help="export width-pruned init vb and exit")
    ap.add_argument("--chan_json", default="./work/vit_width_channels.json")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    D, K = args.vit_depth, args.ffn_dim
    keep = json.load(open(args.keep_json))[f"keep{D}"]
    assert len(keep) == D

    # channel selection (cache to json so KD/assemble reuse identical channels)
    if Path(args.chan_json).exists():
        chan = {int(k): v for k, v in json.load(open(args.chan_json)).items()}
        print(f"[width] loaded cached channels ({args.chan_json})")
    else:
        imp = channel_importance(keep)
        chan = {l: sorted(torch.topk(imp[l], K).indices.tolist()) for l in keep}
        json.dump(chan, open(args.chan_json, "w"))
        print(f"[width] selected top-{K}/4304 channels per layer -> {args.chan_json}")

    cfg = AutoConfig.from_pretrained(TEACHER, trust_remote_code=True)
    cfg.vit_config.num_hidden_layers = D
    cfg.vit_config.intermediate_size = K
    cfg.adapter_config.vit_layers = list(VIT_TAPS)
    student = AutoModelForImageTextToText.from_config(cfg, trust_remote_code=True, dtype=torch.float32)

    tsd = {}
    for s in sorted(
        set(json.load(open(Path(TEACHER) / "model.safetensors.index.json"))["weight_map"].values())
    ):
        tsd.update(load_file(Path(TEACHER) / s))

    rb = re.compile(r"(.*image_vit\.transformer\.resblocks\.)(\d+)(\..*)")
    ssd = student.state_dict()
    new = {}
    copied = sliced = skip = 0
    for k, v in ssd.items():
        m = rb.match(k)
        if m:
            src_l = keep[int(m.group(2))]
            srck = f"{m.group(1)}{src_l}{m.group(3)}"
            w = tsd[srck]
            idx = torch.tensor(chan[src_l])
            if "feed_forward.w1.weight" in k:
                w = w[idx, :]
                sliced += 1
            elif "feed_forward.w1.bias" in k:
                w = w[idx]
                sliced += 1
            elif "feed_forward.w2.weight" in k:
                w = w[:, idx]
                sliced += 1
            if w.shape == v.shape:
                new[k] = w.clone()
                copied += 1
            else:
                skip += 1
                print("  SHAPE MISMATCH", k, tuple(w.shape), "->", tuple(v.shape))
        elif k in tsd and tsd[k].shape == v.shape:
            new[k] = tsd[k].clone()
            copied += 1
        else:
            skip += 1
    miss, unexp = student.load_state_dict(new, strict=False)
    print(
        f"[width build] D={D} ffn={K}: copied={copied} sliced={sliced} skipped={skip} missing={len(miss)} unexpected={len(unexp)}"
    )
    del tsd
    vit_params = sum(p.numel() for p in student.model.vision_backbone.parameters())
    print(f"[width build] vision_backbone params = {vit_params / 1e6:.1f}M")

    if args.save_vb:
        torch.save(
            {k: v.detach().cpu() for k, v in student.model.vision_backbone.state_dict().items()}, args.save_vb
        )
        print(f"[done] width-init vb -> {args.save_vb}")
        return
    if args.vb:
        vb = torch.load(args.vb, map_location="cpu")
        vbm = student.model.vision_backbone.state_dict()
        vb_f = {k: v for k, v in vb.items() if k in vbm and v.shape == vbm[k].shape}
        student.model.vision_backbone.load_state_dict(vb_f, strict=False)
        print(f"[width build] overlaid KD'd vb ({len(vb_f)} tensors)")

    student = student.to(torch.bfloat16)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    student.save_pretrained(args.out, safe_serialization=True)
    try:
        AutoProcessor.from_pretrained(
            TEACHER, trust_remote_code=True, extra_special_tokens={}
        ).save_pretrained(args.out)
    except Exception as e:
        print("[warn] processor:", e)
    for fn in AUX:
        s, d = Path(TEACHER) / fn, Path(args.out) / fn
        if s.exists() and not d.exists():
            shutil.copy2(s, d)
    if (Path(TEACHER) / "assets").is_dir() and not (Path(args.out) / "assets").exists():
        shutil.copytree(Path(TEACHER) / "assets", Path(args.out) / "assets")
    print(f"[done] width student -> {args.out}")


if __name__ == "__main__":
    main()
