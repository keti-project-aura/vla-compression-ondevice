"""Prune ONLY the ViT via an explicit keep-set (SNR-based), keep full LLM + action expert.
(VTP already handles LLM/AE latency; ViT is the remaining bottleneck it can't touch.)
Warm-start: ViT resblocks[j] <- teacher resblocks[keep[j]]; everything else (ViT non-block,
connector, 36L LLM, action expert, embeddings) verbatim from teacher. Then LIBERO FT.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

TEACHER = "./work/.hf_cache/hub/models--allenai--MolmoAct2-LIBERO/snapshots/0d24a92bd1faf321ef497c3bbd5681af97c65aa2"
VIT_TAPS = (-1, -4)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vit_depth", type=int, required=True)
    ap.add_argument("--keep_json", default="./work/vit_snr_result.json")
    ap.add_argument("--vb", default=None, help="KD'd vision_backbone.pt to overlay after warm-start")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    D = args.vit_depth
    keep = json.load(open(args.keep_json))[f"keep{D}"]
    assert len(keep) == D, f"keep {len(keep)} != {D}"
    print(f"[vit-snr build] keep {D} ViT layers <- teacher {keep}")

    cfg = AutoConfig.from_pretrained(TEACHER, trust_remote_code=True)
    cfg.vit_config.num_hidden_layers = D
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
    copied = skip = 0
    mism = []
    for k, v in ssd.items():
        m = rb.match(k)
        srck = f"{m.group(1)}{keep[int(m.group(2))]}{m.group(3)}" if m else k
        if srck in tsd and tsd[srck].shape == v.shape:
            new[k] = tsd[srck].clone()
            copied += 1
        else:
            mism.append((k, srck))
            skip += 1
    miss, unexp = student.load_state_dict(new, strict=False)
    print(f"[vit-snr build] copied={copied} skipped={skip} missing={len(miss)} unexpected={len(unexp)}")
    for x, y in mism[:15]:
        print("   MISMATCH", x, "<-", y)
    del tsd
    if args.vb:
        vb = torch.load(args.vb, map_location="cpu")
        vm, vu = student.model.vision_backbone.load_state_dict(vb, strict=False)
        print(
            f"[vit-snr build] overlaid KD'd vision_backbone from {args.vb}: missing={len(vm)} unexpected={len(vu)}"
        )
    print(f"[vit-snr build] total params = {sum(p.numel() for p in student.parameters()) / 1e9:.3f}B")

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
    print(f"[done] SNR-ViT student -> {args.out}")


if __name__ == "__main__":
    main()
