"""Package a deployable config as a STANDALONE HF-format model for upload:
arch skeleton from the validated build script (config + modeling files + tokenizer/aux),
weights = the FT'd lerobot checkpoint (strip leading 'model.' prefix). Self-contained:
loadable via AutoModelForImageTextToText.from_pretrained(dir, trust_remote_code=True)
and usable as lerobot --policy.checkpoint_path.
"""

import argparse
import subprocess
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["A", "B"], required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.config == "A":
        build = [
            "python",
            str(Path(__file__).resolve().parent / "build_vit_snr.py"),
            "--vit_depth",
            "10",
            "--vb",
            "./work/student_snr10_kd/vision_backbone.pt",
        ]
        ft = "./work/ft_snr10kd/checkpoints/006000/pretrained_model/model.safetensors"
    else:
        build = [
            "python",
            str(Path(__file__).resolve().parent / "build_vit_width.py"),
            "--vit_depth",
            "8",
            "--ffn_dim",
            "2560",
            "--vb",
            "./work/student_width8_kd/vision_backbone.pt",
        ]
        ft = "./work/ft_width8kd/checkpoints/006000/pretrained_model/model.safetensors"

    out = Path(args.out)
    print(f"[release] building arch skeleton -> {out}")
    r = subprocess.run(build + ["--out", str(out)], capture_output=True, text=True)
    print(r.stdout[-500:])
    assert r.returncode == 0, r.stderr[-800:]

    print(f"[release] injecting FT'd weights from {ft}")
    model = AutoModelForImageTextToText.from_pretrained(out, trust_remote_code=True, dtype=torch.bfloat16)
    raw = load_file(ft)
    sd = {(k[len("model.") :] if k.startswith("model.") else k): v for k, v in raw.items()}
    del raw
    miss, unexp = model.load_state_dict(sd, strict=False)
    # missing must be none; unexpected none — verify hard
    print(f"[release] load: missing={len(miss)} unexpected={len(unexp)}")
    assert len(miss) == 0 and len(unexp) == 0, (miss[:5], unexp[:5])
    model.save_pretrained(out, safe_serialization=True)
    print(f"[release] saved FT weights into {out}")

    # sanity forward
    import importlib.util

    spec = importlib.util.spec_from_file_location("pm", str(Path(__file__).resolve().parents[2] / "benchmark" / "profile_molmoact2.py"))
    pm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pm)
    from transformers import AutoProcessor

    pm.patch_modeling_for_bf16(str(out))
    proc = AutoProcessor.from_pretrained(out, trust_remote_code=True, extra_special_tokens={})
    m = (
        AutoModelForImageTextToText.from_pretrained(out, trust_remote_code=True, dtype=torch.bfloat16)
        .to("cuda:0")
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
    imgs, task, state = pm.make_inputs()
    g = torch.Generator(device="cuda").manual_seed(0)
    with torch.inference_mode():
        o = m.predict_action(
            processor=proc,
            images=imgs,
            task=task,
            state=state,
            norm_tag="libero",
            inference_action_mode="continuous",
            enable_depth_reasoning=False,
            num_steps=10,
            normalize_language=True,
            enable_cuda_graph=False,
            generator=g,
        )
    a = o.actions
    import numpy as np

    print(f"[release] SANITY OK — actions {tuple(a.shape) if torch.is_tensor(a) else np.asarray(a).shape}")
    print(f"[release] params = {sum(p.numel() for p in m.parameters()) / 1e9:.3f}B")


if __name__ == "__main__":
    main()
