#!/usr/bin/env python
"""MolmoAct2-LIBERO per-stage latency profiler.

Stage 0 of this file (run with --introspect) just loads the model, prints the
module tree + per-submodule param counts, and the image-processor behavior, so
we can wire up correct per-stage hooks. Profiling logic added after that.

Applies the same upstream bf16 workarounds the release server uses.
"""

import argparse
import os
import time

import numpy as np
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

REPO = "allenai/MolmoAct2-LIBERO"
NORM_TAG = "libero"


def patch_modeling_for_bf16(local_dir: str) -> None:
    patches = [
        (
            "device=device,\n            dtype=torch.float32,\n            generator=generator,",
            "device=device,\n            dtype=source_tensor.dtype,  # patched_bf16_dtype\n            generator=generator,",
            "patched_bf16_dtype",
        ),
        (
            "return value.detach().cpu().numpy().astype(np.float32, copy=False)",
            "return value.detach().cpu().float().numpy().astype(np.float32, copy=False)  # patched_bf16_to_array",
            "patched_bf16_to_array",
        ),
    ]
    candidates = [os.path.join(local_dir, "modeling_molmoact2.py")]
    modules_root = os.path.expanduser("~/.cache/huggingface/modules/transformers_modules")
    hf_home_modules = os.path.join(os.environ.get("HF_HOME", ""), "modules", "transformers_modules")
    for root in (modules_root, hf_home_modules):
        if os.path.isdir(root):
            for sub in os.listdir(root):
                p = os.path.join(root, sub, "modeling_molmoact2.py")
                if os.path.isfile(p):
                    candidates.append(p)
    for path in candidates:
        try:
            src = open(path, encoding="utf-8").read()
        except OSError:
            continue
        new = src
        for needle, repl, marker in patches:
            if marker in new or needle not in new:
                continue
            new = new.replace(needle, repl, 1)
        if new != src:
            open(path, "w", encoding="utf-8").write(new)
            print(f"[patch] applied bf16 patches in {path}")


def load(dtype=torch.bfloat16, device="cuda:0"):
    local_dir = snapshot_download(REPO)
    print(f"[load] snapshot: {local_dir}")
    patch_modeling_for_bf16(local_dir)
    proc = AutoProcessor.from_pretrained(local_dir, trust_remote_code=True, extra_special_tokens={})
    model = (
        AutoModelForImageTextToText.from_pretrained(local_dir, trust_remote_code=True, torch_dtype=dtype)
        .to(device)
        .eval()
    )
    target = next(model.parameters()).dtype

    def move_and_cast(inputs, dev, _t=target):
        out = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                v = v.to(dev)
                if v.is_floating_point() and v.dtype != _t:
                    v = v.to(_t)
            out[k] = v
        return out

    model._move_inputs_to_device = move_and_cast
    return local_dir, proc, model


def introspect(model):
    print("\n==== named_children of model ====")
    for n, c in model.named_children():
        np_ = sum(p.numel() for p in c.parameters())
        print(f"  model.{n:30s} {type(c).__name__:40s} {np_ / 1e6:9.2f}M")
    inner = getattr(model, "model", None)
    if inner is not None:
        print("\n==== named_children of model.model ====")
        for n, c in inner.named_children():
            np_ = sum(p.numel() for p in c.parameters())
            print(f"  model.model.{n:26s} {type(c).__name__:40s} {np_ / 1e6:9.2f}M")
    print("\n==== candidate stage modules (name : params) ====")
    for name, mod in model.named_modules():
        base = name.split(".")[-1]
        if base in {
            "vision_backbone",
            "transformer",
            "action_expert",
            "vit",
            "connector",
            "adapter",
            "vision_adapter",
            "image_vit",
            "mm_adapter",
        }:
            np_ = sum(p.numel() for p in mod.parameters())
            print(f"  {name:45s} {type(mod).__name__:35s} {np_ / 1e6:9.2f}M")


STAGE_PATHS = {
    "ViT+connector": "model.vision_backbone",
    "LLM": "model.transformer",
    "ActionExpert": "model.action_expert",
}


def _get_mod(model, dotted):
    m = model
    for p in dotted.split("."):
        m = getattr(m, p)
    return m


class StageTimer:
    """Accumulate GPU time per stage module across all its forward calls."""

    def __init__(self, model):
        self.events = {k: [] for k in STAGE_PATHS}
        self.calls = dict.fromkeys(STAGE_PATHS, 0)
        self.handles = []
        for name, path in STAGE_PATHS.items():
            mod = _get_mod(model, path)
            mod._stage_name = name
            self.handles.append(mod.register_forward_pre_hook(self._pre))
            self.handles.append(mod.register_forward_hook(self._post))

    def _pre(self, mod, inp):
        s = torch.cuda.Event(enable_timing=True)
        s.record()
        mod._stage_start = s

    def _post(self, mod, inp, out):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.events[mod._stage_name].append((mod._stage_start, e))
        self.calls[mod._stage_name] += 1

    def reset(self):
        for k in self.events:
            self.events[k] = []
            self.calls[k] = 0

    def summary_ms(self):
        torch.cuda.synchronize()
        res = {}
        for k, pairs in self.events.items():
            tot = sum(s.elapsed_time(e) for s, e in pairs)
            res[k] = (tot, self.calls[k])
        return res

    def remove(self):
        for h in self.handles:
            h.remove()


def make_inputs(img_size=256):
    img = np.zeros((img_size, img_size, 3), dtype=np.uint8)
    a = Image.fromarray(img, "RGB")
    w = Image.fromarray(img, "RGB")
    state = np.zeros(8, dtype=np.float32)
    task = "pick up the black bowl between the plate and the ramekin and place it on the plate"
    return [a, w], task, state


@torch.inference_mode()
def call(model, proc, images, task, state, num_steps, cuda_graph):
    return model.predict_action(
        processor=proc,
        images=images,
        task=task,
        state=state,
        norm_tag=NORM_TAG,
        inference_action_mode="continuous",
        enable_depth_reasoning=False,
        num_steps=num_steps,
        normalize_language=True,
        enable_cuda_graph=cuda_graph,
    )


def timed_total(model, proc, inp, num_steps, cuda_graph, iters=20, warmup=3):
    images, task, state = inp
    for _ in range(warmup):
        call(model, proc, images, task, state, num_steps, cuda_graph)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        call(model, proc, images, task, state, num_steps, cuda_graph)
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return float(ts.mean()), float(ts.std()), float(np.median(ts))


def _linfit(xs, ys):
    xs = np.array(xs, float)
    ys = np.array(ys, float)
    b = ((xs - xs.mean()) * (ys - ys.mean())).sum() / ((xs - xs.mean()) ** 2).sum()
    a = ys.mean() - b * xs.mean()
    return a, b  # intercept(fixed), slope(per-step)


def profile(model, proc, dtype_name):
    inp = make_inputs()
    images, task, state = inp
    print(f"\n################ PROFILE (dtype={dtype_name}) ################")

    for graph in [True, False]:
        tag = "CUDA-graph ON (deployment-ish)" if graph else "eager (HTP/per-op-ish)"
        print(f"\n[A] End-to-end latency, {tag}, num_steps sweep (iters=30):")
        print(f"    {'num_steps':>10} {'median_ms':>10} {'mean_ms':>10} {'std':>8}")
        steps = [1, 2, 4, 6, 8, 10]
        meds = []
        for ns in steps:
            m, s, med = timed_total(model, proc, inp, ns, cuda_graph=graph, iters=30, warmup=5)
            meds.append(med)
            print(f"    {ns:>10} {med:>10.2f} {m:>10.2f} {s:>8.2f}")
        fixed, per_step = _linfit(steps, meds)
        print(
            f"    -> regression: fixed(ViT+LLM prefill+processor) ~{fixed:.2f} ms ; per-flow-step ~{per_step:.2f} ms"
        )
        print(
            f"       at num_steps=10: flow~{per_step * 10:.1f} ms ({100 * per_step * 10 / (fixed + per_step * 10):.0f}%), fixed~{fixed:.1f} ms ({100 * fixed / (fixed + per_step * 10):.0f}%)"
        )

    # --- B) per-stage split via hooks (ViT & LLM prefill), eager ---
    print("\n[B] Per-stage GPU time via hooks (eager, num_steps=10, 15 iters):")
    st = StageTimer(model)
    for _ in range(5):
        call(model, proc, images, task, state, 10, False)
    st.reset()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    N = 15
    for _ in range(N):
        call(model, proc, images, task, state, 10, False)
    torch.cuda.synchronize()
    wall = (time.perf_counter() - t0) * 1000 / N
    summ = st.summary_ms()
    st.remove()
    print(f"    eager wall/iter: {wall:.2f} ms")
    for k, (ms, calls) in summ.items():
        print(
            f"      {k:16s} {ms / N:9.2f} ms/iter  ({calls / N:.1f} calls/iter)  {100 * ms / N / wall:5.1f}% of wall"
        )
    vit = summ["ViT+connector"][0] / N
    llm = summ["LLM"][0] / N
    print(
        f"      -> ViT {vit:.1f}ms + LLM-prefill {llm:.1f}ms = {vit + llm:.1f}ms; remainder ~{wall - vit - llm:.1f}ms = action-expert flow loop + processor"
    )

    # --- C) processor (CPU preprocess) overhead, isolated ---
    print("\n[C] Processor preprocess overhead (CPU, isolated):")
    try:
        # mimic predict_action preprocessing: call processor on images+task
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            _ = proc.process(images=images, text=task) if hasattr(proc, "process") else None
            ts.append((time.perf_counter() - t0) * 1000)
        if any(t > 0 for t in ts):
            print(f"      processor.process: median {np.median(ts):.2f} ms")
        else:
            print("      (processor.process not available; processor cost folded into 'fixed')")
    except Exception as e:
        print(f"      processor timing skipped: {type(e).__name__}: {e}")
    print(f"    [mem] peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


def flow_step_sensitivity(model, proc, dtype_name):
    """No-train probe: how few Euler steps keep the action close to the converged
    trajectory? Same initial flow noise (fixed generator) so only step count varies.
    Sizes lever #2 (action flow-step reduction) and may be a free win."""
    inp = make_inputs()
    images, task, state = inp
    print(f"\n################ FLOW-STEP SENSITIVITY (dtype={dtype_name}) ################")

    def act(ns, seed=1234):
        g = torch.Generator(device="cuda").manual_seed(seed)
        with torch.inference_mode():
            out = model.predict_action(
                processor=proc,
                images=images,
                task=task,
                state=state,
                norm_tag=NORM_TAG,
                inference_action_mode="continuous",
                enable_depth_reasoning=False,
                num_steps=ns,
                normalize_language=True,
                enable_cuda_graph=False,
                generator=g,
            )
        a = out.actions
        a = a.detach().to(torch.float32).cpu().numpy() if torch.is_tensor(a) else np.asarray(a, np.float32)
        return a.reshape(-1)

    ref = act(50)  # high-step converged reference

    def cos(x, y):
        return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-9))

    print("    reference = num_steps=50 (converged). cosine of action vs reference:")
    print(f"    {'num_steps':>10} {'cosine':>12} {'max|Δ|':>10}")
    for ns in [1, 2, 3, 4, 6, 8, 10]:
        a = act(ns)
        print(f"    {ns:>10} {cos(a, ref):>12.6f} {np.abs(a - ref).max():>10.4f}")
    print("    (gate used on-device: action cosine >= 0.999)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--introspect", action="store_true")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--flowsens", action="store_true")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = ap.parse_args()
    dt = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    t0 = time.perf_counter()
    local_dir, proc, model = load(dtype=dt)
    print(f"[load] done in {time.perf_counter() - t0:.1f}s, dtype={next(model.parameters()).dtype}")
    print(f"[mem] allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB")
    if args.introspect:
        introspect(model)
    if args.profile:
        profile(model, proc, args.dtype)
    if args.flowsens:
        flow_step_sensitivity(model, proc, args.dtype)
