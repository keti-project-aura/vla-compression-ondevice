"""Module-wise latency benchmark for MolmoAct2: Vision Encoder / LLM / Action Head.

Decomposes one full decision (`select_action` = VLM prefill + continuous action
decode) into per-module GPU time using CUDA events:

- Vision Encoder: forward hooks on `backbone.vision_backbone`.
- LLM:            forward hooks on `backbone.transformer` (prefill pass).
- Action Head:    timing wrappers around `ActionExpert.prepare_context` and
                  `ActionExpert.forward_with_context` (one call per Euler step,
                  batched over KeyStone candidates when K > 1).

Runs eager-mode inference (CUDA graph disabled) so module boundaries stay
observable; absolute numbers are therefore an upper bound on the optimized
path, but the per-module split and step-count scaling are the quantities of
interest. Compares e.g. the stock 10-step flow-matching checkpoint against a
Drift-trained 1-step checkpoint and 1-step + KeyStone (K candidates).

Example:
    python benchmark/bench_module_latency_molmoact2.py \
        --base-path allenai/MolmoAct2-LIBERO-LeRobot \
        --drift-path /path/to/drift/checkpoints/010000/pretrained_model \
        --keystone-k 8 --out bench_module_latency.json
"""

import argparse
import json
import statistics
import time

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.molmoact2.modeling_molmoact2 import MolmoAct2Policy


def build(path, num_steps, keystone_k=0, keystone_c=4):
    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.pretrained_path = path
    cfg.device = "cuda"
    cfg.model_dtype = "bfloat16"
    cfg.enable_inference_cuda_graph = False  # eager mode: keep module boundaries timable
    cfg.inference_action_mode = "continuous"
    cfg.num_inference_steps = num_steps
    if keystone_k and keystone_k > 1:
        cfg.test_time_samples = keystone_k
        cfg.test_time_clusters = keystone_c
    policy = MolmoAct2Policy.from_pretrained(path, config=cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=path,
        preprocessor_overrides={"device_processor": {"device": "cuda"}},
    )
    return policy, pre, post


def obs():
    return {
        "observation.images.image": torch.rand(3, 256, 256),
        "observation.images.wrist_image": torch.rand(3, 256, 256),
        "observation.state": torch.zeros(8),
        "task": "pick up the black bowl and place it on the plate",
    }


class ModuleTimer:
    """Accumulates CUDA-event elapsed time for one module over one decision."""

    def __init__(self):
        self.pairs = []

    def start(self):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.pairs.append([e, None])

    def stop(self):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        self.pairs[-1][1] = e

    def elapsed_ms(self):
        # caller must torch.cuda.synchronize() first
        return sum(s.elapsed_time(e) for s, e in self.pairs if e is not None)

    def reset(self):
        self.pairs = []


def instrument(policy):
    """Attach timers to vision encoder, LLM transformer, and action expert."""
    backbone = policy._backbone()
    expert = policy._action_expert()
    timers = {"vision": ModuleTimer(), "llm": ModuleTimer(), "action": ModuleTimer()}
    handles = []

    def pre_hook(timer):
        def fn(module, args, kwargs=None):
            timer.start()

        return fn

    def post_hook(timer):
        def fn(module, args, *rest):
            timer.stop()

        return fn

    for name, module in (("vision", backbone.vision_backbone), ("llm", backbone.transformer)):
        handles.append(module.register_forward_pre_hook(pre_hook(timers[name])))
        handles.append(module.register_forward_hook(post_hook(timers[name])))

    # The action expert is driven through bound methods (not Module.__call__),
    # so wrap the two entry points that constitute the action head's work.
    wrapped = []
    for method_name in ("prepare_context", "forward_with_context"):
        original = getattr(expert, method_name)

        def make_wrapper(fn, timer=timers["action"]):
            def wrapper(*args, **kwargs):
                timer.start()
                out = fn(*args, **kwargs)
                timer.stop()
                return out

            return wrapper

        setattr(expert, method_name, make_wrapper(original))
        wrapped.append((expert, method_name, original))

    def detach():
        for h in handles:
            h.remove()
        for owner, method_name, original in wrapped:
            setattr(owner, method_name, original)

    return timers, detach


def bench_one(name, path, num_steps, keystone_k, keystone_c, warmup, iters):
    policy, pre, post = build(path, num_steps, keystone_k, keystone_c)
    batch = pre(obs())
    timers, detach = instrument(policy)

    totals, per_module = [], {k: [] for k in timers}
    expert_calls = 0
    with torch.no_grad():
        for i in range(warmup + iters):
            policy.reset()
            for t in timers.values():
                t.reset()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            action = policy.select_action(batch)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= warmup:
                totals.append(dt)
                for k, t in timers.items():
                    per_module[k].append(t.elapsed_ms())
                expert_calls = len(timers["action"].pairs)
    _ = post(action)
    detach()

    mean = lambda xs: round(statistics.mean(xs), 2)  # noqa: E731
    vision, llm, act = (mean(per_module[k]) for k in ("vision", "llm", "action"))
    total = mean(totals)
    res = {
        "config": name,
        "path": str(path),
        "num_inference_steps": num_steps,
        "keystone_k": keystone_k or 1,
        "expert_calls_per_decision": expert_calls,
        "vision_ms": vision,
        "llm_ms": llm,
        "action_head_ms": act,
        "other_ms": round(total - vision - llm - act, 2),
        "total_ms": total,
        "total_ms_std": round(statistics.pstdev(totals), 2),
    }
    del policy, pre, post, batch
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-path", type=str, default="allenai/MolmoAct2-LIBERO-LeRobot")
    ap.add_argument("--drift-path", type=str, default=None)
    ap.add_argument("--base-steps", type=int, default=10)
    ap.add_argument("--keystone-k", type=int, default=8)
    ap.add_argument("--keystone-c", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out", type=str, default="bench_module_latency.json")
    args = ap.parse_args()

    sweep = [(f"fm-{args.base_steps}step", args.base_path, args.base_steps, 0)]
    if args.drift_path:
        sweep.append(("drift-1step", args.drift_path, 1, 0))
        if args.keystone_k > 1:
            sweep.append((f"drift-1step-keystone{args.keystone_k}", args.drift_path, 1, args.keystone_k))

    results = []
    for name, path, steps, k in sweep:
        r = bench_one(name, path, steps, k, args.keystone_c, args.warmup, args.iters)
        print(json.dumps(r))
        results.append(r)

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print("\n=== SUMMARY (ms per decision) ===")
    header = f"{'config':>24} {'vision':>8} {'llm':>8} {'action':>8} {'other':>7} {'TOTAL':>8} {'calls':>6}"
    print(header)
    for r in results:
        print(
            f"{r['config']:>24} {r['vision_ms']:>8} {r['llm_ms']:>8} {r['action_head_ms']:>8} "
            f"{r['other_ms']:>7} {r['total_ms']:>8} {r['expert_calls_per_decision']:>6}"
        )
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
