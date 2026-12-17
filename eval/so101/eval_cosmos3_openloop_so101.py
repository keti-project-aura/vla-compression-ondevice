#!/usr/bin/env python
"""Open-loop evaluation of cosmos3 SO-101 checkpoints on held-out episodes.

For each sampled window of a held-out episode: run the policy's full inference
path (preprocessor -> predict_action_chunk -> postprocessor) from the recorded
observations, then compare the predicted 32-action chunk against the recorded
future actions (raw action units). Also benchmarks single-inference latency.

The held-out set replicates lerobot-train's split (split_episodes with the same
ratio/seed), so it matches the episodes excluded from both training runs.

Usage:
  python eval/so101/eval_cosmos3_openloop_so101.py \
      --policy-path <cosmos3_so101_checkpoint> \
      --output out_eval/morig30k.json
"""

import argparse
import json
import time
from pathlib import Path

import torch

from lerobot.common.val_utils import split_episodes
from lerobot.configs import PreTrainedConfig
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.utils.constants import ACTION

DATASET_REPO = None  # pass --dataset-repo <your SO-101 LeRobot dataset>
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-path", required=True)
    parser.add_argument("--dataset-repo", default=DATASET_REPO, required=DATASET_REPO is None)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--val-seed", type=int, default=42)
    parser.add_argument("--max-episodes", type=int, default=16)
    parser.add_argument("--windows-per-episode", type=int, default=6)
    parser.add_argument("--latency-iters", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-trajectories", type=Path, default=None,
                        help="Optional npz to dump per-window GT/predicted chunks (for 3D viz)")
    args = parser.parse_args()

    cfg = PreTrainedConfig.from_pretrained(args.policy_path)
    cfg.pretrained_path = args.policy_path
    cfg.device = args.device

    meta_probe = LeRobotDataset(args.dataset_repo, episodes=[0]).meta
    delta_timestamps = resolve_delta_timestamps(cfg, meta_probe)

    episodes_all = set(range(meta_probe.total_episodes))
    split = split_episodes(episodes_all, ratio=args.val_ratio, seed=args.val_seed, val_episodes=None)
    val_episodes = sorted(split.val_episodes)[: args.max_episodes]
    print(f"held-out episodes used: {val_episodes}")

    dataset = LeRobotDataset(args.dataset_repo, episodes=val_episodes, delta_timestamps=delta_timestamps)

    policy = make_policy(cfg=cfg, ds_meta=dataset.meta)
    policy.eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=args.policy_path,
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides={
            "device_processor": {"device": args.device},
            "normalizer_processor": {
                "stats": dataset.meta.stats,
                "features": {**cfg.input_features, **cfg.output_features},
                "norm_map": cfg.normalization_mapping,
            },
            "rename_observations_processor": {"rename_map": {}},
        },
        postprocessor_overrides={
            "unnormalizer_processor": {
                "stats": dataset.meta.stats,
                "features": cfg.output_features,
                "norm_map": cfg.normalization_mapping,
            },
        },
    )

    # Map dataset rows to (episode, frame) so windows can be chosen deterministically.
    episode_rows: dict[int, list[int]] = {}
    ep_col = dataset.hf_dataset.select_columns(["episode_index"])["episode_index"]
    for row, ep in enumerate(ep_col):
        episode_rows.setdefault(int(ep), []).append(row)

    chunk = int(cfg.chunk_size)
    per_joint_abs_err: list[torch.Tensor] = []
    sq_err: list[torch.Tensor] = []
    trajectories = []
    n_windows = 0

    for ep in val_episodes:
        rows = episode_rows[ep]
        usable = len(rows) - chunk - 1
        if usable <= 0:
            continue
        stride = max(1, usable // args.windows_per_episode)
        for start in list(range(0, usable, stride))[: args.windows_per_episode]:
            item = dataset[rows[start]]
            # Clone BEFORE preprocessing: the normalizer maps the batch's action
            # tensor to [-1, 1] and `dict(item)` is a shallow copy.
            gt = item[ACTION][: chunk].detach().clone().float().cpu()  # raw units
            batch = dict(item)
            batch = preprocessor(batch)
            with torch.no_grad():
                pred = policy.predict_action_chunk(batch)
            pred = postprocessor(pred)
            pred = pred.squeeze(0).float().cpu()  # [chunk, 6] raw units
            horizon = min(pred.shape[0], gt.shape[0])
            diff = pred[:horizon] - gt[:horizon]
            per_joint_abs_err.append(diff.abs().mean(dim=0))
            sq_err.append((diff ** 2).mean())
            if args.save_trajectories is not None:
                trajectories.append(
                    {"episode": ep, "start": start, "gt": gt[:horizon].numpy(), "pred": pred[:horizon].numpy()}
                )
            n_windows += 1

    per_joint = torch.stack(per_joint_abs_err).mean(dim=0)
    result = {
        "policy_path": args.policy_path,
        "num_inference_steps": int(cfg.num_inference_steps),
        "guidance_scale": float(cfg.guidance_scale),
        "episodes": val_episodes,
        "n_windows": n_windows,
        "action_mae": float(torch.stack(per_joint_abs_err).mean()),
        "action_mse": float(torch.stack(sq_err).mean()),
        "per_joint_mae": {name: float(v) for name, v in zip(JOINT_NAMES, per_joint)},
    }

    # Latency: single-sample end-to-end model inference on an otherwise idle GPU.
    item = dataset[episode_rows[val_episodes[0]][0]]
    batch = preprocessor(dict(item))
    for _ in range(3):  # warmup
        with torch.no_grad():
            policy.predict_action_chunk(batch)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.latency_iters):
        with torch.no_grad():
            policy.predict_action_chunk(batch)
    torch.cuda.synchronize()
    result["latency_s_mean"] = (time.perf_counter() - t0) / args.latency_iters

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    if args.save_trajectories is not None and trajectories:
        import numpy as np

        args.save_trajectories.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.save_trajectories,
            episodes=np.array([t["episode"] for t in trajectories]),
            starts=np.array([t["start"] for t in trajectories]),
            gt=np.stack([t["gt"] for t in trajectories]),
            pred=np.stack([t["pred"] for t in trajectories]),
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
