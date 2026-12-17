#!/usr/bin/env python
"""Export the step-0 ("compression applied, training not started") checkpoint.

Takes the *same* CLI as `lerobot-train` and reproduces exactly what that command
holds in memory before its first optimizer step: the policy built from the
compression config, and the pre/post-processors rebuilt against the training
dataset's statistics. It then writes a `pretrained_model` directory and
optionally pushes it to the Hub.

Why not just re-upload the base checkpoint: applying a compression method is not
always weight-preserving. Grid Sampler adds a randomly initialized
ActiveTokenSampler and shrinks the image token budget the processor emits; Drift
keeps every weight but flips the objective and pins the deployed generator to a
single Euler step. Either way the config and the processor pipeline differ from
the base checkpoint, and the normalizer carries the SO-101 dataset's stats rather
than the base model's -- so the init checkpoint is a distinct artifact and is
what makes a training run reproducible from step 0.

Runs on CPU; no GPU needed.

Environment:
    INIT_EXPORT_DIR    where to write pretrained_model/ (required)
    INIT_PUSH_REPO_ID  Hub repo to push to (optional; skipped when unset)
    INIT_PRIVATE       "true" to create the repo private (default false)
    HF_TOKEN           Hub token, needed for pushing

Usage (arguments mirror the training command exactly):
    INIT_EXPORT_DIR=/tmp/drift-init INIT_PUSH_REPO_ID=user/Model-Init \
    python scripts/export_molmoact2_init_checkpoint.py \
        --policy.path=lerobot/MolmoAct2-SO100_101-LeRobot \
        --policy.use_drifting_loss=true ... --output_dir=/tmp/unused
"""

# NOTE: no `from __future__ import annotations` here -- draccus resolves the
# config class from this module's real annotations, and stringified ones break
# @parser.wrap().
import json
import logging
import os
from pathlib import Path

from huggingface_hub import HfApi

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.datasets import make_dataset
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.utils.import_utils import register_third_party_plugins
from lerobot.utils.utils import init_logging


def _build_processors(cfg: TrainPipelineConfig, policy, dataset):
    """Mirror lerobot_train.py's processor construction for step 0."""
    active_cfg = cfg.trainable_config
    processor_pretrained_path = active_cfg.pretrained_path

    processor_kwargs: dict = {}
    if (processor_pretrained_path and not cfg.resume) or not processor_pretrained_path:
        processor_kwargs["dataset_stats"] = dataset.meta.stats

    if processor_pretrained_path is not None:
        preprocessor_overrides = {
            "device_processor": {"device": cfg.policy.device},
            "normalizer_processor": {
                "stats": dataset.meta.stats,
                "features": {**policy.config.input_features, **policy.config.output_features},
                "norm_map": policy.config.normalization_mapping,
            },
            "rename_observations_processor": {"rename_map": cfg.rename_map},
        }
        postprocessor_overrides = {
            "unnormalizer_processor": {
                "stats": dataset.meta.stats,
                "features": policy.config.output_features,
                "norm_map": policy.config.normalization_mapping,
            },
        }
        if getattr(policy.config, "type", None) == "molmoact2":
            from lerobot.policies.molmoact2.processor_molmoact2 import (
                remap_molmoact2_processor_overrides,
            )

            remap_molmoact2_processor_overrides(
                policy.config, preprocessor_overrides, postprocessor_overrides
            )
        processor_kwargs["preprocessor_overrides"] = preprocessor_overrides
        processor_kwargs["postprocessor_overrides"] = postprocessor_overrides

    return make_pre_post_processors(
        policy_cfg=cfg.policy,
        pretrained_path=processor_pretrained_path,
        **processor_kwargs,
    )


@parser.wrap()
def export_init_checkpoint(cfg: TrainPipelineConfig):
    init_logging()
    # `--policy.path` is filtered out before draccus parsing and only resolved
    # here, exactly as lerobot_train.train() does it.
    cfg.validate()

    export_dir = os.environ.get("INIT_EXPORT_DIR")
    if not export_dir:
        raise SystemExit("Set INIT_EXPORT_DIR to the directory to write the init checkpoint into")
    pretrained_dir = Path(export_dir) / "pretrained_model"
    push_repo_id = os.environ.get("INIT_PUSH_REPO_ID") or None
    private = os.environ.get("INIT_PRIVATE", "false").lower() == "true"

    logging.info("Loading dataset (for normalization statistics)")
    dataset = make_dataset(cfg)

    logging.info("Building policy with compression config applied")
    policy = make_policy(cfg=cfg.policy, ds_meta=dataset.meta, rename_map=cfg.rename_map)
    policy.eval()

    total = sum(p.numel() for p in policy.parameters())
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    logging.info(f"parameters: total={total:,} trainable={trainable:,}")

    logging.info("Building pre/post-processors against dataset statistics")
    preprocessor, postprocessor = _build_processors(cfg, policy, dataset)

    logging.info(f"Saving init checkpoint to {pretrained_dir}")
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(pretrained_dir)
    cfg.save_pretrained(pretrained_dir)
    preprocessor.save_pretrained(pretrained_dir)
    postprocessor.save_pretrained(pretrained_dir)

    # A step-0 marker so this artifact is not mistaken for a trained checkpoint.
    (pretrained_dir / "init_checkpoint.json").write_text(
        json.dumps(
            {
                "training_step": 0,
                "note": "compression applied, training not started",
                "base_policy": str(cfg.policy.pretrained_path),
                "base_vlm_checkpoint": getattr(cfg.policy, "checkpoint_path", None),
                "dataset_repo_id": cfg.dataset.repo_id,
                "parameters_total": total,
                "parameters_trainable": trainable,
            },
            indent=2,
            default=str,  # config values such as pretrained_path are Paths
        )
        + "\n"
    )

    files = sorted(p.name for p in pretrained_dir.iterdir())
    logging.info(f"wrote {len(files)} files: {files}")

    if push_repo_id:
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            raise SystemExit("HF_TOKEN is required to push to the Hub")
        api = HfApi(token=token)
        api.create_repo(repo_id=push_repo_id, repo_type="model", private=private, exist_ok=True)
        logging.info(f"Uploading {pretrained_dir} -> https://huggingface.co/{push_repo_id}")
        api.upload_folder(
            repo_id=push_repo_id,
            repo_type="model",
            folder_path=str(pretrained_dir),
            path_in_repo=".",
            commit_message="Init checkpoint: compression applied, training not started",
        )
        uploaded = set(api.list_repo_files(repo_id=push_repo_id, repo_type="model"))
        missing = [f for f in files if f not in uploaded]
        if missing:
            raise SystemExit(f"verification failed: missing on hub: {missing}")
        logging.info(f"verified https://huggingface.co/{push_repo_id}")


def main():
    register_third_party_plugins()
    export_init_checkpoint()


if __name__ == "__main__":
    main()
