#!/usr/bin/env python

# Copyright 2026 The Allen Institute for Artificial Intelligence and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
import logging
import math
import os
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download

from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature, PreTrainedConfig
from lerobot.optim import (
    AdamWConfig,
    CosineDecayWithWarmupSchedulerConfig,
    LRSchedulerConfig,
    OptimizerConfig,
)
from lerobot.utils.constants import ACTION, OBS_STATE

from ..rtc.configuration_rtc import RTCConfig

MOLMOACT2_DEFAULT_NUM_IMAGES = 2
# 378 px at patch 14 gives a 27x27 patch grid; the image processor's default 2x2 pooling
# makes that ceil(27/2)^2 = 196 tokens. Kept as a literal because it is what the published
# checkpoint was built against; MOLMOACT2_PATCHES_PER_SIDE below is what lets a different
# pooling size be accounted for, and the two are cross-checked in `tokens_per_image`.
MOLMOACT2_IMAGE_TOKENS_PER_IMAGE = 196
MOLMOACT2_PATCHES_PER_SIDE = 27
MOLMOACT2_FIXED_PROMPT_TOKEN_BUDGET = 80
MOLMOACT2_TASK_TOKEN_BUDGET = 32
MOLMOACT2_SEQUENCE_LENGTH_MARGIN = 32
MOLMOACT2_SEQUENCE_LENGTH_MULTIPLE = 64
MOLMOACT2_DISCRETE_ACTION_WRAPPER_TOKENS = 4
MOLMOACT2_MIN_DISCRETE_ACTION_TOKENS_PER_STEP = 6
MOLMOACT2_DISCRETE_ACTION_TOKENS_PER_DIM = 0.95


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HF_ACCESS_TOKEN")


def _resolve_checkpoint_location(
    checkpoint_path: str,
    *,
    revision: str | None = None,
    force_download: bool = False,
) -> str:
    checkpoint_path = str(checkpoint_path or "").strip()
    if not checkpoint_path:
        raise ValueError("MolmoAct2 policy requires `checkpoint_path`.")
    local_path = Path(checkpoint_path).expanduser()
    if local_path.exists():
        return str(local_path)
    return snapshot_download(
        repo_id=checkpoint_path,
        repo_type="model",
        revision=revision,
        force_download=force_download,
        ignore_patterns=["*.py", "*.pyc", "__pycache__/*"],
        token=_hf_token(),
    )


def _load_hf_norm_metadata_for_tag(
    checkpoint_path: str,
    *,
    revision: str | None,
    force_download: bool,
    norm_tag: str | None,
) -> dict[str, Any]:
    norm_tag = str(norm_tag or "").strip()
    if not norm_tag:
        return {}
    checkpoint_location = Path(
        _resolve_checkpoint_location(
            checkpoint_path,
            revision=revision,
            force_download=force_download,
        )
    )
    norm_stats_filename = "norm_stats.json"
    config_path = checkpoint_location / "config.json"
    if config_path.exists():
        with suppress(OSError, json.JSONDecodeError):
            norm_stats_filename = str(
                json.loads(config_path.read_text()).get("norm_stats_filename") or norm_stats_filename
            )
    stats_path = checkpoint_location / norm_stats_filename
    if not stats_path.exists():
        raise FileNotFoundError(
            f"MolmoAct2 HF checkpoint is missing {norm_stats_filename!r}; cannot resolve norm_tag={norm_tag!r}."
        )
    payload = json.loads(stats_path.read_text())
    metadata_by_tag = payload.get("metadata_by_tag")
    if not isinstance(metadata_by_tag, dict):
        raise ValueError(f"MolmoAct2 norm stats file {stats_path} has no metadata_by_tag mapping.")
    metadata = metadata_by_tag.get(norm_tag)
    if not isinstance(metadata, dict):
        available = sorted(str(tag) for tag in metadata_by_tag)
        raise ValueError(f"Unknown MolmoAct2 norm_tag={norm_tag!r}. Available tags: {available}.")
    return metadata


@LRSchedulerConfig.register_subclass("molmoact2_cosine_decay_with_warmup")
@dataclass
class MolmoAct2CosineDecayWithWarmupSchedulerConfig(CosineDecayWithWarmupSchedulerConfig):
    """MolmoAct2-local cosine scheduler with optional decay-step auto-match.

    LeRobot's generic cosine scheduler keeps an explicit integer decay length.
    For MolmoAct2, leaving num_decay_steps unset means "decay across this run's
    training steps"; build() is the first point where num_training_steps is known.
    """

    num_decay_steps: int | None

    def build(self, optimizer, num_training_steps: int):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.peak_lr,
            decay_lr=self.decay_lr,
            num_warmup_steps=self.num_warmup_steps,
            num_decay_steps=num_training_steps if self.num_decay_steps is None else self.num_decay_steps,
        ).build(optimizer, num_training_steps=num_training_steps)


def _round_up(value: int, multiple: int) -> int:
    return int(math.ceil(value / multiple) * multiple)


def infer_molmoact2_max_sequence_length(
    *,
    num_images: int,
    state_dim: int,
    action_dim: int,
    action_horizon: int,
    include_discrete_action: bool,
    image_tokens_per_image: int | None = None,
    image_tokens_total: int | None = None,
) -> int:
    """Infer the padded text/image sequence cap from MolmoAct2's fixed token layout."""
    if num_images < 1:
        num_images = MOLMOACT2_DEFAULT_NUM_IMAGES
    if state_dim < 0:
        state_dim = 0
    if action_dim < 1:
        action_dim = 1
    if action_horizon < 1:
        action_horizon = 1

    # `image_tokens_total` wins when given: with per-camera Grid Sampler budgets the
    # cameras contribute different counts, so num_images * per_image is wrong.
    if image_tokens_total is not None:
        image_tokens = int(image_tokens_total)
    else:
        if image_tokens_per_image is None:
            image_tokens_per_image = MOLMOACT2_IMAGE_TOKENS_PER_IMAGE
        image_tokens = num_images * image_tokens_per_image
    prompt_tokens = (
        MOLMOACT2_FIXED_PROMPT_TOKEN_BUDGET
        + MOLMOACT2_TASK_TOKEN_BUDGET
        + state_dim
        + MOLMOACT2_SEQUENCE_LENGTH_MARGIN
    )
    action_tokens = 0
    if include_discrete_action:
        action_tokens_per_step = max(
            MOLMOACT2_MIN_DISCRETE_ACTION_TOKENS_PER_STEP,
            math.ceil(action_dim * MOLMOACT2_DISCRETE_ACTION_TOKENS_PER_DIM),
        )
        action_tokens = MOLMOACT2_DISCRETE_ACTION_WRAPPER_TOKENS + action_horizon * action_tokens_per_step

    return _round_up(
        image_tokens + prompt_tokens + action_tokens,
        MOLMOACT2_SEQUENCE_LENGTH_MULTIPLE,
    )


@PreTrainedConfig.register_subclass("molmoact2")
@dataclass
class MolmoAct2Config(PreTrainedConfig):
    """MolmoAct2 policy backed by the converted HF checkpoint implementation."""

    checkpoint_path: str = "allenai/MolmoAct2"
    checkpoint_revision: str | None = None
    checkpoint_force_download: bool = False

    n_obs_steps: int = 1
    chunk_size: int = 30
    n_action_steps: int = 30

    action_mode: str = "both"
    inference_action_mode: str | None = None
    discrete_action_tokenizer: str = "allenai/MolmoAct2-FAST-Tokenizer"
    discrete_generation_max_steps: int | None = None
    norm_tag: str | None = None

    setup_type: str = ""
    control_mode: str = ""
    image_keys: list[str] = field(default_factory=list)
    normalize_language: bool = True
    add_setup_tokens: bool = True
    add_control_tokens: bool = True
    normalize_gripper: bool = False
    num_state_tokens: int = 256
    # Leave unset for the default MolmoAct2 sequence budget inferred from the fixed
    # image/prompt/state/action token layout. Override only for unusual long prompts.
    max_sequence_length: int | None = None

    # Grid Sampler (GridS, ICML 2026) token pruning: replace each image's pooled patch
    # grid (196 tokens for single-crop 256x256) with `grid_token_sampler_num_tokens`
    # tokens sampled by an ActiveTokenSampler in the vision backbone. The sampler is a
    # new module without pretrained weights: enable it for fine-tuning, and keep the
    # value consistent with how the checkpoint was trained when loading one.
    use_grid_token_sampler: bool = False
    # An int applies the same budget to every camera. A list gives each camera in
    # `image_keys` its own budget, so views can be pruned asymmetrically (e.g. prune
    # the overhead view hard and leave the wrist view intact). `0` means "no pruning
    # for this camera": that camera keeps its full pooled grid and skips the sampler
    # entirely, which is NOT the same as asking for 196 sampled tokens -- the sampler
    # resamples through bilinear interpolation and adds a coordinate embedding, so it
    # is not an identity even when the count matches.
    grid_token_sampler_num_tokens: int | list[int] = 16
    # Which selection strategy the sampler uses. "original" predicts coordinates from the
    # globally pooled feature map; "conv2d_instead_of_global_pool" scores every location
    # with a conv head and takes the top-K cells, so selection depends on scene content
    # and duplicate positions are structurally impossible. The two use different
    # parameters (scout_mlp vs score_head), so a checkpoint is tied to its strategy.
    vtp_type: str = "original"

    # Fixed by released MolmoAct2 checkpoints. We validate this at model load.
    expected_max_action_dim: int = 32

    # Flow-matching training knobs copied from the original MolmoAct2 training path.
    num_flow_timesteps: int = 8
    flow_matching_cutoff: float = 1.0
    flow_matching_time_offset: float = 0.001
    flow_matching_time_scale: float = 0.999
    flow_matching_beta_alpha: float = 1.0
    flow_matching_beta_beta: float = 1.5
    num_inference_steps: int | None = None
    mask_action_dim_padding: bool = True
    enable_inference_cuda_graph: bool = True
    # MolmoAct2-local eval option. When enabled, stochastic continuous action
    # generation uses a rollout-local generator derived from eval_seed.
    per_episode_seed: bool = False
    eval_seed: int | None = None
    rtc_config: RTCConfig | None = None

    # Drifting loss objective (one-step generator, arXiv:2602.04770). False keeps the
    # standard flow-matching continuous path. Applies only to the continuous action
    # expert; the discrete autoregressive path is unchanged.
    use_drifting_loss: bool = False
    # Number of generated action samples per observation. Must be >= 2 so samples
    # can repel each other.
    drifting_gen_per_label: int = 8
    # Kernel temperatures used by the canonical Drift field.
    drifting_temperatures: tuple[float, ...] = (0.02, 0.05, 0.2)
    # Per-action-dim matching (default for MolmoAct2, see
    # docs/Drift_KeyStone_for_MolmoAct2.md): groups = the valid action dims; each
    # dim's time-series over the chunk (padded steps zero-masked) is matched across
    # the G samples. Mutually exclusive with per-timestep.
    drifting_perdim_loss: bool = True
    # True: one drift_loss call per chunk timestep. False (with perdim also False):
    # a single call on the flattened chunk.
    drifting_per_timestep_loss: bool = False
    # Number of action-expert calls the trained generator makes. 1 (default) is the
    # published Drift/Drift-VLA setting: a single Euler step from pure noise, which
    # is what `num_inference_steps=1` deploys. K > 1 trains a K-step generator
    # instead -- the drift objective only needs samples and their gradient, so the
    # sample can be produced by chaining K Euler steps on the SAME schedule the
    # decoder uses (t = idx/K, dt = 1/K), with gradient flowing through the whole
    # chain. Set `num_inference_steps` to the same K so train and deploy match.
    #
    # NOTE this is a variant not present in Drift (arXiv:2602.04770) or Drift-VLA;
    # both train strictly one-step. It also costs K backbone+expert passes per step,
    # because the joint per-layer pass recomputes the backbone on every call.
    drifting_generator_steps: int = 1

    # Image-token pooling for the vision tower, as [h, w]. None keeps whatever the checkpoint's
    # image processor carries, which for the published MolmoAct2 is [2, 2]. Raising it trades
    # visual resolution for sequence length: on a 27x27 patch grid, [2, 2] yields 196 tokens per
    # image and [3, 3] yields 81, so two cameras go from 392 tokens to 162. The saving is real
    # compute, not just memory, because the backbone attends over the whole packed sequence.
    #
    # This must be set on the CONFIG rather than poked into the processor, so that it round-trips
    # into the saved checkpoint -- a reloaded run that quietly reverted to [2, 2] would change
    # the token count under a name that says otherwise.
    image_pooling_size: tuple[int, int] | None = None

    # Temporal smoothness penalty on the GENERATED chunk, added to the drifting loss:
    #
    #     loss = drift_loss + w * mean( (a[t+1] - 2 a[t] + a[t-1])^2 )
    #
    # 0.0 (default) is off and byte-identical to the stock objective. Why it exists: the
    # drifting loss matches DISTRIBUTIONS -- its target is stopgrad(gen + V), recomputed
    # from the current samples every step -- and nothing in it constrains a sample to be
    # smooth in time. Flow matching gets smoothness for free because it regresses the
    # demonstration's own velocity field; drift trades that away for distribution matching.
    # Measured on step55000: the model's own 30-step chunk reverses direction 14.4 times a
    # second against the demonstrations' 2.6, and its second difference in normalised action
    # space is 9.3e-4 against the demos' 9.1e-5 (mean) -- an order of magnitude rougher. On
    # the robot that shows up as 17 reversals/s on every joint, 1.84x the demo path length,
    # and 0.2% of the episode spent still where demos spend 27%.
    #
    # Scale guide, so the weight is not guesswork: at the model's current roughness a weight
    # of ~750 makes this term about 10% of the drift loss (~6.9), ~1900 makes it 25%. The
    # penalty applies to every generated sibling, is masked to valid steps and dims, and
    # reports as `drift_smoothness` in the metrics.
    drifting_smoothness_weight: float = 0.0

    # KeyStone-style test-time self-consistency (arXiv:2605.08638) — inference only,
    # no retraining. K > 1 draws K candidate chunks from ONE shared backbone KV
    # context and executes the medoid of the dominant cluster (see keystone_util).
    # 1 (default) = disabled, byte-identical to the stock sampling paths.
    test_time_samples: int = 1
    # C for the k-means stage (Drift-VLA validated K=8 / C=4). Clamped to K at runtime.
    test_time_clusters: int = 4
    # Unimodality-guard threshold tau: below it the candidates count as one compact
    # cluster and the global medoid is returned without k-means.
    test_time_unimodal_tau: float = 0.3

    # Default is full finetuning with gradients from the action expert flowing into the VLM.
    enable_lora_vlm: bool = False
    lora_rank: int = 64
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_bias: str = "none"
    enable_lora_action_expert: bool = False
    enable_knowledge_insulation: bool = False
    # Joint-frame conversion for the MolmoAct2 state/action frame-transform processor
    # steps. None (default) = no-op, which is the intended setting for fine-tuning
    # (the checkpoint's arm->model frame conversion is only needed for zero-shot use).
    # Ported from huggingface/lerobot main to match the published checkpoint's
    # processor pipeline. See processor_molmoact2.py MolmoAct2{State,Action}FrameTransformStep.
    joint_signs: list[float] | None = None
    joint_offsets: list[float] | None = None
    freeze_embedding: bool = True
    train_action_expert_only: bool = False
    gradient_checkpointing: bool = False

    model_dtype: str = "bfloat16"
    softmax_auxiliary_loss: bool = True
    softmax_auxiliary_loss_scale: float = 1e-4
    discrete_loss_token_weighting: str = "root_subsegments_root_tokens"

    optimizer_lr: float = 1e-5
    optimizer_vit_lr: float = 5e-6
    optimizer_connector_lr: float = 5e-6
    optimizer_action_expert_lr: float = 5e-5
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-6
    optimizer_weight_decay: float = 0.0
    optimizer_grad_clip_norm: float = 1.0

    scheduler_warmup_steps: int = 200
    scheduler_decay_steps: int | None = None
    scheduler_decay_lr: float = 1e-6

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,
            "ACTION": NormalizationMode.QUANTILES,
        }
    )

    input_features: dict[str, PolicyFeature] = field(default_factory=dict)
    output_features: dict[str, PolicyFeature] = field(default_factory=dict)
    dataset_feature_names: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.action_mode not in {"continuous", "discrete", "both"}:
            raise ValueError(
                f"Unsupported action_mode={self.action_mode!r}. "
                "Expected one of {'continuous', 'discrete', 'both'}."
            )
        if self.inference_action_mode not in {None, "continuous", "discrete"}:
            raise ValueError(
                f"Unsupported inference_action_mode={self.inference_action_mode!r}. "
                "Expected one of {None, 'continuous', 'discrete'}."
            )
        if self.inference_action_mode == "continuous" and self.action_mode == "discrete":
            raise ValueError("MolmoAct2 action_mode='discrete' cannot run continuous inference.")
        if self.inference_action_mode == "discrete" and self.action_mode == "continuous":
            raise ValueError("MolmoAct2 action_mode='continuous' cannot run discrete inference.")
        if self.train_action_expert_only and self.action_mode != "continuous":
            raise ValueError("MolmoAct2 train_action_expert_only requires action_mode='continuous'.")
        if self.train_action_expert_only and self.enable_lora_vlm:
            raise ValueError("MolmoAct2 train_action_expert_only is incompatible with enable_lora_vlm.")
        if self.enable_lora_action_expert and not self.enable_lora_vlm:
            raise ValueError("MolmoAct2 enable_lora_action_expert requires enable_lora_vlm.")
        if self.chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {self.chunk_size}.")
        if self.n_action_steps < 1:
            raise ValueError(f"n_action_steps must be >= 1, got {self.n_action_steps}.")
        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot exceed chunk_size ({self.chunk_size})."
            )
        if self.expected_max_action_dim != 32:
            raise ValueError("MolmoAct2 released checkpoints use expected_max_action_dim=32.")
        if self.model_dtype not in {"float32", "bfloat16", "float16"}:
            raise ValueError(
                f"Unsupported model_dtype={self.model_dtype!r}. Expected 'float32', 'bfloat16', or 'float16'."
            )
        if self.lora_rank < 1:
            raise ValueError(f"lora_rank must be >= 1, got {self.lora_rank}.")
        if self.lora_alpha < 1:
            raise ValueError(f"lora_alpha must be >= 1, got {self.lora_alpha}.")
        if not 0 <= self.lora_dropout <= 1:
            raise ValueError(f"lora_dropout must be in [0, 1], got {self.lora_dropout}.")
        if self.lora_bias not in {"none", "all", "lora_only"}:
            raise ValueError(
                f"Unsupported lora_bias={self.lora_bias!r}. Expected one of 'none', 'all', or 'lora_only'."
            )
        if self.discrete_loss_token_weighting not in {
            "none",
            "token",
            "root_tokens",
            "root_subsegments",
            "root_subsegments_root_tokens",
        }:
            raise ValueError(
                f"Unsupported discrete_loss_token_weighting={self.discrete_loss_token_weighting!r}."
            )
        if self.discrete_generation_max_steps is not None and self.discrete_generation_max_steps < 1:
            raise ValueError(
                f"discrete_generation_max_steps must be >= 1 or None, got {self.discrete_generation_max_steps}."
            )
        if self.max_sequence_length is not None and self.max_sequence_length < 1:
            raise ValueError(f"max_sequence_length must be >= 1 or None, got {self.max_sequence_length}.")
        if self.use_drifting_loss:
            if self.action_mode == "discrete":
                raise ValueError(
                    "`use_drifting_loss=True` requires a continuous action path; "
                    "action_mode='discrete' has no flow-matching expert to replace."
                )
            if self.drifting_gen_per_label < 2:
                raise ValueError(
                    "`drifting_gen_per_label` (G) must be >= 2; G=1 degenerates the drift objective "
                    "(no sibling samples to repel from)."
                )
            try:
                drifting_temperatures = tuple(float(t) for t in self.drifting_temperatures)
            except TypeError as exc:
                raise ValueError("`drifting_temperatures` must be a non-empty iterable of floats.") from exc
            if len(drifting_temperatures) == 0:
                raise ValueError("`drifting_temperatures` must contain at least one positive value.")
            for temperature in drifting_temperatures:
                if not math.isfinite(temperature) or temperature <= 0:
                    raise ValueError(
                        "`drifting_temperatures` must contain only finite positive values; "
                        f"got {self.drifting_temperatures}."
                    )
            self.drifting_temperatures = drifting_temperatures
            if self.drifting_perdim_loss and self.drifting_per_timestep_loss:
                raise ValueError(
                    "`drifting_perdim_loss=True` is mutually exclusive with "
                    "`drifting_per_timestep_loss=True`; set per-timestep loss to False."
                )
            if self.rtc_config is not None:
                raise ValueError(
                    "`rtc_config` is incompatible with `use_drifting_loss=True`: Real-Time Chunking "
                    "hooks into the multi-step flow-matching integrator, and the drift-trained "
                    "generator is deployed as a single Euler step (num_inference_steps=1)."
                )
            if self.drifting_generator_steps < 1:
                raise ValueError(
                    f"`drifting_generator_steps` must be >= 1, got {self.drifting_generator_steps}."
                )
            deployed_steps = self.num_inference_steps
            if deployed_steps is None:
                # Leaving it unset is the dangerous case, not a neutral one: the checkpoint's
                # own schedule then survives (the published MolmoAct2 ships
                # num_inference_steps=None, num_flow_timesteps=8), so a drift-trained
                # generator would be deployed as an 8-step flow-matching decode -- a
                # different function from the one that was trained, silently, with nothing in
                # the logs to show it. Pinning it here means a drift run cannot be
                # mis-deployed even if the launcher forgets the flag, and the value is
                # written into the checkpoint's config so rollouts inherit it too.
                self.num_inference_steps = int(self.drifting_generator_steps)
                deployed_steps = self.num_inference_steps
                logging.info(
                    "use_drifting_loss=True with num_inference_steps unset; pinning it to "
                    f"drifting_generator_steps={deployed_steps} so the trained generator and "
                    "the deployed decode are the same function."
                )
            if int(deployed_steps) != int(self.drifting_generator_steps):
                raise ValueError(
                    f"`drifting_generator_steps={self.drifting_generator_steps}` trains a "
                    f"{self.drifting_generator_steps}-step generator but "
                    f"`num_inference_steps={deployed_steps}` deploys a {deployed_steps}-step one. "
                    "Drift's whole premise is that the trained objective and the deployed "
                    "generator are the same function, so these must agree."
                )
            # NOTE: `num_flow_timesteps` is a flow-matching training setting and is never
            # read on the drift path -- the drift loss expands the batch by
            # `drifting_gen_per_label` instead, and the generator's step count is
            # `drifting_generator_steps`. It is deliberately left untouched.
        if self.use_grid_token_sampler:
            from lerobot.policies.active_token_sampler import VTP_TYPES

            if self.vtp_type not in VTP_TYPES:
                raise ValueError(f"`vtp_type` must be one of {VTP_TYPES}, got {self.vtp_type!r}.")
        if self.test_time_samples < 1:
            raise ValueError(f"`test_time_samples` must be >= 1, got {self.test_time_samples}.")
        if self.test_time_samples > 1:
            if self.rtc_config is not None:
                raise ValueError(
                    "`test_time_samples` > 1 is incompatible with `rtc_config`: RTC guides the "
                    "denoising of ONE chunk toward the previously committed actions, while "
                    "test-time selection draws K independent candidates — the two chunk-consistency "
                    "mechanisms do not compose."
                )
            if self.test_time_clusters < 2:
                raise ValueError(
                    f"`test_time_clusters` must be >= 2 when selection is on, got {self.test_time_clusters}."
                )
            if not self.test_time_unimodal_tau > 0:
                raise ValueError(
                    f"`test_time_unimodal_tau` must be > 0, got {self.test_time_unimodal_tau}."
                )

    def inferred_max_sequence_length(
        self,
        *,
        num_images: int | None = None,
        state_dim: int | None = None,
        action_dim: int | None = None,
        action_horizon: int | None = None,
        include_discrete_action: bool | None = None,
    ) -> int:
        if self.max_sequence_length is not None:
            return int(self.max_sequence_length)

        if num_images is None:
            num_images = len(self.image_keys) or len(self.image_features) or MOLMOACT2_DEFAULT_NUM_IMAGES
        if state_dim is None:
            state_feature = self.robot_state_feature
            state_dim = int(state_feature.shape[0]) if state_feature is not None else 0
        if action_dim is None:
            action_feature = self.action_feature
            action_dim = (
                int(action_feature.shape[0]) if action_feature is not None else self.expected_max_action_dim
            )
        if action_horizon is None:
            action_horizon = self.chunk_size
        if include_discrete_action is None:
            include_discrete_action = self.action_mode in {"discrete", "both"}

        return infer_molmoact2_max_sequence_length(
            num_images=int(num_images),
            state_dim=int(state_dim),
            action_dim=int(action_dim),
            action_horizon=int(action_horizon),
            include_discrete_action=bool(include_discrete_action),
            image_tokens_total=self.total_image_tokens(int(num_images)),
        )

    @property
    def grid_token_sampler_budgets(self) -> list[int] | None:
        """Raw per-camera budgets, PRESERVING 0 as "this camera is not pruned".

        This is what the model needs: a 0 means build no sampler for that camera and
        pass its pooled grid through untouched. Do not confuse it with
        `grid_token_budgets`, which resolves 0 to the full grid size so token counts
        add up -- feeding those to the model would build a 196-token sampler for an
        unpruned camera, which resamples through bilinear interpolation and is not an
        identity.
        """
        if not self.use_grid_token_sampler:
            return None
        raw = self.grid_token_sampler_num_tokens
        n_cams = len(self.image_keys) or MOLMOACT2_DEFAULT_NUM_IMAGES
        if isinstance(raw, (list, tuple)):
            return [int(v) for v in raw]
        return [int(raw)] * n_cams

    @property
    def grid_token_budgets(self) -> list[int] | None:
        """Per-camera token budgets in `image_keys` order, or None when not pruning.

        `0` marks a camera that keeps its full pooled grid. An int config is expanded
        to every camera so callers never have to handle both shapes.
        """
        if not self.use_grid_token_sampler:
            return None
        raw = self.grid_token_sampler_num_tokens
        n_cams = len(self.image_keys) or MOLMOACT2_DEFAULT_NUM_IMAGES
        if isinstance(raw, (list, tuple)):
            budgets = [int(v) for v in raw]
        else:
            budgets = [int(raw)] * n_cams
        return [MOLMOACT2_IMAGE_TOKENS_PER_IMAGE if b <= 0 else b for b in budgets]

    @property
    def image_tokens_per_image(self) -> int:
        """Tokens per image, for the uniform case.

        Kept for callers that predate per-camera budgets. With asymmetric budgets there
        is no single value, so use `total_image_tokens()` instead -- this raises rather
        than silently returning one camera's budget for all of them.
        """
        budgets = self.grid_token_budgets
        if budgets is None:
            return MOLMOACT2_IMAGE_TOKENS_PER_IMAGE
        if len(set(budgets)) != 1:
            raise ValueError(
                f"`image_tokens_per_image` is undefined for per-camera budgets {budgets}; "
                "use `total_image_tokens(num_images)`."
            )
        return budgets[0]

    def tokens_per_image(self) -> int:
        """Tokens one image contributes after pooling.

        Derived rather than assumed: the pooled grid is ceil(27/h) x ceil(27/w), and at the
        default [2, 2] that reproduces MOLMOACT2_IMAGE_TOKENS_PER_IMAGE exactly -- asserted
        below, so a change to either constant cannot silently drift from the other. Without
        this, setting image_pooling_size would leave the sequence-length estimate sized for
        196 tokens per image and quietly waste the saving it was set to obtain.
        """
        if self.image_pooling_size is None:
            return MOLMOACT2_IMAGE_TOKENS_PER_IMAGE
        h, w = (int(v) for v in self.image_pooling_size)
        if h < 1 or w < 1:
            raise ValueError(f"`image_pooling_size` must be >= 1 in both dims, got {self.image_pooling_size}.")
        n = math.ceil(MOLMOACT2_PATCHES_PER_SIDE / h) * math.ceil(MOLMOACT2_PATCHES_PER_SIDE / w)
        if (h, w) == (2, 2) and n != MOLMOACT2_IMAGE_TOKENS_PER_IMAGE:
            raise AssertionError(
                f"pooled-grid formula gives {n} at 2x2 but "
                f"MOLMOACT2_IMAGE_TOKENS_PER_IMAGE is {MOLMOACT2_IMAGE_TOKENS_PER_IMAGE}."
            )
        return n

    def total_image_tokens(self, num_images: int) -> int:
        """Image tokens the whole observation contributes, summed over cameras."""
        budgets = self.grid_token_budgets
        if budgets is None:
            return int(num_images) * self.tokens_per_image()
        if num_images <= len(budgets):
            return sum(budgets[: int(num_images)])
        # More images than configured cameras: pad with the last budget.
        return sum(budgets) + (int(num_images) - len(budgets)) * budgets[-1]

    @property
    def observation_delta_indices(self) -> None:
        return None

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None

    def get_optimizer_preset(self) -> OptimizerConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self) -> LRSchedulerConfig | None:
        return MolmoAct2CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    def set_dataset_feature_metadata(self, features: dict[str, Any]) -> None:
        self.dataset_feature_names = {}
        for key in (ACTION, OBS_STATE):
            feature = features.get(key) if isinstance(features, dict) else None
            if isinstance(feature, dict) and feature.get("names") is not None:
                self.dataset_feature_names[key] = feature["names"]

    def validate_features(self) -> None:
        """Validate and set up MolmoAct2 input and output features."""
        image_features = [key for key, feat in self.input_features.items() if feat.type == FeatureType.VISUAL]
        if not image_features:
            raise ValueError(
                "MolmoAct2 policy requires at least one visual input feature. "
                "No features of type FeatureType.VISUAL found in input_features."
            )

        if OBS_STATE not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE,
                shape=(0,),
            )
            self.input_features[OBS_STATE] = state_feature

        if ACTION not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.expected_max_action_dim,),
            )
            self.output_features[ACTION] = action_feature

    def apply_norm_tag_metadata(self) -> None:
        if not str(self.norm_tag or "").strip():
            return
        metadata = _load_hf_norm_metadata_for_tag(
            self.checkpoint_path,
            revision=self.checkpoint_revision,
            force_download=bool(self.checkpoint_force_download),
            norm_tag=self.norm_tag,
        )
        if metadata.get("action_horizon") is not None:
            self.chunk_size = int(metadata["action_horizon"])
        if metadata.get("n_action_steps") is not None:
            self.n_action_steps = int(metadata["n_action_steps"])
        if not self.setup_type and metadata.get("setup_type") is not None:
            self.setup_type = str(metadata["setup_type"])
        if not self.control_mode and metadata.get("control_mode") is not None:
            self.control_mode = str(metadata["control_mode"])

    def saved_policy_action_mode(self) -> str | None:
        pretrained_path = getattr(self, "pretrained_path", None)
        if pretrained_path is None:
            return None
        config_path = Path(pretrained_path) / "config.json"
        if not config_path.exists():
            return None
        try:
            mode = json.loads(config_path.read_text()).get("action_mode")
        except (OSError, json.JSONDecodeError):
            return None
        if mode in {"continuous", "discrete", "both"}:
            return str(mode)
        return None

    def training_action_mode(self, saved_policy_action_mode: str | None = None) -> str:
        return saved_policy_action_mode or self.action_mode

    def validate_inference_action_mode(self, saved_policy_action_mode: str | None = None) -> None:
        requested_mode = self.inference_action_mode
        if requested_mode is None:
            return
        training_mode = self.training_action_mode(saved_policy_action_mode)
        if requested_mode == "continuous" and training_mode == "discrete":
            raise ValueError(
                "MolmoAct2 checkpoint was trained with action_mode='discrete' and cannot run "
                "continuous inference."
            )
        if requested_mode == "discrete" and training_mode == "continuous":
            raise ValueError(
                "MolmoAct2 checkpoint was trained with action_mode='continuous' and cannot run "
                "discrete inference. Train with action_mode='both' or action_mode='discrete' first."
            )

    def validate_checkpoint_action_mode(
        self,
        checkpoint_action_mode: str,
        *,
        has_action_expert: bool,
    ) -> None:
        if self.action_mode == "both" and checkpoint_action_mode != "both":
            raise ValueError(
                f"action_mode='both' requires checkpoint action_mode='both', got {checkpoint_action_mode!r}."
            )
        if self.action_mode == "discrete" and checkpoint_action_mode not in {"discrete", "both"}:
            raise ValueError(
                f"action_mode='discrete' requires checkpoint action_mode in {{'discrete', 'both'}}, "
                f"got {checkpoint_action_mode!r}."
            )
        if self.action_mode in {"continuous", "both"} and not has_action_expert:
            raise ValueError("Continuous MolmoAct2 training requires an action expert checkpoint.")

    def resolve_inference_action_mode(
        self,
        requested_mode: str | None,
        saved_policy_action_mode: str | None = None,
    ) -> str:
        training_mode = self.training_action_mode(saved_policy_action_mode)
        if requested_mode is None:
            requested_mode = self.inference_action_mode
        if requested_mode is None:
            raise ValueError(
                "MolmoAct2 inference requires `inference_action_mode` to be set explicitly "
                "to either 'continuous' or 'discrete'."
            )
        if requested_mode not in {"continuous", "discrete"}:
            raise ValueError("MolmoAct2 inference_action_mode must be either 'continuous' or 'discrete'.")
        if requested_mode == "continuous" and training_mode == "discrete":
            raise ValueError("MolmoAct2 action_mode='discrete' checkpoint cannot run continuous inference.")
        if requested_mode == "discrete" and training_mode == "continuous":
            raise ValueError("MolmoAct2 action_mode='continuous' checkpoint cannot run discrete inference.")
        return requested_mode
