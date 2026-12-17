#!/usr/bin/env python

# Copyright 2025 HuggingFace Inc. team. All rights reserved.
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

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

# Selection strategies for the Grid Sampler.
#
# "original"
#     Predict K (x, y) coordinates from the globally average-pooled feature map and
#     bilinearly sample there. Because the only input is one global vector, the
#     coordinates carry no spatial evidence: measured on VTP20/60 and VTPtoponly20/60
#     rollouts, sample positions moved 2.2-4.3 px between frames (a patch is 16 px) and
#     differed by 1.3-2.3 px between successes and failures, i.e. they were effectively
#     fixed regardless of scene content. 11-29% of the K tokens landed on duplicate
#     positions and 36-63% of the image was never sampled.
#
# "conv2d_instead_of_global_pool"
#     Score every location with a small conv head and take the top-K cells. Selection
#     depends directly on each cell's features, and topk returns distinct indices so
#     duplicates are structurally zero without any auxiliary loss.
#
# Both return (B, K, C) from (B, C, H, W), so the vision backbone's reassembly and the
# processor's image-placeholder count need no changes.
VTP_TYPE_ORIGINAL = "original"
VTP_TYPE_CONV2D = "conv2d_instead_of_global_pool"
VTP_TYPES = (VTP_TYPE_ORIGINAL, VTP_TYPE_CONV2D)


class ActiveTokenSampler(nn.Module):
    """Prune a pooled patch grid to `num_tokens` tokens.

    The two strategies use different parameters -- `scout_mlp.*` versus `score_head.*` --
    so a checkpoint trained with one cannot be loaded into the other. `vtp_type` is
    recorded in the policy config so old and new checkpoints coexist.
    """

    def __init__(
        self,
        vision_dim: int,
        num_tokens: int = 16,
        embed_coords: bool = True,
        noise_scale: float = 0.1,
        vtp_type: str = VTP_TYPE_ORIGINAL,
    ):
        super().__init__()
        if vtp_type not in VTP_TYPES:
            raise ValueError(f"vtp_type must be one of {VTP_TYPES}, got {vtp_type!r}.")
        self.num_tokens = num_tokens
        self.embed_coords = embed_coords
        self.noise_scale = noise_scale
        self.vision_dim = vision_dim
        self.vtp_type = vtp_type

        if vtp_type == VTP_TYPE_ORIGINAL:
            self.scout_mlp = nn.Sequential(
                nn.Linear(vision_dim, 512),
                nn.ReLU(),
                nn.Linear(512, num_tokens * 2),
                nn.Sigmoid(),
            )
        else:
            # 1x1 mixes channels at each location, 3x3 folds in neighbouring context so a
            # selected cell's gradient also lifts its neighbours' scores -- which is what
            # keeps never-selected regions from being stranded under hard selection.
            self.score_head = nn.Sequential(
                nn.Conv2d(vision_dim, 256, kernel_size=1),
                nn.GELU(),
                nn.Conv2d(256, 1, kernel_size=3, padding=1),
            )

        if self.embed_coords:
            self.coord_encoder = nn.Sequential(
                nn.Linear(2, 256),
                nn.ReLU(),
                nn.Linear(256, vision_dim),
            )

    def forward(self, feature_map, noise=None):
        # `noise` is accepted for signature compatibility; neither strategy uses it.
        B, C, H, W = feature_map.shape  # noqa: N806
        if H != W:
            s = min(H, W)
            feature_map = F.adaptive_avg_pool2d(feature_map, (s, s))
            B, C, H, W = feature_map.shape  # noqa: N806

        if self.vtp_type == VTP_TYPE_ORIGINAL:
            return self._forward_original(feature_map, B, H, W)
        return self._forward_conv2d(feature_map, B, C, H, W)

    def _forward_original(self, feature_map, B, H, W):  # noqa: N803
        global_feat = feature_map.mean(dim=(2, 3))
        pred_coords = self.scout_mlp(global_feat).view(B, self.num_tokens, 2)
        grid_coords = pred_coords * 2.0 - 1.0

        raw_sampled_feats = (
            F.grid_sample(feature_map, grid_coords.unsqueeze(1), align_corners=False, mode="bilinear")
            .squeeze(2)
            .transpose(1, 2)
        )
        final_feats = raw_sampled_feats

        if self.embed_coords:
            coord_emb = self.coord_encoder(pred_coords)
            final_feats = raw_sampled_feats + coord_emb

        return final_feats

    def _forward_conv2d(self, feature_map, B, C, H, W):  # noqa: N803
        num_cells = H * W
        if self.num_tokens > num_cells:
            # Silently clamping would emit fewer tokens than the processor reserves
            # placeholders for, and the image tokens would scatter into the language
            # sequence misaligned -- no error, just a broken model.
            raise ValueError(
                f"num_tokens={self.num_tokens} exceeds the {H}x{W}={num_cells} pooled grid; "
                "the processor would reserve more image placeholders than the backbone emits."
            )

        flat = feature_map.flatten(2).transpose(1, 2)  # (B, HW, C)
        logits = self.score_head(feature_map).flatten(1)  # (B, HW)
        idx = logits.topk(self.num_tokens, dim=1).indices  # (B, K), distinct by construction

        # Straight-through: the forward value is exactly the gathered feature (the factor
        # is 1), while the backward pass routes gradient into score_head as
        # d(log w_sel)/d(logits), which is bounded by [-1, 1] since
        # d(log softmax_i)/d(logit_j) = delta_ij - w_j. The normalisation is needed, not
        # just the selected logits: without the competing term the scores diverge.
        # No temperature: topk is invariant to monotone rescaling, so tau would only
        # scale the gradient, which duplicates the final conv's own weight scale.
        #
        # Computed in the log domain, NOT as `w_sel / w_sel.detach()` on softmax outputs.
        # topk keeps K of HW cells, so the lowest-ranked KEPT cell sits near the bottom of
        # the distribution: at K=156 of 196 its weight is exp(-(logit range)). Once that
        # range passes ~110 the weight underflows to exactly 0 in bfloat16, and the ratio
        # becomes 0/0 = NaN -- which is what made every conv2d run read `loss:nan grdn:nan`
        # from step 1. log_softmax has no such floor (a 1e-40 weight is just -92.0), and
        # `x - x.detach()` is exactly 0 for any magnitude, so exp() returns exactly 1.0.
        # Verified equivalent: forward matches the plain gather bit-for-bit, and the
        # gradients of the two forms agree to 1.8e-15 in float64.
        log_w = torch.log_softmax(logits, dim=1)
        log_w_sel = torch.gather(log_w, 1, idx).unsqueeze(-1)  # (B, K, 1)
        feats = torch.gather(flat, 1, idx.unsqueeze(-1).expand(-1, -1, C))
        feats = feats * torch.exp(log_w_sel - log_w_sel.detach())

        if self.embed_coords:
            # topk orders by score, so token order varies per frame; the position has to
            # be injected explicitly rather than implied by sequence order.
            ys = torch.div(idx, W, rounding_mode="floor").to(feats.dtype) / max(H - 1, 1)
            xs = (idx % W).to(feats.dtype) / max(W - 1, 1)
            feats = feats + self.coord_encoder(torch.stack([xs, ys], dim=-1))

        return feats
