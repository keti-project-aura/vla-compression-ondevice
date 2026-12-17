#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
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

"""Drifting loss (torch-only) for the one-step "Drifting" generator objective.

Shared by the MolmoAct2, PI05 and XVLA policies (each wires its own generator
pass; this module is the objective only and depends on nothing but torch).

Faithful structural port of the official JAX `drift_loss` (lambertae/drifting,
`drift_loss.py`) restricted to the surface this integration uses: the model's
own samples serve as the negatives (sibling self-repulsion), so the API takes
only `gen` and `data`. The reference's explicit-negative and per-sample-weight
plumbing is deliberately not carried -- with weights of ones and no explicit
negatives it is numerically the identity, and re-adding it is one concat away.

Layout convention: an optional leading GROUP dim batches independent matching
problems that must NOT share statistics. Within one group, the distance ruler
`scale` and each temperature's force RMS are global scalars; everything else is
local to a single (group, b) matching problem. The MolmoAct2 integration uses
groups = chunk timesteps (per-timestep mode) or one group over the flattened
chunk (flat mode), which makes the two granularities a single code path.

Gradient contract: the drifted goal is frozen (computed under `no_grad`, with
AMP autocast force-disabled -- see `drift_loss_grouped`); gradient flows only
through the live `gen` in the final residual, so minimizing the loss moves each
sample along its own field: `mse(gen, stopgrad(gen + V))`.
"""

import math

import torch
import torch.nn.functional as F  # noqa: N812


def validate_temperatures(temperatures):
    """Return `temperatures` as a tuple of finite positive floats, or raise."""
    try:
        temps = tuple(float(r) for r in temperatures)
    except TypeError as exc:
        raise ValueError("`temperatures` must be a non-empty iterable of finite positive floats.") from exc
    if len(temps) == 0:
        raise ValueError("`temperatures` must contain at least one positive value.")
    for r in temps:
        if not math.isfinite(r) or r <= 0:
            raise ValueError(f"`temperatures` must contain only finite positive values; got {temps}.")
    return temps


def _pairwise_dist(x, y, eps=1e-8):
    """Pairwise L2 distance, [..., N, D] x [..., M, D] -> [..., N, M].

    Exact port of the official JAX cdist (dot-product formula + eps clamp);
    matches the reference kernel rather than `torch.cdist`.
    """
    xy = torch.einsum("...nd,...md->...nm", x, y)
    xx = torch.einsum("...nd,...nd->...n", x, x)
    yy = torch.einsum("...md,...md->...m", y, y)
    sq_dist = xx.unsqueeze(-1) + yy.unsqueeze(-2) - 2 * xy
    return torch.sqrt(torch.clamp(sq_dist, min=eps))


def _drift_goal(gen_detached, data, valid, temps, scale_mode="adaptive"):
    """Drifted targets for a batch of groups. fp32 inputs, runs under no_grad.

    gen_detached: [T, B, C, S] detached samples; data: [T, B, P, S] positives;
    valid: [T, B] float mask; temps: tuple of K temperatures.

    Returns (goal [T, B, C, S], scale_inputs [T], scale [T], energy [K, T]).
    Group statistics (scale, per-temperature force RMS) are masked means over
    each group's valid units. Empty groups get placeholder statistics (scale
    1.0, energy 0.0) and produce garbage-but-finite goal rows; callers exclude
    them via `valid` (their loss units are zeroed).
    """
    c_gen, s_dim = gen_detached.shape[2], gen_detached.shape[3]
    cand = torch.cat([gen_detached, data], dim=2)  # [T, B, Y, S]; siblings first
    y_cand = cand.shape[2]
    v_unit = valid[:, :, None, None]

    # Stage 1: one ruler per group, then express samples and distances in units of it.
    dist = _pairwise_dist(gen_detached, cand)  # [T, B, C, Y]
    pair_count = valid.sum(dim=1) * (c_gen * y_cand)  # [T]
    if scale_mode == "adaptive":
        # Default: masked mean over ALL pair distances, generator included. This is the
        # feedback path that makes the objective scale-free -- if the samples spread out, the
        # ruler grows with them, everything re-normalises, and the loss reports no problem.
        # Measured on a GR00T run: sample_variance 0.024 -> 0.507 over 65k steps while the
        # loss sat flat at ~6.5 the whole way.
        scale = (dist * v_unit).sum(dim=(1, 2, 3)) / pair_count.clamp(min=1.0)
    elif scale_mode == "data":
        # Ruler from the DEMONSTRATIONS only, so it cannot follow the generator. Distances
        # are taken between each group's demo vectors ACROSS the batch: within one
        # observation there is a single positive, so the only data-only spread available is
        # how far apart the demonstrated actions of different observations are. That is a
        # property of the corpus, fixed for a given batch distribution, which is exactly the
        # anchor the adaptive ruler lacks.
        data_pair = _pairwise_dist(data, data)  # [T, B, P, P]
        cross = _pairwise_dist(data.transpose(1, 2), data.transpose(1, 2))  # [T, P, B, B]
        # Use the across-batch spread; fall back to the in-group one if B == 1.
        scale = cross.mean(dim=(1, 2, 3)) if data.shape[1] > 1 else data_pair.mean(dim=(1, 2, 3))
    else:
        raise ValueError(f"unknown scale_mode={scale_mode!r}; expected 'adaptive' or 'data'.")
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    scale_inputs = torch.clamp(scale / (s_dim**0.5), min=1e-3)

    gen_scaled = gen_detached / scale_inputs[:, None, None, None]
    cand_scaled = cand / scale_inputs[:, None, None, None]
    dist_normed = dist / torch.clamp(scale, min=1e-3)[:, None, None, None]

    # Mask gen self-connections (added to the NORMALIZED distance, so the
    # masking strength scales with the temperature).
    self_mask = F.pad(torch.eye(c_gen, device=dist.device, dtype=dist.dtype), (0, y_cand - c_gen))
    dist_normed = dist_normed + self_mask * 100.0

    # Stages 2-3, all temperatures at once. [K, T, B, C, Y]:
    # bistochastic affinity (geometric mean of row- and column-softmax), split
    # into the sibling block and the data block, mass-coupled so coefficient
    # rows sum to ~0 and the force is a pure sum of (y - g) displacements.
    r_view = dist_normed.new_tensor(temps).view(-1, 1, 1, 1, 1)
    logits = -dist_normed.unsqueeze(0) / r_view
    aff = torch.sqrt(torch.clamp(logits.softmax(dim=-1) * logits.softmax(dim=-2), min=1e-6))
    aff_sib, aff_data = aff[..., :c_gen], aff[..., c_gen:]
    coeff = torch.cat(
        [-aff_sib * aff_data.sum(dim=-1, keepdim=True), aff_data * aff_sib.sum(dim=-1, keepdim=True)],
        dim=-1,
    )

    # Stage 4: per-(temperature, group) unit-RMS forces, summed over K.
    force = torch.einsum("ktbcy,tbys->ktbcs", coeff, cand_scaled)
    force = force - coeff.sum(dim=-1, keepdim=True) * gen_scaled
    unit_count = valid.sum(dim=1) * (c_gen * s_dim)  # [T]
    energy = (force.square() * v_unit).sum(dim=(2, 3, 4)) / unit_count.clamp(min=1.0)  # [K, T]
    force_rms = torch.sqrt(torch.clamp(energy, min=1e-8))
    drift = (force / force_rms[:, :, None, None, None]).sum(dim=0)  # [T, B, C, S]

    return gen_scaled + drift, scale_inputs, scale, energy


def drift_loss_grouped(gen, data, valid=None, temperatures=(0.02, 0.05, 0.2), scale_mode="adaptive"):
    """Drift loss over a leading group dim; groups have independent statistics.

    Args:
        gen: [T, B, C, S] generated samples (carry gradient). The C siblings of
            each (group, b) matching problem serve as each other's negatives.
        data: [T, B, P, S] data points (the positives), P >= 1.
        valid: optional [T, B] bool. Invalid units are excluded from group
            statistics and contribute exactly zero loss and zero gradient.
        temperatures: bandwidths; each contributes one unit-RMS force.

    Returns:
        loss: [T, B] per-unit drift energy, exactly zero at invalid units.
        info: detached per-group tensors {"scale": [T], "loss_{R}": [T]}.
            Empty groups hold placeholders; average with `valid.any(dim=1)`.
    """
    temps = validate_temperatures(temperatures)
    # At-least-fp32 compute dtype: bf16/fp16 inputs are promoted to fp32; float64
    # inputs (verification/arbitration runs) keep full precision.
    compute_dtype = torch.float64 if gen.dtype == torch.float64 else torch.float32
    gen = gen.to(compute_dtype)
    data = data.to(compute_dtype)
    v = gen.new_ones(gen.shape[:2]) if valid is None else valid.to(gen.dtype)

    # Goal computation (no gradients) -- the drifted target is frozen. Force
    # at-least-fp32 even under AMP autocast: the cdist/softmax/einsum chain is
    # numerically delicate (bf16 shifts per-sample losses by ~1e-1) and the
    # official JAX reference runs it in fp32. The dtype promotion above does
    # not survive autocast on its own (einsum inputs are re-cast on entry),
    # hence the explicit disable.
    with torch.no_grad(), torch.autocast(device_type=gen.device.type, enabled=False):
        goal, scale_inputs, scale, energy = _drift_goal(gen.detach(), data, v, temps, scale_mode)

    # Loss with gradients through gen only (everything above is grad-free).
    # Masking the residual BEFORE squaring keeps invalid units at exactly zero
    # value and zero gradient even if their (excluded) goal rows are extreme.
    gen_scaled = gen / scale_inputs[:, None, None, None]
    diff = (gen_scaled - goal) * v[:, :, None, None]
    loss = diff.square().mean(dim=(-1, -2))  # [T, B]

    info = {"scale": scale}
    for r, e in zip(temps, energy, strict=True):
        info[f"loss_{r}"] = e
    return loss, info


def drift_loss(gen, data, temperatures=(0.02, 0.05, 0.2)):
    """Single-group drift loss: gen [B, C, S], data [B, P, S] -> ([B], info).

    Thin wrapper over `drift_loss_grouped` with one group; info values are
    0-dim detached tensors ("scale" and one "loss_{R}" per temperature).
    """
    loss, info = drift_loss_grouped(gen.unsqueeze(0), data.unsqueeze(0), None, temperatures)
    return loss.squeeze(0), {k: t.squeeze(0) for k, t in info.items()}


def drift_loss_from_samples(
    gen,
    demo,
    temperatures=(0.02, 0.05, 0.2),
    perdim=True,
    scale_mode="adaptive",
    variance_anchor=None,
):
    """Drift loss over one-step samples, plus the usual diagnostics.

    Every policy that carries this objective produces the same two tensors -- G
    one-step samples per observation and the demonstrated chunk -- and then needs
    the identical grouping, reduction and diagnostic bookkeeping. That shared tail
    lives here so each policy only has to supply the samples.

    Args:
        gen: [B, G, chunk, dim] one-step samples; carries gradient. The G siblings
            of an observation are each other's negatives.
        demo: [B, chunk, dim] the demonstrated action chunk.
        temperatures: bandwidths handed to `drift_loss_grouped`.
        perdim: group by action dim (independent statistics per dim) rather than
            over one flattened chunk. Per-dim is the default everywhere because
            action dims live on unrelated scales and sharing a distance ruler
            across them lets the widest dim dominate the matching.
        scale_mode: "adaptive" (default, the published behaviour) measures the distance
            ruler over all pairs including the generator's own samples; "data" measures it
            over the demonstrations only. See `_drift_goal`.
        variance_anchor: optional (weight, target) that adds
            `weight * (sample_variance - target)^2` to the loss. The drift objective is
            scale-free by construction -- force is RMS-normalised per temperature and the
            ruler is data-dependent -- so nothing in it pins the absolute spread of the G
            siblings, and runs wander until they either explode (measured: 0.024 -> 0.507)
            or collapse (measured: 0.876 -> 0.000). This is the missing restoring force.
            One-sided: `target` is a CEILING, so a spread below it is left alone. The
            penalty is quadratic, hence near-silent just above the target and stiff far
            above it, which is why `weight` has to be large to bite at 2x target.

    Returns:
        (loss scalar, detached diagnostics dict).
    """
    if gen.ndim != 4:
        raise ValueError(f"`gen` must be [B, G, chunk, dim], got shape {tuple(gen.shape)}")
    if demo.ndim != 3:
        raise ValueError(f"`demo` must be [B, chunk, dim], got shape {tuple(demo.shape)}")

    gen = gen.to(dtype=torch.float32)
    demo = demo.to(dtype=torch.float32)

    if perdim:
        # Groups = action dims: [dim, B, G, chunk].
        gen_g = gen.permute(3, 0, 1, 2)
        demo_g = demo.permute(2, 0, 1).unsqueeze(2)
    else:
        # One group over the flattened chunk: [1, B, G, chunk * dim].
        gen_g = gen.flatten(2).unsqueeze(0)
        demo_g = demo.flatten(1)[None, :, None, :]

    per_unit, drift_info = drift_loss_grouped(
        gen_g, demo_g, None, tuple(temperatures), scale_mode
    )
    loss = per_unit.mean()

    # Computed WITH gradient, unlike the diagnostic copy below -- the whole point is for the
    # spread to feel a force. Same reduction as the diagnostic so the reported number and
    # the penalised number are the same quantity.
    anchor_term = 0.0
    if variance_anchor is not None:
        w, target = (float(v) for v in variance_anchor)
        if w != 0.0:
            live_var = gen.var(dim=1, unbiased=False).mean()
            # ONE-SIDED: `target` is a ceiling, not a set-point. A two-sided
            # `(var - target)^2` makes the target a FLOOR as well, and there is no evidence
            # 0.024 should be one -- it is simply where exp64 was passing through on its way
            # up. The runs that contracted instead (sample_variance -> 0.000) were stable in
            # the training sense; a near-deterministic generator is not the failure this
            # anchor exists to stop. Measured consequence of getting this wrong: the
            # flow-matching checkpoint starts at 0.002, so a two-sided penalty spends the
            # early run inflating its spread 12x -- manufacturing the very instability being
            # prevented, and showing up as grad norms 4x those of the same init without the
            # anchor.
            penalty = torch.clamp(live_var - target, min=0.0).square()
            loss = loss + w * penalty
            anchor_term = float((w * penalty).detach())

    with torch.no_grad():
        info = {"drift_scale": drift_info["scale"].mean().item()}
        for r in validate_temperatures(temperatures):
            info[f"drift_loss_{r}"] = drift_info[f"loss_{r}"].mean().item()
        # Action-quality proxy, and a mode-collapse detector: if the G siblings
        # collapse onto one point `sample_variance` goes to zero.
        info["centroid_mse"] = (gen.mean(dim=1) - demo).square().mean().item()
        info["sample_variance"] = gen.var(dim=1, unbiased=False).mean().item()
        info["variance_anchor_term"] = anchor_term

    return loss, info
