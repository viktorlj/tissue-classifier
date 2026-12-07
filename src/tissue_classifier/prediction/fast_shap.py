"""Fast exact incremental pre-activation SHAP engine & CNA window grouping for TOPO v2.0.

Key exact algorithmic speedup (zero approximation error vs full forward pass):
  In all 40 networks of DifferentiableBlend (2x RealMLP + 2x TabM across 5 folds x 2 arms),
  every operation preceding the first activation is strictly per-feature followed by a linear sum:
    - RealMLP: Bias -> Scale -> smooth_clip(3) -> PLREmbeddingsCosBias(k+1 ch) -> Scale -> Linear(W0)
    - TabM:    TorchQuantileTransform -> ScaleEnsemble(K=32) -> Linear(W0)

  For any antithetic PermutationSHAP chain over V varying units and B background donors:
    1. Run per-feature transforms (PLR embeddings / TorchQuantileTransform) ONCE on B+1 rows.
    2. Compute initial donor pre-activations h_bg and foreground pre-activation h_fg ONCE.
    3. Along each permutation, flipping one unit updates h^(1) incrementally by its pre-activation
       delta (single vector add for RealMLP; L2-cached rank-1/small-block update for TabM),
       skipping invariant donor-unit pairs where delta == 0, and evaluating only the small
       post-layer-0 MLP tail.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import torch
from torch import nn

from ..preprocessing.cna import ACROCENTRIC_CHROMS, HG19_CENTROMERES
from .predictor import DifferentiableBlend, _RealMLPRuntimeWrapper, _TabMRuntimeWrapper

SHAPGroupingMode = Literal["cna_arms_focal", "cna_arms", "none"]
CNA_FOCAL_RESIDUAL_THRESHOLD = 1.0


@dataclass
class SHAPGroupingSchema:
    """Disjoint partition of union features into SHAP explanation units."""

    mode: SHAPGroupingMode
    unit_names: list[str]
    unit_coord_map: np.ndarray          # int64, shape (W_total,) -> unit index [0..U-1]
    unit_display_values: np.ndarray     # float32, shape (U,)
    unit_members: list[list[int]]       # union feature indices per unit
    n_focal_bins: int
    n_cna_arms: int


def _parse_cna_bin_feature(feature_name: str) -> Optional[tuple[str, str, int, int, str]]:
    """Parse CNA_bin__chr{c}_{s}_{e} or CNA_zbin__chr{c}_{s}_{e} (and __missing).

    Returns (kind, chrom_no_prefix, start, end, locus_key) or None.
    """
    base = feature_name[:-9] if feature_name.endswith("__missing") else feature_name
    if base.startswith("CNA_bin__chr"):
        kind = "bin"
        payload = base[len("CNA_bin__") :]
    elif base.startswith("CNA_zbin__chr"):
        kind = "zbin"
        payload = base[len("CNA_zbin__") :]
    else:
        return None
    parts = payload.split("_")
    if len(parts) != 3 or not parts[0].startswith("chr"):
        return None
    chrom = parts[0][3:]
    if chrom not in HG19_CENTROMERES:
        return None
    try:
        start = int(parts[1])
        end = int(parts[2])
    except ValueError:
        return None
    return kind, chrom, start, end, payload


def _assign_cna_arm(chrom: str, start: int, end: int) -> str:
    """Assign hg19 10 Mb bin to its canonical chromosome arm (e.g. 'chr1p', 'chr14q')."""
    if chrom in ACROCENTRIC_CHROMS:
        return f"chr{chrom}q"
    mid = 0.5 * (start + end)
    arm_letter = "p" if mid < HG19_CENTROMERES[chrom] else "q"
    return f"chr{chrom}{arm_letter}"


def build_shap_grouping(
    union_features: list[str],
    union_coord_map: np.ndarray,
    fg_union_display: np.ndarray,
    mode: SHAPGroupingMode = "cna_arms_focal",
    focal_z_threshold: float = CNA_FOCAL_RESIDUAL_THRESHOLD,
) -> SHAPGroupingSchema:
    """Build a 100% disjoint partition of union features for coherent SHAP masking.

    Modes:
      - 'none': Raw union features (identity partition).
      - 'cna_arms': Merge 10 Mb CNA_bin + CNA_zbin features into canonical chromosome arms
        (CNA_arm__chr{c}{p|q}); keep all non-bin features (mutations, SVs, SBS-6, clinical,
        CNA summary stats) individual.
      - 'cna_arms_focal': Same as 'cna_arms', except any 10 Mb locus whose sample Z-score
        deviates from its arm mean by > focal_z_threshold stays as a paired focal unit
        (CNA_focal__chr{c}_{s}_{e} combining its CNA_bin + CNA_zbin) so focal amplifications
        and deep deletions remain visible at 10 Mb resolution.
    """
    cmap = np.asarray(union_coord_map, dtype=np.int64)
    disp = np.asarray(fg_union_display, dtype=np.float32)
    n_union = len(union_features)

    if mode == "none":
        return SHAPGroupingSchema(
            mode="none",
            unit_names=list(union_features),
            unit_coord_map=cmap.copy(),
            unit_display_values=disp.copy(),
            unit_members=[[i] for i in range(n_union)],
            n_focal_bins=0,
            n_cna_arms=0,
        )

    # First pass: parse 10 Mb CNA bin features and collect arm z-scores
    parsed: list[Optional[tuple[str, str, int, int, str]]] = [
        _parse_cna_bin_feature(fn) for fn in union_features
    ]
    has_any_cna_bins = any(p is not None for p in parsed)
    if not has_any_cna_bins:
        return SHAPGroupingSchema(
            mode=mode,
            unit_names=list(union_features),
            unit_coord_map=cmap.copy(),
            unit_display_values=disp.copy(),
            unit_members=[[i] for i in range(n_union)],
            n_focal_bins=0,
            n_cna_arms=0,
        )

    arm_z_vals: dict[str, list[float]] = {}
    locus_z_val: dict[str, float] = {}
    locus_arm: dict[str, str] = {}

    for idx, info in enumerate(parsed):
        if info is None:
            continue
        kind, chrom, start, end, loc_key = info
        arm = _assign_cna_arm(chrom, start, end)
        locus_arm[loc_key] = arm
        if kind == "zbin" and not union_features[idx].endswith("__missing"):
            val = float(disp[idx])
            if np.isfinite(val):
                arm_z_vals.setdefault(arm, []).append(val)
                locus_z_val[loc_key] = val

    focal_loci: set[str] = set()
    if mode == "cna_arms_focal":
        arm_z_mean = {
            arm: float(np.mean(vals)) for arm, vals in arm_z_vals.items() if len(vals) > 0
        }
        for loc_key, arm in locus_arm.items():
            z_val = locus_z_val.get(loc_key)
            a_mean = arm_z_mean.get(arm)
            if z_val is not None and a_mean is not None:
                if abs(z_val - a_mean) > focal_z_threshold:
                    focal_loci.add(loc_key)

    # Second pass: assign every union feature to exactly one unit
    feat_to_unit_name: list[str] = []
    for idx, fn in enumerate(union_features):
        info = parsed[idx]
        if info is None:
            feat_to_unit_name.append(fn)
        else:
            _kind, chrom, start, end, loc_key = info
            if loc_key in focal_loci:
                feat_to_unit_name.append(f"CNA_focal__{loc_key}")
            else:
                arm = _assign_cna_arm(chrom, start, end)
                feat_to_unit_name.append(f"CNA_arm__{arm}")

    unit_names = sorted(set(feat_to_unit_name))
    u_lookup = {name: i for i, name in enumerate(unit_names)}
    union_to_unit = np.array([u_lookup[name] for name in feat_to_unit_name], dtype=np.int64)
    unit_coord_map = union_to_unit[cmap]

    unit_members: list[list[int]] = [[] for _ in range(len(unit_names))]
    for u_i, g_i in enumerate(union_to_unit):
        unit_members[int(g_i)].append(int(u_i))

    if sum(len(m) for m in unit_members) != n_union:
        raise RuntimeError("Incomplete SHAP feature grouping partition")

    # Compute biologically meaningful display value per unit
    unit_display = np.zeros(len(unit_names), dtype=np.float32)
    n_arms = 0
    n_focal = 0
    for g_i, (uname, members) in enumerate(zip(unit_names, unit_members)):
        if len(members) == 1:
            unit_display[g_i] = disp[members[0]]
        else:
            if uname.startswith("CNA_arm__"):
                n_arms += 1
            elif uname.startswith("CNA_focal__"):
                n_focal += 1
            z_members = [
                m
                for m in members
                if union_features[m].startswith("CNA_zbin__")
                and not union_features[m].endswith("__missing")
            ]
            use = z_members if z_members else members
            unit_display[g_i] = float(np.mean(disp[use]))

    return SHAPGroupingSchema(
        mode=mode,
        unit_names=unit_names,
        unit_coord_map=unit_coord_map,
        unit_display_values=unit_display,
        unit_members=unit_members,
        n_focal_bins=n_focal,
        n_cna_arms=n_arms,
    )


def _is_empty_static_model(mod: nn.Module) -> bool:
    return sum(1 for _ in mod.parameters()) == 0 and sum(1 for _ in mod.buffers()) == 0


def _can_decompose_realmlp(static_model: nn.Module, dynamic_model: nn.Module) -> bool:
    if not _is_empty_static_model(static_model):
        return False
    tfms = getattr(dynamic_model, "tfms", None)
    if tfms is None or len(tfms) < 3:
        return False
    emb_branch = getattr(tfms[0], "layers", None)
    if emb_branch is None or len(emb_branch) < 1:
        return False
    branch0_tfms = getattr(emb_branch[0], "tfms", None)
    if branch0_tfms is None or len(branch0_tfms) < 3:
        return False
    plr = branch0_tfms[2]
    if not (hasattr(plr, "weight_2") and hasattr(plr, "plr_use_densenet")):
        return False
    mlp_tfms = getattr(tfms[2], "tfms", None)
    if mlp_tfms is None or len(mlp_tfms) < 2:
        return False
    l0_tfms = getattr(mlp_tfms[0], "tfms", None)
    if l0_tfms is None or len(l0_tfms) < 4:
        return False
    return (
        hasattr(l0_tfms[0], "scale")
        and hasattr(l0_tfms[1], "weight")
        and hasattr(l0_tfms[1], "factor")
        and hasattr(l0_tfms[2], "bias")
    )


def _can_decompose_tabm(wrapper: _TabMRuntimeWrapper) -> bool:
    tm = wrapper.tabm_model
    if getattr(tm, "num_module", None) is not None or getattr(tm, "cat_module", None) is not None:
        return False
    if getattr(tm, "k", None) is None or getattr(tm, "minimal_ensemble_adapter", None) is None:
        return False
    backbone = getattr(tm, "backbone", None)
    blocks = getattr(backbone, "blocks", None)
    if blocks is None or len(blocks) < 1 or len(blocks[0]) < 1:
        return False
    return isinstance(blocks[0][0], nn.Linear) and hasattr(tm, "output")


def can_use_incremental_engine(blend: DifferentiableBlend) -> bool:
    """Return True if every network in blend supports exact Layer-0 pre-activation decomposition."""
    if blend.is_multiview:
        for vspec, per_fold_arms in zip(blend.view_specs, blend.view_modules):
            vfamily = vspec["family"]
            for mod in per_fold_arms:
                if vfamily == "realmlp":
                    if not isinstance(mod, _RealMLPRuntimeWrapper):
                        return False
                    if not _can_decompose_realmlp(mod.static_model, mod.dynamic_model):
                        return False
                elif vfamily == "tabm":
                    if not isinstance(mod, _TabMRuntimeWrapper):
                        return False
                    if not _can_decompose_tabm(mod):
                        return False
                else:
                    return False
        return True
    else:
        for static_m, dynamic_m in zip(blend.static, blend.dynamic):
            if not _can_decompose_realmlp(static_m, dynamic_m):
                return False
        return True


def _eval_realmlp_network_incremental(
    dynamic_model: nn.Module,
    fg_f: torch.Tensor,            # (D_f,) on device
    bg_f: torch.Tensor,            # (B, D_f) on device
    unit_cols: list[np.ndarray],   # length V: column indices in fold f per varying unit
    unit_varies: np.ndarray,       # bool (B, V): whether donor b varies on unit v in fold f
    perms: list[np.ndarray],       # P permutations of [0..V-1]
    n_classes: int,
    tail_batch_size: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate one RealMLP network across all P permutations using exact Layer-0 cumsum.

    Returns CPU float32 tensors:
      probs_bg:  (B, C)
      probs_fg:  (C,)
      probs_fwd: (P, V-1, B, C)
      probs_bwd: (P, V-1, B, C)
    """
    device = fg_f.device
    B, D = bg_f.shape
    V = len(unit_cols)
    P = len(perms)

    emb_mod = dynamic_model.tfms[0]
    plr_layer = emb_mod.layers[0].tfms[2]
    k_plr = int(plr_layer.weight_2.shape[-1])
    use_densenet = bool(plr_layer.plr_use_densenet)

    mlp = dynamic_model.tfms[2]
    l0 = mlp.tfms[0]
    s0 = l0.tfms[0].scale[0, 0]                       # (E,)
    W0 = l0.tfms[1].weight[0] * l0.tfms[1].factor     # (E, H)
    b0 = l0.tfms[2].bias[0, 0]                        # (H,)
    l0_post = l0.tfms[3:]                             # ParametricActivation + Dropout
    rest_layers = mlp.tfms[1:]
    H = int(W0.shape[1])

    def _run_tail(h: torch.Tensor) -> torch.Tensor:
        out = {"x_cont": h.unsqueeze(0)}
        for layer in l0_post:
            out = layer(out)
        for layer in rest_layers:
            out = layer(out)
        return torch.softmax(out["x_cont"][0], dim=-1)

    # 1. Embed B+1 rows ONCE
    all_x = torch.cat([bg_f, fg_f.unsqueeze(0)], dim=0)  # (B+1, D)
    e_all = emb_mod(
        {
            "x_cont": all_x.unsqueeze(0),
            "x_cat": torch.empty((1, B + 1, 0), dtype=torch.long, device=device),
        }
    )["x_cont"][0]  # (B+1, E)

    W_eff = W0 * s0[:, None]  # (E, H)
    h_all = e_all @ W_eff + b0  # (B+1, H)
    h_bg = h_all[:B]            # (B, H)
    h_fg = h_all[B]             # (H,)

    probs_bg = _run_tail(h_bg).to("cpu")                    # (B, C)
    probs_fg = _run_tail(h_fg.unsqueeze(0))[0].to("cpu")    # (C,)

    if V <= 1:
        empty = torch.empty((P, 0, B, n_classes), dtype=torch.float32)
        return probs_bg, probs_fg, empty, empty.clone()

    # 2. Precompute per-unit pre-activation delta: (B, V, H)
    # Reshape e_all & W_eff into per-feature channel blocks (PLR + optional raw densenet)
    e_plr = e_all[:, : k_plr * D].view(B + 1, D, k_plr)
    W_plr = W_eff[: k_plr * D, :].view(D, k_plr, H)
    if use_densenet:
        e_raw = e_all[:, k_plr * D :].view(B + 1, D, 1)
        W_raw = W_eff[k_plr * D :, :].view(D, 1, H)
        e_feat = torch.cat([e_plr, e_raw], dim=2)  # (B+1, D, k_plr+1)
        W_feat = torch.cat([W_plr, W_raw], dim=1)  # (D, k_plr+1, H)
    else:
        e_feat = e_plr
        W_feat = W_plr

    # Collect unique fold columns appearing in any varying unit
    flat_cols: list[int] = []
    flat_unit_ids: list[int] = []
    for v_i, cols in enumerate(unit_cols):
        if len(cols) > 0:
            for c in cols:
                flat_cols.append(int(c))
                flat_unit_ids.append(v_i)

    delta_unit = torch.zeros((B, V, H), dtype=torch.float32, device=device)
    if flat_cols:
        col_t = torch.tensor(flat_cols, dtype=torch.long, device=device)
        de_c = e_feat[B : B + 1, col_t, :] - e_feat[:B, col_t, :]  # (B, M, C_emb)
        d_c = torch.einsum("bmc,mch->bmh", de_c, W_feat[col_t])    # (B, M, H)
        uid_t = torch.tensor(flat_unit_ids, dtype=torch.long, device=device)
        delta_unit.index_add_(1, uid_t, d_c)

    # 3. Evaluate all P permutations via vectorized cumsum + skipping inactive donors
    probs_fwd = torch.empty((P, V - 1, B, n_classes), dtype=torch.float32)
    probs_bwd = torch.empty((P, V - 1, B, n_classes), dtype=torch.float32)
    probs_fg_exp = probs_fg.unsqueeze(0).expand(B, n_classes)

    for p_idx, perm in enumerate(perms):
        perm_steps = perm[:-1]  # V-1 intermediate steps
        perm_t = torch.from_numpy(perm_steps).to(device=device, dtype=torch.long)
        d_ord = delta_unit[:, perm_t, :]  # (B, V-1, H)
        # Transpose to (V-1, B, H) for step-major layout
        cs = torch.cumsum(d_ord, dim=1).transpose(0, 1)  # (V-1, B, H)
        h_f = h_bg.unsqueeze(0) + cs                     # (V-1, B, H)
        h_b = h_fg.unsqueeze(0).unsqueeze(0) - cs        # (V-1, B, H)

        act_np = unit_varies[:, perm_steps].T  # (V-1, B) bool
        act_t = torch.from_numpy(act_np).to(device=device)

        h_f_act = h_f[act_t]  # (N_act, H)
        h_b_act = h_b[act_t]  # (N_act, H)
        n_act = int(h_f_act.shape[0])

        if n_act > 0:
            pf_chunks = []
            pb_chunks = []
            for st in range(0, n_act, tail_batch_size):
                en = min(st + tail_batch_size, n_act)
                pf_chunks.append(_run_tail(h_f_act[st:en]).to("cpu"))
                pb_chunks.append(_run_tail(h_b_act[st:en]).to("cpu"))
            pf_vals = torch.cat(pf_chunks, dim=0)
            pb_vals = torch.cat(pb_chunks, dim=0)

            act_cpu = torch.from_numpy(act_np)
            probs_fwd[p_idx][act_cpu] = pf_vals
            probs_bwd[p_idx][act_cpu] = pb_vals

        # Forward-fill inactive donor slots from previous step (O(V) tiny copies)
        prev_f = probs_bg
        prev_b = probs_fg_exp
        for t in range(V - 1):
            row_act = act_np[t]
            if not row_act.all():
                inact = torch.from_numpy(~row_act)
                probs_fwd[p_idx, t, inact] = prev_f[inact]
                probs_bwd[p_idx, t, inact] = prev_b[inact]
            prev_f = probs_fwd[p_idx, t]
            prev_b = probs_bwd[p_idx, t]

    return probs_bg, probs_fg, probs_fwd, probs_bwd


def _eval_tabm_network_incremental(
    wrapper: _TabMRuntimeWrapper,
    fg_f: torch.Tensor,            # (D_f,) on device
    bg_f: torch.Tensor,            # (B, D_f) on device
    unit_cols: list[np.ndarray],   # length V: fold column indices per varying unit
    unit_varies: np.ndarray,       # bool (B, V)
    perms: list[np.ndarray],
    n_classes: int,
    tail_batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate one TabM network across all P permutations using exact Layer-0 incremental updates.

    Precomputes TorchQuantileTransform once on B+1 rows, then maintains the (B, K, H) pre-activation
    state incrementally along each permutation with L2-cached rank-1 (single feature) or small-block
    (merged CNA arm) updates while skipping invariant donors.
    """
    device = fg_f.device
    B, D_f = bg_f.shape
    V = len(unit_cols)
    P = len(perms)

    tm = wrapper.tabm_model
    r_mat = tm.minimal_ensemble_adapter.weight  # (K, D_z)
    lin0 = tm.backbone.blocks[0][0]
    W0 = lin0.weight.T.contiguous()             # (D_z, H)
    b0 = lin0.bias                              # (H,)
    blk0_post = tm.backbone.blocks[0][1:]       # ReLU, Dropout
    rest_blocks = tm.backbone.blocks[1:]
    out_layer = tm.output
    avg_logits = wrapper.average_logits

    K = int(r_mat.shape[0])
    H = int(W0.shape[1])

    def _run_tail(h: torch.Tensor) -> torch.Tensor:
        x = h
        for mod in blk0_post:
            x = mod(x)
        for blk in rest_blocks:
            x = blk(x)
        logits_k = out_layer(x).float()
        if avg_logits:
            return torch.softmax(logits_k.mean(dim=1), dim=-1)
        return torch.softmax(logits_k, dim=-1).mean(dim=1)

    # 1. Run TorchQuantileTransform ONCE on B+1 rows
    all_x = torch.cat([bg_f, fg_f.unsqueeze(0)], dim=0)  # (B+1, D_f)
    z_all = torch.index_select(wrapper.qt(all_x), 1, wrapper.col_indices)  # (B+1, D_z)

    # Compute initial donor & foreground pre-activations: (B+1, K, H)
    h_all = (z_all[:, None, :] * r_mat[None, :, :]) @ W0 + b0
    h_bg = h_all[:B]   # (B, K, H)
    h_fg = h_all[B]    # (K, H)

    probs_bg = _run_tail(h_bg).to("cpu")
    probs_fg = _run_tail(h_fg.unsqueeze(0))[0].to("cpu")

    if V <= 1:
        empty = torch.empty((P, 0, B, n_classes), dtype=torch.float32)
        return probs_bg, probs_fg, empty, empty.clone()

    # Map fold input column index -> position in z_all (handling any col_indices subset)
    col_indices_np = wrapper.col_indices.detach().cpu().numpy()
    fold_to_z = np.full(D_f, -1, dtype=np.int64)
    fold_to_z[col_indices_np] = np.arange(len(col_indices_np), dtype=np.int64)

    # Pre-extract per-unit z-deltas, r_mat slices, W0 slices
    dz_all = z_all[B : B + 1, :] - z_all[:B, :]  # (B, D_z)
    unit_z_info: list[Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = []
    unit_eff_varies = np.zeros((B, V), dtype=bool)

    for v_i, cols in enumerate(unit_cols):
        if len(cols) == 0:
            unit_z_info.append(None)
            continue
        z_cols = fold_to_z[cols]
        z_cols = z_cols[z_cols >= 0]
        if len(z_cols) == 0:
            unit_z_info.append(None)
            continue
        z_t = torch.from_numpy(z_cols).to(device=device, dtype=torch.long)
        dz_u = dz_all[:, z_t]  # (B, M)
        # A donor only changes in TabM if its quantile-transformed z actually differs!
        var_b = (dz_u != 0.0).any(dim=1).detach().cpu().numpy() & unit_varies[:, v_i]
        if not var_b.any():
            unit_z_info.append(None)
            continue
        unit_eff_varies[:, v_i] = var_b
        r_u = r_mat[:, z_t]    # (K, M)
        W_u = W0[z_t, :]       # (M, H)
        unit_z_info.append((dz_u, r_u, W_u))

    probs_fwd = torch.empty((P, V - 1, B, n_classes), dtype=torch.float32)
    probs_bwd = torch.empty((P, V - 1, B, n_classes), dtype=torch.float32)
    probs_fg_exp = probs_fg.unsqueeze(0).expand(B, n_classes)

    buf_cap = max(tail_batch_size, 2 * B)
    buf = torch.empty((buf_cap, K, H), dtype=torch.float32, device=device)

    for p_idx, perm in enumerate(perms):
        perm_steps = perm[:-1]
        h_cur_f = h_bg.clone()
        h_cur_b = h_fg.unsqueeze(0).expand(B, K, H).clone()

        buf_pos = 0
        pending: list[tuple[int, np.ndarray, int, int]] = []  # (t, act_idx_np, pos_f, n_act)

        def _flush() -> None:
            nonlocal buf_pos
            if buf_pos == 0:
                return
            out_probs = _run_tail(buf[:buf_pos]).to("cpu")
            for t_slot, act_np_idx, pos_f, n_a in pending:
                idx_t = torch.from_numpy(act_np_idx)
                probs_fwd[p_idx, t_slot, idx_t] = out_probs[pos_f : pos_f + n_a]
                probs_bwd[p_idx, t_slot, idx_t] = out_probs[pos_f + n_a : pos_f + 2 * n_a]
            pending.clear()
            buf_pos = 0

        act_matrix = unit_eff_varies[:, perm_steps].T  # (V-1, B)

        for t, u_idx in enumerate(perm_steps):
            info = unit_z_info[int(u_idx)]
            if info is None:
                continue
            act_np = act_matrix[t]
            act_idx_np = np.flatnonzero(act_np)
            n_act = len(act_idx_np)
            if n_act == 0:
                continue

            dz_u, r_u, W_u = info
            idx_t = torch.from_numpy(act_idx_np).to(device=device, dtype=torch.long)

            if dz_u.shape[1] == 1:
                # Fast L2-cached rank-1 update for single feature:
                # outer(r, W) is (K, H) = 64-96 KB, computed ONCE for all active donors!
                rw = torch.outer(r_u[:, 0], W_u[0])  # (K, H)
                scales = dz_u[idx_t, 0]              # (n_act,)
                delta_act = scales[:, None, None] * rw[None, :, :]
            else:
                # Exact small-block update for merged CNA arm / focal pair (M <= ~40 cols)
                dz_act = dz_u[idx_t, :]  # (n_act, M)
                delta_act = (dz_act[:, None, :] * r_u[None, :, :]) @ W_u  # (n_act, K, H)

            h_cur_f[idx_t] += delta_act
            h_cur_b[idx_t] -= delta_act

            need = 2 * n_act
            if buf_pos + need > buf_cap:
                _flush()
            buf[buf_pos : buf_pos + n_act] = h_cur_f[idx_t]
            buf[buf_pos + n_act : buf_pos + need] = h_cur_b[idx_t]
            pending.append((t, act_idx_np, buf_pos, n_act))
            buf_pos += need

        _flush()

        # Forward-fill unchanged donor probabilities
        prev_f = probs_bg
        prev_b = probs_fg_exp
        for t in range(V - 1):
            row_act = act_matrix[t]
            if not row_act.all():
                inact = torch.from_numpy(~row_act)
                probs_fwd[p_idx, t, inact] = prev_f[inact]
                probs_bwd[p_idx, t, inact] = prev_b[inact]
            prev_f = probs_fwd[p_idx, t]
            prev_b = probs_bwd[p_idx, t]

    return probs_bg, probs_fg, probs_fwd, probs_bwd


def generate_shap_permutations(n_varying: int, n_permutations: int, seed: int) -> list[np.ndarray]:
    """Generate identical permutation sequence to shap.PermutationExplainer(seed=seed)."""
    rng = np.random.RandomState(seed)
    inds = np.arange(n_varying, dtype=np.int64)
    perms: list[np.ndarray] = []
    for _ in range(n_permutations):
        rng.shuffle(inds)
        perms.append(inds.copy())
    return perms


def run_incremental_permutation_shap(
    blend: DifferentiableBlend,
    fg_packed: np.ndarray,
    bg_packed: np.ndarray,
    unit_coord_map: np.ndarray,
    varying_units: np.ndarray,
    n_permutations: int,
    seed: int,
    perms: Optional[list[np.ndarray]] = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact antithetic PermutationSHAP over DifferentiableBlend via Layer-0 pre-activation.

    Returns:
      values:      float64 (V, C) SHAP attributions for varying_units
      base_values: float64 (C,) expected background probability E[f(bg)]
      error_std:   float64 (V, C) std across 2 * n_permutations half-cycles
      fg_pred:     float64 (C,) calibrated foreground prediction
    """
    device = blend.compute_device
    fg = np.asarray(fg_packed, dtype=np.float32)
    bg = np.asarray(bg_packed, dtype=np.float32)
    cmap = np.asarray(unit_coord_map, dtype=np.int64)
    var_units = np.asarray(varying_units, dtype=np.int64)

    B = bg.shape[0]
    V = len(var_units)
    C = len(blend.labels)
    n_folds = len(blend.widths)

    if perms is None:
        perms = generate_shap_permutations(V, n_permutations, seed)
    P = len(perms)

    # Map unit_id -> local varying index [0..V-1] (-1 if invariant)
    max_unit_id = int(max(cmap.max(), var_units.max())) + 1
    unit_to_var = np.full(max_unit_id, -1, dtype=np.int64)
    unit_to_var[var_units] = np.arange(V, dtype=np.int64)

    # Split packed inputs and unit memberships per fold
    fold_fg: list[torch.Tensor] = []
    fold_bg: list[torch.Tensor] = []
    fold_unit_cols: list[list[np.ndarray]] = []
    fold_unit_varies: list[np.ndarray] = []

    offset = 0
    for w in blend.widths:
        fg_f_np = fg[offset : offset + w]
        bg_f_np = bg[:, offset : offset + w]
        cmap_f = cmap[offset : offset + w]
        offset += w

        fold_fg.append(torch.from_numpy(fg_f_np.copy()).to(device=device, dtype=torch.float32))
        fold_bg.append(torch.from_numpy(bg_f_np.copy()).to(device=device, dtype=torch.float32))

        cols_per_v: list[list[int]] = [[] for _ in range(V)]
        v_ids_f = unit_to_var[cmap_f]
        for col_i, v_i in enumerate(v_ids_f):
            if v_i >= 0:
                cols_per_v[int(v_i)].append(col_i)
        cols_arr = [np.asarray(c, dtype=np.int64) for c in cols_per_v]
        fold_unit_cols.append(cols_arr)

        varies_f = np.zeros((B, V), dtype=bool)
        diff_mask = bg_f_np != fg_f_np[None, :]  # (B, w)
        for v_i, cols in enumerate(cols_arr):
            if len(cols) > 0:
                varies_f[:, v_i] = diff_mask[:, cols].any(axis=1)
        fold_unit_varies.append(varies_f)

    # Stream one network at a time, replicating DifferentiableBlend.forward_components exactly
    with torch.no_grad():
        if blend.is_multiview:
            unw_log_bg = torch.zeros((B, C), dtype=torch.float32)
            bal_log_bg = torch.zeros((B, C), dtype=torch.float32)
            unw_log_fg = torch.zeros((C,), dtype=torch.float32)
            bal_log_fg = torch.zeros((C,), dtype=torch.float32)
            unw_log_fwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)
            bal_log_fwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)
            unw_log_bwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)
            bal_log_bwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)

            for w_v, vspec, per_fold_arms in zip(
                blend.view_weights, blend.view_specs, blend.view_modules
            ):
                vfamily = vspec["family"]
                pu_bg = torch.zeros((B, C), dtype=torch.float32)
                pb_bg = torch.zeros((B, C), dtype=torch.float32)
                pu_fg = torch.zeros((C,), dtype=torch.float32)
                pb_fg = torch.zeros((C,), dtype=torch.float32)
                pu_fwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)
                pb_fwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)
                pu_bwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)
                pb_bwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)

                for fold in range(n_folds):
                    for arm_idx, (acc_bg, acc_fg, acc_fwd, acc_bwd) in enumerate(
                        [
                            (pu_bg, pu_fg, pu_fwd, pu_bwd),
                            (pb_bg, pb_fg, pb_fwd, pb_bwd),
                        ]
                    ):
                        net = per_fold_arms[2 * fold + arm_idx]
                        if vfamily == "realmlp":
                            assert isinstance(net, _RealMLPRuntimeWrapper)
                            r_bg, r_fg, r_fwd, r_bwd = _eval_realmlp_network_incremental(
                                net.dynamic_model,
                                fold_fg[fold],
                                fold_bg[fold],
                                fold_unit_cols[fold],
                                fold_unit_varies[fold],
                                perms,
                                C,
                            )
                        else:
                            assert isinstance(net, _TabMRuntimeWrapper)
                            r_bg, r_fg, r_fwd, r_bwd = _eval_tabm_network_incremental(
                                net,
                                fold_fg[fold],
                                fold_bg[fold],
                                fold_unit_cols[fold],
                                fold_unit_varies[fold],
                                perms,
                                C,
                            )
                        acc_bg.add_(r_bg)
                        acc_fg.add_(r_fg)
                        if V > 1:
                            acc_fwd.add_(r_fwd)
                            acc_bwd.add_(r_bwd)

                inv_folds = 1.0 / n_folds
                unw_log_bg.add_(torch.log(torch.clamp(pu_bg * inv_folds, min=1e-12, max=1.0)), alpha=w_v)
                bal_log_bg.add_(torch.log(torch.clamp(pb_bg * inv_folds, min=1e-12, max=1.0)), alpha=w_v)
                unw_log_fg.add_(torch.log(torch.clamp(pu_fg * inv_folds, min=1e-12, max=1.0)), alpha=w_v)
                bal_log_fg.add_(torch.log(torch.clamp(pb_fg * inv_folds, min=1e-12, max=1.0)), alpha=w_v)
                if V > 1:
                    unw_log_fwd.add_(torch.log(torch.clamp(pu_fwd * inv_folds, min=1e-12, max=1.0)), alpha=w_v)
                    bal_log_fwd.add_(torch.log(torch.clamp(pb_fwd * inv_folds, min=1e-12, max=1.0)), alpha=w_v)
                    unw_log_bwd.add_(torch.log(torch.clamp(pu_bwd * inv_folds, min=1e-12, max=1.0)), alpha=w_v)
                    bal_log_bwd.add_(torch.log(torch.clamp(pb_bwd * inv_folds, min=1e-12, max=1.0)), alpha=w_v)

            unw_bg = torch.softmax(unw_log_bg, dim=-1)
            bal_bg = torch.softmax(bal_log_bg, dim=-1)
            unw_fg = torch.softmax(unw_log_fg, dim=-1)
            bal_fg = torch.softmax(bal_log_fg, dim=-1)
            unw_fwd = torch.softmax(unw_log_fwd, dim=-1) if V > 1 else unw_log_fwd
            bal_fwd = torch.softmax(bal_log_fwd, dim=-1) if V > 1 else bal_log_fwd
            unw_bwd = torch.softmax(unw_log_bwd, dim=-1) if V > 1 else unw_log_bwd
            bal_bwd = torch.softmax(bal_log_bwd, dim=-1) if V > 1 else bal_log_bwd
        else:
            # Legacy v1 10-network RealMLP layout
            pu_bg = torch.zeros((B, C), dtype=torch.float32)
            pb_bg = torch.zeros((B, C), dtype=torch.float32)
            pu_fg = torch.zeros((C,), dtype=torch.float32)
            pb_fg = torch.zeros((C,), dtype=torch.float32)
            pu_fwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)
            pb_fwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)
            pu_bwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)
            pb_bwd = torch.zeros((P, max(V - 1, 0), B, C), dtype=torch.float32)
            for fold in range(n_folds):
                for arm_idx, (acc_bg, acc_fg, acc_fwd, acc_bwd) in enumerate(
                    [(pu_bg, pu_fg, pu_fwd, pu_bwd), (pb_bg, pb_fg, pb_fwd, pb_bwd)]
                ):
                    r_bg, r_fg, r_fwd, r_bwd = _eval_realmlp_network_incremental(
                        blend.dynamic[2 * fold + arm_idx],
                        fold_fg[fold],
                        fold_bg[fold],
                        fold_unit_cols[fold],
                        fold_unit_varies[fold],
                        perms,
                        C,
                    )
                    acc_bg.add_(r_bg)
                    acc_fg.add_(r_fg)
                    if V > 1:
                        acc_fwd.add_(r_fwd)
                        acc_bwd.add_(r_bwd)
            inv_folds = 1.0 / n_folds
            unw_bg, bal_bg = pu_bg * inv_folds, pb_bg * inv_folds
            unw_fg, bal_fg = pu_fg * inv_folds, pb_fg * inv_folds
            unw_fwd, bal_fwd = pu_fwd * inv_folds, pb_fwd * inv_folds
            unw_bwd, bal_bwd = pu_bwd * inv_folds, pb_bwd * inv_folds

        # Final arm pooling & vector/temperature calibration
        alpha = blend.alpha_balanced
        vec_a = blend.vec_a.detach().to("cpu") if blend.use_vector_scaling else None
        vec_b = blend.vec_b.detach().to("cpu") if blend.use_vector_scaling else None

        def _pool_and_calibrate(unw: torch.Tensor, bal: torch.Tensor) -> torch.Tensor:
            if blend.pooling == "logit":
                raw = torch.softmax(
                    (1.0 - alpha) * torch.log(torch.clamp(unw, min=1e-12, max=1.0))
                    + alpha * torch.log(torch.clamp(bal, min=1e-12, max=1.0)),
                    dim=-1,
                )
            else:
                raw = (1.0 - alpha) * unw + alpha * bal
            log_raw = torch.log(torch.clamp(raw, min=1e-12, max=1.0))
            if vec_a is not None and vec_b is not None:
                return torch.softmax(log_raw * vec_a + vec_b, dim=-1)
            return torch.softmax(log_raw / blend.temperature, dim=-1)

        cal_bg = _pool_and_calibrate(unw_bg, bal_bg)      # (B, C)
        cal_fg = _pool_and_calibrate(unw_fg, bal_fg)      # (C,)
        cal_fwd = _pool_and_calibrate(unw_fwd, bal_fwd) if V > 1 else None  # (P, V-1, B, C)
        cal_bwd = _pool_and_calibrate(unw_bwd, bal_bwd) if V > 1 else None  # (P, V-1, B, C)

    # Exact float64 antithetic Shapley aggregation matching shap.PermutationExplainer
    base_out = cal_bg.to(torch.float64).mean(dim=0).numpy()  # (C,)
    fg_out = cal_fg.to(torch.float64).numpy()                # (C,)
    fwd_mean = cal_fwd.to(torch.float64).mean(dim=2).numpy() if cal_fwd is not None else None
    bwd_mean = cal_bwd.to(torch.float64).mean(dim=2).numpy() if cal_bwd is not None else None

    history = np.zeros((2 * P, V, C), dtype=np.float64)
    outputs = np.empty((2 * V + 1, C), dtype=np.float64)
    outputs[0] = base_out
    outputs[V] = fg_out
    outputs[2 * V] = base_out

    for p_idx, perm in enumerate(perms):
        if V > 1 and fwd_mean is not None and bwd_mean is not None:
            outputs[1:V] = fwd_mean[p_idx]
            outputs[V + 1 : 2 * V] = bwd_mean[p_idx]
        # Forward pass: outputs[t + 1] - outputs[t]
        history[2 * p_idx, perm] = outputs[1 : V + 1] - outputs[0:V]
        # Antithetic backward pass: outputs[V + t] - outputs[V + t + 1]
        history[2 * p_idx + 1, perm] = outputs[V : 2 * V] - outputs[V + 1 : 2 * V + 1]

    values = history.mean(axis=0)
    error_std = history.std(axis=0)
    return values, base_out, error_std, fg_out
