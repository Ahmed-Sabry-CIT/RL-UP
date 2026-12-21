"""Multi-Method Explainable AI (XAI) for Actual RL Agent Decisions.

Complements ``xai_shap.online`` / ``xai_shap.offline`` (Method 1: TreeSHAP on
the downstream tree classifier) by directly explaining *actual decisions made
by the trained RL agents* (Agent 1 ``pi_FS`` and Agent 2 ``pi_DA``) using
three additional XAI methods:

- Method 2 — **LIME Tabular Explanations** (``LimePolicyExplainer``): local
  interpretable linear surrogate around specific agent observations explaining
  why ``pi_DA`` chose an augmentation strategy and why ``pi_FS`` kept/pruned
  specific features.
- Method 3 — **Integrated Gradients / Saliency Maps** (``PolicySaliencyExplainer``):
  exact white-box gradient attribution through the PyTorch policy/Q-networks
  showing which state inputs drove each agent's decision.
- Method 4 — **Counterfactual Explanations & Rule-Based Surrogate Trees**
  (``CounterfactualPolicyExplainer`` & ``SurrogateRuleExplainer``): finds
  minimal state perturbations that flip an agent's decision, and distills the
  neural RL policy into human-readable ``IF-THEN`` rules with measured fidelity.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    TORCH_AVAILABLE = False

try:
    from lime.lime_tabular import LimeTabularExplainer
    LIME_AVAILABLE = True
except ImportError:  # pragma: no cover
    LimeTabularExplainer = None  # type: ignore
    LIME_AVAILABLE = False


# ----------------------------------------------------- Observation Naming
def da_observation_feature_names(n_clusters: int = 4) -> list[str]:
    """Human-readable names matching ``JointFSDAEnv._da_obs()`` (width 3K+4)."""
    names: list[str] = []
    for k in range(int(n_clusters)):
        names.extend([
            f"cluster_{k}_miss_rate",
            f"cluster_{k}_density",
            f"cluster_{k}_uncertainty_shap",
        ])
    names.extend(["minority_ratio", "synth_fraction", "step_progress", "val_macro_f1"])
    return names


def fs_feature_context_names() -> list[str]:
    """Names of the 7 inputs governing Agent 1's per-feature keep/prune decision."""
    return [
        "currently_selected",
        "global_shap_importance",
        "mean_redundancy",
        "step_progress",
        "val_macro_f1",
        "val_gmean",
        "selected_fraction",
    ]


def format_da_action_label(spec: dict[str, Any]) -> str:
    if spec.get("method") == "none" or spec.get("ratio", 0.0) == 0.0:
        return "NO-OP (none)"
    return f"{spec['method'].upper()} | Cluster {spec['cluster_id']} | ratio={spec['ratio']:.2f}"


# ------------------------------------------- Method 2: LIME for Agent Decisions
@dataclass
class LimeDecisionExplanation:
    agent: str
    decision_label: str
    predicted_prob: float
    top_contributions: list[dict[str, Any]]
    summary_text: str


class LimePolicyExplainer:
    """LIME Tabular explainer for actual ``pi_DA`` and ``pi_FS`` policy decisions."""

    def __init__(self, *, seed: int = 42, num_samples: int = 400) -> None:
        self.seed = int(seed)
        self.num_samples = int(num_samples)

    def _require_lime(self) -> None:
        if not LIME_AVAILABLE:
            raise ImportError("lime package is required; install with `pip install lime`.")

    def explain_da_decision(
        self,
        da_prob_fn: Callable[[np.ndarray], np.ndarray],
        obs_da: np.ndarray,
        background_obs: np.ndarray,
        action_space: Any,
        *,
        n_clusters: int = 4,
        num_features: int = 8,
    ) -> LimeDecisionExplanation:
        """Explain why Agent 2 (``pi_DA``) selected its greedy action for ``obs_da``."""
        self._require_lime()
        x = np.asarray(obs_da, dtype=np.float64).reshape(-1)
        bg = np.asarray(background_obs, dtype=np.float64)
        if bg.ndim == 1:
            bg = bg.reshape(1, -1)
        # Ensure slight non-zero variance in background for LIME discretization
        rng = np.random.default_rng(self.seed)
        if len(bg) < 25:
            jitter = np.clip(bg[rng.integers(0, len(bg), size=40)] + rng.normal(0, 0.03, size=(40, bg.shape[1])), 0.0, 1.0)
            bg = np.vstack([bg, jitter])

        feat_names = da_observation_feature_names(n_clusters)
        probs = np.asarray(da_prob_fn(x.reshape(1, -1)), dtype=np.float64)[0]
        chosen_id = int(np.argmax(probs))
        chosen_prob = float(probs[chosen_id])
        label = format_da_action_label(action_space.decode(chosen_id))

        def binary_target_prob(X_batch: np.ndarray) -> np.ndarray:
            p = np.asarray(da_prob_fn(np.clip(X_batch, 0.0, 1.0)), dtype=np.float64)[:, chosen_id]
            return np.column_stack([1.0 - p, p])

        explainer = LimeTabularExplainer(
            training_data=bg,
            feature_names=feat_names,
            class_names=["Other Action", label],
            mode="classification",
            discretize_continuous=False,
            random_state=self.seed,
        )
        exp = explainer.explain_instance(
            x,
            binary_target_prob,
            labels=(1,),
            num_features=min(num_features, len(feat_names)),
            num_samples=self.num_samples,
        )
        contribs = [
            {
                "feature": fname,
                "state_value": round(float(x[feat_names.index(fname)]), 4) if fname in feat_names else None,
                "lime_weight": round(float(w), 6),
                "direction": "supports_decision" if w >= 0 else "opposes_decision",
            }
            for fname, w in exp.as_list(label=1)
        ]
        top_pos = [c for c in contribs if c["lime_weight"] > 0][:3]
        def _fmt_w(w: float) -> str:
            return f"{w:+.2e}" if 0 < abs(w) < 1e-3 else f"{w:+.3f}"
        drivers = ", ".join(f"{c['feature']}={c['state_value']} ({_fmt_w(c['lime_weight'])})" for c in top_pos) or "balanced state"
        summary = f"Agent 2 chose [{label}] (p={chosen_prob:.3f}) primarily driven by: {drivers}."
        return LimeDecisionExplanation(
            agent="da_agent",
            decision_label=label,
            predicted_prob=round(chosen_prob, 4),
            top_contributions=contribs,
            summary_text=summary,
        )

    def explain_fs_feature_decision(
        self,
        fs_prob_fn: Callable[[np.ndarray], np.ndarray],
        obs_fs: np.ndarray,
        feature_idx: int,
        feature_name: str,
        *,
        num_features: int = 7,
    ) -> LimeDecisionExplanation:
        """Explain why Agent 1 (``pi_FS``) chose KEEP vs PRUNE for ``feature_idx``."""
        self._require_lime()
        base_obs = np.asarray(obs_fs, dtype=np.float64).reshape(-1)
        F = (base_obs.size - 4) // 3
        j = int(feature_idx)
        # 7-D compact local view for feature j: [mask_j, imp_j, red_j, t, f1, gmean, sel_frac]
        x7 = np.array(
            [
                base_obs[j],
                base_obs[F + j],
                base_obs[2 * F + j],
                base_obs[3 * F],
                base_obs[3 * F + 1],
                base_obs[3 * F + 2],
                base_obs[3 * F + 3],
            ],
            dtype=np.float64,
        )
        rng = np.random.default_rng(self.seed + j)
        bg7 = np.clip(
            np.column_stack([
                rng.integers(0, 2, size=80).astype(float),
                rng.uniform(0.0, max(0.25, float(base_obs[F : 2 * F].max()) * 1.5), size=80),
                rng.uniform(0.0, 1.0, size=80),
                rng.uniform(0.0, 1.0, size=80),
                rng.uniform(0.2, 0.95, size=80),
                rng.uniform(0.2, 0.95, size=80),
                rng.uniform(0.2, 1.0, size=80),
            ]),
            0.0,
            1.0,
        )

        def prob_keep_from_7d(X7: np.ndarray) -> np.ndarray:
            batch = np.repeat(base_obs.reshape(1, -1), len(X7), axis=0)
            X7c = np.clip(X7, 0.0, 1.0)
            batch[:, j] = X7c[:, 0]
            batch[:, F + j] = X7c[:, 1]
            batch[:, 2 * F + j] = X7c[:, 2]
            batch[:, 3 * F : 3 * F + 4] = X7c[:, 3:7]
            p_keep = np.asarray(fs_prob_fn(batch), dtype=np.float64)[:, j]
            return np.column_stack([1.0 - p_keep, p_keep])

        p_keep_now = float(prob_keep_from_7d(x7.reshape(1, -1))[0, 1])
        kept = p_keep_now >= 0.5
        decision = f"{'KEEP' if kept else 'PRUNE'} feature '{feature_name}'"
        feat_names = fs_feature_context_names()

        explainer = LimeTabularExplainer(
            training_data=bg7,
            feature_names=feat_names,
            class_names=["PRUNE", "KEEP"],
            mode="classification",
            discretize_continuous=False,
            random_state=self.seed + j,
        )
        exp = explainer.explain_instance(
            x7,
            prob_keep_from_7d,
            labels=(1,),
            num_features=min(num_features, len(feat_names)),
            num_samples=self.num_samples,
        )
        contribs = [
            {
                "feature": fname,
                "state_value": round(float(x7[feat_names.index(fname)]), 4) if fname in feat_names else None,
                "lime_weight": round(float(w), 6),
                "direction": "pushes_keep" if w >= 0 else "pushes_prune",
            }
            for fname, w in exp.as_list(label=1)
        ]
        top_c = sorted(contribs, key=lambda d: abs(d["lime_weight"]), reverse=True)[:3]
        drivers = ", ".join(f"{c['feature']}={c['state_value']} ({c['lime_weight']:+.3f})" for c in top_c)
        summary = f"Agent 1 decided [{decision}] (P(keep)={p_keep_now:.3f}) driven by: {drivers}."
        return LimeDecisionExplanation(
            agent="fs_agent",
            decision_label=decision,
            predicted_prob=round(p_keep_now if kept else 1.0 - p_keep_now, 4),
            top_contributions=contribs,
            summary_text=summary,
        )


# ------------------------------------ Method 3: Integrated Gradients / Saliency
@dataclass
class SaliencyExplanation:
    agent: str
    decision_label: str
    feature_names: list[str]
    attributions: list[float]
    top_drivers: list[dict[str, Any]]


class PolicySaliencyExplainer:
    """White-box Integrated Gradients & Input*Gradient saliency for PyTorch agents."""

    def __init__(self, *, steps: int = 24) -> None:
        self.steps = int(steps)

    def _require_torch(self) -> None:
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for PolicySaliencyExplainer.")

    def explain_da_saliency(
        self,
        trainer: Any,
        obs_da: np.ndarray,
        *,
        n_clusters: int = 4,
    ) -> SaliencyExplanation:
        """Integrated Gradients of log pi_DA(a* | obs_da) w.r.t. obs_da."""
        self._require_torch()
        x = torch.as_tensor(obs_da, dtype=torch.float32)
        baseline = torch.zeros_like(x)
        with torch.no_grad():
            probs = trainer.da_action_probs(x)
            chosen_id = int(probs.argmax().item())
        label = format_da_action_label(trainer.space.decode(chosen_id))

        grads = torch.zeros_like(x)
        for alpha in np.linspace(0.0, 1.0, self.steps + 1)[1:]:
            inp = (baseline + float(alpha) * (x - baseline)).detach().requires_grad_(True)
            p = trainer.da_action_probs(inp)
            score = torch.log(p[chosen_id].clamp_min(1e-8))
            g = torch.autograd.grad(score, inp)[0]
            grads = grads + g
        ig = ((x - baseline) * (grads / self.steps)).detach().cpu().numpy()

        names = da_observation_feature_names(n_clusters)
        order = np.argsort(np.abs(ig))[::-1][:6]
        drivers = [
            {
                "feature": names[int(i)],
                "state_value": round(float(obs_da[int(i)]), 4),
                "attribution": round(float(ig[int(i)]), 6),
            }
            for i in order
        ]
        return SaliencyExplanation(
            agent="da_agent",
            decision_label=label,
            feature_names=names,
            attributions=[round(float(v), 6) for v in ig],
            top_drivers=drivers,
        )

    def explain_fs_saliency(
        self,
        trainer: Any,
        obs_fs: np.ndarray,
        feature_names: Sequence[str],
    ) -> SaliencyExplanation:
        """Aggregate Integrated Gradients of pi_FS over its 3F+4 observation blocks."""
        self._require_torch()
        x = torch.as_tensor(obs_fs, dtype=torch.float32)
        F = (x.numel() - 4) // 3
        baseline = torch.zeros_like(x)
        with torch.no_grad():
            p_keep = trainer.fs_keep_probs(x)
            chosen_mask = (p_keep >= 0.5).float()

        grads = torch.zeros_like(x)
        for alpha in np.linspace(0.0, 1.0, self.steps + 1)[1:]:
            inp = (baseline + float(alpha) * (x - baseline)).detach().requires_grad_(True)
            pk = trainer.fs_keep_probs(inp).clamp(1e-6, 1.0 - 1e-6)
            logp = (chosen_mask * torch.log(pk) + (1.0 - chosen_mask) * torch.log(1.0 - pk)).mean()
            g = torch.autograd.grad(logp, inp)[0]
            grads = grads + g
        ig = ((x - baseline) * (grads / self.steps)).detach().cpu().numpy()

        # Group attributions by interpretable observation channel
        channel_names = [
            "prev_mask_block",
            "global_shap_block",
            "redundancy_block",
            "step_progress",
            "val_macro_f1",
            "val_gmean",
            "selected_fraction",
        ]
        channel_vals = [
            float(np.abs(ig[:F]).sum()),
            float(np.abs(ig[F : 2 * F]).sum()),
            float(np.abs(ig[2 * F : 3 * F]).sum()),
            float(abs(ig[3 * F])),
            float(abs(ig[3 * F + 1])),
            float(abs(ig[3 * F + 2])),
            float(abs(ig[3 * F + 3])),
        ]
        # Also identify top individual features driving the mask via SHAP/redundancy gradients
        per_feat_mag = np.abs(ig[:F]) + np.abs(ig[F : 2 * F]) + np.abs(ig[2 * F : 3 * F])
        top_f = np.argsort(per_feat_mag)[::-1][:6]
        drivers = [
            {
                "feature": str(feature_names[int(i)]),
                "decision": "KEEP" if chosen_mask[int(i)].item() >= 0.5 else "PRUNE",
                "shap_value": round(float(obs_fs[F + int(i)]), 4),
                "redundancy": round(float(obs_fs[2 * F + int(i)]), 4),
                "total_saliency": round(float(per_feat_mag[int(i)]), 6),
            }
            for i in top_f
        ]
        n_kept = int(chosen_mask.sum().item())
        return SaliencyExplanation(
            agent="fs_agent",
            decision_label=f"Selected {n_kept}/{F} features ({100.0 * (1 - n_kept / F):.1f}% pruned)",
            feature_names=channel_names,
            attributions=[round(v, 6) for v in channel_vals],
            top_drivers=drivers,
        )


# --------------------------- Method 4A: Counterfactual Explanations of Agents
@dataclass
class CounterfactualExplanation:
    agent: str
    original_decision: str
    counterfactual_decision: str
    found: bool
    changes: list[dict[str, Any]]
    summary_text: str


class CounterfactualPolicyExplainer:
    """Finds minimal state perturbations that flip an RL agent's actual decision."""

    def explain_fs_counterfactual(
        self,
        fs_prob_fn: Callable[[np.ndarray], np.ndarray],
        obs_fs: np.ndarray,
        feature_idx: int,
        feature_name: str,
    ) -> CounterfactualExplanation:
        """Find minimal change to feature's SHAP importance or redundancy that flips KEEP <-> PRUNE."""
        base = np.asarray(obs_fs, dtype=np.float64).reshape(-1)
        F = (base.size - 4) // 3
        j = int(feature_idx)
        p0 = float(fs_prob_fn(base.reshape(1, -1))[0, j])
        kept0 = p0 >= 0.5
        orig_label = f"{'KEEP' if kept0 else 'PRUNE'} '{feature_name}' (p={p0:.3f})"

        best_cf = None
        best_dist = float("inf")
        # 1-D search over SHAP importance and redundancy, then joint 2-D grid
        imp_grid = np.linspace(0.0, min(1.0, max(0.35, float(base[F : 2 * F].max()) * 3.0)), 41)
        red_grid = np.linspace(0.0, 1.0, 41)

        candidates = []
        for imp_v in imp_grid:
            candidates.append((imp_v, float(base[2 * F + j])))
        for red_v in red_grid:
            candidates.append((float(base[F + j]), red_v))
        for imp_v in np.linspace(0.0, min(1.0, max(0.5, float(base[F : 2 * F].max()) * 4.0)), 15):
            for red_v in np.linspace(0.0, 1.0, 15):
                candidates.append((imp_v, red_v))

        batch = np.repeat(base.reshape(1, -1), len(candidates), axis=0)
        for row_i, (imp_v, red_v) in enumerate(candidates):
            batch[row_i, F + j] = imp_v
            batch[row_i, 2 * F + j] = red_v
        probs = fs_prob_fn(batch)[:, j]

        orig_imp, orig_red = float(base[F + j]), float(base[2 * F + j])
        for row_i, (imp_v, red_v) in enumerate(candidates):
            if (probs[row_i] >= 0.5) != kept0:
                dist = abs(imp_v - orig_imp) + abs(red_v - orig_red)
                if dist < best_dist:
                    best_dist = dist
                    best_cf = (imp_v, red_v, float(probs[row_i]))

        if best_cf is None:
            return CounterfactualExplanation(
                agent="fs_agent",
                original_decision=orig_label,
                counterfactual_decision="No flip within [0, 1] bounds",
                found=False,
                changes=[],
                summary_text=f"Agent 1's decision [{orig_label}] is robust: no perturbation of SHAP/redundancy in [0,1] flipped it.",
            )

        imp_v, red_v, p_new = best_cf
        changes = []
        if abs(imp_v - orig_imp) > 1e-4:
            changes.append({"feature": "global_shap_importance", "from": round(orig_imp, 4), "to": round(imp_v, 4), "delta": round(imp_v - orig_imp, 4)})
        if abs(red_v - orig_red) > 1e-4:
            changes.append({"feature": "mean_redundancy", "from": round(orig_red, 4), "to": round(red_v, 4), "delta": round(red_v - orig_red, 4)})
        cf_label = f"{'KEEP' if not kept0 else 'PRUNE'} '{feature_name}' (p={p_new:.3f})"
        ch_str = " and ".join(f"{c['feature']}: {c['from']} -> {c['to']} ({c['delta']:+.4f})" for c in changes)
        return CounterfactualExplanation(
            agent="fs_agent",
            original_decision=orig_label,
            counterfactual_decision=cf_label,
            found=True,
            changes=changes,
            summary_text=f"Counterfactual: Changing {ch_str} flips Agent 1 from [{orig_label}] to [{cf_label}].",
        )

    def explain_da_counterfactual(
        self,
        da_prob_fn: Callable[[np.ndarray], np.ndarray],
        obs_da: np.ndarray,
        action_space: Any,
        *,
        n_clusters: int = 4,
        seed: int = 42,
    ) -> CounterfactualExplanation:
        """Find minimal perturbation to ``obs_da`` that flips Agent 2's chosen augmentation action."""
        base = np.asarray(obs_da, dtype=np.float64).reshape(-1)
        names = da_observation_feature_names(n_clusters)
        probs0 = da_prob_fn(base.reshape(1, -1))[0]
        a0 = int(np.argmax(probs0))
        orig_label = f"{format_da_action_label(action_space.decode(a0))} (p={probs0[a0]:.3f})"

        best_cf = None
        best_dist = float("inf")
        # 1) Single-feature counterfactual sweep across all 3K+4 state dimensions
        cands = []
        for dim in range(len(base)):
            for val in np.linspace(0.0, 1.0, 25):
                x = base.copy()
                x[dim] = val
                cands.append((x, [dim]))
        # 2) Sparse 2-feature perturbations around base state
        rng = np.random.default_rng(seed)
        for _ in range(400):
            dims = rng.choice(len(base), size=2, replace=False).tolist()
            x = base.copy()
            for d in dims:
                x[d] = float(rng.uniform(0.0, 1.0))
            cands.append((x, dims))

        X_batch = np.stack([c[0] for c in cands], axis=0)
        P_batch = da_prob_fn(X_batch)
        pred_ids = np.argmax(P_batch, axis=1)

        for row_i, (x, dims) in enumerate(cands):
            a_new = int(pred_ids[row_i])
            if a_new != a0:
                dist = float(np.linalg.norm(x - base, ord=1)) + 0.05 * len(dims)
                if dist < best_dist:
                    best_dist = dist
                    best_cf = (x, dims, a_new, float(P_batch[row_i, a_new]))

        if best_cf is None:
            return CounterfactualExplanation(
                agent="da_agent",
                original_decision=orig_label,
                counterfactual_decision="No flip found in local neighborhood",
                found=False,
                changes=[],
                summary_text=f"Agent 2's decision [{orig_label}] remained unchanged across tested state perturbations.",
            )

        x_new, dims, a_new, p_new = best_cf
        changes = [
            {
                "feature": names[d],
                "from": round(float(base[d]), 4),
                "to": round(float(x_new[d]), 4),
                "delta": round(float(x_new[d] - base[d]), 4),
            }
            for d in dims
            if abs(float(x_new[d] - base[d])) > 1e-4
        ]
        cf_label = f"{format_da_action_label(action_space.decode(a_new))} (p={p_new:.3f})"
        ch_str = " and ".join(f"{c['feature']}: {c['from']} -> {c['to']} ({c['delta']:+.4f})" for c in changes)
        return CounterfactualExplanation(
            agent="da_agent",
            original_decision=orig_label,
            counterfactual_decision=cf_label,
            found=True,
            changes=changes,
            summary_text=f"Counterfactual: Changing {ch_str} flips Agent 2 from [{orig_label}] to [{cf_label}].",
        )


# --------------------------- Method 4B: Rule-Based Surrogate Policy Extraction
@dataclass
class SurrogateRuleReport:
    agent: str
    fidelity: float
    n_samples: int
    tree_depth: int
    rules_text: str


class SurrogateRuleExplainer:
    """Distills trained RL agent policies into human-readable IF-THEN decision trees."""

    def __init__(self, *, max_depth: int = 3, seed: int = 42) -> None:
        self.max_depth = int(max_depth)
        self.seed = int(seed)

    def distill_fs_rules(
        self,
        obs_fs_list: Sequence[np.ndarray],
        masks_list: Sequence[np.ndarray],
    ) -> SurrogateRuleReport:
        """Fit a shallow rule tree predicting Agent 1's per-feature KEEP vs PRUNE decision."""
        rows_X, rows_y = [], []
        for obs, mask in zip(obs_fs_list, masks_list):
            arr = np.asarray(obs, dtype=np.float64).reshape(-1)
            m = np.asarray(mask, dtype=int).reshape(-1)
            F = (arr.size - 4) // 3
            scalars = arr[3 * F : 3 * F + 4]
            for j in range(F):
                rows_X.append([arr[j], arr[F + j], arr[2 * F + j], *scalars])
                rows_y.append(int(m[j]))
        X = np.asarray(rows_X, dtype=np.float64)
        y = np.asarray(rows_y, dtype=int)
        tree = DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.seed)
        tree.fit(X, y)
        fidelity = float(np.mean(tree.predict(X) == y))
        rules = export_text(tree, feature_names=fs_feature_context_names(), decimals=4)
        return SurrogateRuleReport(
            agent="fs_agent",
            fidelity=round(fidelity, 4),
            n_samples=int(len(y)),
            tree_depth=int(tree.get_depth()),
            rules_text=rules,
        )

    def distill_da_rules(
        self,
        obs_da_list: Sequence[np.ndarray],
        action_ids: Sequence[int],
        action_space: Any,
        *,
        n_clusters: int = 4,
    ) -> SurrogateRuleReport:
        """Fit a shallow rule tree predicting Agent 2's augmentation method/action."""
        X = np.asarray(obs_da_list, dtype=np.float64)
        y = np.asarray(action_ids, dtype=int)
        names = da_observation_feature_names(n_clusters)
        tree = DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.seed)
        tree.fit(X, y)
        fidelity = float(np.mean(tree.predict(X) == y))
        rules = export_text(tree, feature_names=names, decimals=4)
        # Annotate class IDs with readable action labels
        unique_classes = sorted(set(y.tolist()))
        legend = "\n".join(f"  class {cid} => {format_da_action_label(action_space.decode(cid))}" for cid in unique_classes)
        return SurrogateRuleReport(
            agent="da_agent",
            fidelity=round(fidelity, 4),
            n_samples=int(len(y)),
            tree_depth=int(tree.get_depth()),
            rules_text=f"Action Legend:\n{legend}\n\nDecision Rules:\n{rules}",
        )


# ----------------------------------------- End-to-End Agent Decision XAI Audit
def plot_agent_xai_panel(
    da_lime: LimeDecisionExplanation,
    da_saliency: SaliencyExplanation,
    fs_lime: LimeDecisionExplanation,
    fs_saliency: SaliencyExplanation,
    output_path: str | Path,
    *,
    title: str | None = None,
) -> Path:
    """Save a 2x2 visual panel comparing LIME and Integrated Gradients for both agents."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.6))

    # 1) DA LIME
    ax = axes[0, 0]
    c = da_lime.top_contributions[:8][::-1]
    vals = [d["lime_weight"] for d in c]
    labs = [d["feature"] for d in c]
    colors = ["#2e7d32" if v >= 0 else "#c62828" for v in vals]
    ax.barh(labs, vals, color=colors, alpha=0.85)
    ax.axvline(0.0, color="#333", lw=0.8)
    ax.set_title(f"Method 2 (LIME) — Agent 2 (pi_DA)\n{da_lime.decision_label} (p={da_lime.predicted_prob:.2f})", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("LIME Local Weight")
    ax.ticklabel_format(style="sci", axis="x", scilimits=(-2, 2))
    ax.grid(axis="x", alpha=0.25)

    # 2) DA Integrated Gradients Saliency
    ax = axes[0, 1]
    d_sal = da_saliency.top_drivers[:8][::-1]
    s_vals = [d["attribution"] for d in d_sal]
    s_labs = [d["feature"] for d in d_sal]
    s_colors = ["#1565c0" if v >= 0 else "#ef6c00" for v in s_vals]
    ax.barh(s_labs, s_vals, color=s_colors, alpha=0.85)
    ax.axvline(0.0, color="#333", lw=0.8)
    ax.set_title(f"Method 3 (Integrated Gradients) — Agent 2 (pi_DA)\n{da_saliency.decision_label}", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("IG Attribution on log pi_DA(a*|o)")
    ax.grid(axis="x", alpha=0.25)

    # 3) FS LIME
    ax = axes[1, 0]
    fc = fs_lime.top_contributions[:7][::-1]
    f_vals = [d["lime_weight"] for d in fc]
    f_labs = [d["feature"] for d in fc]
    f_colors = ["#2e7d32" if v >= 0 else "#c62828" for v in f_vals]
    ax.barh(f_labs, f_vals, color=f_colors, alpha=0.85)
    ax.axvline(0.0, color="#333", lw=0.8)
    ax.set_title(f"Method 2 (LIME) — Agent 1 (pi_FS)\n{fs_lime.decision_label}", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("LIME Weight on P(KEEP)")
    ax.grid(axis="x", alpha=0.25)

    # 4) FS Integrated Gradients Channel Saliency
    ax = axes[1, 1]
    ch_order = np.argsort(fs_saliency.attributions)
    ax.barh(
        [fs_saliency.feature_names[i] for i in ch_order],
        [fs_saliency.attributions[i] for i in ch_order],
        color="#6a1b9a",
        alpha=0.85,
    )
    ax.set_title(f"Method 3 (Integrated Gradients) — Agent 1 (pi_FS)\n{fs_saliency.decision_label}", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Total |IG| Attribution by Observation Channel")
    ax.grid(axis="x", alpha=0.25)

    for a in axes.flat:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    fig.suptitle(title or "Explainable AI Audit of Actual RL Agent Decisions (LIME + Integrated Gradients)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def explain_trained_marl_decisions(
    trainer: Any,
    env: Any,
    feature_names: Sequence[str],
    output_dir: str | Path,
    *,
    dataset_label: str = "dataset",
    n_rollout_episodes: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Methods 2 (LIME), 3 (Integrated Gradients), 4 (Counterfactuals + Rule Tree)
    on actual decisions made by a trained MARL agent pair in ``env``.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    trainer.eval_mode()

    obs_fs_hist, obs_da_hist, mask_hist, aid_hist, step_records = [], [], [], [], []
    for ep in range(n_rollout_episodes):
        obs, _ = env.reset(seed=seed + 500 + ep)
        while env.agents:
            obs_fs = obs["fs_agent"].copy()
            obs_da = obs["da_agent"].copy()
            actions, mask, aid, *_ = trainer.action(obs, deterministic=(ep == 0))
            obs_fs_hist.append(obs_fs)
            obs_da_hist.append(obs_da)
            mask_hist.append(mask.copy())
            aid_hist.append(int(aid))
            nxt, rew, _, _, infos = env.step(actions)
            step_records.append(
                {
                    "episode": ep,
                    "step": int(infos["fs_agent"]["t"]),
                    "macro_f1": float(infos["fs_agent"]["macro_f1"]),
                    "feature_reduction": float(infos["fs_agent"]["feature_reduction"]),
                    "reward": float(rew["fs_agent"]),
                    "da_action_id": int(aid),
                    "da_action_label": format_da_action_label(trainer.space.decode(int(aid))),
                }
            )
            obs = nxt

    # Select the highest-reward actual decision step to explain in detail
    best_step_idx = int(np.argmax([r["reward"] for r in step_records]))
    obs_fs_target = obs_fs_hist[best_step_idx]
    obs_da_target = obs_da_hist[best_step_idx]
    mask_target = mask_hist[best_step_idx]
    F = env.F

    # Pick one high-SHAP KEPT feature and one PRUNED feature to explain for Agent 1
    imp_vec = obs_fs_target[F : 2 * F]
    kept_idx = np.flatnonzero(mask_target >= 0.5)
    pruned_idx = np.flatnonzero(mask_target < 0.5)
    kept_feat = int(kept_idx[np.argmax(imp_vec[kept_idx])]) if len(kept_idx) else 0
    pruned_feat = int(pruned_idx[np.argmin(imp_vec[pruned_idx])]) if len(pruned_idx) else int(np.argmin(imp_vec))

    def fs_prob_fn(X_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return trainer.fs_keep_probs(torch.as_tensor(X_np, dtype=torch.float32)).cpu().numpy()

    def da_prob_fn(X_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return trainer.da_action_probs(torch.as_tensor(X_np, dtype=torch.float32)).cpu().numpy()

    # Method 2: LIME
    lime_exp = LimePolicyExplainer(seed=seed)
    da_lime = lime_exp.explain_da_decision(
        da_prob_fn, obs_da_target, np.asarray(obs_da_hist), trainer.space, n_clusters=env.K
    )
    fs_lime_kept = lime_exp.explain_fs_feature_decision(
        fs_prob_fn, obs_fs_target, kept_feat, str(feature_names[kept_feat])
    )
    fs_lime_pruned = lime_exp.explain_fs_feature_decision(
        fs_prob_fn, obs_fs_target, pruned_feat, str(feature_names[pruned_feat])
    )

    # Method 3: Integrated Gradients Saliency
    sal_exp = PolicySaliencyExplainer(steps=24)
    da_sal = sal_exp.explain_da_saliency(trainer, obs_da_target, n_clusters=env.K)
    fs_sal = sal_exp.explain_fs_saliency(trainer, obs_fs_target, feature_names)

    # Method 4A: Counterfactual Explanations
    cf_exp = CounterfactualPolicyExplainer()
    da_cf = cf_exp.explain_da_counterfactual(da_prob_fn, obs_da_target, trainer.space, n_clusters=env.K, seed=seed)
    fs_cf_kept = cf_exp.explain_fs_counterfactual(fs_prob_fn, obs_fs_target, kept_feat, str(feature_names[kept_feat]))
    fs_cf_pruned = cf_exp.explain_fs_counterfactual(fs_prob_fn, obs_fs_target, pruned_feat, str(feature_names[pruned_feat]))

    # Method 4B: Surrogate Decision-Tree Rules
    rule_exp = SurrogateRuleExplainer(max_depth=3, seed=seed)
    fs_rules = rule_exp.distill_fs_rules(obs_fs_hist, mask_hist)
    da_rules = rule_exp.distill_da_rules(obs_da_hist, aid_hist, trainer.space, n_clusters=env.K)

    panel_path = plot_agent_xai_panel(
        da_lime,
        da_sal,
        fs_lime_kept,
        fs_sal,
        out / "agent_decisions_xai_panel.png",
        title=f"XAI Audit of Actual RL Agent Decisions — {dataset_label} ({trainer.algorithm_name.upper()})",
    )

    report = {
        "dataset": dataset_label,
        "algorithm": trainer.algorithm_name,
        "explained_step": step_records[best_step_idx],
        "n_rollout_steps_analyzed": len(step_records),
        "method_2_lime": {
            "da_agent": asdict(da_lime),
            "fs_agent_kept": asdict(fs_lime_kept),
            "fs_agent_pruned": asdict(fs_lime_pruned),
        },
        "method_3_integrated_gradients_saliency": {
            "da_agent": asdict(da_sal),
            "fs_agent": asdict(fs_sal),
        },
        "method_4_counterfactuals": {
            "da_agent": asdict(da_cf),
            "fs_agent_kept": asdict(fs_cf_kept),
            "fs_agent_pruned": asdict(fs_cf_pruned),
        },
        "method_4_surrogate_rules": {
            "fs_agent": asdict(fs_rules),
            "da_agent": asdict(da_rules),
        },
        "panel_plot": str(panel_path),
    }
    (out / "agent_decisions_xai_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
