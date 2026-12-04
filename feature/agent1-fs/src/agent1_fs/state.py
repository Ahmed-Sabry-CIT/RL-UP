"""``fs_agent`` observation assembly and global-importance wiring for ``pi_FS``.

Frozen layout (``docs/INTERFACE_CONTRACT.md``), ``F`` features::

    obs = [ mask(F),
            global importance(F),      # TreeSHAP mean |SHAP|, normalised to sum 1
            redundancy(F),             # mean |corr| with the other features
            t/T, macro-F1, G-Mean, selected-fraction ]     -> 3F + 4, Box[0, 1]

``FeatureObservationBuilder`` reproduces that vector byte-for-byte from the raw
signals, so an agent can be developed and unit-tested without stepping the
environment. ``ImportanceWiring`` adapts any ``importance_provider`` hook
(TreeSHAP from ``feature/xai-shap`` or the built-in gain fallback) to a full-F,
normalised vector for the actor.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

# Repository layout: <repo>/feature/agent1-fs/src/agent1_fs/state.py
_SIBLING_XAI_SRC = Path(__file__).resolve().parents[3] / "xai-shap" / "src"

FS_OBS_SCALARS = ("t_frac", "macro_f1", "gmean", "selected_fraction")
FS_OBS_SCALAR_DIM = len(FS_OBS_SCALARS)


def fs_observation_dim(n_features: int) -> int:
    """``3F + 4`` — the frozen ``fs_agent`` observation width."""
    if int(n_features) < 1:
        raise ValueError("n_features must be >= 1")
    return 3 * int(n_features) + FS_OBS_SCALAR_DIM


def n_features_from_observation(obs: np.ndarray) -> int:
    """Recover ``F`` from an ``fs_agent`` observation, validating the layout."""
    arr = np.asarray(obs)
    if arr.ndim != 1:
        raise ValueError(f"fs observation must be 1-D, got shape {arr.shape}")
    if arr.size <= FS_OBS_SCALAR_DIM or (arr.size - FS_OBS_SCALAR_DIM) % 3:
        raise ValueError(
            f"fs observation width {arr.size} is not 3F+{FS_OBS_SCALAR_DIM}"
        )
    return (arr.size - FS_OBS_SCALAR_DIM) // 3


def _normalise_importance(values: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Clip to non-negative, keep finite, normalise to sum 1 (uniform if all zero)."""
    arr = np.nan_to_num(np.asarray(values, dtype=np.float64).reshape(-1),
                        nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.clip(arr, 0.0, None)
    total = float(arr.sum())
    if total <= 0.0:
        return fallback.astype(np.float32)
    return (arr / total).astype(np.float32)


@dataclass(frozen=True)
class FeatureObservation:
    """Decoded ``fs_agent`` observation, useful for logging and diagnostics."""

    mask: np.ndarray
    importance: np.ndarray
    redundancy: np.ndarray
    t_frac: float
    macro_f1: float
    gmean: float
    selected_fraction: float

    @property
    def n_features(self) -> int:
        return int(self.mask.size)

    @property
    def n_selected(self) -> int:
        return int(self.mask.sum())

    def to_vector(self) -> np.ndarray:
        return np.concatenate([
            self.mask.astype(np.float32),
            self.importance.astype(np.float32),
            self.redundancy.astype(np.float32),
            np.asarray([self.t_frac, self.macro_f1, self.gmean,
                        self.selected_fraction], dtype=np.float32),
        ]).astype(np.float32)


class FeatureObservationBuilder:
    """Builds exactly the ``fs_agent`` observation the environment emits.

    Parameters
    ----------
    redundancy:
        Static ``(F,)`` redundancy block, typically ``RedundancyAnalyzer.score_vector``
        or ``env.redundancy``.
    clip:
        Clip the assembled vector into ``[0, 1]`` (the observation space bounds).
    """

    def __init__(self, redundancy: np.ndarray, *, clip: bool = True) -> None:
        red = np.asarray(redundancy, dtype=np.float32).reshape(-1)
        if red.size < 1:
            raise ValueError("redundancy vector must be non-empty")
        if not np.isfinite(red).all():
            raise ValueError("redundancy vector contains NaN/Inf")
        if red.min() < -1e-6 or red.max() > 1.0 + 1e-6:
            raise ValueError("redundancy values must lie in [0, 1]")
        self.redundancy = np.clip(red, 0.0, 1.0).astype(np.float32)
        self.clip = bool(clip)

    @property
    def n_features(self) -> int:
        return int(self.redundancy.size)

    @property
    def dim(self) -> int:
        return fs_observation_dim(self.n_features)

    def build(
        self,
        mask: np.ndarray,
        importance: np.ndarray,
        *,
        t: int,
        horizon: int,
        macro_f1: float,
        gmean: float,
    ) -> np.ndarray:
        """Assemble ``[mask, importance, redundancy, t/T, F1, G-Mean, sel-frac]``.

        ``importance`` accepts either the full ``(F,)`` vector or the
        sub-vector of length ``mask.sum()`` returned by an ``importance_provider``.
        """
        F = self.n_features
        m = np.asarray(mask, dtype=bool).reshape(-1)
        if m.size != F:
            raise ValueError(f"mask length {m.size} != n_features {F}")
        if horizon <= 0:
            raise ValueError("horizon must be positive")

        imp = np.asarray(importance, dtype=np.float64).reshape(-1)
        if imp.size == F:
            full = np.zeros(F, dtype=np.float64)
            full[m] = imp[m]
            target = m
        elif imp.size == int(m.sum()):
            full = np.zeros(F, dtype=np.float64)
            full[m] = imp
            target = m
        else:
            raise ValueError(
                f"importance length {imp.size} must be F={F} or mask.sum()={int(m.sum())}"
            )
        if target.sum() == 0:
            raise ValueError("mask has no active features")
        uniform = np.zeros(F, dtype=np.float32)
        uniform[m] = 1.0 / max(int(m.sum()), 1)
        full_imp = _normalise_importance(full, uniform)

        t_frac = float(np.clip(t / horizon, 0.0, 1.0))
        obs = np.concatenate([
            m.astype(np.float32),
            full_imp,
            self.redundancy,
            np.asarray([t_frac, macro_f1, gmean, m.sum() / F], dtype=np.float32),
        ]).astype(np.float32)
        if self.clip:
            obs = np.clip(obs, 0.0, 1.0)
        return obs

    def decode(self, obs: np.ndarray) -> FeatureObservation:
        """Split an ``fs_agent`` observation back into named components."""
        arr = np.asarray(obs, dtype=np.float32).reshape(-1)
        F = n_features_from_observation(arr)
        if F != self.n_features:
            raise ValueError(f"observation F={F} != builder F={self.n_features}")
        m = arr[:F] >= 0.5
        imp = arr[F:2 * F]
        red = arr[2 * F:3 * F]
        t_frac, macro_f1, gmean, sel = (float(v) for v in arr[3 * F:])
        return FeatureObservation(
            mask=m, importance=imp.copy(), redundancy=red.copy(), t_frac=t_frac,
            macro_f1=macro_f1, gmean=gmean, selected_fraction=sel,
        )

    def validate(self, obs: np.ndarray) -> None:
        """Raise unless ``obs`` matches the frozen shape and value bounds."""
        arr = np.asarray(obs, dtype=np.float64)
        if arr.shape != (self.dim,):
            raise ValueError(f"expected shape ({self.dim},), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("observation contains NaN/Inf")
        if arr.min() < -1e-6 or arr.max() > 1.0 + 1e-6:
            raise ValueError(
                f"observation out of [0, 1]: min={arr.min():.4f}, max={arr.max():.4f}"
            )


# --------------------------------------------------------------- importance
def _gain_importance(clf: Any, X_sub: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fallback signal: model gain importance, else |corr(feature, label)|."""
    imp = getattr(clf, "feature_importances_", None)
    if imp is not None and len(imp) == X_sub.shape[1]:
        return np.abs(np.asarray(imp, dtype=float))
    yc = np.asarray(y, dtype=float) - np.asarray(y, dtype=float).mean()
    Xc = np.asarray(X_sub, dtype=float) - np.asarray(X_sub, dtype=float).mean(axis=0)
    return np.abs(Xc.T @ yc) / (
        np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc) + 1e-12
    )


def _load_sibling_xai_provider():
    """Import ``TreeSHAPImportanceProvider`` from ``feature/xai-shap``.

    ``feature/xai-shap/src/xai_shap.py`` is a single module with relative imports
    (``from .alignment import ...``), so it cannot be imported as a top-level
    module. We register its ``src`` directory as a synthetic package, exactly as
    that component's own tests do, and load only the online half we need.
    """
    try:
        from xai_shap.online import TreeSHAPImportanceProvider  # type: ignore

        return TreeSHAPImportanceProvider
    except ImportError:
        pass

    if not _SIBLING_XAI_SRC.is_dir():
        raise ImportError(
            "xai_shap is not installed and feature/xai-shap/src was not found"
        )

    import importlib.util
    import types

    pkg = sys.modules.get("xai_shap")
    if pkg is None or not hasattr(pkg, "__path__"):
        pkg = types.ModuleType("xai_shap")
        pkg.__path__ = [str(_SIBLING_XAI_SRC)]  # type: ignore[attr-defined]
        sys.modules["xai_shap"] = pkg

    for name in ("alignment", "online"):
        fqname = f"xai_shap.{name}"
        if fqname in sys.modules:
            continue
        spec = importlib.util.spec_from_file_location(fqname, _SIBLING_XAI_SRC / f"{name}.py")
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {fqname}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[fqname] = module
        spec.loader.exec_module(module)

    return sys.modules["xai_shap.online"].TreeSHAPImportanceProvider


def resolve_importance_provider(backend: str = "auto", **kwargs: Any) -> Callable[..., np.ndarray]:
    """Return a hook with signature ``(clf, X_sub, y, mask) -> ndarray[mask.sum()]``.

    ``backend="shap"`` uses Ziad Khaled's ``TreeSHAPImportanceProvider`` and
    raises if ``feature/xai-shap`` or ``shap`` is unavailable.
    ``backend="auto"`` prefers TreeSHAP and silently falls back to gain
    importance for offline development.
    """
    if backend not in {"auto", "shap", "gain"}:
        raise ValueError("backend must be 'auto', 'shap' or 'gain'")
    if backend in {"auto", "shap"}:
        try:
            if str(_SIBLING_XAI_SRC) not in sys.path and _SIBLING_XAI_SRC.is_dir():
                sys.path.append(str(_SIBLING_XAI_SRC))
            provider = _load_sibling_xai_provider()(**kwargs)
            provider.kind = "tree_shap"
            return provider
        except Exception:
            if backend == "shap":
                raise

    def provider(clf: Any, X_sub: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return _gain_importance(clf, X_sub, y, mask)

    provider.kind = "gain_fallback"
    return provider


class ImportanceWiring:
    """Wraps an ``importance_provider`` and exposes a clean full-F signal.

    Guarantees, enforced on every call:
      * exactly ``mask.sum()`` finite, non-negative values;
      * subspace -> full feature space scatter with zeros on pruned features;
      * normalisation to sum 1 so the actor sees an interpretable distribution;
      * caching of the last full vector for diagnostics (`last_full`).
    """

    def __init__(
        self,
        provider: Callable[..., np.ndarray] | None = None,
        *,
        normalize: bool = True,
    ) -> None:
        self.provider = provider if provider is not None else resolve_importance_provider()
        self.normalize = bool(normalize)
        self.last_full: np.ndarray | None = None
        self.n_calls = 0

    @property
    def backend(self) -> str:
        """``"tree_shap"`` when Ziad Khaled's provider is in use, else the fallback."""
        return str(getattr(self.provider, "kind", type(self.provider).__name__))

    def __call__(self, clf: Any, X_sub: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
        m = np.asarray(mask, dtype=bool).reshape(-1)
        if m.size == 0 or not m.any():
            raise ValueError("mask must activate at least one feature")
        raw = np.asarray(self.provider(clf, X_sub, y, m), dtype=np.float64).reshape(-1)
        k = int(m.sum())
        if raw.size != k:
            raise ValueError(f"importance provider returned {raw.size} values, expected {k}")
        if not np.isfinite(raw).all():
            raise ValueError("importance provider returned NaN/Inf")
        raw = np.clip(raw, 0.0, None)
        if self.normalize:
            total = float(raw.sum())
            raw = raw / total if total > 0 else np.full(k, 1.0 / k)
        full = np.zeros(m.size, dtype=np.float32)
        full[m] = raw.astype(np.float32)
        self.last_full = full
        self.n_calls += 1
        return full

    def subvector(self, clf: Any, X_sub: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """The raw hook output, for passing straight to ``JointFSDAEnv``."""
        self(clf, X_sub, y, mask)
        m = np.asarray(mask, dtype=bool)
        return self.last_full[m].astype(np.float32)
