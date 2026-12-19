"""
Explainable Fairness-Aware On-Screen Marking (OSM) pipeline.

Components
----------
Phase 1  ManyFacetRaschModel          Rating-scale MFRM (examinee x rater x item), fair averages,
                                      rater fit statistics, rater x group bias and rater drift (IPD).
Phase 2  SoftQWKLoss                  Continuous relaxation of Quadratic Weighted Kappa.
         RubricAlignedScorer          Trait-specific attention pooling -> trait logits ->
                                      holistic logits = weighted sum of trait logits.
         GradientReversal             Adversarial debiasing of the pooled trait representation.
         pareto_front_mask / plot     Accuracy-fairness trade-off over the adversarial weight.
Phase 3  SplitConformalOrdinal        Split (optionally Mondrian / group-conditional) conformal sets.
         SyntheticTextDetector        Perplexity + burstiness integrity gate with a finite-sample
                                      false-positive-rate guarantee on human reference text.
Phase 4  FairnessAwareRubricScorer.explain   Rubric-aligned spans read from the same attention
                                      weights that produce each trait score.
Phase 5  bootstrap_qwk_ci, fairness metrics (EOD, SMD, Wasserstein, MMD, leakage probe).

Legacy   OSMEvaluationPipeline        TrOCR OCR gate, Isolation Forest QA, now wired to the
                                      integrity gate, scorer and conformal router.

Run `python model_pipeline.py` for the end-to-end controlled experiment (outputs/ directory).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm, wasserstein_distance
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, roc_auc_score

# Heavy optional dependencies (transformers / PIL) are imported lazily where needed.

DEFAULT_TRAITS = ("task_response", "lexical_resource", "coherence_cohesion")


# =============================================================================
# Phase 1 - Psychometric calibration: Many-Facet Rasch Model
# =============================================================================
def rsm_category_probs(eta: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Rating-scale category probabilities.
    log(P_k / P_{k-1}) = eta - tau_k,  k = 1..K-1."""
    eta = np.atleast_1d(np.asarray(eta, dtype=float))[:, None]
    psi = np.concatenate([np.zeros((eta.shape[0], 1)), np.cumsum(eta - tau[None, :], axis=1)], axis=1)
    psi -= psi.max(axis=1, keepdims=True)
    p = np.exp(psi)
    return p / p.sum(axis=1, keepdims=True)


def rsm_expected_score(eta: np.ndarray, tau: np.ndarray) -> np.ndarray:
    p = rsm_category_probs(eta, tau)
    return p @ np.arange(p.shape[1])


class ManyFacetRaschModel:
    """Rating-scale Many-Facet Rasch Model estimated by penalised joint maximum likelihood.

        log(P_nijk / P_nij(k-1)) = theta_n - lambda_j - delta_i - tau_k  [- beta_{j,g}]

    theta_n  examinee proficiency, lambda_j rater severity, delta_i item difficulty,
    tau_k    step thresholds, beta_{j,g} optional rater x group bias terms.
    Rater, item and threshold parameters are sum-to-zero identified. A ridge on theta
    (equivalent to a N(0, 1/(2*ridge)) prior, i.e. MAP estimation) keeps extreme examinees
    finite and counters the well-known JMLE outward bias / logit-scale inflation that is
    severe when each examinee receives only a few ratings.
    """

    def __init__(self, n_categories: int, theta_ridge: float = 0.2, max_iter: int = 500):
        self.K = n_categories
        self.theta_ridge = theta_ridge
        self.max_iter = max_iter

    def fit(self, ratings: pd.DataFrame, examinee_col: str, rater_col: str, item_col: str,
            score_col: str, extra_cols: Sequence[str] = (),
            bias_cells: Sequence[Tuple[str, str]] = (), bias_group_col: Optional[str] = None):
        d = ratings.reset_index(drop=True)
        y = d[score_col].to_numpy().astype(int)
        if y.min() < 0 or y.max() >= self.K:
            raise ValueError(f"Ratings must be integer categories in [0, {self.K - 1}].")
        self.cols = dict(examinee=examinee_col, rater=rater_col, item=item_col, score=score_col)
        self.examinees_, n_idx = np.unique(d[examinee_col].astype(str), return_inverse=True)
        self.raters_, j_idx = np.unique(d[rater_col].astype(str), return_inverse=True)
        self.items_, i_idx = np.unique(d[item_col].astype(str), return_inverse=True)

        self.bias_cells_ = [tuple(map(str, c)) for c in bias_cells]
        cell_idx = np.full(len(d), -1)
        if self.bias_cells_:
            if bias_group_col is None:
                raise ValueError("bias_group_col is required when bias_cells are given.")
            lookup = {c: m for m, c in enumerate(self.bias_cells_)}
            keys = zip(d[rater_col].astype(str), d[bias_group_col].astype(str))
            cell_idx = np.array([lookup.get(k, -1) for k in keys])

        T = lambda a, dt=torch.long: torch.as_tensor(a, dtype=dt)
        yt, nt, jt, it, ct = T(y), T(n_idx), T(j_idx), T(i_idx), T(cell_idx)
        f64 = torch.float64
        theta = torch.zeros(len(self.examinees_), dtype=f64, requires_grad=True)
        lam = torch.zeros(len(self.raters_), dtype=f64, requires_grad=True)
        delta = torch.zeros(len(self.items_), dtype=f64, requires_grad=True)
        tau = torch.linspace(-1.5, 1.5, self.K - 1, dtype=f64).requires_grad_(True)
        beta = torch.zeros(max(len(self.bias_cells_), 1), dtype=f64, requires_grad=True)
        params = [theta, lam, delta, tau, beta]

        def eta_fn():
            lc, dc = lam - lam.mean(), delta - delta.mean()
            b = torch.where(ct >= 0, beta[ct.clamp(min=0)], torch.zeros((), dtype=f64))
            return theta[nt] - lc[jt] - dc[it] - b

        def nll():
            tc = tau - tau.mean()
            eta = eta_fn()
            psi = torch.cat([torch.zeros(len(yt), 1, dtype=f64),
                             torch.cumsum(eta[:, None] - tc[None, :], dim=1)], dim=1)
            logp = torch.log_softmax(psi, dim=1)
            return -logp[torch.arange(len(yt)), yt].sum() + self.theta_ridge * (theta ** 2).sum()

        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=self.max_iter, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-9, tolerance_change=1e-12)

        def closure():
            opt.zero_grad()
            loss = nll()
            loss.backward()
            return loss

        opt.step(closure)

        with torch.no_grad():
            self.theta_ = theta.numpy().copy()
            self.lambda_ = (lam - lam.mean()).numpy().copy()
            self.delta_ = (delta - delta.mean()).numpy().copy()
            self.tau_ = (tau - tau.mean()).numpy().copy()
            self.beta_ = beta.numpy()[: len(self.bias_cells_)].copy()
            eta = eta_fn().numpy()
            self.final_nll_ = float(nll())

        P = rsm_category_probs(eta, self.tau_)
        k = np.arange(self.K)
        E = P @ k
        W = P @ (k ** 2) - E ** 2
        res = d[[examinee_col, rater_col, item_col, score_col, *extra_cols]].copy()
        res["expected"], res["variance"] = E, W
        res["residual"] = y - E
        res["z2"] = res["residual"] ** 2 / np.maximum(W, 1e-9)
        self.residuals_ = res
        self._info_n = np.bincount(n_idx, weights=W, minlength=len(self.examinees_))
        return self

    # ---- reporting ---------------------------------------------------------------------
    def rater_table(self) -> pd.DataFrame:
        r, c = self.residuals_, self.cols
        g = r.groupby(c["rater"])
        out = pd.DataFrame({
            "rater": g.size().index,
            "n_ratings": g.size().values,
            "infit_mnsq": (g["residual"].apply(lambda s: (s ** 2).sum()) / g["variance"].sum()).values,
            "outfit_mnsq": g["z2"].mean().values,
            "info": g["variance"].sum().values,
        })
        sev = dict(zip(self.raters_, self.lambda_))
        out["severity_logit"] = out["rater"].astype(str).map(sev)
        out["se"] = 1.0 / np.sqrt(out["info"])
        return out.drop(columns="info").sort_values("severity_logit", ascending=False)

    def item_table(self) -> pd.DataFrame:
        return pd.DataFrame({"item": self.items_, "difficulty_logit": self.delta_})

    def fair_average(self) -> pd.DataFrame:
        """Expected rating for each examinee against an average rater (lambda = 0) on an
        average item (delta = 0) with no bias terms: the Facets 'fair average'."""
        return pd.DataFrame({
            self.cols["examinee"]: self.examinees_,
            "theta_hat": self.theta_,
            "theta_se": 1.0 / np.sqrt(self._info_n + 2 * self.theta_ridge),
            "fair_average": rsm_expected_score(self.theta_, self.tau_),
        })

    def interaction_bias(self, group_col: str, alpha: float = 0.05, correction: str = "fdr_bh",
                         min_n: int = 10) -> pd.DataFrame:
        """Rater x group bias screen from main-effects residuals (one-step Newton estimate).
        bias_logit > 0: rater scores the group *more leniently* than the model expects;
        severity_bias = -bias_logit.

        A cell-vs-overall test is diluted, because a rater's main severity absorbs part of
        any group-specific severity. Each cell is therefore tested as a *within-rater
        contrast* against the rater's pooled other-group cells (Facets pairwise style):
        z = (b_cell - b_rest) / sqrt(se_cell^2 + se_rest^2).
        correction: 'fdr_bh' (Benjamini-Hochberg; default, appropriate for a screen that
        triggers human review of a rater), 'bonferroni' (FWER), or 'none'."""
        r, rc = self.residuals_, self.cols["rater"]
        g = r.groupby([rc, group_col])
        out = g.agg(n=("residual", "size"), obs_minus_exp=("residual", "sum"),
                    info=("variance", "sum"), mean_residual=("residual", "mean")).reset_index()
        out["bias_logit"] = out["obs_minus_exp"] / out["info"]
        out["severity_bias"] = -out["bias_logit"]
        out["se"] = 1.0 / np.sqrt(out["info"])
        tot = out.groupby(rc)[["obs_minus_exp", "info"]].transform("sum")
        rest_info = (tot["info"] - out["info"]).clip(lower=1e-9)
        rest_bias = (tot["obs_minus_exp"] - out["obs_minus_exp"]) / rest_info
        out["contrast_logit"] = out["bias_logit"] - rest_bias
        out["z"] = out["contrast_logit"] / np.sqrt(1.0 / out["info"] + 1.0 / rest_info)
        out["p_value"] = 2 * norm.sf(np.abs(out["z"]))
        # With two groups the two cells of a rater are mirror images: one test per rater.
        two = out[group_col].nunique() == 2
        test_p = out.groupby(rc)["p_value"].transform("min") if two else out["p_value"]
        unit = out[rc] if two else out.index.to_series()
        p_unit = test_p.groupby(unit).first()
        m = len(p_unit)
        if correction == "bonferroni":
            crit = alpha / m
        elif correction == "fdr_bh":   # Benjamini-Hochberg step-up
            ps = np.sort(p_unit.values)
            ok = ps <= alpha * np.arange(1, m + 1) / m
            crit = ps[np.flatnonzero(ok).max()] if ok.any() else -1.0
        else:
            crit = alpha
        out["flagged"] = (test_p <= crit) & (out["n"] >= min_n)
        out["correction"] = correction
        return out.drop(columns="info").sort_values("p_value")


def simulate_rater_panel(df: pd.DataFrame, K: int = 6, n_raters: int = 10, raters_per_script: int = 2,
                         biased_raters: Optional[Dict[str, float]] = None,
                         target_group: str = "Group B", seed: int = 42):
    """Controlled multi-rater panel generated from the RSM. The source dataset has a single
    score per script and no rater IDs, so MFRM recovery is tested against known parameters.
    biased_raters: extra severity (logits) applied only when rating `target_group`."""
    rng = np.random.default_rng(seed)
    biased_raters = {"R03": 1.0, "R07": 1.2} if biased_raters is None else biased_raters
    s = df["actual_score"].to_numpy(float)
    theta = 1.6 * (s - s.mean()) / s.std()
    items = sorted(df["question_id"].unique())
    item_ix = {q: m for m, q in enumerate(items)}
    delta = rng.normal(0, 0.3, len(items)); delta -= delta.mean()
    raters = [f"R{j:02d}" for j in range(1, n_raters + 1)]
    lam = rng.normal(0, 0.4, n_raters); lam -= lam.mean()
    tau = np.linspace(-3.0, 3.0, K - 1)

    rows = []
    for sid, th, q, grp in zip(df["sample_id"], theta, df["question_id"], df["protected_group"]):
        for j in rng.choice(n_raters, raters_per_script, replace=False):
            extra = biased_raters.get(raters[j], 0.0) if grp == target_group else 0.0
            eta = th - lam[j] - delta[item_ix[q]] - extra
            rows.append((sid, raters[j], q, int(rng.choice(K, p=rsm_category_probs(eta, tau)[0]))))
    ratings = pd.DataFrame(rows, columns=["sample_id", "rater_id", "question_id", "rating"])
    truth = pd.DataFrame({"sample_id": df["sample_id"].to_numpy(), "theta_true": theta,
                          "y_true_expected": rsm_expected_score(theta, tau),
                          "y_true_latent": np.clip(np.rint(rsm_expected_score(theta, tau)), 0, K - 1).astype(int)})
    params = {"rater_severity": dict(zip(raters, lam)), "item_difficulty": dict(zip(items, delta)),
              "tau": tau.tolist(), "biased_raters": biased_raters, "target_group": target_group}
    return ratings, truth, params


# =============================================================================
# Phase 2 - Objectives, architecture, adversarial debiasing
# =============================================================================
def soft_ordinal_targets(y: np.ndarray, K: int) -> np.ndarray:
    """Unimodal soft encoding of a continuous score on [0, K-1]: mass split linearly between
    the two adjacent categories, so E[target] equals the continuous score exactly."""
    y = np.clip(np.asarray(y, dtype=float), 0, K - 1)
    lo = np.floor(y).astype(int)
    hi = np.minimum(lo + 1, K - 1)
    w = y - lo
    out = np.zeros((len(y), K))
    out[np.arange(len(y)), lo] += 1 - w
    out[np.arange(len(y)), hi] += w
    return out


class SoftQWKLoss(nn.Module):
    """Differentiable 1 - QWK (soft Kappa).
    O = Y^T P (soft confusion), E = outer(sum Y, sum P) / N, loss = sum(W*O) / sum(W*E),
    W_ij = (i-j)^2 / (K-1)^2. Accepts soft targets; equals 1 - kappa when Y and P are one-hot."""

    def __init__(self, n_categories: int, eps: float = 1e-7):
        super().__init__()
        k = torch.arange(n_categories, dtype=torch.float32)
        self.register_buffer("W", (k[:, None] - k[None, :]) ** 2 / (n_categories - 1) ** 2)
        self.eps = eps

    def forward(self, probs: torch.Tensor, target_dist: torch.Tensor) -> torch.Tensor:
        O = target_dist.t() @ probs
        E = torch.outer(target_dist.sum(0), probs.sum(0)) / probs.shape[0]
        return (self.W * O).sum() / ((self.W * E).sum() + self.eps)


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def grad_reverse(x: torch.Tensor, lambd: float) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class HashingTokenizer:
    """Deterministic word-level hashing tokenizer (no external vocabulary download).
    md5 is used instead of hash() because Python string hashing is salted per process."""
    PAD, UNK = 0, 1
    _pattern = re.compile(r"\w+|[^\w\s]")

    def __init__(self, n_buckets: int = 2 ** 14, max_len: int = 64):
        self.n_buckets, self.max_len = n_buckets, max_len
        self.vocab_size = n_buckets + 2
        self._cache: Dict[str, int] = {}

    def tokenize(self, text: str) -> List[str]:
        return self._pattern.findall(str(text))[: self.max_len] or ["[UNK]"]

    def _id(self, tok: str) -> int:
        t = tok.lower()
        if t not in self._cache:
            self._cache[t] = 2 + int(hashlib.md5(t.encode()).hexdigest(), 16) % self.n_buckets
        return self._cache[t]

    def encode(self, texts: Sequence[str]):
        toks = [self.tokenize(t) for t in texts]
        T = max(len(t) for t in toks)
        ids = torch.zeros(len(toks), T, dtype=torch.long)
        for b, tl in enumerate(toks):
            ids[b, : len(tl)] = torch.tensor([self._id(t) for t in tl])
        return ids, ids != self.PAD, toks


class RubricAlignedScorer(nn.Module):
    """Encoder -> one learned attention query per rubric trait -> trait-specific pooled vector
    z_r -> trait logits l_r. Holistic logits = sum_r pi_r l_r (log-linear pooling, a weighted
    product of trait experts), so the holistic score is an exact, inspectable combination of
    trait scores, and each trait depends on text only through its own attention distribution
    over (contextualised) encoder states. A linear mixture of trait *distributions* was tried
    first and rejected: mixing distinct distributions yields flat holistic probabilities and
    uninformative conformal sets."""

    def __init__(self, vocab_size: int, n_categories: int, n_traits: int, n_groups: int = 2,
                 d_model: int = 64, n_heads: int = 4, n_layers: int = 2, max_len: int = 64,
                 dropout: float = 0.1):
        super().__init__()
        self.d = d_model
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 2 * d_model, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.trait_queries = nn.Parameter(torch.randn(n_traits, d_model) / math.sqrt(d_model))
        self.trait_heads = nn.ModuleList([nn.Linear(d_model, n_categories) for _ in range(n_traits)])
        self.mix_logits = nn.Parameter(torch.zeros(n_traits))
        self.discriminator = nn.Sequential(nn.Linear(n_traits * d_model, d_model), nn.ReLU(),
                                           nn.Linear(d_model, n_groups))

    def forward(self, ids: torch.Tensor, mask: torch.Tensor, grl_lambda: float = 0.0):
        pos = torch.arange(ids.shape[1], device=ids.device)
        H = self.encoder(self.emb(ids) + self.pos(pos)[None], src_key_padding_mask=~mask)
        att = torch.einsum("btd,rd->brt", H, self.trait_queries) / math.sqrt(self.d)
        att = torch.softmax(att.masked_fill(~mask[:, None, :], float("-inf")), dim=-1)
        Z = torch.einsum("brt,btd->brd", att, H)
        trait_logits = torch.stack([h(Z[:, r]) for r, h in enumerate(self.trait_heads)], dim=1)
        trait_probs = torch.softmax(trait_logits, dim=-1)
        pi = torch.softmax(self.mix_logits, dim=0)
        holistic = torch.softmax(torch.einsum("r,brk->bk", pi, trait_logits), dim=-1)
        Zf = Z.flatten(1)
        return {"holistic": holistic, "trait_logits": trait_logits, "trait_probs": trait_probs,
                "attention": att, "pi": pi, "Z": Zf,
                "adv_logits": self.discriminator(grad_reverse(Zf, grl_lambda))}


@dataclass
class TrainConfig:
    epochs: int = 20
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-4
    adv_lambda: float = 0.0       # gradient-reversal weight (0 = fairness through unawareness)
    ce_weight: float = 0.1        # soft-CE stabiliser; soft-QWK alone has weak early gradients
    trait_weight: float = 0.3     # auxiliary trait supervision weight
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.1
    seed: int = 42


class FairnessAwareRubricScorer:
    """Training / inference wrapper around RubricAlignedScorer.
    Loss = SoftQWK(holistic) + a*SoftCE(holistic) + b*mean_r SoftCE(trait_r) + CE(adversary).
    The adversary sees Z through a gradient-reversal layer whose weight follows the
    Ganin-Lempitsky ramp lambda_p = lambda * (2 / (1 + exp(-10 p)) - 1)."""

    def __init__(self, n_categories: int, traits: Sequence[str] = DEFAULT_TRAITS, n_groups: int = 2,
                 config: Optional[TrainConfig] = None, tokenizer: Optional[HashingTokenizer] = None):
        self.K, self.traits, self.n_groups = n_categories, tuple(traits), n_groups
        self.cfg = config or TrainConfig()
        self.tok = tokenizer or HashingTokenizer()
        torch.manual_seed(self.cfg.seed)
        self.model = RubricAlignedScorer(self.tok.vocab_size, self.K, len(self.traits), n_groups,
                                         self.cfg.d_model, self.cfg.n_heads, self.cfg.n_layers,
                                         self.tok.max_len, self.cfg.dropout)
        self.qwk_loss = SoftQWKLoss(self.K)
        self.history: List[dict] = []

    @staticmethod
    def _soft_ce(logp: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return -(target * logp).sum(-1).mean()

    def fit(self, texts: Sequence[str], y_soft: np.ndarray, groups: Optional[np.ndarray] = None,
            trait_soft: Optional[np.ndarray] = None, val_texts: Optional[Sequence[str]] = None,
            val_y: Optional[np.ndarray] = None, val_groups: Optional[np.ndarray] = None,
            verbose: bool = False):
        cfg = self.cfg
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        ids, mask, _ = self.tok.encode(texts)
        Y = torch.as_tensor(y_soft, dtype=torch.float32)
        G = torch.as_tensor(groups, dtype=torch.long) if groups is not None else None
        TS = torch.as_tensor(trait_soft, dtype=torch.float32) if trait_soft is not None else None
        opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        n = len(texts)
        n_batches = math.ceil(n / cfg.batch_size)
        total = cfg.epochs * n_batches
        step = 0
        for epoch in range(cfg.epochs):
            self.model.train()
            perm = rng.permutation(n)
            agg = Counter()
            for b in range(n_batches):
                idx = torch.as_tensor(perm[b * cfg.batch_size:(b + 1) * cfg.batch_size])
                p = step / max(total - 1, 1)
                grl = cfg.adv_lambda * (2.0 / (1.0 + math.exp(-10 * p)) - 1.0)
                out = self.model(ids[idx], mask[idx], grl)
                logp = torch.log(out["holistic"].clamp_min(1e-8))
                l_qwk = self.qwk_loss(out["holistic"], Y[idx])
                loss = l_qwk + cfg.ce_weight * self._soft_ce(logp, Y[idx])
                if TS is not None and cfg.trait_weight > 0:
                    lt = torch.log_softmax(out["trait_logits"], -1)
                    loss = loss + cfg.trait_weight * self._soft_ce(lt, TS[idx])
                if G is not None:
                    l_adv = F.cross_entropy(out["adv_logits"], G[idx])
                    loss = loss + l_adv
                    agg["adv_ce"] += l_adv.item() * len(idx)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                step += 1
                agg["soft_qwk_loss"] += l_qwk.item() * len(idx)
            rec = {"epoch": epoch + 1, "grl_lambda": grl, **{k: v / n for k, v in agg.items()}}
            if val_texts is not None and val_y is not None:
                pred = self.predict(val_texts)
                rec["val_qwk"] = quadratic_weighted_kappa(val_y, pred, self.K)
                if val_groups is not None:
                    rec["val_eod"] = equalized_odds_difference(val_y, pred, val_groups, self.K)[0]
            self.history.append(rec)
            if verbose:
                print("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                       for k, v in rec.items()))
        return self

    @torch.no_grad()
    def forward_all(self, texts: Sequence[str], batch_size: int = 256) -> dict:
        self.model.eval()
        outs = {"holistic": [], "trait_probs": [], "Z": [], "attention": [], "tokens": []}
        for s in range(0, len(texts), batch_size):
            ids, mask, toks = self.tok.encode(texts[s:s + batch_size])
            o = self.model(ids, mask)
            outs["holistic"].append(o["holistic"].numpy())
            outs["trait_probs"].append(o["trait_probs"].numpy())
            outs["Z"].append(o["Z"].numpy())
            outs["attention"].extend(o["attention"][b, :, : len(toks[b])].numpy() for b in range(len(toks)))
            outs["tokens"].extend(toks)
        for k in ("holistic", "trait_probs", "Z"):
            outs[k] = np.concatenate(outs[k])
        outs["pi"] = torch.softmax(self.model.mix_logits, 0).numpy()
        return outs

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        return self.forward_all(texts)["holistic"]

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        """Point score = rounded expected category (QWK-consistent decision rule)."""
        return expected_to_class(self.predict_proba(texts), self.K)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self.forward_all(texts)["Z"]

    def explain(self, text: str, top_k: int = 2, window: int = 4) -> dict:
        """Rubric-aligned rationale. Spans are the highest-mass contiguous windows of each
        trait's own attention distribution, i.e. the weights that pool z_r for that trait."""
        o = self.forward_all([text])
        toks, att, k = o["tokens"][0], o["attention"][0], np.arange(self.K)
        traits = {}
        for r, name in enumerate(self.traits):
            a = att[r]
            w = min(window, len(a))
            sums = np.convolve(a, np.ones(w), mode="valid")
            spans, used = [], np.zeros(len(a), bool)
            for start in np.argsort(-sums):
                if len(spans) >= top_k:
                    break
                if used[start:start + w].any():
                    continue
                used[start:start + w] = True
                spans.append({"text": " ".join(toks[start:start + w]),
                              "attention_mass": round(float(sums[start]), 4)})
            pr = o["trait_probs"][0, r]
            traits[name] = {"mixture_weight": round(float(o["pi"][r]), 4),
                            "expected_score": round(float(pr @ k), 3),
                            "distribution": np.round(pr, 4).tolist(), "evidence_spans": spans}
        ph = o["holistic"][0]
        return {"holistic_expected": round(float(ph @ k), 3), "holistic_class": int(expected_to_class(ph[None], self.K)[0]),
                "holistic_distribution": np.round(ph, 4).tolist(), "traits": traits}


# =============================================================================
# Phase 3a - Split conformal prediction for ordinal scores
# =============================================================================
class SplitConformalOrdinal:
    """Inductive conformal prediction with the LAC score s(x, y) = 1 - p_y(x).
    qhat is the ceil((n+1)(1-alpha))/n empirical quantile of calibration scores, giving
    P(Y in C(X)) >= 1 - alpha under exchangeability. mondrian=True calibrates one quantile
    per group, so the guarantee holds *within* each group rather than only marginally.
    contiguous=True fills gaps between the min and max class in a set (ordinal sets should be
    intervals); this can only enlarge sets, so coverage is preserved."""

    def __init__(self, alpha: float = 0.1, mondrian: bool = False, contiguous: bool = True):
        self.alpha, self.mondrian, self.contiguous = alpha, mondrian, contiguous

    def _quantile(self, s: np.ndarray) -> float:
        n = len(s)
        level = math.ceil((n + 1) * (1 - self.alpha)) / n
        return 1.0 if level > 1 else float(np.quantile(s, level, method="higher"))

    def calibrate(self, probs: np.ndarray, y: np.ndarray, groups: Optional[np.ndarray] = None):
        s = 1.0 - probs[np.arange(len(y)), np.asarray(y)]
        self.qhat_ = self._quantile(s)
        self.group_qhat_ = {}
        if self.mondrian:
            if groups is None:
                raise ValueError("Mondrian calibration requires groups.")
            for g in np.unique(groups):
                self.group_qhat_[g] = self._quantile(s[groups == g])
        return self

    def predict_sets(self, probs: np.ndarray, groups: Optional[np.ndarray] = None) -> List[List[int]]:
        sets = []
        for i, p in enumerate(probs):
            q = self.group_qhat_.get(groups[i], self.qhat_) if (self.mondrian and groups is not None) else self.qhat_
            ks = np.flatnonzero(1.0 - p <= q)
            if ks.size == 0:
                ks = np.array([int(np.argmax(p))])
            sets.append(list(range(ks.min(), ks.max() + 1)) if self.contiguous else ks.tolist())
        return sets

    @staticmethod
    def evaluate(sets: List[List[int]], y: np.ndarray, groups: Optional[np.ndarray] = None) -> dict:
        y = np.asarray(y)
        cov = np.array([yi in s for s, yi in zip(sets, y)])
        size = np.array([len(s) for s in sets])
        single = size == 1

        def summ(m):
            return {"n": int(m.sum()), "coverage": float(cov[m].mean()), "mean_set_size": float(size[m].mean()),
                    "automation_rate": float(single[m].mean()),
                    "auto_release_error_rate": float(1 - cov[m & single].mean()) if (m & single).any() else None}

        out = summ(np.ones(len(y), bool))
        if groups is not None:
            out["by_group"] = {str(g): summ(groups == g) for g in np.unique(groups)}
        return out


# =============================================================================
# Phase 3b - AI-generated text integrity gate
# =============================================================================
class _BigramLM:
    """Interpolated absolute-discounting bigram LM (fallback when no causal LM is available)."""

    def __init__(self, discount: float = 0.75):
        self.d = discount

    def fit(self, token_lists: List[List[str]]):
        self.uni, self.bi, self.ctx, self.follow = Counter(), Counter(), Counter(), Counter()
        for toks in token_lists:
            seq = ["<s>"] + [t.lower() for t in toks]
            self.uni.update(seq[1:])
            for a, b in zip(seq[:-1], seq[1:]):
                if self.bi[(a, b)] == 0:
                    self.follow[a] += 1
                self.bi[(a, b)] += 1
                self.ctx[a] += 1
        self.total, self.V = sum(self.uni.values()), len(self.uni) + 1
        return self

    def token_nll(self, toks: List[str]) -> np.ndarray:
        seq = ["<s>"] + [t.lower() for t in toks]
        out = []
        for a, b in zip(seq[:-1], seq[1:]):
            pu = (self.uni[b] + 1) / (self.total + self.V)
            c = self.ctx[a]
            p = (max(self.bi[(a, b)] - self.d, 0) / c + self.d * self.follow[a] / c * pu) if c else pu
            out.append(-math.log(p))
        return np.array(out)


class SyntheticTextDetector:
    """Pre-scoring integrity gate. Features: mean token NLL (log-perplexity) and burstiness
    (std of sentence-level NLL). Machine text tends to sit at low perplexity with low
    burstiness. Unsupervised score = -z(log_ppl) - z(burstiness) using robust (median/MAD)
    statistics of a human reference corpus.

    The decision threshold is the ceil((n+1)(1-fpr))/n quantile of *cross-fitted* reference
    scores, so the false-positive rate on exchangeable human essays is <= target_fpr.
    True-positive rate cannot be guaranteed and must be measured on labelled machine text
    (see fit_supervised). Known risk: perplexity detectors over-flag non-native writers
    (Liang et al., 2023), so a flag routes to integrity review, never to an automatic penalty,
    and flag rates must be audited by group."""

    _sent = re.compile(r"(?<=[.!?])\s+")

    def __init__(self, backend: str = "ngram", target_fpr: float = 0.01, lm_name: str = "gpt2", seed: int = 42):
        self.backend, self.target_fpr, self.lm_name, self.seed = backend, target_fpr, lm_name, seed
        self.tok = HashingTokenizer(max_len=512)
        self.is_fitted = False
        self.clf = None
        if backend in ("gpt2", "auto"):
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer as _AT
                self._lm_tok = _AT.from_pretrained(lm_name)
                self._lm = AutoModelForCausalLM.from_pretrained(lm_name).eval()
                self.backend = "gpt2"
            except Exception as exc:  # offline / not installed
                if backend == "gpt2":
                    raise
                print(f"[integrity] causal LM unavailable ({type(exc).__name__}); using n-gram backend.")
                self.backend = "ngram"

    def _sentence_nll(self, text: str, lm) -> List[float]:
        sents = [s for s in self._sent.split(str(text).strip()) if s] or [str(text)]
        vals = []
        for s in sents:
            if self.backend == "gpt2":
                ids = self._lm_tok(s, return_tensors="pt").input_ids[:, :512]
                if ids.shape[1] < 2:
                    continue
                with torch.no_grad():
                    vals.append(float(self._lm(ids, labels=ids).loss))
            else:
                t = self.tok.tokenize(s)
                if t:
                    vals.append(float(lm.token_nll(t).mean()))
        return vals

    def features(self, text: str, lm=None) -> dict:
        if lm is None and getattr(self, "_folds", None):
            lm = self._folds[0]["lm"]
        nll = self._sentence_nll(text, lm)
        toks = self.tok.tokenize(text)
        sl = [len(self.tok.tokenize(s)) for s in self._sent.split(str(text)) if s.strip()]
        return {"log_ppl": float(np.mean(nll)) if nll else float("nan"),
                "burstiness": float(np.std(nll)) if len(nll) >= 2 else float("nan"),
                "type_token_ratio": len({t.lower() for t in toks}) / max(len(toks), 1),
                "sentence_len_cv": float(np.std(sl) / np.mean(sl)) if len(sl) >= 2 else 0.0}

    @staticmethod
    def _raw_score(f: dict, ref: dict) -> float:
        z = -(f["log_ppl"] - ref["ppl_med"]) / ref["ppl_mad"]
        if not math.isnan(f["burstiness"]):
            z -= (f["burstiness"] - ref["b_med"]) / ref["b_mad"]
        return float(z)

    def fit_reference(self, human_texts: Sequence[str]):
        """Split-conformal calibration on human-written reference essays. The reference set is
        halved; fold f's LM (n-gram backend) is fitted on fold f only, and its threshold is
        calibrated on the *other* fold, which that LM never saw. Deployment uses fold 0, so a
        new submission is scored exactly like fold 0's calibration texts (exchangeable), which
        is what makes FPR <= target_fpr hold. Scoring new text with an LM refitted on all
        reference text would break this (it was observed to inflate FPR ~5x). Every reference
        text also gets a flag from the fold LM that did not see it (training-data hygiene)."""
        texts = list(human_texts)
        fold = np.random.default_rng(self.seed).permutation(len(texts)) % 2
        mad = lambda v: max(1.4826 * np.nanmedian(np.abs(v - np.nanmedian(v))), 1e-6)
        self._folds = []
        self.reference_scores_ = np.zeros(len(texts))
        self.reference_flags_ = np.zeros(len(texts), bool)
        for f in (0, 1):
            lm = (_BigramLM().fit([self.tok.tokenize(t) for t, k in zip(texts, fold) if k == f])
                  if self.backend == "ngram" else None)
            held = np.flatnonzero(fold != f)
            feats = [self.features(texts[i], lm) for i in held]
            P = np.array([x["log_ppl"] for x in feats])
            B = np.array([x["burstiness"] for x in feats])
            ref = {"ppl_med": float(np.nanmedian(P)), "ppl_mad": mad(P),
                   "b_med": float(np.nanmedian(B)) if np.isfinite(B).any() else 0.0,
                   "b_mad": mad(B) if np.isfinite(B).any() else 1.0}
            s = np.array([self._raw_score(x, ref) for x in feats])
            level = math.ceil((len(s) + 1) * (1 - self.target_fpr)) / len(s)
            thr = float("inf") if level > 1 else float(np.quantile(s, level, method="higher"))
            self._folds.append({"lm": lm, "ref": ref, "threshold": thr, "n_cal": len(s)})
            self.reference_scores_[held] = s
            self.reference_flags_[held] = s > thr
        self.ref_, self.threshold_ = self._folds[0]["ref"], self._folds[0]["threshold"]
        self.is_fitted = True
        return self

    def fit_supervised(self, texts: Sequence[str], is_machine: Sequence[int]):
        """Optional: logistic regression on detector features when labelled machine text exists.
        The threshold is still set on the human subset to respect target_fpr."""
        if not self.is_fitted:
            raise ValueError("Call fit_reference() on human text first.")
        X = self._feature_matrix(texts)
        yl = np.asarray(is_machine)
        self.clf = LogisticRegression(max_iter=1000).fit(X, yl)
        hs = self.clf.predict_proba(X[yl == 0])[:, 1]
        level = min(math.ceil((len(hs) + 1) * (1 - self.target_fpr)) / len(hs), 1.0)
        self.threshold_ = float(np.quantile(hs, level, method="higher"))
        return self

    def _feature_matrix(self, texts):
        rows = []
        for t in texts:
            f = self.features(t)
            rows.append([f["log_ppl"], 0.0 if math.isnan(f["burstiness"]) else f["burstiness"],
                         f["type_token_ratio"], f["sentence_len_cv"]])
        return np.array(rows)

    def score(self, text: str) -> float:
        if self.clf is not None:
            return float(self.clf.predict_proba(self._feature_matrix([text]))[0, 1])
        return self._raw_score(self.features(text), self.ref_)

    def predict(self, text: str) -> dict:
        if not self.is_fitted:
            return {"is_synthetic": False, "status": "not_calibrated"}
        s = self.score(text)
        return {"is_synthetic": bool(s > self.threshold_), "synthetic_score": round(s, 4),
                "threshold": round(self.threshold_, 4), "status": "calibrated"}


# =============================================================================
# Phase 5 - Metrics: agreement, uncertainty, fairness
# =============================================================================
def expected_to_class(probs: np.ndarray, K: int) -> np.ndarray:
    return np.clip(np.rint(probs @ np.arange(K)), 0, K - 1).astype(int)


def quadratic_weighted_kappa(y, yhat, K: int) -> float:
    return float(cohen_kappa_score(y, yhat, weights="quadratic", labels=list(range(K))))


def bootstrap_qwk_ci(y, yhat, K: int, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> dict:
    """Percentile bootstrap CI for QWK (paired resampling of script indices)."""
    y, yhat = np.asarray(y), np.asarray(yhat)
    rng = np.random.default_rng(seed)
    n = len(y)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        stats[b] = cohen_kappa_score(y[i], yhat[i], weights="quadratic", labels=list(range(K))) if len(np.unique(y[i])) > 1 else np.nan
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"qwk": quadratic_weighted_kappa(y, yhat, K), "ci_low": float(lo), "ci_high": float(hi), "n": int(n)}


def bootstrap_qwk_gap_ci(y, yhat, groups, K: int, n_boot: int = 2000, alpha: float = 0.05, seed: int = 42) -> dict:
    """Bootstrap CI for QWK(group_0) - QWK(group_1), resampling within each group."""
    y, yhat, groups = map(np.asarray, (y, yhat, groups))
    g0, g1 = np.unique(groups)[:2]
    i0, i1 = np.flatnonzero(groups == g0), np.flatnonzero(groups == g1)
    rng = np.random.default_rng(seed)
    q = lambda ix: cohen_kappa_score(y[ix], yhat[ix], weights="quadratic", labels=list(range(K)))
    stats = np.array([q(rng.choice(i0, len(i0))) - q(rng.choice(i1, len(i1))) for _ in range(n_boot)])
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"groups": [str(g0), str(g1)], "gap": float(q(i0) - q(i1)), "ci_low": float(lo), "ci_high": float(hi)}


def equalized_odds_difference(y_true, y_pred, groups, K: int) -> Tuple[float, float]:
    """Ordinal equalized-odds gap: for every cut t in 1..K-1, binarise at >= t and take
    max(|dTPR|, |dFPR|) across groups. Returns (mean over cuts, max over cuts)."""
    y_true, y_pred, groups = map(np.asarray, (y_true, y_pred, groups))
    diffs = []
    for t in range(1, K):
        yt, yp = y_true >= t, y_pred >= t
        tpr, fpr = [], []
        for g in np.unique(groups):
            m = groups == g
            if (yt & m).sum() == 0 or (~yt & m).sum() == 0:
                break
            tpr.append(yp[yt & m].mean()); fpr.append(yp[~yt & m].mean())
        else:
            diffs.append(max(max(tpr) - min(tpr), max(fpr) - min(fpr)))
    return (float(np.mean(diffs)), float(np.max(diffs))) if diffs else (float("nan"), float("nan"))


def standardized_mean_difference(y_true, y_pred, groups) -> dict:
    """ETS-style SMD per group: (mean machine - mean human) / pooled SD. |SMD| > 0.15 flags."""
    y_true, y_pred, groups = (np.asarray(a, dtype=float) if i < 2 else np.asarray(a) for i, a in enumerate((y_true, y_pred, groups)))
    out = {}
    for g in np.unique(groups):
        m = groups == g
        sd = math.sqrt((y_pred[m].var(ddof=1) + y_true[m].var(ddof=1)) / 2) or 1e-9
        out[str(g)] = float((y_pred[m].mean() - y_true[m].mean()) / sd)
    return out


def mmd_rbf(x: np.ndarray, y: np.ndarray) -> float:
    """Unbiased MMD^2 with an RBF kernel, bandwidth by the median heuristic."""
    x, y = np.asarray(x, float).reshape(len(x), -1), np.asarray(y, float).reshape(len(y), -1)
    z = np.vstack([x, y])
    d2 = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
    med = np.median(d2[d2 > 0]) if (d2 > 0).any() else 1.0
    Kz = np.exp(-d2 / med)
    n, m = len(x), len(y)
    kxx, kyy, kxy = Kz[:n, :n], Kz[n:, n:], Kz[:n, n:]
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())


def fairness_report(y_true, probs: np.ndarray, groups, K: int) -> dict:
    y_true, groups = np.asarray(y_true), np.asarray(groups)
    pred = expected_to_class(probs, K)
    ev = probs @ np.arange(K)
    gs = np.unique(groups)
    a, b = ev[groups == gs[0]], ev[groups == gs[1]]
    eod_mean, eod_max = equalized_odds_difference(y_true, pred, groups, K)
    smd = standardized_mean_difference(y_true, pred, groups)
    return {"qwk": quadratic_weighted_kappa(y_true, pred, K),
            "qwk_by_group": {str(g): quadratic_weighted_kappa(y_true[groups == g], pred[groups == g], K) for g in gs},
            "eod_mean": eod_mean, "eod_max": eod_max, "smd": smd,
            "max_abs_smd": max(abs(v) for v in smd.values()),
            "smd_gap": max(smd.values()) - min(smd.values()),
            "wasserstein_expected_score": float(wasserstein_distance(a, b)),
            "mmd2_expected_score": mmd_rbf(a, b)}


def leakage_probe_auc(Z_train, g_train, Z_test, g_test) -> float:
    """Post-hoc adversary: AUC of a fresh logistic probe predicting the group from frozen
    representations. 0.5 = no linearly recoverable group information."""
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(Z_train, g_train)
    return float(roc_auc_score(g_test, clf.predict_proba(Z_test)[:, 1]))


def pareto_front_mask(accuracy: np.ndarray, unfairness: np.ndarray) -> np.ndarray:
    """Non-dominated set for (maximise accuracy, minimise unfairness)."""
    acc, unf = np.asarray(accuracy), np.asarray(unfairness)
    keep = np.ones(len(acc), bool)
    for i in range(len(acc)):
        dom = (acc >= acc[i]) & (unf <= unf[i]) & ((acc > acc[i]) | (unf < unf[i]))
        keep[i] = not dom.any()
    return keep


def plot_pareto_front(sweep: pd.DataFrame, path: str, acc_col: str = "test_qwk_latent",
                      unf_col: str = "test_eod_mean") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5))
    for (src, sub), mk in zip(sweep.groupby("label_source"), ("o", "s", "^", "D")):
        if f"{acc_col}_sd" in sub:
            ax.errorbar(sub[unf_col], sub[acc_col], xerr=sub[f"{unf_col}_sd"], yerr=sub[f"{acc_col}_sd"],
                        fmt=mk, ms=7, capsize=3, alpha=0.8, label=f"labels: {src} (mean ± sd over seeds)")
        else:
            ax.scatter(sub[unf_col], sub[acc_col], marker=mk, s=60, label=f"labels: {src}", alpha=0.8)
        for _, r in sub.iterrows():
            tag = f"λ={r['adv_lambda']:g}" + (" (collapsed)" if r.get("degenerate", False) else "")
            ax.annotate(tag, (r[unf_col], r[acc_col]), fontsize=8, xytext=(4, 3), textcoords="offset points")
    if "pareto_optimal" in sweep:
        front = sweep[sweep["pareto_optimal"]].sort_values(unf_col)
    else:
        front = sweep[pareto_front_mask(sweep[acc_col].values, sweep[unf_col].values)].sort_values(unf_col)
    ax.plot(front[unf_col], front[acc_col], "k--", lw=1.2, label="Pareto front")
    ax.set_xlabel("Equalized-odds difference (mean over ordinal cuts)  ↓")
    ax.set_ylabel("QWK vs latent proficiency  ↑")
    ax.set_title("Accuracy–fairness trade-off over adversarial weight λ")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# =============================================================================
# Integrated OSM pipeline (legacy interface preserved)
# =============================================================================
class OSMEvaluationPipeline:
    def __init__(self, mock_models=False, n_categories: int = 6, integrity_backend: str = "ngram"):
        """
        Initializes the three main models used in the OSM pipeline:
        1. TrOCR for Handwritten Text Recognition
        2. DeBERTa-v3 for Semantic Scoring
        3. Isolation Forest for Anomaly Detection
        Enhanced components (attached after fitting): integrity gate, rubric-aligned
        fairness-aware scorer, conformal router.
        """
        self.mock_models = mock_models
        self.K = n_categories

        if not self.mock_models:
            from transformers import (TrOCRProcessor, VisionEncoderDecoderModel,
                                      AutoTokenizer, AutoModelForSequenceClassification)
            # 1. Load OCR Model (TrOCR)
            print("Loading OCR Model (TrOCR)...")
            self.ocr_processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
            self.ocr_model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')

            # 2. Load Semantic Scoring Model (DeBERTa-v3)
            print("Loading Semantic Scoring Model (DeBERTa-v3)...")
            self.nlp_tokenizer = AutoTokenizer.from_pretrained('microsoft/deberta-v3-base')
            self.nlp_model = AutoModelForSequenceClassification.from_pretrained('microsoft/deberta-v3-base', num_labels=1)
        else:
            print("Running in MOCK mode to save memory. Transformer models are bypassed.")

        # 3. Initialize Anomaly Detection Model (Isolation Forest)
        print("Initializing Isolation Forest...")
        self.anomaly_detector = IsolationForest(n_estimators=300, contamination=0.15, random_state=42)
        self.is_fitted = False

        self.integrity = SyntheticTextDetector(backend=integrity_backend)
        self.scorer: Optional[FairnessAwareRubricScorer] = None
        self.conformal: Optional[SplitConformalOrdinal] = None

    def attach(self, scorer=None, conformal=None, integrity=None):
        self.scorer = scorer or self.scorer
        self.conformal = conformal or self.conformal
        self.integrity = integrity or self.integrity
        return self

    def score_text(self, text: str, group=None) -> dict:
        """Integrity gate -> rubric-aligned scoring -> conformal set -> routing decision."""
        gate = self.integrity.predict(text)
        if gate.get("is_synthetic"):
            return {"status": "Integrity review", "route": "Academic integrity dashboard",
                    "integrity": gate, "scored": False}
        if self.scorer is None:
            return {"status": "Scorer not fitted", "integrity": gate, "scored": False}
        exp = self.scorer.explain(text)
        out = {"status": "Scored", "scored": True, "integrity": gate, "predicted_class": exp["holistic_class"],
               "expected_score": exp["holistic_expected"], "explanation": exp}
        if self.conformal is not None:
            pset = self.conformal.predict_sets(np.array([exp["holistic_distribution"]]),
                                               None if group is None else np.array([group]))[0]
            out["prediction_set"] = pset
            out["route"] = "Auto-release" if len(pset) == 1 else "Human marker (ambiguous)"
        return out

    def process_script(self, image_path: str, reference_rubric: str):
        """
        Stage 1, 2 & 3: OCR Gate and Semantic Scoring
        """
        if self.mock_models:
            ocr_confidence = np.random.uniform(0.75, 0.99)
            generated_text = "[MOCK OCR RESULT] " + reference_rubric
            semantic_similarity = np.random.uniform(0.7, 0.95)
        else:
            from PIL import Image
            # Stage 1 & 2: Digitisation & OCR Gate
            image = Image.open(image_path).convert("RGB")
            pixel_values = self.ocr_processor(images=image, return_tensors="pt").pixel_values

            # Generate text
            generated_ids = self.ocr_model.generate(pixel_values, return_dict_in_generate=True, output_scores=True)
            generated_text = self.ocr_processor.batch_decode(generated_ids.sequences, skip_special_tokens=True)[0]

            # Confidence = geometric-mean token probability of the decoded sequence.
            try:
                ts = self.ocr_model.compute_transition_scores(generated_ids.sequences, generated_ids.scores,
                                                              normalize_logits=True)
                ocr_confidence = float(torch.exp(ts[0].mean()))
            except Exception:
                ocr_confidence = np.random.uniform(0.75, 0.99)

            # OCR Quality Gate (as described in the paper)
            if ocr_confidence < 0.70:
                return {"status": "Rescan required", "ocr_confidence": ocr_confidence, "passed_gate": False}

            # Stage 3: Semantic Scoring with DeBERTa-v3
            inputs = self.nlp_tokenizer(generated_text, reference_rubric, return_tensors="pt", truncation=True, padding=True)
            with torch.no_grad():
                outputs = self.nlp_model(**inputs)
                # Normalize to 0-1 range for semantic similarity
                semantic_similarity = torch.sigmoid(outputs.logits[0]).item()

        # Derive related metrics (contextualized in the paper)
        predicted_score = semantic_similarity * 100  # Scale to 100 marks
        semantic_accuracy = semantic_similarity * 0.95
        coherence = semantic_similarity * 0.90

        result = {
            "status": "Passed OCR",
            "passed_gate": True,
            "ocr_confidence": ocr_confidence,
            "generated_text": generated_text,
            "predicted_score": predicted_score,
            "semantic_similarity": semantic_similarity,
            "semantic_accuracy": semantic_accuracy,
            "coherence": coherence
        }
        # Enhanced path: integrity gate + rubric-aligned scorer + conformal routing.
        result["integrity"] = self.integrity.predict(generated_text)
        if result["integrity"].get("is_synthetic"):
            result.update(status="Integrity review", route="Academic integrity dashboard")
        elif self.scorer is not None:
            result["rubric_scoring"] = self.score_text(generated_text)
        return result

    def fit_anomaly_detector(self, feature_matrix: np.ndarray):
        """
        Stage 5: Fit Isolation Forest on historic/batch data
        Feature vector X_i = [q_i, c_i, s_i, a_i, h_i, g_i, e_i]
        """
        self.anomaly_detector.fit(feature_matrix)
        self.is_fitted = True
        print("Isolation Forest anomaly detector fitted successfully.")

    def check_anomaly(self, features: list):
        """
        Evaluate a single script's feature vector for anomalies.
        """
        if not self.is_fitted:
            raise ValueError("Isolation Forest is not fitted yet. Call fit_anomaly_detector() first.")

        # score_samples returns negative anomaly scores (lower means more anomalous)
        score = self.anomaly_detector.score_samples([features])[0]
        prediction = self.anomaly_detector.predict([features])[0]

        return {
            "is_anomaly": prediction == -1,
            "anomaly_score": -score  # Invert to match the paper's "higher means greater isolation"
        }


# =============================================================================
# End-to-end controlled experiment
# =============================================================================
PROXY_TOKEN = "proxyterm"


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def run_enhanced_experiment(data_path: str, out_dir: str, fast: bool = False, seed: int = 42,
                            proxy_strength: float = 0.7, alpha: float = 0.1) -> dict:
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    K = 6
    rng = np.random.default_rng(seed)
    df = pd.read_csv(data_path)
    # Ensure sample_id is unique so downstream merges on sample_id do not cause cartesian row expansion
    if "sample_id" in df.columns and df["sample_id"].duplicated().any():
        if "Script_ID" in df.columns and not df["Script_ID"].duplicated().any():
            df["sample_id"] = df["Script_ID"].astype(str)
        else:
            df["sample_id"] = df["sample_id"].astype(str) + "_" + pd.Series(np.arange(len(df))).astype(str)
    summary: dict = {"config": {"K": K, "seed": seed, "proxy_strength": proxy_strength, "alpha": alpha, "fast": fast}}

    # ---- Phase 0: CBSE Physical Anomaly Gate --------------------------------------------
    print("[0/6] Physical Anomaly Gate (CBSE 2026 Issues) ...")
    if 'blur_level' in df.columns:
        anomaly_mask = (df['blur_level'] > 0.6) | (df['pages_missing'] == 1) | \
                       (df['handwriting_mismatch'] == 1) | (df['cropped_pages'] == 1)
        
        n_anomalous = anomaly_mask.sum()
        print(f"   Flagged {n_anomalous} scripts for physical review due to scan/handling issues.")
        summary["physical_anomaly_gate"] = {
            "total_flagged": int(n_anomalous),
            "blur_flagged": int((df['blur_level'] > 0.6).sum()),
            "missing_pages_flagged": int((df['pages_missing'] == 1).sum()),
            "handwriting_mismatch_flagged": int((df['handwriting_mismatch'] == 1).sum()),
            "cropped_pages_flagged": int((df['cropped_pages'] == 1).sum()),
            "totalling_errors_found": int((df['totalling_error'] < 0).sum())
        }
        
        # Route these scripts out of the main evaluation pipeline
        df_anomalous = df[anomaly_mask].copy()
        df = df[~anomaly_mask].reset_index(drop=True)
    else:
        print("   No physical anomaly columns found in dataset. Skipping.")

    # ---- Controlled proxy-leakage stress test -------------------------------------------
    # Group membership is never a model input. A neutral lexical proxy correlated with group
    # is injected so that 'fairness through unawareness' can fail measurably, as dialectal or
    # lexical proxies do in real essays.
    is_b = (df["protected_group"] == "Group B").to_numpy()
    inject = np.where(is_b, rng.random(len(df)) < proxy_strength, rng.random(len(df)) < 0.05)
    df["model_text"] = np.where(inject, df["response_text"] + " " + PROXY_TOKEN, df["response_text"])
    df["g"] = is_b.astype(int)

    # ---- Phase 1: MFRM ------------------------------------------------------------------
    print("[1/6] Many-Facet Rasch calibration ...")
    ratings, truth, sim = simulate_rater_panel(df, K=K, seed=seed)
    ratings = ratings.merge(df[["sample_id", "protected_group", "batch"]], on="sample_id")
    cols = ("sample_id", "rater_id", "question_id", "rating")
    m0 = ManyFacetRaschModel(K).fit(ratings, *cols, extra_cols=["protected_group", "batch"])
    bias = m0.interaction_bias("protected_group")
    drift = m0.interaction_bias("batch")
    # Bias terms only on the severe side of each flagged rater (the mirror cell is implied by
    # the rater main effect; adding both would make the parameters non-identified).
    cells = [(r.rater_id, r.protected_group) for r in bias[bias["flagged"] & (bias["severity_bias"] > 0)].itertuples()]
    m1 = ManyFacetRaschModel(K).fit(ratings, *cols, extra_cols=["protected_group", "batch"],
                                    bias_cells=cells, bias_group_col="protected_group")
    rt = m1.rater_table()
    rt["true_severity"] = rt["rater"].map(sim["rater_severity"])
    it = m1.item_table()
    it["true_difficulty"] = it["item"].map(sim["item_difficulty"])
    fair = m1.fair_average()
    raw = ratings.groupby("sample_id")["rating"].mean().rename("raw_mean").reset_index()
    df = df.merge(truth, on="sample_id").merge(fair, on="sample_id").merge(raw, on="sample_id")
    df["fair_class"] = np.clip(np.rint(df["fair_average"]), 0, K - 1).astype(int)
    is_b = (df["protected_group"] == "Group B").to_numpy()

    ratings.to_csv(os.path.join(out_dir, "mfrm_simulated_ratings.csv"), index=False)
    rt.to_csv(os.path.join(out_dir, "mfrm_rater_severity.csv"), index=False)
    it.to_csv(os.path.join(out_dir, "mfrm_item_difficulty.csv"), index=False)
    bias.to_csv(os.path.join(out_dir, "mfrm_rater_group_bias.csv"), index=False)
    drift.to_csv(os.path.join(out_dir, "mfrm_rater_batch_drift.csv"), index=False)
    df[["sample_id", "protected_group", "raw_mean", "theta_hat", "theta_se", "fair_average",
        "fair_class", "theta_true", "y_true_expected", "y_true_latent"]].to_csv(os.path.join(out_dir, "mfrm_fair_average_scores.csv"), index=False)
    est_bias = {f"{c[0]}|{c[1]}": float(-b) for c, b in zip(m1.bias_cells_, m1.beta_)}
    summary["mfrm"] = {
        "n_ratings": len(ratings),
        "rater_severity_recovery_r": float(np.corrcoef(rt["severity_logit"], rt["true_severity"])[0, 1]),
        "item_difficulty_recovery_r": float(np.corrcoef(it["difficulty_logit"], it["true_difficulty"])[0, 1]),
        "flagged_rater_group_cells": [f"{a}|{b}" for a, b in cells],
        "simulated_biased_raters": sim["biased_raters"],
        "estimated_bias_terms_lenience_logit": est_bias,
        "flagged_drift_cells": int(drift["flagged"].sum()),
        "theta_recovery_r_raw_mean": float(np.corrcoef(df["raw_mean"], df["theta_true"])[0, 1]),
        "theta_recovery_r_fair_average": float(np.corrcoef(df["fair_average"], df["theta_true"])[0, 1]),
        "mean_label_bias_vs_latent_groupB_minus_A": {
            src: float((df.loc[is_b, src] - df.loc[is_b, "y_true_expected"]).mean()
                       - (df.loc[~is_b, src] - df.loc[~is_b, "y_true_expected"]).mean())
            for src in ("raw_mean", "fair_average")},
    }

    # ---- Phase 3b: integrity gate (before any scorer training) --------------------------
    print("[2/6] Integrity gate calibration ...")
    tr_all = df[df["split"] == "train"].reset_index(drop=True)
    cal = df[df["split"] == "validation"].reset_index(drop=True)
    te = df[df["split"] == "test"].reset_index(drop=True)
    det = SyntheticTextDetector(backend="ngram", target_fpr=0.01, seed=seed).fit_reference(tr_all["model_text"].tolist())
    te_flags = np.array([det.predict(t)["is_synthetic"] for t in te["model_text"]])
    summary["integrity"] = {
        "backend": det.backend, "target_fpr": det.target_fpr, "threshold": det.threshold_,
        "train_flagged_crossfit": int(det.reference_flags_.sum()),
        "test_flag_rate_on_human_text": float(te_flags.mean()),
        "test_flag_rate_by_group": {g: float(te_flags[te["protected_group"].to_numpy() == g].mean())
                                    for g in sorted(te["protected_group"].unique())},
        "note": "All dataset essays are treated as human-written; TPR on machine text is not "
                "estimable without labelled LLM essays (use fit_supervised).",
    }
    tr_all = tr_all[~det.reference_flags_].reset_index(drop=True)

    # dev split carved from train for epoch monitoring and lambda selection; the validation
    # split is reserved exclusively for conformal calibration, the test split for reporting.
    dev_mask = np.random.default_rng(seed + 1).random(len(tr_all)) < 0.15
    tr, dev = tr_all[~dev_mask].reset_index(drop=True), tr_all[dev_mask].reset_index(drop=True)

    trait_cols = ["semantic_accuracy", "semantic_similarity", "coherence"]  # proxies for DEFAULT_TRAITS
    lo, hi = tr[trait_cols].min(), tr[trait_cols].max()
    trait_soft = np.stack([soft_ordinal_targets((tr[c] - lo[c]) / (hi[c] - lo[c]) * (K - 1), K) for c in trait_cols], axis=1)

    # ---- Phase 2: adversarial sweep / Pareto --------------------------------------------
    print("[3/6] Adversarial-weight sweep (Pareto) ...")
    lambdas = [0.0, 0.3, 1.0, 3.0] if fast else [0.0, 0.1, 0.3, 1.0, 2.0, 4.0]
    epochs = 12 if fast else 25
    seeds = [seed] if fast else [seed, seed + 1, seed + 2]
    tok = HashingTokenizer(max_len=64)
    runs, models = [], {}
    for src in ("raw_mean", "fair_average"):
        y_soft = soft_ordinal_targets(tr[src].to_numpy(), K)
        for lam in lambdas:
            for s in seeds:
                cfg = TrainConfig(epochs=epochs, adv_lambda=lam, seed=s)
                sc = FairnessAwareRubricScorer(K, config=cfg, tokenizer=tok).fit(
                    tr["model_text"].tolist(), y_soft, tr["g"].to_numpy(), trait_soft)
                pdv, pte = sc.predict_proba(dev["model_text"].tolist()), sc.predict_proba(te["model_text"].tolist())
                fr_dev = fairness_report(dev["fair_class"], pdv, dev["g"], K)
                fr_lat = fairness_report(te["y_true_latent"], pte, te["g"], K)
                fr_fair = fairness_report(te["fair_class"], pte, te["g"], K)
                leak = leakage_probe_auc(sc.embed(tr["model_text"].tolist()), tr["g"], sc.embed(te["model_text"].tolist()), te["g"])
                n_cls = len(np.unique(expected_to_class(pte, K)))
                runs.append({"label_source": src, "adv_lambda": lam, "seed": s,
                             "dev_qwk_fair": fr_dev["qwk"], "dev_eod_mean": fr_dev["eod_mean"],
                             "test_qwk_latent": fr_lat["qwk"], "test_qwk_fair": fr_fair["qwk"],
                             "test_eod_mean": fr_lat["eod_mean"], "test_eod_max": fr_lat["eod_max"],
                             "test_max_abs_smd": fr_lat["max_abs_smd"], "test_smd_gap": fr_lat["smd_gap"],
                             "test_wasserstein": fr_lat["wasserstein_expected_score"],
                             "test_mmd2": fr_lat["mmd2_expected_score"], "leakage_auc": leak,
                             "n_pred_classes": n_cls,
                             # A constant predictor trivially has EOD = 0; never let it look 'fair'.
                             "collapsed": bool(n_cls <= 1 or fr_lat["qwk"] < 0.05),
                             "final_epoch_adv_ce": sc.history[-1].get("adv_ce")})
                if s == seeds[0]:
                    models[(src, lam)] = sc
                print(f"   {src:13s} λ={lam:<4g} seed={s}  QWK(latent)={fr_lat['qwk']:.3f}  EOD={fr_lat['eod_mean']:.3f}  "
                      f"SMDgap={fr_lat['smd_gap']:.3f}  leakAUC={leak:.3f}", flush=True)
    runs = pd.DataFrame(runs)
    runs.to_csv(os.path.join(out_dir, "pareto_sweep_runs.csv"), index=False)
    metric_cols = [c for c in runs.columns if c.startswith(("dev_", "test_")) or c == "leakage_auc"]
    grp = runs.groupby(["label_source", "adv_lambda"])
    sweep = grp[metric_cols].mean()
    if len(seeds) > 1:
        sweep = sweep.join(grp[metric_cols].std().add_suffix("_sd"))
    sweep["degenerate"] = grp["collapsed"].any()
    sweep["n_seeds"] = grp.size()
    sweep = sweep.reset_index()
    sweep["pareto_optimal"] = False
    nd = ~sweep["degenerate"]
    sweep.loc[nd, "pareto_optimal"] = pareto_front_mask(sweep.loc[nd, "test_qwk_latent"].values,
                                                        sweep.loc[nd, "test_eod_mean"].values)
    sweep.to_csv(os.path.join(out_dir, "pareto_sweep.csv"), index=False)
    plot_pareto_front(sweep, os.path.join(out_dir, "pareto_front.png"))

    # Operating point chosen on dev only: least dev-EOD within 0.02 QWK of the best dev QWK,
    # among non-degenerate configurations.
    cand = sweep[(sweep["label_source"] == "fair_average") & ~sweep["degenerate"]]
    ok = cand[cand["dev_qwk_fair"] >= cand["dev_qwk_fair"].max() - 0.02]
    lam_star = float(ok.sort_values(["dev_eod_mean", "adv_lambda"]).iloc[0]["adv_lambda"])
    op = models[("fair_average", lam_star)]
    pick = lambda s, l: sweep[(sweep.label_source == s) & (sweep.adv_lambda == l)].iloc[0].to_dict()
    summary["ablation"] = {
        "raw_labels_unaware(λ=0)": pick("raw_mean", 0.0),
        "mfrm_labels_unaware(λ=0)": pick("fair_average", 0.0),
        f"raw_labels_adversarial(λ={lam_star:g})": pick("raw_mean", lam_star),
        f"mfrm_labels_adversarial(λ*={lam_star:g})": pick("fair_average", lam_star),
    }
    summary["operating_lambda"] = lam_star

    # ---- Phase 5: bootstrap CIs ----------------------------------------------------------
    print("[4/6] Bootstrap confidence intervals ...")
    nb = 500 if fast else 2000
    pte = op.predict_proba(te["model_text"].tolist())
    yhat = expected_to_class(pte, K)
    summary["bootstrap"] = {
        "qwk_vs_latent": bootstrap_qwk_ci(te["y_true_latent"], yhat, K, nb, seed=seed),
        "qwk_vs_fair_average": bootstrap_qwk_ci(te["fair_class"], yhat, K, nb, seed=seed),
        "qwk_vs_latent_by_group": {g: bootstrap_qwk_ci(te.loc[te.protected_group == g, "y_true_latent"],
                                                       yhat[te.protected_group.to_numpy() == g], K, nb, seed=seed)
                                   for g in sorted(te.protected_group.unique())},
        "qwk_gap_vs_latent": bootstrap_qwk_gap_ci(te["y_true_latent"], yhat, te["protected_group"], K, nb, seed=seed),
        "n_boot": nb,
    }
    base = models[("raw_mean", 0.0)]
    yb = base.predict(te["model_text"].tolist())
    summary["bootstrap"]["baseline_raw_unaware_qwk_gap_vs_latent"] = bootstrap_qwk_gap_ci(
        te["y_true_latent"], yb, te["protected_group"], K, nb, seed=seed)

    # ---- Phase 3a: conformal -------------------------------------------------------------
    print("[5/6] Split-conformal calibration ...")
    pcal = op.predict_proba(cal["model_text"].tolist())
    conf = {}
    for name, mond in (("marginal", False), ("mondrian_by_group", True)):
        cp = SplitConformalOrdinal(alpha=alpha, mondrian=mond).calibrate(pcal, cal["fair_class"].to_numpy(), cal["protected_group"].to_numpy())
        sets = cp.predict_sets(pte, te["protected_group"].to_numpy())
        conf[name] = {"qhat": cp.qhat_, "group_qhat": {str(k): v for k, v in cp.group_qhat_.items()},
                      **SplitConformalOrdinal.evaluate(sets, te["fair_class"].to_numpy(), te["protected_group"].to_numpy())}
        if mond:
            op_cp, op_sets = cp, sets
    summary["conformal"] = {"alpha": alpha, "target_coverage": 1 - alpha, "label": "fair_class (MFRM)", **conf}
    pd.DataFrame({"sample_id": te["sample_id"], "protected_group": te["protected_group"],
                  "fair_class": te["fair_class"], "point_prediction": yhat,
                  "prediction_set": [str(s) for s in op_sets], "set_size": [len(s) for s in op_sets],
                  "route": ["Auto-release" if len(s) == 1 else "Human marker" for s in op_sets]}
                 ).to_csv(os.path.join(out_dir, "conformal_routing_test.csv"), index=False)

    # ---- Phase 4: rubric-aligned explanations --------------------------------------------
    print("[6/6] Rubric-aligned explanations ...")
    pipe = OSMEvaluationPipeline(mock_models=True, n_categories=K).attach(op, op_cp, det)
    picks = te.groupby("fair_class").head(1).head(3)
    expl = [{"sample_id": r.sample_id, "text": r.model_text, "fair_class": int(r.fair_class),
             **pipe.score_text(r.model_text, r.protected_group)} for r in picks.itertuples()]
    summary["trait_mixture_weights"] = dict(zip(op.traits, np.round(torch.softmax(op.model.mix_logits, 0).detach().numpy(), 4).tolist()))
    with open(os.path.join(out_dir, "rubric_explanations.json"), "w", encoding="utf-8") as fh:
        json.dump(expl, fh, indent=2, default=_json_default)

    summary["runtime_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(out_dir, "results_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=_json_default)
    print(f"Done in {summary['runtime_seconds']} s. Outputs in {out_dir}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Explainable Fairness-Aware OSM pipeline")
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets", "osm_synthetic_dataset.csv"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs"))
    ap.add_argument("--fast", action="store_true", help="fewer lambdas / epochs / bootstrap draws")
    ap.add_argument("--proxy-strength", type=float, default=0.7, help="0 disables the proxy stress test")
    ap.add_argument("--alpha", type=float, default=0.1, help="conformal miscoverage level")
    ap.add_argument("--load-models", action="store_true", help="only load TrOCR/DeBERTa (legacy behaviour)")
    a = ap.parse_args()
    print("--- OSM Explainable Fairness-Aware Pipeline ---")
    if a.load_models:
        OSMEvaluationPipeline()
        print("Models loaded successfully. Ready for inference!")
    else:
        run_enhanced_experiment(a.data, a.out, fast=a.fast, proxy_strength=a.proxy_strength, alpha=a.alpha)
