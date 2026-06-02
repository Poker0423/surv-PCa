#!/usr/bin/env python3
"""
Phase 1: Clinical Feature Baseline Experiments — BCR Prediction
================================================================
Models:
  1. Cox Proportional Hazards (lifelines)
  2. CAPRA Score Approximation (manual, PSA-excluded proxy)
  3. Gradient Boosting Survival (scikit-survival, proxy for XGBoost*)
  4. Random Survival Forest  (scikit-survival, additional baseline)
  5. DeepSurv  (custom torch, MLP-Cox)
  6. MLP + DeepHit  (ScalableDeepHit text-only mode)

Evaluation (per thesis §5.3):
  - 5-fold stratified CV (stratified on DFS_STATUS)
  - Harrell C-index + 95% Bootstrap CI (n=1000)
  - Time-dependent AUC  (1yr / 3yr / 5yr)
  - Integrated Brier Score (IBS)

Usage:
  conda run -n pca4 python experiments/phase1_clinical_baselines.py

  *  XGBoost (pip install xgboost) can replace GBM — same script,
     swap GradientBoostingSurvivalAnalysis for the XGBoost wrapper.
"""

import sys, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import t as t_dist

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from lifelines import CoxPHFitter
from sksurv.metrics import (concordance_index_censored,
                             cumulative_dynamic_auc,
                             integrated_brier_score)
from sksurv.ensemble import (GradientBoostingSurvivalAnalysis,
                              RandomSurvivalForest)
from sksurv.util import Surv

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
CLINICAL_TSV = Path("/Users/sh01840ml/Desktop/PCa/data/TCGA-PRAD/clinical/"
                    "clinical_patient.tsv")
RESULTS_DIR = ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# 1.  Data loading & feature engineering
# ─────────────────────────────────────────────────────────────
T_STAGE_MAP = {
    "T2a": 1, "T2b": 2, "T2c": 3,
    "T3a": 4, "T3b": 5, "T3c": 6, "T4": 7,
}

def load_data() -> pd.DataFrame:
    df = pd.read_csv(CLINICAL_TSV, sep="\t", low_memory=False)

    # ── Survival labels ──────────────────────────────────────
    df["time"]  = pd.to_numeric(df["DFS_MONTHS"], errors="coerce")
    df["event"] = (df["DFS_STATUS"] == "1:Recurred/Progressed").astype(int)
    # Clamp to 60 months (DeepHit max)
    df["event"] = np.where(df["time"] > 60, 0, df["event"])
    df["time"]  = df["time"].clip(upper=60)
    df = df.dropna(subset=["time"])

    # ── Clinical features ────────────────────────────────────
    df["gleason"]      = pd.to_numeric(df["GLEASON_SCORE"], errors="coerce")
    df["gleason_p"]    = pd.to_numeric(df["GLEASON_PATTERN_PRIMARY"], errors="coerce")
    df["gleason_s"]    = pd.to_numeric(df["GLEASON_PATTERN_SECONDARY"], errors="coerce")
    df["t_stage"]      = df["PATH_T_STAGE"].map(T_STAGE_MAP)
    df["margin"]       = (df["RESIDUAL_TUMOR"] == "R1").astype(float)
    df["age"]          = pd.to_numeric(df["AGE"], errors="coerce")
    df["lymph_pos"]    = pd.to_numeric(df["LYMPH_NODES_EXAMINED_HE_COUNT"],
                                       errors="coerce")
    df["m0"]           = (df["CLIN_M_STAGE"] == "M0").astype(float)

    # ── CAPRA-like score (PSA excluded; use as ordinal risk proxy) ──
    # Points: Gleason primary 4/5 (+1), secondary 4/5 (+1),
    #         T3/T4 (+3), age≥50 (+1)
    df["capra_approx"] = (
        (df["gleason_p"] >= 4).astype(float)
        + (df["gleason_s"] >= 4).astype(float)
        + ((df["t_stage"] >= 4).astype(float) * 3)   # T3a+ → +3
        + (df["age"] >= 50).astype(float)
        + df["margin"]                                # R1 → +1
    )

    return df


FEATURE_COLS = ["age", "gleason", "gleason_p", "gleason_s",
                "t_stage", "margin", "lymph_pos", "m0"]

# ─────────────────────────────────────────────────────────────
# 2.  Preprocessing helper (fit-on-train, transform-test)
# ─────────────────────────────────────────────────────────────
def preprocess(X_tr, X_te):
    imp = SimpleImputer(strategy="mean")
    X_tr = imp.fit_transform(X_tr)
    X_te = imp.transform(X_te)
    sc  = StandardScaler()
    X_tr = sc.fit_transform(X_tr)
    X_te = sc.transform(X_te)
    return X_tr.astype(np.float32), X_te.astype(np.float32)


def to_sksurv(event: np.ndarray, time: np.ndarray):
    return Surv.from_arrays(event.astype(bool), time)


# ─────────────────────────────────────────────────────────────
# 3.  Bootstrap C-index CI
# ─────────────────────────────────────────────────────────────
def bootstrap_cindex(risk, event, time, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    n_samples = len(risk)
    ci_vals = []
    for _ in range(n):
        idx = rng.integers(0, n_samples, n_samples)
        e_b, t_b, r_b = event[idx], time[idx], risk[idx]
        if e_b.sum() < 2:
            continue
        try:
            c, _, _, _, _ = concordance_index_censored(
                e_b.astype(bool), t_b, r_b)
            ci_vals.append(c)
        except Exception:
            continue
    lo, hi = np.percentile(ci_vals, [2.5, 97.5])
    return np.mean(ci_vals), lo, hi


# ─────────────────────────────────────────────────────────────
# 4.  Metric aggregation across folds
# ─────────────────────────────────────────────────────────────
TIME_POINTS = np.array([12.0, 36.0, 60.0])   # 1 / 3 / 5 years (months)

def aggregate_folds(fold_results: list[dict]) -> dict:
    keys = fold_results[0].keys()
    agg  = {}
    for k in keys:
        vals = [f[k] for f in fold_results]
        agg[k]        = float(np.mean(vals))
        agg[k + "_std"] = float(np.std(vals))
    return agg


# ─────────────────────────────────────────────────────────────
# 5.  DeepSurv (custom torch MLP-Cox)
# ─────────────────────────────────────────────────────────────
class DeepSurvNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def cox_ph_loss(risk_scores, times, events):
    """Breslow's partial likelihood, vectorised."""
    order  = torch.argsort(times, descending=True)
    rs     = risk_scores[order]
    ev     = events[order]
    log_cumsum = torch.logcumsumexp(rs, dim=0)
    loss   = -torch.mean((rs - log_cumsum)[ev.bool()])
    return loss


def train_deepsurv(X_tr, y_tr_time, y_tr_event,
                   X_val, epochs=200, lr=5e-4, hidden=64):
    device = "cpu"
    model  = DeepSurvNet(X_tr.shape[1], hidden).to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=lr,
                               weight_decay=1e-4)
    Xt = torch.tensor(X_tr, device=device)
    tt = torch.tensor(y_tr_time, dtype=torch.float32, device=device)
    et = torch.tensor(y_tr_event, dtype=torch.float32, device=device)

    best_loss, patience, counter = 1e9, 20, 0
    best_state = None
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        loss = cox_ph_loss(model(Xt), tt, et)
        loss.backward()
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        risk = model(torch.tensor(X_val, device=device)).numpy()
    return risk


# ─────────────────────────────────────────────────────────────
# 6.  MLP + DeepHit  (ScalableDeepHit, text-only)
# ─────────────────────────────────────────────────────────────
sys.path.insert(0, str(ROOT))
from deephitmodel.multimodel import ScalableDeepHit, DeepHitNLLLoss
from deephitmodel.utlis.util_data import process_labels

NUM_BINS = 60
MAX_TIME = 60.0


def train_mlp_deephit(X_tr, y_tr_time, y_tr_event,
                      X_val, epochs=200, lr=1e-4, alpha=0.5):
    device = "cpu"
    n_feat = X_tr.shape[1]
    model  = ScalableDeepHit(text_dim=n_feat, path_dim=2048,
                              hidden_dim=128, num_durations=NUM_BINS).to(device)
    opt    = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = DeepHitNLLLoss()

    y_t, y_e = process_labels(y_tr_time.tolist(), y_tr_event.tolist(),
                               num_bins=NUM_BINS, max_time=MAX_TIME)
    Xt = torch.tensor(X_tr, device=device)

    # ── event-weighted sampler ───────────────────────────────
    w  = np.where(y_tr_event == 1, 4.5, 1.0)
    from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
    ds  = TensorDataset(Xt, y_t, y_e)
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.float32),
                                    len(w), replacement=True)
    loader  = DataLoader(ds, batch_size=32, sampler=sampler)

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    # 初始化为起始权重，防止全部loss为NaN时best_params为None
    best_params = {k: v.clone() for k, v in model.state_dict().items()}
    best_loss, patience, counter = 1e9, 20, 0

    for ep in range(epochs):
        model.train()
        epoch_loss = 0.0
        valid_batches = 0
        for xb, tb, eb in loader:
            opt.zero_grad()
            pred = model(text=xb)
            loss = loss_fn(pred, tb, eb)
            if torch.isnan(loss) or torch.isinf(loss):
                continue          # 跳过NaN/Inf批次（末端删失导致log(0)）
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item()
            valid_batches += 1
        sched.step()
        if valid_batches == 0:
            continue
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            best_params = {k: v.clone() for k, v in model.state_dict().items()}
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break

    model.load_state_dict(best_params)
    model.eval()
    Xv = torch.tensor(X_val, device=device)
    with torch.no_grad():
        pmf  = model(text=Xv).numpy()           # (n, 60)
    # Risk score = mean event time (lower = less risk → negate for C-index)
    bins = np.arange(NUM_BINS, dtype=float)
    risk = pmf @ bins                            # expected event time
    surv = 1.0 - pmf.cumsum(axis=1)             # (n, 60) survival function
    return -risk, surv                           # negate: higher = more risk


# ─────────────────────────────────────────────────────────────
# 7.  Per-fold evaluation
# ─────────────────────────────────────────────────────────────
def eval_fold(risk_scores, surv_fn,
              event_tr, time_tr,
              event_te, time_te) -> dict:
    """Returns dict of metrics for one fold."""
    # C-index
    c, *_ = concordance_index_censored(event_te.astype(bool),
                                        time_te, risk_scores)

    # Time-dependent AUC
    try:
        y_tr_sk = to_sksurv(event_tr, time_tr)
        y_te_sk = to_sksurv(event_te, time_te)
        valid_tp = TIME_POINTS[(TIME_POINTS < time_te.max()) &
                                (TIME_POINTS > time_te.min())]
        if len(valid_tp) > 0:
            auc_arr, _ = cumulative_dynamic_auc(y_tr_sk, y_te_sk,
                                                risk_scores, valid_tp)
            auc_dict = {f"auc_{int(tp//12)}yr": float(v)
                        for tp, v in zip(valid_tp, auc_arr)}
        else:
            auc_dict = {}
    except Exception:
        auc_dict = {}

    # Integrated Brier Score (needs survival function matrix)
    ibs = float("nan")
    if surv_fn is not None:
        try:
            times_ibs = np.linspace(1, min(59.9, time_te.max() * 0.99),
                                    num=50)
            y_tr_sk = to_sksurv(event_tr, time_tr)
            y_te_sk = to_sksurv(event_te, time_te)
            # surv_fn columns correspond to bins 0..59 (months)
            surv_at = np.array([
                surv_fn[:, min(int(t), NUM_BINS - 1)] for t in times_ibs
            ]).T  # (n_test, n_times)
            ibs = integrated_brier_score(y_tr_sk, y_te_sk,
                                          surv_at, times_ibs)
        except Exception:
            pass

    return {"cindex": float(c), "ibs": ibs, **auc_dict}


# ─────────────────────────────────────────────────────────────
# 8.  Main cross-validation loop
# ─────────────────────────────────────────────────────────────
def run_model(name: str, fold_fn, df: pd.DataFrame,
              X: np.ndarray, skf) -> dict:
    """Run 5-fold CV for any model, collect metrics."""
    print(f"\n{'─'*55}")
    print(f"  {name}")
    print(f"{'─'*55}")
    fold_results, all_risk, all_event, all_time = [], [], [], []
    y_event = df["event"].values
    y_time  = df["time"].values

    for fold, (tr_idx, te_idx) in enumerate(skf.split(X, y_event), 1):
        X_tr, X_te = X[tr_idx], X[te_idx]
        X_tr_p, X_te_p = preprocess(X_tr, X_te)
        y_te_event, y_te_time = y_event[te_idx], y_time[te_idx]
        y_tr_event, y_tr_time = y_event[tr_idx], y_time[tr_idx]

        risk, surv_fn = fold_fn(
            X_tr_p, y_tr_time, y_tr_event,
            X_te_p, y_te_time, y_te_event,
        )
        m = eval_fold(risk, surv_fn,
                      y_tr_event, y_tr_time,
                      y_te_event, y_te_time)
        fold_results.append(m)
        all_risk.extend(risk.tolist())
        all_event.extend(y_te_event.tolist())
        all_time.extend(y_te_time.tolist())
        print(f"  Fold {fold}  C-index={m['cindex']:.4f}"
              f"  IBS={m['ibs']:.4f}" if not np.isnan(m["ibs"])
              else f"  Fold {fold}  C-index={m['cindex']:.4f}")

    agg = aggregate_folds(fold_results)
    # Bootstrap CI from per-fold C-index values (avoids cross-model risk-score pooling)
    fold_ci = np.array([m["cindex"] for m in fold_results])
    rng = np.random.default_rng(42)
    boot_means = [np.mean(rng.choice(fold_ci, len(fold_ci), replace=True))
                  for _ in range(2000)]
    lo, hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    agg["cindex_ci_lo"] = lo
    agg["cindex_ci_hi"] = hi
    print(f"\n  → C-index = {agg['cindex']:.4f} ± {agg['cindex_std']:.4f}"
          f"  95%CI [{lo:.4f}, {hi:.4f}]")
    return agg


def main():
    df = load_data()
    print(f"Dataset: {len(df)} patients, "
          f"{df['event'].sum()} events ({df['event'].mean()*100:.1f}%)")

    X_raw = df[FEATURE_COLS].values
    skf   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results = {}

    # ── 1.  Cox Proportional Hazards ─────────────────────────
    def cox_fold(X_tr, y_tr_t, y_tr_e, X_te, y_te_t, y_te_e):
        cols    = FEATURE_COLS
        tr_df   = pd.DataFrame(X_tr, columns=cols)
        te_df   = pd.DataFrame(X_te, columns=cols)
        tr_df["time"] = y_tr_t
        tr_df["event"] = y_tr_e
        cph = CoxPHFitter(penalizer=0.1)
        cph.fit(tr_df, "time", "event", show_progress=False)
        risk = cph.predict_partial_hazard(te_df).values
        # Survival matrix: 60 monthly time points
        times_grid = np.arange(1, NUM_BINS + 1, dtype=float)
        surv_matrix = cph.predict_survival_function(
            te_df, times=times_grid).values.T   # (n, 60)
        return risk, surv_matrix

    results["Cox_PH"] = run_model("Cox Proportional Hazards",
                                   cox_fold, df, X_raw, skf)

    # ── 2.  CAPRA Approximation ──────────────────────────────
    def capra_fold(X_tr, y_tr_t, y_tr_e, X_te, y_te_t, y_te_e):
        # CAPRA score already computed as a single feature
        capra_idx = FEATURE_COLS.index("gleason") - len(FEATURE_COLS)
        # Reload capra_approx directly from df via index trick
        return None, None   # will be replaced below

    # Special case: capra uses a single pre-computed ordinal score
    y_event = df["event"].values
    y_time  = df["time"].values
    capra_scores = df["capra_approx"].fillna(0).values
    fold_results_capra = []
    all_risk_c, all_ev_c, all_t_c = [], [], []
    for tr_idx, te_idx in skf.split(capra_scores.reshape(-1, 1), y_event):
        risk = capra_scores[te_idx]
        m    = eval_fold(risk, None,
                         y_event[tr_idx], y_time[tr_idx],
                         y_event[te_idx], y_time[te_idx])
        fold_results_capra.append(m)
        all_risk_c.extend(risk.tolist())
        all_ev_c.extend(y_event[te_idx].tolist())
        all_t_c.extend(y_time[te_idx].tolist())
    agg_c   = aggregate_folds(fold_results_capra)
    _, lo_c, hi_c = bootstrap_cindex(np.array(all_risk_c),
                                      np.array(all_ev_c),
                                      np.array(all_t_c))
    agg_c["cindex_ci_lo"] = lo_c
    agg_c["cindex_ci_hi"] = hi_c
    print(f"\n{'─'*55}")
    print(f"  CAPRA Score Approximation (no PSA)")
    print(f"{'─'*55}")
    print(f"  → C-index = {agg_c['cindex']:.4f} ± {agg_c['cindex_std']:.4f}"
          f"  95%CI [{lo_c:.4f}, {hi_c:.4f}]")
    results["CAPRA_approx"] = agg_c

    # ── 3.  Gradient Boosting Survival (proxy for XGBoost) ───
    def gbm_fold(X_tr, y_tr_t, y_tr_e, X_te, y_te_t, y_te_e):
        y_tr_sk = to_sksurv(y_tr_e, y_tr_t)
        gbm = GradientBoostingSurvivalAnalysis(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            subsample=0.8, random_state=42)
        gbm.fit(X_tr, y_tr_sk)
        risk = gbm.predict(X_te)
        return risk, None

    results["GBM_Survival"] = run_model(
        "Gradient Boosting Survival (proxy for XGBoost)",
        gbm_fold, df, X_raw, skf)

    # ── 4.  Random Survival Forest ───────────────────────────
    def rsf_fold(X_tr, y_tr_t, y_tr_e, X_te, y_te_t, y_te_e):
        y_tr_sk = to_sksurv(y_tr_e, y_tr_t)
        rsf = RandomSurvivalForest(
            n_estimators=200, max_depth=6, min_samples_leaf=5,
            n_jobs=4, random_state=42)
        rsf.fit(X_tr, y_tr_sk)
        risk = rsf.predict(X_te)
        # Survival function at monthly time points
        times_grid = np.arange(1, NUM_BINS + 1, dtype=float)
        surv_fn_list = rsf.predict_survival_function(X_te)
        surv_matrix = np.array([sf(times_grid) for sf in surv_fn_list])
        return risk, surv_matrix

    results["RSF"] = run_model(
        "Random Survival Forest",
        rsf_fold, df, X_raw, skf)

    # ── 5.  DeepSurv ─────────────────────────────────────────
    def deepsurv_fold(X_tr, y_tr_t, y_tr_e, X_te, y_te_t, y_te_e):
        risk = train_deepsurv(X_tr, y_tr_t, y_tr_e, X_te,
                               epochs=300, lr=5e-4, hidden=64)
        return risk, None

    results["DeepSurv"] = run_model(
        "DeepSurv (MLP-Cox)",
        deepsurv_fold, df, X_raw, skf)

    # ── 6.  MLP + DeepHit ────────────────────────────────────
    def deephit_fold(X_tr, y_tr_t, y_tr_e, X_te, y_te_t, y_te_e):
        risk, surv = train_mlp_deephit(
            X_tr, y_tr_t, y_tr_e, X_te,
            epochs=300, lr=1e-4, alpha=0.5)
        return risk, surv

    results["MLP_DeepHit"] = run_model(
        "MLP + DeepHit (clinical features, text-only)",
        deephit_fold, df, X_raw, skf)

    # ── Save results ─────────────────────────────────────────
    out_path = RESULTS_DIR / "phase1_clinical_baselines.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n{'='*55}")
    print(f"Results saved → {out_path}")
    print(f"{'='*55}")

    # ── Summary table ─────────────────────────────────────────
    print(f"\n{'Model':<38} {'C-index':>8} {'±std':>6} {'95%CI':>16}")
    print("─" * 72)
    for model_name, m in results.items():
        lo = m.get("cindex_ci_lo", float("nan"))
        hi = m.get("cindex_ci_hi", float("nan"))
        print(f"{model_name:<38} {m['cindex']:>8.4f} "
              f"{m['cindex_std']:>6.4f}  [{lo:.4f}, {hi:.4f}]")


if __name__ == "__main__":
    main()
