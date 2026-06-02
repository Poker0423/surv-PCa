#!/usr/bin/env python3
"""
Phase 2C: WSI Multimodal Survival Experiments — BCR Prediction
===============================================================
Models evaluated (5-fold stratified CV, same protocol as Phase 1):
  1. WSI-only      ScalableDeepHit(pathology=wsi_pca)
  2. Clinical-only ScalableDeepHit(text=clin)   [subset baseline]
  3. Clinical+WSI  ScalableDeepHit(text=clin, pathology=wsi_pca)

Feature notes:
  - WSI features (2048-dim) are L2-normalised then reduced via PCA
    (n_components = min(128, n_train-1)) before entering the model.
    This stabilises training with small N (≈50 slides).
  - Clinical features: same 8-feature set as Phase 1, mean-imputed + scaled.

Evaluation:
  - Harrell C-index + 95% Bootstrap CI (2000 resamples)
  - Time-dependent AUC at 1 / 3 / 5 years
  - Integrated Brier Score (IBS)

Output:
  experiments/results/phase2_wsi_experiments.json

Usage:
  conda run -n pca4 python experiments/phase2_wsi_experiments.py
  (requires wsi_features.npz from phase2_wsi_preprocessing.py)
"""

import sys, json, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sksurv.metrics import (concordance_index_censored,
                             cumulative_dynamic_auc,
                             integrated_brier_score)
from sksurv.util import Surv

warnings.filterwarnings("ignore")

ROOT         = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deephitmodel.multimodel import ScalableDeepHit, DeepHitNLLLoss
from deephitmodel.utlis.util_data import process_labels

CLINICAL_TSV = Path("/Users/sh01840ml/Desktop/PCa/data/TCGA-PRAD/clinical/clinical_patient.tsv")
FEATURES_DIR = ROOT / "experiments" / "features"
RESULTS_DIR  = ROOT / "experiments" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

NUM_BINS    = 60
MAX_TIME    = 60.0
TIME_POINTS = np.array([12.0, 36.0, 60.0])   # 1 / 3 / 5 years (months)
PCA_DIMS    = 128   # WSI PCA target dimension

T_STAGE_MAP = {
    "T2a": 1, "T2b": 2, "T2c": 3,
    "T3a": 4, "T3b": 5, "T3c": 6, "T4": 7,
}
FEATURE_COLS = ["age", "gleason", "gleason_p", "gleason_s",
                "t_stage", "margin", "lymph_pos", "m0"]


# ── Data loading ───────────────────────────────────────────────────────────────
def load_merged_data() -> pd.DataFrame:
    # Clinical
    df = pd.read_csv(CLINICAL_TSV, sep="\t", low_memory=False)

    df["time"]  = pd.to_numeric(df["DFS_MONTHS"], errors="coerce")
    df["event"] = (df["DFS_STATUS"] == "1:Recurred/Progressed").astype(int)
    df["event"] = np.where(df["time"] > 60, 0, df["event"])
    df["time"]  = df["time"].clip(upper=60)
    df = df.dropna(subset=["time"])

    df["gleason"]   = pd.to_numeric(df["GLEASON_SCORE"],            errors="coerce")
    df["gleason_p"] = pd.to_numeric(df["GLEASON_PATTERN_PRIMARY"],  errors="coerce")
    df["gleason_s"] = pd.to_numeric(df["GLEASON_PATTERN_SECONDARY"],errors="coerce")
    df["t_stage"]   = df["PATH_T_STAGE"].map(T_STAGE_MAP)
    df["margin"]    = (df["RESIDUAL_TUMOR"] == "R1").astype(float)
    df["age"]       = pd.to_numeric(df["AGE"], errors="coerce")
    df["lymph_pos"] = pd.to_numeric(df["LYMPH_NODES_EXAMINED_HE_COUNT"], errors="coerce")
    df["m0"]        = (df["CLIN_M_STAGE"] == "M0").astype(float)

    # WSI features
    feat_path = FEATURES_DIR / "wsi_features.npz"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"WSI features not found: {feat_path}\n"
            "Run phase2_wsi_preprocessing.py first."
        )
    data         = np.load(feat_path, allow_pickle=True)
    wsi_case_ids = data["case_ids"].tolist()
    wsi_features = data["features"].astype(np.float32)   # (N, 2048)

    wsi_df = pd.DataFrame(
        wsi_features,
        columns=[f"wsi_{i}" for i in range(wsi_features.shape[1])],
    )
    wsi_df["PATIENT_ID"] = wsi_case_ids

    merged = df.merge(wsi_df, on="PATIENT_ID", how="inner")

    print(f"Dataset: {len(merged)} patients "
          f"(clinical={len(df)}, WSI={len(wsi_case_ids)})")
    print(f"Events : {merged['event'].sum()} "
          f"({merged['event'].mean()*100:.1f}%)")

    return merged


# ── Preprocessing helpers ─────────────────────────────────────────────────────
def preprocess_clinical(X_tr: np.ndarray,
                         X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    imp = SimpleImputer(strategy="mean")
    sc  = StandardScaler()
    X_tr = sc.fit_transform(imp.fit_transform(X_tr))
    X_te = sc.transform(imp.transform(X_te))
    return X_tr.astype(np.float32), X_te.astype(np.float32)


def preprocess_wsi(X_tr: np.ndarray,
                   X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # L2-normalise
    X_tr = normalize(X_tr, norm="l2")
    X_te = normalize(X_te, norm="l2")
    # PCA dimensionality reduction (fit on train only)
    n_comp = min(PCA_DIMS, X_tr.shape[0] - 1, X_tr.shape[1])
    pca    = PCA(n_components=n_comp, random_state=42)
    X_tr   = pca.fit_transform(X_tr)
    X_te   = pca.transform(X_te)
    return X_tr.astype(np.float32), X_te.astype(np.float32)


def to_sksurv(event: np.ndarray, time: np.ndarray):
    return Surv.from_arrays(event.astype(bool), time)


# ── Bootstrap CI over fold C-indices ─────────────────────────────────────────
def bootstrap_cindex_folds(fold_cindices: np.ndarray,
                            n: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng  = np.random.default_rng(seed)
    boot = [np.mean(rng.choice(fold_cindices, len(fold_cindices), replace=True))
            for _ in range(n)]
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


# ── Per-fold metric evaluation ────────────────────────────────────────────────
def eval_fold(risk_scores: np.ndarray, surv_fn: np.ndarray | None,
              event_tr: np.ndarray, time_tr: np.ndarray,
              event_te: np.ndarray, time_te: np.ndarray) -> dict:
    c, *_ = concordance_index_censored(
        event_te.astype(bool), time_te, risk_scores
    )

    auc_dict: dict = {}
    try:
        y_tr_sk  = to_sksurv(event_tr, time_tr)
        y_te_sk  = to_sksurv(event_te, time_te)
        valid_tp = TIME_POINTS[
            (TIME_POINTS < time_te.max()) & (TIME_POINTS > time_te.min())
        ]
        if len(valid_tp) > 0:
            auc_arr, _ = cumulative_dynamic_auc(
                y_tr_sk, y_te_sk, risk_scores, valid_tp
            )
            auc_dict = {
                f"auc_{int(tp//12)}yr": float(v)
                for tp, v in zip(valid_tp, auc_arr)
            }
    except Exception:
        pass

    ibs = float("nan")
    if surv_fn is not None:
        try:
            times_ibs = np.linspace(1, min(59.9, time_te.max() * 0.99), 50)
            y_tr_sk   = to_sksurv(event_tr, time_tr)
            y_te_sk   = to_sksurv(event_te, time_te)
            surv_at   = np.array([
                surv_fn[:, min(int(t), NUM_BINS - 1)] for t in times_ibs
            ]).T  # (n_test, n_times)
            ibs = integrated_brier_score(y_tr_sk, y_te_sk, surv_at, times_ibs)
        except Exception:
            pass

    return {"cindex": float(c), "ibs": ibs, **auc_dict}


def aggregate_folds(fold_results: list[dict]) -> dict:
    keys = fold_results[0].keys()
    agg: dict = {}
    for k in keys:
        vals = [f[k] for f in fold_results if not np.isnan(f[k])]
        agg[k]            = float(np.mean(vals)) if vals else float("nan")
        agg[k + "_std"]   = float(np.std(vals))  if vals else float("nan")
    return agg


# ── ScalableDeepHit training ──────────────────────────────────────────────────
def train_deephit(
    clin_tr: np.ndarray | None,
    wsi_tr:  np.ndarray | None,
    y_tr_time:  np.ndarray,
    y_tr_event: np.ndarray,
    clin_te: np.ndarray | None,
    wsi_te:  np.ndarray | None,
    epochs: int = 300,
    lr:     float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Train ScalableDeepHit with any combination of clinical / WSI modalities.
    Returns (risk_scores, surv_fn) for the test set.
    """
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    # Infer dims from actual data
    text_dim = clin_tr.shape[1] if clin_tr is not None else 8
    path_dim = wsi_tr.shape[1]  if wsi_tr  is not None else PCA_DIMS

    model = ScalableDeepHit(
        text_dim=text_dim,
        path_dim=path_dim,
        hidden_dim=128,
        num_durations=NUM_BINS,
    ).to(device)

    opt     = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = DeepHitNLLLoss()

    y_t, y_e = process_labels(
        y_tr_time.tolist(), y_tr_event.tolist(),
        num_bins=NUM_BINS, max_time=MAX_TIME,
    )

    # Event-weighted sampler to address class imbalance
    w       = np.where(y_tr_event == 1, 4.5, 1.0)
    sampler = WeightedRandomSampler(
        torch.tensor(w, dtype=torch.float32), len(w), replacement=True
    )
    batch_sz = min(16, len(y_tr_event))

    # Build TensorDataset in fixed order: [wsi], [clin], y_t, y_e
    tensors = []
    if wsi_tr  is not None:
        tensors.append(torch.tensor(wsi_tr,  dtype=torch.float32))
    if clin_tr is not None:
        tensors.append(torch.tensor(clin_tr, dtype=torch.float32))
    tensors += [y_t, y_e]

    loader = DataLoader(
        TensorDataset(*tensors),
        batch_size=batch_sz,
        sampler=sampler,
        drop_last=False,
    )

    sched       = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_params = {k: v.clone() for k, v in model.state_dict().items()}
    best_loss, patience, counter = 1e9, 30, 0

    for ep in range(epochs):
        model.train()
        epoch_loss, valid_batches = 0.0, 0

        for batch in loader:
            opt.zero_grad()

            # Unpack in the same order tensors were built
            idx   = 0
            wsi_b = batch[idx].to(device) if wsi_tr  is not None else None
            if wsi_tr  is not None: idx += 1
            clin_b = batch[idx].to(device) if clin_tr is not None else None
            if clin_tr is not None: idx += 1
            tb = batch[idx].to(device)
            eb = batch[idx + 1].to(device)

            pred = model(text=clin_b, pathology=wsi_b)
            loss = loss_fn(pred, tb, eb)

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss   += loss.item()
            valid_batches += 1

        sched.step()
        if valid_batches == 0:
            continue

        if epoch_loss < best_loss:
            best_loss   = epoch_loss
            best_params = {k: v.clone() for k, v in model.state_dict().items()}
            counter     = 0
        else:
            counter += 1
            if counter >= patience:
                break

    model.load_state_dict(best_params)
    model.eval()

    with torch.no_grad():
        wsi_v  = torch.tensor(wsi_te,  dtype=torch.float32).to(device) \
                 if wsi_te  is not None else None
        clin_v = torch.tensor(clin_te, dtype=torch.float32).to(device) \
                 if clin_te is not None else None
        pmf = model(text=clin_v, pathology=wsi_v).cpu().numpy()  # (N, 60)

    bins = np.arange(NUM_BINS, dtype=float)
    risk = -(pmf @ bins)                     # negate: larger = higher risk
    surv = 1.0 - pmf.cumsum(axis=1)         # (N, 60) survival function
    return risk, surv


# ── 5-fold CV runner ─────────────────────────────────────────────────────────
def run_model(
    name:     str,
    df:       pd.DataFrame,
    clin_X:   np.ndarray,
    wsi_X:    np.ndarray,
    skf:      StratifiedKFold,
    use_clin: bool = True,
    use_wsi:  bool = True,
) -> dict:
    print(f"\n{'─'*65}")
    print(f"  {name}")
    print(f"{'─'*65}")

    y_event = df["event"].values
    y_time  = df["time"].values
    fold_results: list[dict] = []

    for fold, (tr_idx, te_idx) in enumerate(skf.split(clin_X, y_event), 1):
        c_tr, c_te = clin_X[tr_idx], clin_X[te_idx]
        w_tr, w_te = wsi_X[tr_idx],  wsi_X[te_idx]
        y_tr_e = y_event[tr_idx]; y_te_e = y_event[te_idx]
        y_tr_t = y_time[tr_idx];  y_te_t = y_time[te_idx]

        c_tr_p, c_te_p = preprocess_clinical(c_tr, c_te)
        w_tr_p, w_te_p = preprocess_wsi(w_tr, w_te)

        risk, surv = train_deephit(
            clin_tr  = c_tr_p if use_clin else None,
            wsi_tr   = w_tr_p if use_wsi  else None,
            y_tr_time=y_tr_t, y_tr_event=y_tr_e,
            clin_te  = c_te_p if use_clin else None,
            wsi_te   = w_te_p if use_wsi  else None,
        )

        m = eval_fold(risk, surv, y_tr_e, y_tr_t, y_te_e, y_te_t)
        fold_results.append(m)

        auc1 = m.get("auc_1yr", float("nan"))
        auc3 = m.get("auc_3yr", float("nan"))
        print(
            f"  Fold {fold}  C-index={m['cindex']:.4f}"
            + (f"  AUC-1yr={auc1:.4f}" if not np.isnan(auc1) else "")
            + (f"  AUC-3yr={auc3:.4f}" if not np.isnan(auc3) else "")
        )

    agg     = aggregate_folds(fold_results)
    fold_ci = np.array([m["cindex"] for m in fold_results])
    lo, hi  = bootstrap_cindex_folds(fold_ci)
    agg["cindex_ci_lo"] = lo
    agg["cindex_ci_hi"] = hi

    print(
        f"\n  → C-index = {agg['cindex']:.4f} ± {agg['cindex_std']:.4f}"
        f"  95%CI [{lo:.4f}, {hi:.4f}]"
    )
    return agg


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  Phase 2: WSI Multimodal Survival Experiments")
    print("=" * 65)

    df      = load_merged_data()
    clin_X  = df[FEATURE_COLS].values
    wsi_cols = [c for c in df.columns if c.startswith("wsi_")]
    wsi_X   = df[wsi_cols].values

    skf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

    results: dict = {}

    # 1. WSI-only
    results["WSI_only"] = run_model(
        "WSI-only  (ScalableDeepHit, pathology modality)",
        df, clin_X, wsi_X, skf,
        use_clin=False, use_wsi=True,
    )

    # 2. Clinical+WSI fusion
    results["Clinical_WSI_fusion"] = run_model(
        "Clinical + WSI  (ScalableDeepHit, text + pathology)",
        df, clin_X, wsi_X, skf,
        use_clin=True, use_wsi=True,
    )

    # 3. Clinical-only on this WSI subset (subset baseline)
    results["Clinical_only_subset"] = run_model(
        "Clinical-only on WSI subset  (ScalableDeepHit, text modality)",
        df, clin_X, wsi_X, skf,
        use_clin=True, use_wsi=False,
    )

    # Save
    out_path = RESULTS_DIR / "phase2_wsi_experiments.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Summary table
    print(f"\n{'='*65}")
    print(f"Results saved → {out_path}")
    print(f"{'='*65}\n")

    header = f"{'Model':<47} {'C-index':>8} {'±std':>6} {'95%CI':>16}"
    print(header)
    print("─" * len(header))
    for model_name, m in results.items():
        lo = m.get("cindex_ci_lo", float("nan"))
        hi = m.get("cindex_ci_hi", float("nan"))
        print(
            f"{model_name:<47} {m['cindex']:>8.4f} "
            f"{m['cindex_std']:>6.4f}  [{lo:.4f}, {hi:.4f}]"
        )

    # Cross-reference with Phase 1 baseline (Cox PH C-index = 0.713)
    phase1_cox = 0.713
    fusion_c   = results.get("Clinical_WSI_fusion", {}).get("cindex", 0.0)
    wsi_only_c = results.get("WSI_only", {}).get("cindex", 0.0)
    subset_c   = results.get("Clinical_only_subset", {}).get("cindex", 0.0)

    print(f"\n{'─'*65}")
    print(f"Phase 1 Cox PH (full 500-patient set) : C-index = {phase1_cox:.4f}")
    print(
        f"Phase 2 Clinical+WSI fusion           : C-index = {fusion_c:.4f}"
        f"  ({'↑ improvement' if fusion_c > subset_c else '↓ no gain vs clinical-only'})"
    )
    if fusion_c > phase1_cox:
        print("✓ Multimodal WSI fusion exceeds Phase 1 Cox PH baseline")
    else:
        delta = phase1_cox - fusion_c
        print(
            f"  Note: fusion C-index is {delta:.4f} below Phase 1 Cox PH.\n"
            f"  This is expected with n≈50 — larger WSI cohort needed to close the gap."
        )


if __name__ == "__main__":
    main()
