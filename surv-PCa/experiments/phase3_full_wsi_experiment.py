#!/usr/bin/env python3
"""
Phase 3: Full WSI Multimodal Survival Experiment
=================================================
Runs the complete BCR prediction experiment on the full TCGA-PRAD cohort
with WSI features (target n ≥ 400), using the best encoder from H3.

Prerequisites:
  1. phase3_full_wsi_download.py   — download all SVS files
  2. phase2_wsi_preprocessing.py --all  OR
     phase4_h3_encoder_features.py --encoder musk  (for best encoder)

Models (5-fold CV, same protocol as Phase 1 & 2):
  1. Clinical-only baseline       (ScalableDeepHit, text only)
  2. WSI-only                     (ScalableDeepHit, pathology only)
  3. Clinical + WSI Transformer   (ScalableDeepHit, text + pathology)
  Plus: re-run Phase-1 Cox PH on the WSI-matched subset for fair comparison.

Feature file selection priority:
  wsi_features_musk.npz  →  wsi_features.npz  (auto-fallback)

Output: experiments/results/phase3_full_wsi_experiment.json

Usage:
  # Use MUSK features if available, else fall back to ResNet50-ImageNet
  conda run -n pca4 python experiments/phase3_full_wsi_experiment.py

  # Force specific feature file
  conda run -n pca4 python experiments/phase3_full_wsi_experiment.py \
      --features wsi_features_musk.npz
"""

import argparse, json, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler
from sksurv.linear_model import CoxPHSurvivalAnalysis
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
TIME_POINTS = np.array([12.0, 36.0, 60.0])
PCA_DIMS    = 128
MIN_WSI_N   = 100   # warn if fewer slides available

T_STAGE_MAP = {
    "T2a": 1, "T2b": 2, "T2c": 3,
    "T3a": 4, "T3b": 5, "T3c": 6, "T4": 7,
}
FEATURE_COLS = ["age", "gleason", "gleason_p", "gleason_s",
                "t_stage", "margin", "lymph_pos", "m0"]


# ── Data loading ───────────────────────────────────────────────────────────────
def load_merged_data(feat_npz: Path) -> pd.DataFrame:
    df = pd.read_csv(CLINICAL_TSV, sep="\t", low_memory=False)
    df["time"]  = pd.to_numeric(df["DFS_MONTHS"], errors="coerce")
    df["event"] = (df["DFS_STATUS"] == "1:Recurred/Progressed").astype(int)
    df["event"] = np.where(df["time"] > MAX_TIME, 0, df["event"])
    df["time"]  = df["time"].clip(upper=MAX_TIME)
    df = df.dropna(subset=["time"])

    df["gleason"]   = pd.to_numeric(df["GLEASON_SCORE"],             errors="coerce")
    df["gleason_p"] = pd.to_numeric(df["GLEASON_PATTERN_PRIMARY"],   errors="coerce")
    df["gleason_s"] = pd.to_numeric(df["GLEASON_PATTERN_SECONDARY"], errors="coerce")
    df["t_stage"]   = df["PATH_T_STAGE"].map(T_STAGE_MAP)
    df["margin"]    = (df["RESIDUAL_TUMOR"] == "R1").astype(float)
    df["age"]       = pd.to_numeric(df["AGE"], errors="coerce")
    df["lymph_pos"] = pd.to_numeric(df["LYMPH_NODES_EXAMINED_HE_COUNT"], errors="coerce")
    df["m0"]        = (df["CLIN_M_STAGE"] == "M0").astype(float)

    data   = np.load(feat_npz, allow_pickle=True)
    feat_d = data["features"].shape[1]
    wsi_df = pd.DataFrame(
        data["features"].astype(np.float32),
        columns=[f"wsi_{i}" for i in range(feat_d)],
    )
    wsi_df["PATIENT_ID"] = data["case_ids"].tolist()
    merged = df.merge(wsi_df, on="PATIENT_ID", how="inner")

    print(f"Dataset: {len(merged)} patients (feat_dim={feat_d})")
    print(f"Events : {merged['event'].sum()} ({merged['event'].mean()*100:.1f}%)")

    if len(merged) < MIN_WSI_N:
        print(f"\n[WARN] Only {len(merged)} patients with WSI features.")
        print("  Run phase3_full_wsi_download.py + phase2_wsi_preprocessing.py first.")

    return merged


# ── Preprocessing ──────────────────────────────────────────────────────────────
def preprocess_clinical(X_tr, X_te):
    imp = SimpleImputer(strategy="mean")
    sc  = StandardScaler()
    return (sc.fit_transform(imp.fit_transform(X_tr)).astype(np.float32),
            sc.transform(imp.transform(X_te)).astype(np.float32))


def preprocess_wsi(X_tr, X_te):
    X_tr = normalize(X_tr, norm="l2")
    X_te = normalize(X_te, norm="l2")
    n_comp = min(PCA_DIMS, X_tr.shape[0] - 1, X_tr.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    return pca.fit_transform(X_tr).astype(np.float32), \
           pca.transform(X_te).astype(np.float32)


def to_sksurv(event, time):
    return Surv.from_arrays(event.astype(bool), time)


def bootstrap_cindex_folds(fold_ci, n=2000, seed=42):
    rng  = np.random.default_rng(seed)
    boot = [np.mean(rng.choice(fold_ci, len(fold_ci), replace=True)) for _ in range(n)]
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def eval_fold(risk, surv_fn, ev_tr, t_tr, ev_te, t_te):
    c, *_ = concordance_index_censored(ev_te.astype(bool), t_te, risk)
    auc_dict = {}
    try:
        valid_tp = TIME_POINTS[(TIME_POINTS < t_te.max()) & (TIME_POINTS > t_te.min())]
        if len(valid_tp) > 0:
            auc_arr, _ = cumulative_dynamic_auc(
                to_sksurv(ev_tr, t_tr), to_sksurv(ev_te, t_te), risk, valid_tp)
            auc_dict = {f"auc_{int(tp//12)}yr": float(v)
                        for tp, v in zip(valid_tp, auc_arr)}
    except Exception:
        pass
    ibs = float("nan")
    if surv_fn is not None:
        try:
            times_ibs = np.linspace(1, min(59.9, t_te.max() * 0.99), 50)
            ibs = integrated_brier_score(
                to_sksurv(ev_tr, t_tr), to_sksurv(ev_te, t_te),
                np.array([surv_fn[:, min(int(t), NUM_BINS-1)] for t in times_ibs]).T,
                times_ibs)
        except Exception:
            pass
    return {"cindex": float(c), "ibs": ibs, **auc_dict}


def aggregate_folds(fold_results):
    agg = {}
    for k in fold_results[0]:
        vals = [f[k] for f in fold_results if not np.isnan(f[k])]
        agg[k]          = float(np.mean(vals)) if vals else float("nan")
        agg[k + "_std"] = float(np.std(vals))  if vals else float("nan")
    return agg


def _device():
    if torch.backends.mps.is_available():  return torch.device("mps")
    if torch.cuda.is_available():          return torch.device("cuda")
    return torch.device("cpu")


# ── Cox PH baseline ────────────────────────────────────────────────────────────
def train_cox(X_tr, y_tr_time, y_tr_event, X_te):
    imp = SimpleImputer(strategy="mean")
    sc  = StandardScaler()
    X_tr_s = sc.fit_transform(imp.fit_transform(X_tr))
    X_te_s = sc.transform(imp.transform(X_te))
    cox = CoxPHSurvivalAnalysis(alpha=0.1, ties="efron")
    cox.fit(X_tr_s, to_sksurv(y_tr_event, y_tr_time))
    return cox.predict(X_te_s), None


# ── ScalableDeepHit training ──────────────────────────────────────────────────
def train_deephit(clin_tr, wsi_tr, y_tr_time, y_tr_event,
                  clin_te, wsi_te, epochs=300, lr=1e-4):
    device = _device()
    text_d = clin_tr.shape[1] if clin_tr is not None else 8
    path_d = wsi_tr.shape[1]  if wsi_tr  is not None else PCA_DIMS

    model = ScalableDeepHit(
        text_dim=text_d, path_dim=path_d,
        hidden_dim=128, num_durations=NUM_BINS,
    ).to(device)

    opt     = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = DeepHitNLLLoss()
    y_t, y_e = process_labels(y_tr_time.tolist(), y_tr_event.tolist(),
                               num_bins=NUM_BINS, max_time=MAX_TIME)

    w       = np.where(y_tr_event == 1, 4.5, 1.0)
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.float32),
                                    len(w), replacement=True)
    tensors = []
    if wsi_tr  is not None: tensors.append(torch.tensor(wsi_tr))
    if clin_tr is not None: tensors.append(torch.tensor(clin_tr))
    tensors += [y_t, y_e]

    loader  = DataLoader(
        TensorDataset(*tensors),
        batch_size=min(32, len(y_tr_event)), sampler=sampler,
    )
    sched       = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_params = {k: v.clone() for k, v in model.state_dict().items()}
    best_loss, patience, counter = 1e9, 30, 0

    for _ in range(epochs):
        model.train()
        epoch_loss, valid_batches = 0.0, 0
        for batch in loader:
            idx = 0
            wsi_b  = batch[idx].to(device) if wsi_tr  is not None else None
            if wsi_tr  is not None: idx += 1
            clin_b = batch[idx].to(device) if clin_tr is not None else None
            if clin_tr is not None: idx += 1
            tb, eb = batch[idx].to(device), batch[idx+1].to(device)
            opt.zero_grad()
            pred = model(text=clin_b, pathology=wsi_b)
            loss = loss_fn(pred, tb, eb)
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item()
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
        w_t = torch.tensor(wsi_te).to(device)  if wsi_te  is not None else None
        c_t = torch.tensor(clin_te).to(device) if clin_te is not None else None
        pmf = model(text=c_t, pathology=w_t).cpu().numpy()
    bins = np.arange(NUM_BINS, dtype=float)
    return -(pmf @ bins), 1.0 - pmf.cumsum(axis=1)


# ── 5-fold CV runner ─────────────────────────────────────────────────────────
def run_model(name, df, clin_X, wsi_X, skf,
              use_clin=True, use_wsi=True, use_cox=False):
    print(f"\n{'─'*65}\n  {name}\n{'─'*65}")
    y_event, y_time = df["event"].values, df["time"].values
    fold_results = []

    for fold, (tr_idx, te_idx) in enumerate(skf.split(clin_X, y_event), 1):
        c_tr, c_te = clin_X[tr_idx], clin_X[te_idx]
        w_tr, w_te = wsi_X[tr_idx],  wsi_X[te_idx]
        y_tr_e = y_event[tr_idx]; y_te_e = y_event[te_idx]
        y_tr_t = y_time[tr_idx];  y_te_t = y_time[te_idx]

        if use_cox:
            risk, surv = train_cox(c_tr, y_tr_t, y_tr_e, c_te)
        else:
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
        print(f"  Fold {fold}  C-index={m['cindex']:.4f}"
              + (f"  AUC-1yr={auc1:.4f}" if not np.isnan(auc1) else "")
              + (f"  AUC-3yr={auc3:.4f}" if not np.isnan(auc3) else ""))

    agg    = aggregate_folds(fold_results)
    lo, hi = bootstrap_cindex_folds(np.array([f["cindex"] for f in fold_results]))
    agg["cindex_ci_lo"] = lo
    agg["cindex_ci_hi"] = hi
    print(f"\n  → C-index = {agg['cindex']:.4f} ± {agg['cindex_std']:.4f}"
          f"  95%CI [{lo:.4f}, {hi:.4f}]")
    return agg


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=str, default=None,
                        help="Feature NPZ filename in experiments/features/ "
                             "(default: auto-select MUSK > ResNet50-ImageNet)")
    args = parser.parse_args()

    print("=" * 65)
    print("  Phase 3: Full WSI Multimodal Survival Experiment")
    print("=" * 65)

    # Auto-select best available feature file
    if args.features:
        feat_path = FEATURES_DIR / args.features
    else:
        for candidate in ["wsi_features_musk.npz", "wsi_features.npz"]:
            feat_path = FEATURES_DIR / candidate
            if feat_path.exists():
                break
        else:
            print("\nERROR: No WSI feature file found.")
            print("  Run phase3_full_wsi_download.py + phase2_wsi_preprocessing.py first.")
            return

    print(f"\nUsing feature file: {feat_path.name}")
    df     = load_merged_data(feat_path)
    clin_X = df[FEATURE_COLS].values
    wsi_X  = df[[c for c in df.columns if c.startswith("wsi_")]].values

    n_splits = max(3, min(5, int(df["event"].sum())))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    results: dict = {}

    # Cox PH on WSI-matched subset (fair comparison to Phase-1 full-cohort result)
    results["Cox_PH_WSI_subset"] = run_model(
        "Cox PH — clinical features only (WSI-matched subset)",
        df, clin_X, wsi_X, skf,
        use_clin=True, use_wsi=False, use_cox=True,
    )

    # Clinical-only DeepHit
    results["Clinical_only"] = run_model(
        "Clinical-only — ScalableDeepHit (text modality)",
        df, clin_X, wsi_X, skf,
        use_clin=True, use_wsi=False,
    )

    # WSI-only DeepHit
    results["WSI_only"] = run_model(
        "WSI-only — ScalableDeepHit (pathology modality)",
        df, clin_X, wsi_X, skf,
        use_clin=False, use_wsi=True,
    )

    # Clinical + WSI fusion (Transformer CLS)
    results["Clinical_WSI_fusion"] = run_model(
        "Clinical + WSI — ScalableDeepHit (Transformer fusion)",
        df, clin_X, wsi_X, skf,
        use_clin=True, use_wsi=True,
    )

    # Metadata
    results["_meta"] = {
        "n_patients":    int(len(df)),
        "n_events":      int(df["event"].sum()),
        "event_rate_pct": float(df["event"].mean() * 100),
        "feature_file":  feat_path.name,
        "n_cv_folds":    n_splits,
        "phase1_cox_full_cohort": 0.7132,  # Phase-1 reference
    }

    out_path = RESULTS_DIR / "phase3_full_wsi_experiment.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    # Summary
    print(f"\n{'='*65}")
    print(f"Results saved → {out_path}\n")
    header = f"{'Model':<38} {'C-index':>8} {'±std':>6} {'95%CI':>16}"
    print(header)
    print("─" * len(header))
    for mname, m in results.items():
        if mname.startswith("_"):
            continue
        lo = m.get("cindex_ci_lo", float("nan"))
        hi = m.get("cindex_ci_hi", float("nan"))
        print(f"{mname:<38} {m['cindex']:>8.4f} {m['cindex_std']:>6.4f}"
              f"  [{lo:.4f}, {hi:.4f}]")

    print()
    phase1_ref = 0.7132
    fusion_c   = results["Clinical_WSI_fusion"]["cindex"]
    clin_c     = results["Clinical_only"]["cindex"]
    print(f"Phase-1 Cox PH (full 494-patient cohort) : {phase1_ref:.4f}")
    print(f"Phase-3 Clinical+WSI fusion (this run)   : {fusion_c:.4f}")
    if fusion_c > clin_c:
        print(f"✓ Multimodal gain over clinical-only: +{fusion_c - clin_c:.4f}")
    else:
        print(f"  Fusion did not improve over clinical-only "
              f"(Δ={fusion_c - clin_c:+.4f}). "
              f"Consider encoder upgrade or larger cohort.")


if __name__ == "__main__":
    main()
