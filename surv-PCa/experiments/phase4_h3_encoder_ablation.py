#!/usr/bin/env python3
"""
Phase 4 · H3: WSI Encoder Ablation
=====================================
Compares three WSI encoder choices using the same Transformer-CLS fusion
(ScalableDeepHit) on the Phase-2 subset (n ≈ 35, Clinical+WSI mode):

  1. ResNet50-ImageNet   → wsi_features.npz          (Phase-2 result)
  2. ResNet50-RandomInit → wsi_features_random.npz
  3. MUSK (ms_aug=True)  → wsi_features_musk.npz

Prerequisites:
  - Run phase4_h3_encoder_features.py first to produce random/MUSK features.

Output: experiments/results/phase4_h3_encoder_ablation.json

Usage:
  conda run -n pca4 python experiments/phase4_h3_encoder_ablation.py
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
TIME_POINTS = np.array([12.0, 36.0, 60.0])
PCA_DIMS    = 128

T_STAGE_MAP = {
    "T2a": 1, "T2b": 2, "T2c": 3,
    "T3a": 4, "T3b": 5, "T3c": 6, "T4": 7,
}
FEATURE_COLS = ["age", "gleason", "gleason_p", "gleason_s",
                "t_stage", "margin", "lymph_pos", "m0"]

ENCODER_FILES = {
    "ResNet50_ImageNet":   "wsi_features.npz",
    "ResNet50_RandomInit": "wsi_features_random.npz",
    "MUSK_ms_aug":         "wsi_features_musk.npz",
    "TITAN":               "wsi_features_titan.npz",
}


# ── Data loading ───────────────────────────────────────────────────────────────
def load_clinical() -> pd.DataFrame:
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
    return df


def load_merged(clinical_df, feat_npz: Path) -> pd.DataFrame:
    data   = np.load(feat_npz, allow_pickle=True)
    feat_d = int(data["features"].shape[1])
    wsi_df = pd.DataFrame(
        data["features"].astype(np.float32),
        columns=[f"wsi_{i}" for i in range(feat_d)],
    )
    wsi_df["PATIENT_ID"] = data["case_ids"].tolist()
    merged = clinical_df.merge(wsi_df, on="PATIENT_ID", how="inner")
    print(f"  {feat_npz.name}: {len(merged)} patients, "
          f"{merged['event'].sum()} events, feat_dim={feat_d}")
    return merged


# ── Preprocessing & helpers (identical to other phase scripts) ─────────────────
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


# ── Train ScalableDeepHit (Transformer fusion, Clinical+WSI) ──────────────────
def train_deephit(clin_tr, wsi_tr, y_tr_time, y_tr_event,
                  clin_te, wsi_te, epochs=300, lr=1e-4):
    device = _device()
    model  = ScalableDeepHit(
        text_dim=clin_tr.shape[1],
        path_dim=wsi_tr.shape[1],
        hidden_dim=128, num_durations=NUM_BINS,
    ).to(device)

    opt     = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = DeepHitNLLLoss()
    y_t, y_e = process_labels(y_tr_time.tolist(), y_tr_event.tolist(),
                               num_bins=NUM_BINS, max_time=MAX_TIME)

    w       = np.where(y_tr_event == 1, 4.5, 1.0)
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.float32),
                                    len(w), replacement=True)
    loader  = DataLoader(
        TensorDataset(torch.tensor(wsi_tr), torch.tensor(clin_tr), y_t, y_e),
        batch_size=min(16, len(y_tr_event)), sampler=sampler,
    )
    sched       = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_params = {k: v.clone() for k, v in model.state_dict().items()}
    best_loss, patience, counter = 1e9, 30, 0

    for _ in range(epochs):
        model.train()
        epoch_loss, valid_batches = 0.0, 0
        for wsi_b, clin_b, tb, eb in loader:
            wsi_b, clin_b = wsi_b.to(device), clin_b.to(device)
            tb, eb = tb.to(device), eb.to(device)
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
        pmf = model(
            text=torch.tensor(clin_te).to(device),
            pathology=torch.tensor(wsi_te).to(device),
        ).cpu().numpy()
    bins = np.arange(NUM_BINS, dtype=float)
    return -(pmf @ bins), 1.0 - pmf.cumsum(axis=1)


# ── 5-fold CV per encoder ──────────────────────────────────────────────────────
def run_encoder(enc_name, df, clin_X, wsi_X, skf):
    print(f"\n{'─'*65}\n  Encoder: {enc_name}\n{'─'*65}")
    y_event, y_time = df["event"].values, df["time"].values
    fold_results = []

    for fold, (tr_idx, te_idx) in enumerate(skf.split(clin_X, y_event), 1):
        c_tr_p, c_te_p = preprocess_clinical(clin_X[tr_idx], clin_X[te_idx])
        w_tr_p, w_te_p = preprocess_wsi(wsi_X[tr_idx], wsi_X[te_idx])
        risk, surv = train_deephit(
            c_tr_p, w_tr_p, y_time[tr_idx], y_event[tr_idx],
            c_te_p, w_te_p,
        )
        m = eval_fold(risk, surv,
                      y_event[tr_idx], y_time[tr_idx],
                      y_event[te_idx], y_time[te_idx])
        fold_results.append(m)
        auc1 = m.get("auc_1yr", float("nan"))
        print(f"  Fold {fold}  C-index={m['cindex']:.4f}"
              + (f"  AUC-1yr={auc1:.4f}" if not np.isnan(auc1) else ""))

    agg    = aggregate_folds(fold_results)
    lo, hi = bootstrap_cindex_folds(np.array([f["cindex"] for f in fold_results]))
    agg["cindex_ci_lo"] = lo
    agg["cindex_ci_hi"] = hi
    print(f"\n  → C-index = {agg['cindex']:.4f} ± {agg['cindex_std']:.4f}"
          f"  95%CI [{lo:.4f}, {hi:.4f}]")
    return agg


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  Phase 4 · H3: WSI Encoder Ablation (Clinical+WSI, Transformer)")
    print("=" * 65)

    clinical_df = load_clinical()
    results = {}

    for enc_name, fname in ENCODER_FILES.items():
        feat_path = FEATURES_DIR / fname
        if not feat_path.exists():
            print(f"\n[SKIP] {fname} not found — run phase4_h3_encoder_features.py first")
            continue

        df     = load_merged(clinical_df, feat_path)
        clin_X = df[FEATURE_COLS].values
        wsi_X  = df[[c for c in df.columns if c.startswith("wsi_")]].values

        skf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)

        results[enc_name] = run_encoder(enc_name, df, clin_X, wsi_X, skf)
        # note potential data leakage for MUSK trained on TCGA
        if "MUSK" in enc_name:
            results[enc_name]["note"] = (
                "MUSK trained on TCGA-PRAD slides — performance may be inflated "
                "due to data leakage. Compare vs RandomInit to assess magnitude."
            )

    out_path = RESULTS_DIR / "phase4_h3_encoder_ablation.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*65}")
    print(f"Results saved → {out_path}\n")
    header = f"{'Encoder':<28} {'C-index':>8} {'±std':>6} {'95%CI':>16}"
    print(header)
    print("─" * len(header))
    for name, m in results.items():
        lo = m.get("cindex_ci_lo", float("nan"))
        hi = m.get("cindex_ci_hi", float("nan"))
        tag = " *leak*" if "MUSK" in name else ""
        print(f"{name:<28} {m['cindex']:>8.4f} {m['cindex_std']:>6.4f}"
              f"  [{lo:.4f}, {hi:.4f}]{tag}")
    print()
    print("* MUSK performance may be inflated (TCGA-PRAD in training data).")
    print("  Key comparison: MUSK vs RandomInit quantifies leakage-adjusted gain.")


if __name__ == "__main__":
    main()
