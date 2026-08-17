#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

"""
import os
import shutil
import traceback
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import joblib

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split, KFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve, auc

from sksurv.metrics import concordance_index_ipcw

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
EXPR_F = DATA_DIR / "expr_samples_x_genes.csv"
MUT_F  = DATA_DIR / "mut_samples_x_genes.csv"
SURV_F = DATA_DIR / "survival_aligned.csv"
CLIN_F = DATA_DIR / "clinical_tcga_paad_survival_full.csv"

RUN_TAG = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_BASE = PROJECT_ROOT / "output" / "multimodal_mlp"
OUT_DIR = OUT_BASE / "result_19"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 79
TEST_FRAC = 0.2
N_FOLDS = 10         # 10-fold CV
BATCH_SIZE = 25
NUM_WORKERS = 10
EPOCHS = 500        # set as required
LR = 0.0001 #1e-4
WEIGHT_DECAY = 1e-3
GRAD_CLIP_NORM = 1.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = True if torch.cuda.is_available() else False

np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

print("Device selected:", DEVICE, "USE_AMP:", USE_AMP)
print("PyTorch version:", torch.__version__)

# ---------------- Best config (edit here to tweak) -------------------
BEST_CFG_OVERRIDES = {
    "expr_layers": [800, 80, 10, 4],
    "expr_dropouts": [0.5, 0.4, 0.3, 0.3],
    "mut_layers": [180],
    "mut_dropouts": 0.5,
    "clin_layers": [80],
    "clin_dropouts": 0.4,
    "merged_layers": [200],
    "merged_dropouts": 0.5
}

# ---------------- utilities ---------------------
def ensure_dir(d): Path(d).mkdir(parents=True, exist_ok=True)

def normalize_patient_token_from_sample(sample_id: str) -> str:
    if pd.isna(sample_id): return ""
    s = str(sample_id).strip(); parts = s.split('-')
    if len(parts) >= 3: return '-'.join(parts[:3]).upper()
    return s[:12].upper()

def prepare_survival_table(surv_df):
    sd = surv_df.copy(); cols_lower = [c.lower() for c in sd.columns]
    sample_col = None
    for cand in ['sample','barcode','bcr_patient_barcode','unnamed: 0','_patient','submitter_id','id','case_id','submitter_id']:
        if cand in cols_lower:
            sample_col = sd.columns[cols_lower.index(cand)]; break
    time_col = None
    for cand in ['os.time','os_time','days_to_death','days_to_last_follow_up','time','survival_time','days']:
        if cand in cols_lower: time_col = sd.columns[cols_lower.index(cand)]; break
    event_col = None
    for cand in ['os','vital_status','status','event','deceased','board deceased']:
        if cand in cols_lower: event_col = sd.columns[cols_lower.index(cand)]; break
    if sample_col is None or time_col is None:
        raise RuntimeError("Could not find sample/time columns in survival file. Inspect columns.")
    sd['patient_token'] = sd[sample_col].astype(str).map(normalize_patient_token_from_sample)
    sd['time'] = pd.to_numeric(sd[time_col], errors='coerce')
    if event_col is not None:
        ev = sd[event_col]; sd['event'] = pd.to_numeric(ev, errors='coerce')
        if sd['event'].isna().all():
            sd['event'] = ev.astype(str).str.contains('dead|deceased|died|1|true', case=False).astype(int)
        else:
            sd['event'] = sd['event'].fillna(0).astype(int)
    else:
        sd['event'] = 0
    sd = sd[sd['time'].notna()].copy()
    def pick_row(group):
        evrows = group[group['event'] == 1]
        if len(evrows) > 0: return evrows.loc[evrows['time'].idxmax()]
        return group.loc[group['time'].idxmax()]
    try:
        sd_clean = sd.groupby('patient_token', as_index=False).apply(lambda g: pick_row(g), include_groups=False).reset_index(drop=True)
    except TypeError:
        sd_clean = sd.groupby('patient_token', as_index=False).apply(lambda g: pick_row(g)).reset_index(drop=True)
    surv_out = sd_clean[['patient_token','time','event']].copy()
    return surv_out

def robust_read_clinical(path):
    if not path.exists(): return None
    tries = []
    try:
        df = pd.read_csv(path, index_col=0)
        tries.append(("index_col=0", df.shape))
        cols_lower = [c.lower() for c in df.columns]
        for cand in ['sample','barcode','bcr_patient_barcode','patient','submitter_id','case_id','id']:
            if cand in cols_lower:
                try:
                    df = df.set_index([c for c in df.columns if c.lower()==cand][0])
                    tries.append(("reset index from column "+cand, df.shape))
                    break
                except Exception:
                    pass
        return df
    except Exception as e:
        tries.append(("index_col=0 failed", str(e)))
    try:
        df = pd.read_csv(path, sep=None, engine='python')
        tries.append(("sep=None engine=python", df.shape))
        cols_lower = [c.lower() for c in df.columns]
        for cand in ['sample','barcode','bcr_patient_barcode','patient','submitter_id','case_id','id']:
            if cand in cols_lower:
                try:
                    df = df.set_index([c for c in df.columns if c.lower()==cand][0])
                    tries.append(("set index to "+cand, df.shape))
                    break
                except Exception:
                    pass
        return df
    except Exception as e:
        tries.append(("sep autodetect failed", str(e)))
    try:
        df = pd.read_csv(path, sep='\t', engine='python')
        tries.append(("sep='\\t'", df.shape))
        cols_lower = [c.lower() for c in df.columns]
        for cand in ['sample','barcode','bcr_patient_barcode','patient','submitter_id','case_id','id']:
            if cand in cols_lower:
                try:
                    df = df.set_index([c for c in df.columns if c.lower()==cand][0])
                    tries.append(("set index to "+cand, df.shape))
                    break
                except Exception:
                    pass
        return df
    except Exception as e:
        tries.append(("tab read failed", str(e)))
    print("Clinical read attempts:", tries)
    return None

def process_clinical_df(clin_df):
    if clin_df is None: return None
    df = clin_df.copy()
    cols_lower = [c.lower() for c in df.columns]
    gender_col = None
    for cand in ['demographic.gender','gender','sex','patient.gender']:
        for i,c in enumerate(cols_lower):
            if cand in c:
                gender_col = df.columns[i]; break
        if gender_col is not None: break
    numeric_candidates = []
    for i,c in enumerate(cols_lower):
        if 'age' in c or 'days' in c or 'follow_up' in c or 'time' in c:
            numeric_candidates.append(df.columns[i])
    out = pd.DataFrame(index=df.index)
    if gender_col is not None:
        g = df[gender_col].astype(str).str.strip().str.lower()
        female_mask = g.str.contains(r'female|f\b|fem', regex=True, na=False)
        male_mask = g.str.contains(r'male|m\b|masc', regex=True, na=False)
        if pd.api.types.is_numeric_dtype(df[gender_col]):
            out['C_demographic.gender'] = pd.to_numeric(df[gender_col], errors='coerce').fillna(np.nan)
        else:
            val = pd.Series(data=np.nan, index=df.index)
            val[female_mask] = 1
            val[~female_mask & male_mask] = 0
            if val.isna().all():
                first = g.str[0]
                val[first=='f'] = 1
                val[first=='m'] = 0
            out['C_demographic.gender'] = val.astype('float')
        print("Collapsed gender into single binary column: 'C_demographic.gender' (female=1, male=0)")
    for col in numeric_candidates:
        if col == gender_col: continue
        s = pd.to_numeric(df[col], errors='coerce')
        out[f"C_{col}"] = s
    drop_cols = out.columns[out.isna().all()].tolist()
    if drop_cols:
        print("Dropping clinical columns that are all-NaN (no info):", drop_cols)
        out = out.drop(columns=drop_cols)
    out.columns = [str(c).replace(' ', '.').replace('/', '.').replace('\\', '.') for c in out.columns]
    return out

def make_structured_array(times, events):
    return np.array([(bool(e), float(t)) for e,t in zip(events, times)], dtype=[('event','?'),('time','<f8')])

# ---------------- model utilities ----------------
def _expand_dropout_spec(drop_spec, n_layers, default=0.35):
    if isinstance(drop_spec, (list, tuple, np.ndarray)):
        if len(drop_spec) >= n_layers: return list(drop_spec[:n_layers])
        pad_val = float(drop_spec[-1]) if len(drop_spec)>0 else default
        return list(drop_spec) + [pad_val]*(n_layers - len(drop_spec))
    else:
        return [float(drop_spec)]*n_layers

def _norm_layer(num_features):
    return nn.LayerNorm(num_features)

class MMWrapperSimple(nn.Module):
    def __init__(self, expr_idx, mut_idx, clin_idx, expr_layers, mut_layers, clin_layers, merged_layers, expr_dropouts=0.35, mut_dropouts=0.35, clin_dropouts=0.35, merged_dropouts=0.35):
        super().__init__()
        self.expr_idx = expr_idx; self.mut_idx = mut_idx; self.clin_idx = clin_idx
        if len(expr_idx)>0 and expr_layers:
            edrops = _expand_dropout_spec(expr_dropouts, len(expr_layers), default=0.35)
            el = []; prev = len(expr_idx)
            for h,d in zip(expr_layers, edrops):
                el += [nn.Linear(prev,h), _norm_layer(h), nn.ReLU(inplace=True), nn.Dropout(d)]; prev = h
            self.expr_net = nn.Sequential(*el); self.expr_out = expr_layers[-1]
        else:
            self.expr_net = None; self.expr_out = 0
        if len(mut_idx)>0 and mut_layers:
            mdrops = _expand_dropout_spec(mut_dropouts, len(mut_layers), default=0.35)
            ml = []; prev = len(mut_idx)
            for h,d in zip(mut_layers, mdrops):
                ml += [nn.Linear(prev,h), _norm_layer(h), nn.ReLU(inplace=True), nn.Dropout(d)]; prev = h
            self.mut_net = nn.Sequential(*ml); self.mut_out = mut_layers[-1]
        else:
            self.mut_net = None; self.mut_out = 0
        if len(clin_idx)>0 and clin_layers:
            cdrops = _expand_dropout_spec(clin_dropouts, len(clin_layers), default=0.35)
            cl = []; prev = len(clin_idx)
            for h,d in zip(clin_layers, cdrops):
                cl += [nn.Linear(prev,h), _norm_layer(h), nn.ReLU(inplace=True), nn.Dropout(d)]; prev = h
            self.clin_net = nn.Sequential(*cl); self.clin_out = clin_layers[-1]
        else:
            self.clin_net = None; self.clin_out = 0
        merged_in = int(self.expr_out + self.mut_out + self.clin_out)
        if merged_in == 0:
            self.head = nn.Sequential(nn.Linear(1,1))
        else:
            mdrops = _expand_dropout_spec(merged_dropouts, len(merged_layers), default=0.35)
            merged_seq = []; prev = merged_in
            for h,d in zip(merged_layers, mdrops):
                merged_seq += [nn.Linear(prev,h), _norm_layer(h), nn.ReLU(inplace=True), nn.Dropout(d)]; prev = h
            merged_seq += [nn.Linear(prev,1)]
            self.head = nn.Sequential(*merged_seq)
    def forward(self, x_concat):
        out_parts = []
        if self.expr_net is not None and len(self.expr_idx)>0:
            x_expr = x_concat[:, self.expr_idx]; out_expr = self.expr_net(x_expr); out_parts.append(out_expr)
        elif len(self.expr_idx)>0:
            out_parts.append(torch.zeros((x_concat.shape[0], self.expr_out), device=x_concat.device))
        if self.mut_net is not None and len(self.mut_idx)>0:
            x_mut = x_concat[:, self.mut_idx]; out_mut = self.mut_net(x_mut); out_parts.append(out_mut)
        elif len(self.mut_idx)>0:
            out_parts.append(torch.zeros((x_concat.shape[0], self.mut_out), device=x_concat.device))
        if self.clin_net is not None and len(self.clin_idx)>0:
            x_clin = x_concat[:, self.clin_idx]; out_clin = self.clin_net(x_clin); out_parts.append(out_clin)
        elif len(self.clin_idx)>0:
            out_parts.append(torch.zeros((x_concat.shape[0], self.clin_out), device=x_concat.device))
        if len(out_parts)==0:
            cat = torch.zeros((x_concat.shape[0],1), device=x_concat.device)
        else:
            cat = torch.cat(out_parts, dim=1)
        return self.head(cat).squeeze(-1)

# Cox partial likelihood loss
def neg_log_partial_likelihood(risk_scores, times, events):
    device = risk_scores.device if torch.is_tensor(risk_scores) else None
    if not torch.is_tensor(times): times = torch.tensor(times, dtype=torch.float32, device=device)
    else: times = times.to(device).to(dtype=torch.float32)
    if not torch.is_tensor(events): events = torch.tensor(events, dtype=torch.float32, device=device)
    else: events = events.to(device).to(dtype=torch.float32)
    if torch.is_tensor(risk_scores): rs = risk_scores.to(device).to(dtype=torch.float32)
    else: rs = torch.tensor(risk_scores, dtype=torch.float32, device=device)
    order = torch.argsort(times, descending=True)
    rs_ord = rs[order]; ev = events[order]
    try:
        lse = torch.logcumsumexp(rs_ord, dim=0)
    except Exception:
        lse = []
        for i in range(len(rs_ord)):
            if i == 0: lse.append(rs_ord[0])
            else:
                a = lse[-1]; b = rs_ord[i]; m = torch.maximum(a,b)
                lse.append(m + torch.log(torch.exp(a-m) + torch.exp(b-m)))
        lse = torch.stack(lse)
    loss = torch.sum(ev * (rs_ord - lse))
    return -loss / (ev.sum() + 1e-8)

# plotting helpers
def save_plot_train_val(values_train, values_val, outpath, ylabel, title):
    plt.figure(figsize=(6,4))
    if len(values_train): plt.plot(values_train, label='train')
    if len(values_val): plt.plot(values_val, label='val')
    plt.xlabel('Epoch'); plt.ylabel(ylabel); plt.title(title); plt.legend(); plt.tight_layout()
    plt.savefig(outpath); plt.close()

def save_roc_pr(y_true, scores, out_prefix, title_prefix=""):
    try:
        fpr, tpr, _ = roc_curve(y_true, scores)
        roc_auc = auc(fpr, tpr)
        plt.figure(figsize=(6,5))
        plt.plot(fpr, tpr, label=f"AUC={roc_auc:.3f}")
        plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"{title_prefix} ROC"); plt.legend(); plt.tight_layout()
        plt.savefig(out_prefix + "_roc.png"); plt.close()
    except Exception as e:
        print("Could not plot ROC:", e)
    try:
        prec, rec, _ = precision_recall_curve(y_true, scores)
        pr_auc = auc(rec, prec)
        plt.figure(figsize=(6,5))
        plt.plot(rec, prec, label=f"PR AUC={pr_auc:.3f}")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"{title_prefix} PR"); plt.legend(); plt.tight_layout()
        plt.savefig(out_prefix + "_pr.png"); plt.close()
    except Exception as e:
        print("Could not plot PR:", e)

# ---------------- CV training (single-run HPT-less) ----------------
def run_cv_fixed(cfg, X, times, events, feature_names, expr_idx, mut_idx, clin_idx,
                 device=DEVICE, n_folds=N_FOLDS, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE, out_root=OUT_DIR):
    tag = "multimodal_fixed"
    out_dir = Path(out_root) / tag
    ensure_dir(out_dir)
    ensure_dir(out_dir / "models"); ensure_dir(out_dir / "history"); ensure_dir(out_dir / "plots"); ensure_dir(out_dir / "data_split")

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    X_all = X.copy(); t_all = times.copy(); e_all = events.copy()
    per_fold_results = []
    fold = 0

    for tr_idx, val_idx in kf.split(X_all):
        fold += 1
        print(f"[FIXED] fold {fold}/{n_folds}")
        Xtr = X_all[tr_idx]; Xval = X_all[val_idx]
        ttr = t_all[tr_idx]; etr = e_all[tr_idx]
        tval = t_all[val_idx]; evals = e_all[val_idx]

        model = MMWrapperSimple(expr_idx, mut_idx, clin_idx,
                                cfg.get("expr_layers", []), cfg.get("mut_layers", []), cfg.get("clin_layers", []), cfg.get("merged_layers", []),
                                cfg.get("expr_dropouts", 0.35), cfg.get("mut_dropouts", 0.35), cfg.get("clin_dropouts", 0.35), cfg.get("merged_dropouts", 0.35)).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)

        train_ds = TensorDataset(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ttr, dtype=torch.float32), torch.tensor(etr, dtype=torch.float32))
        val_ds   = TensorDataset(torch.tensor(Xval, dtype=torch.float32), torch.tensor(tval, dtype=torch.float32), torch.tensor(evals, dtype=torch.float32))
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=NUM_WORKERS)
        val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=NUM_WORKERS)

        history = {'epoch': [], 'train_loss': [], 'val_loss': [], 'train_c': [], 'val_c': []}
        scaler_amp = torch.cuda.amp.GradScaler(enabled=USE_AMP) if USE_AMP and hasattr(torch.cuda.amp, "GradScaler") else None

        for epoch in range(epochs):
            model.train(); total_loss=0.0; n_samples=0
            for xb_np, ytime_np, yevt_np in train_loader:
                xb = xb_np.to(device); ytime = ytime_np.to(device); yevt = yevt_np.to(device)
                optimizer.zero_grad()
                if USE_AMP:
                    with torch.cuda.amp.autocast():
                        out_eval = model(xb)
                        loss = neg_log_partial_likelihood(out_eval, ytime, yevt)
                    scaler_amp.scale(loss).backward(); scaler_amp.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                    scaler_amp.step(optimizer); scaler_amp.update()
                else:
                    out_eval = model(xb)
                    loss = neg_log_partial_likelihood(out_eval, ytime, yevt)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM); optimizer.step()
                total_loss += float(loss.item()) * xb.size(0); n_samples += xb.size(0)
            train_loss = total_loss / max(1, n_samples)

            # train concordance
            model.eval(); preds_train=[]; times_train=[]; evs_train=[]
            with torch.no_grad():
                for xb_np, ytime_np, yevt_np in train_loader:
                    xb = xb_np.to(device)
                    out_eval = model(xb)
                    preds_train.append(out_eval.detach().cpu().numpy()); times_train.append(ytime_np.numpy()); evs_train.append(yevt_np.numpy())
            preds_train = np.concatenate(preds_train) if preds_train else np.array([])
            times_train = np.concatenate(times_train) if times_train else np.array([])
            evs_train = np.concatenate(evs_train) if evs_train else np.array([])
            try:
                train_c = float(concordance_index_ipcw(make_structured_array(ttr, etr), make_structured_array(times_train, evs_train), preds_train)[0])
            except Exception:
                train_c = np.nan

            # validation
            val_preds=[]; val_times=[]; val_events=[]; total_val_loss=0.0; nval=0
            with torch.no_grad():
                for xb_np, ytime_np, yevt_np in val_loader:
                    xb = xb_np.to(device); ytime = ytime_np.to(device); yevt = yevt_np.to(device)
                    out_eval = model(xb)
                    loss_val = neg_log_partial_likelihood(out_eval, ytime, yevt)
                    total_val_loss += float(loss_val.item()) * xb.size(0); nval += xb.size(0)
                    val_preds.append(out_eval.detach().cpu().numpy()); val_times.append(ytime_np.numpy()); val_events.append(yevt_np.numpy())
            val_loss = total_val_loss / max(1, nval)
            if len(val_preds)==0:
                val_c = np.nan
            else:
                val_preds_arr = np.concatenate(val_preds); vt = np.concatenate(val_times); ve = np.concatenate(val_events)
                try:
                    val_c = float(concordance_index_ipcw(make_structured_array(ttr, etr), make_structured_array(vt, ve), val_preds_arr)[0])
                except Exception:
                    val_c = np.nan

            history['epoch'].append(epoch+1); history['train_loss'].append(float(train_loss)); history['val_loss'].append(float(val_loss))
            history['train_c'].append(float(train_c) if not pd.isna(train_c) else np.nan); history['val_c'].append(float(val_c) if not pd.isna(val_c) else np.nan)

        # finalize fold preds (train and val)
        with torch.no_grad():
            tr_preds=[]; tr_times=[]; tr_events=[]
            for xb_np, ytime_np, yevt_np in train_loader:
                xb = xb_np.to(device)
                out_eval = model(xb)
                tr_preds.append(out_eval.detach().cpu().numpy()); tr_times.append(ytime_np.numpy()); tr_events.append(yevt_np.numpy())
            tr_preds = np.concatenate(tr_preds) if tr_preds else np.array([])
            tr_times = np.concatenate(tr_times) if tr_times else np.array([])
            tr_events = np.concatenate(tr_events) if tr_events else np.array([])

            v_preds=[]; v_times=[]; v_events=[]
            for xb_np, ytime_np, yevt_np in val_loader:
                xb = xb_np.to(device)
                out_eval = model(xb)
                v_preds.append(out_eval.detach().cpu().numpy()); v_times.append(ytime_np.numpy()); v_events.append(yevt_np.numpy())
            v_preds = np.concatenate(v_preds) if v_preds else np.array([])
            v_times = np.concatenate(v_times) if v_times else np.array([])
            v_events = np.concatenate(v_events) if v_events else np.array([])

        # Save fold artifacts
        fold_model_path = out_dir / "models" / f"fold_{fold}_state_dict.pt"
        torch.save(model.state_dict(), fold_model_path)
        hist_path = out_dir / "history" / f"fold_{fold}_history.csv"
        pd.DataFrame(history).to_csv(hist_path, index=False)

        short_title = f"f{fold}"
        try:
            save_plot_train_val(history['train_c'], history['val_c'], out_dir / "plots" / f"fold_{fold}_concordance.png", ylabel="Concordance", title=f"{short_title} concord")
            save_plot_train_val(history['train_loss'], history['val_loss'], out_dir / "plots" / f"fold_{fold}_loss.png", ylabel="Loss", title=f"{short_title} loss")
        except Exception:
            pass

        # save fold preds/times/events for selection and plotting
        np.save(out_dir / "data_split" / f"fold_{fold}_train_preds.npy", tr_preds)
        np.save(out_dir / "data_split" / f"fold_{fold}_train_times.npy", tr_times)
        np.save(out_dir / "data_split" / f"fold_{fold}_train_events.npy", tr_events)
        np.save(out_dir / "data_split" / f"fold_{fold}_val_preds.npy", v_preds)
        np.save(out_dir / "data_split" / f"fold_{fold}_val_times.npy", v_times)
        np.save(out_dir / "data_split" / f"fold_{fold}_val_events.npy", v_events)
        
        # ================== SAVE FOLD FEATURE MATRICES ==================
        np.save(out_dir / "data_split" / f"fold_{fold}_train_X.npy", Xtr)
        np.save(out_dir / "data_split" / f"fold_{fold}_val_X.npy", Xval)

        # Also save indices for traceability
        np.save(out_dir / "data_split" / f"fold_{fold}_train_idx.npy", tr_idx)
        np.save(out_dir / "data_split" / f"fold_{fold}_val_idx.npy", val_idx)
        # ================================================================
              

        try:
            fold_c = float(concordance_index_ipcw(make_structured_array(ttr, etr), make_structured_array(v_times, v_events), v_preds)[0])
        except Exception:
            fold_c = np.nan

        per_fold_results.append({
            'fold': fold,
            'fold_c': fold_c,
            'model_path': str(fold_model_path),
            'history_path': str(hist_path),
            'plot_concordance': str(out_dir / "plots" / f"fold_{fold}_concordance.png"),
            'plot_loss': str(out_dir / "plots" / f"fold_{fold}_loss.png"),
            'train_idx': tr_idx,
            'val_idx': val_idx
        })

        del model; torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # pick best fold and remove others
    best = max(per_fold_results, key=lambda x: (float(x['fold_c']) if not pd.isna(x['fold_c']) else -np.inf))
    best_fold = int(best['fold']); best_c = float(best['fold_c']) if not pd.isna(best['fold_c']) else np.nan
    print(f"[FIXED] Best fold: {best_fold} (val concordance={best_c:.4f})")

    kept_model_dst = out_dir / "models" / f"best_fold_{best_fold}_state_dict.pt"
    kept_history_dst = out_dir / "history" / f"best_fold_{best_fold}_history.csv"
    kept_plot_conc_dst = out_dir / "plots" / f"best_fold_{best_fold}_concordance.png"
    kept_plot_loss_dst = out_dir / "plots" / f"best_fold_{best_fold}_loss.png"


    for info in per_fold_results:
        if int(info['fold']) == best_fold:
            try: shutil.move(info['model_path'], kept_model_dst)
            except Exception: pass
            try: shutil.move(info['history_path'], kept_history_dst)
            except Exception: pass
            try: shutil.move(info['plot_concordance'], kept_plot_conc_dst)
            except Exception: pass
            try: shutil.move(info['plot_loss'], kept_plot_loss_dst)
            except Exception: pass
        else:
            # remove non-best artifacts
            for p in ('model_path','history_path','plot_concordance','plot_loss'):
                fpath = info.get(p)
                if fpath and os.path.exists(fpath):
                    try: os.remove(fpath)
                    except Exception: pass
            for suf in ['train_preds','train_times','train_events','val_preds','val_times','val_events',
                        'train_X','val_X','train_idx','val_idx']:
                p = out_dir / "data_split" / f"fold_{info['fold']}_{suf}.npy"
                try:
                    if p.exists(): p.unlink()
                except Exception:
                    pass

    # ====================== V12 ADDITION ======================
    # Save FULL best-fold model AFTER best_fold_<k>_state_dict.pt exists
    best_full_model_dst = out_dir / "models" / f"best_fold_{best_fold}_full_model.pt"

    model_full = MMWrapperSimple(
        expr_idx, mut_idx, clin_idx,
        cfg.get("expr_layers", []),
        cfg.get("mut_layers", []),
        cfg.get("clin_layers", []),
        cfg.get("merged_layers", []),
        cfg.get("expr_dropouts", 0.35),
        cfg.get("mut_dropouts", 0.35),
        cfg.get("clin_dropouts", 0.35),
        cfg.get("merged_dropouts", 0.35)
        ).to(device)

    state = torch.load(kept_model_dst, map_location=device)
    model_full.load_state_dict(state)
    model_full.eval()

    torch.save({
        "model": model_full,
        "expr_idx": expr_idx,
        "mut_idx": mut_idx,
        "clin_idx": clin_idx,
        "feature_names": feature_names,
        "config": cfg
        }, best_full_model_dst)

    print("Saved FULL best-fold model to:", best_full_model_dst)
    assert best_full_model_dst.exists(), "Best full model was not saved!"
    
    # Free GPU memory (optional but recommended)
    del model_full
    torch.cuda.empty_cache()
# =========================================================

    # load best-fold preds/times/events for AUROC/PR plotting and final metrics
    train_preds_path = out_dir / "data_split" / f"fold_{best_fold}_train_preds.npy"
    train_times_path = out_dir / "data_split" / f"fold_{best_fold}_train_times.npy"
    train_events_path = out_dir / "data_split" / f"fold_{best_fold}_train_events.npy"
    val_preds_path = out_dir / "data_split" / f"fold_{best_fold}_val_preds.npy"
    val_times_path = out_dir / "data_split" / f"fold_{best_fold}_val_times.npy"
    val_events_path = out_dir / "data_split" / f"fold_{best_fold}_val_events.npy"

    train_preds = np.load(train_preds_path) if train_preds_path.exists() else np.array([])
    train_times = np.load(train_times_path) if train_times_path.exists() else np.array([])
    train_events = np.load(train_events_path) if train_events_path.exists() else np.array([])
    val_preds = np.load(val_preds_path) if val_preds_path.exists() else np.array([])
    val_times = np.load(val_times_path) if val_times_path.exists() else np.array([])
    val_events = np.load(val_events_path) if val_events_path.exists() else np.array([])

    median_train_t = int(np.median(times))
    train_bin = ((train_events == 1) & (train_times <= median_train_t)).astype(int) if train_preds.size else np.array([])
    val_bin = ((val_events == 1) & (val_times <= median_train_t)).astype(int) if val_preds.size else np.array([])

    # save combined train/val AUROC and PR plots for best fold
    try:
        if train_preds.size or val_preds.size:
            if train_preds.size:
                fpr_t, tpr_t, _ = roc_curve(train_bin, train_preds); auc_t = auc(fpr_t, tpr_t)
            if val_preds.size:
                fpr_v, tpr_v, _ = roc_curve(val_bin, val_preds); auc_v = auc(fpr_v, tpr_v)
            plt.figure(figsize=(6,5))
            if train_preds.size: plt.plot(fpr_t, tpr_t, label=f"train AUC={auc_t:.3f}")
            if val_preds.size: plt.plot(fpr_v, tpr_v, label=f"val AUC={auc_v:.3f}")
            plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title(f"best f{best_fold} AUROC"); plt.legend(); plt.tight_layout()
            plt.savefig(out_dir / "plots" / f"best_fold_train_val_auroc.png"); plt.close()
    except Exception as e:
        print("Could not plot combined AUROC:", e)

    try:
        if train_preds.size:
            prec_t, rec_t, _ = precision_recall_curve(train_bin, train_preds); pr_auc_t = auc(rec_t, prec_t)
        if val_preds.size:
            prec_v, rec_v, _ = precision_recall_curve(val_bin, val_preds); pr_auc_v = auc(rec_v, prec_v)
        plt.figure(figsize=(6,5))
        if train_preds.size: plt.plot(rec_t, prec_t, label=f"train PR AUC={pr_auc_t:.3f}")
        if val_preds.size: plt.plot(rec_v, prec_v, label=f"val PR AUC={pr_auc_v:.3f}")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title(f"best f{best_fold} PR"); plt.legend(); plt.tight_layout()
        plt.savefig(out_dir / "plots" / f"best_fold_train_val_pr.png"); plt.close()
    except Exception as e:
        print("Could not plot combined PR:", e)

    meta = {
        'tag': tag,
        'mean_val_concordance': float(np.nanmean([p['fold_c'] for p in per_fold_results])),
        'best_fold': best_fold,
        'best_fold_concordance': best_c,
        'best_model_checkpoint': str(kept_model_dst),
        'best_history': str(kept_history_dst),
        'plots_dir': str(out_dir / "plots"),
        'data_split_dir': str(out_dir / "data_split"),
        'median_train_time': int(median_train_t)
    }
    pd.DataFrame([meta]).to_csv(out_dir / "run_meta.csv", index=False)

    # return best-fold preds + times/events so caller can compute concordance correctly
    return {'meta': meta,
            'out_dir': out_dir,
            'train_preds': train_preds,
            'train_times': train_times,
            'train_events': train_events,
            'train_bin': train_bin,
            'val_preds': val_preds,
            'val_times': val_times,
            'val_events': val_events,
            'val_bin': val_bin}

# ---------------- MAIN ----------------
def main():
    print("Starting V11 multimodal fixed-run pipeline... Device:", DEVICE)
    if not EXPR_F.exists() or not MUT_F.exists() or not SURV_F.exists():
        raise FileNotFoundError("Ensure data files exist in data folder or update DATA_DIR in script.")

    expr = pd.read_csv(EXPR_F, index_col=0)
    mut  = pd.read_csv(MUT_F, index_col=0)
    try:
        surv = pd.read_csv(SURV_F)
    except Exception:
        surv = pd.read_table(SURV_F, sep=None, engine='python')

    clin_df_raw = robust_read_clinical(CLIN_F)
    clin_df = None
    if clin_df_raw is not None:
        print("Clinical table loaded with shape:", clin_df_raw.shape)
        clin_df = process_clinical_df(clin_df_raw)
        if clin_df is not None:
            print("Processed clinical columns:", list(clin_df.columns))
    else:
        print("No clinical data loaded (file missing or parse failed). Proceeding without clinical.")

    # combine modalities (simple)
    def match_modalities_simple(expr_df, mut_df, surv_table, clin_df=None):
        expr_tokens = pd.Series([normalize_patient_token_from_sample(i) for i in expr_df.index], index=expr_df.index, name='patient_token')
        mut_tokens  = pd.Series([normalize_patient_token_from_sample(i) for i in mut_df.index], index=mut_df.index, name='patient_token')
        expr_set = set(expr_tokens.unique()); mut_set = set(mut_tokens.unique()); surv_set = set(surv_table['patient_token'].unique())
        clin_tokens = None; clin_set = set()
        if clin_df is not None:
            if clin_df.index.isnull().any() or (clin_df.index.dtype.kind in 'iu' and not all([str(i).upper().startswith('TCGA') for i in clin_df.index.astype(str)])):
                for cand in ['sample','barcode','bcr_patient_barcode','patient','submitter_id','case_id','id']:
                    cols_lower = [c.lower() for c in clin_df.columns]
                    if cand in cols_lower:
                        try:
                            clin_df = clin_df.set_index([c for c in clin_df.columns if c.lower()==cand][0]); break
                        except Exception: pass
            clin_tokens = pd.Series([normalize_patient_token_from_sample(i) for i in clin_df.index.astype(str)], index=clin_df.index, name='patient_token')
            clin_set = set(clin_tokens.unique())
            inter = expr_set.intersection(mut_set).intersection(surv_set).intersection(clin_set)
        else:
            inter = expr_set.intersection(mut_set).intersection(surv_set)
        if len(inter) == 0:
            raise RuntimeError("No common patient tokens found between modalities after normalization.")
        chosen = sorted(inter)
        print(f"Matched patient tokens: {len(chosen)} (showing first 5): {chosen[:5]}")
        rows = []
        for p in chosen:
            row = {'patient_token': p}
            expr_rows = [idx for idx, tok in expr_tokens.items() if tok == p]
            if expr_rows:
                r = expr_df.loc[expr_rows[0]]
                for c,v in r.items(): row[str(c)] = v
            mut_rows = [idx for idx, tok in mut_tokens.items() if tok == p]
            if mut_rows:
                r = mut_df.loc[mut_rows[0]]
                for c,v in r.items(): row["M_"+str(c)] = v
            if clin_df is not None:
                clin_rows = [idx for idx, tok in clin_tokens.items() if tok == p]
                if clin_rows:
                    r = clin_df.loc[clin_rows[0]]
                    if not hasattr(r, "items"):
                        row[f"C_{clin_df.columns[0]}"] = r
                    else:
                        for c,v in r.items():
                            colname = str(c)
                            if not colname.startswith("C_"):
                                colname = "C_"+colname
                            row[colname] = v
            rows.append(row)
        combined = pd.DataFrame.from_records(rows).set_index('patient_token')
        allnan_cols = combined.columns[combined.isna().all()].tolist()
        if allnan_cols:
            print("Dropping columns that are all-NaN (no information):", allnan_cols)
            combined = combined.drop(columns=allnan_cols)
        surv_index = surv_table.set_index('patient_token')
        surv_for = surv_index.reindex(combined.index)
        combined['time'] = surv_for['time'].values
        combined['event'] = surv_for['event'].values
        for col in combined.columns:
            if col not in ('time','event'):
                combined[col] = pd.to_numeric(combined[col], errors='coerce')
        combined = combined[combined['time'].notna()].copy()
        allnan2 = combined.columns[combined.isna().all()].tolist()
        if len(allnan2) > 0:
            print("Dropping columns that are all-NaN (after time attach):", allnan2)
            combined = combined.drop(columns=allnan2)
        feature_cols = [c for c in combined.columns if c not in ('time','event')]
        return combined, feature_cols

    surv_table = prepare_survival_table(surv)
    combined, feat_cols = match_modalities_simple(expr, mut, surv_table, clin_df=clin_df)
    if combined.shape[0] == 0: raise RuntimeError("No matched samples.")
    combined['event'] = combined['event'].astype(int)
    total_events = int(combined['event'].sum())
    if total_events == 0: raise RuntimeError("No events in data.")

    feature_names = [c for c in combined.columns if c not in ('time','event')]
    mut_cols = [c for c in feature_names if c.startswith("M_")]
    expr_cols = [c for c in feature_names if (not c.startswith("M_") and not c.startswith("C_"))]
    clin_cols = [c for c in feature_names if c.startswith("C_")]
    print("Combined shape:", combined.shape)
    print("Feature count:", len(feature_names), "Expression dim:", len(expr_cols), "Mutation dim:", len(mut_cols), "Clinical dim:", len(clin_cols))

    # Save combined
    data_out = OUT_DIR / "data"; data_out.mkdir(parents=True, exist_ok=True)
    combined.to_csv(data_out / "combined_matched_all_modalities.csv", index=True)

    # train/test split
    strat = combined['event'] if combined['event'].nunique()>1 else None
    train_df, test_df = train_test_split(combined, test_size=TEST_FRAC, random_state=RANDOM_STATE, stratify=strat)
    train_df.to_csv(data_out / "train_outer.csv", index=True); test_df.to_csv(data_out / "test_outer.csv", index=True)

    # ---------------- preprocessing ----------------
    feature_names = [c for c in combined.columns if c not in ('time','event')]
    X_train_df_full = train_df[feature_names].copy()
    X_test_df_full  = test_df[feature_names].copy()

    # drop all-NaN columns early
    allnan_cols = X_train_df_full.columns[X_train_df_full.isna().all()].tolist()
    if len(allnan_cols)>0:
        print("Dropping all-NaN columns before imputation:", allnan_cols)
        X_train_df_full = X_train_df_full.drop(columns=allnan_cols)
        X_test_df_full = X_test_df_full.drop(columns=allnan_cols, errors='ignore')
        feature_names = [c for c in feature_names if c not in allnan_cols]

    # detect clinical binary columns and exclude from scaling
    clinical_cols = [c for c in feature_names if c.startswith("C_")]
    clinical_binary_cols = []
    for c in clinical_cols:
        vals = X_train_df_full[c].dropna().unique()
        try:
            vals_set = set([int(v) for v in vals])
        except Exception:
            vals_set = set(vals)
        if len(vals_set) > 0 and vals_set.issubset({0,1}):
            clinical_binary_cols.append(c)
    binary_cols = clinical_binary_cols
    print("Clinical columns detected:", clinical_cols)
    print("Detected clinical binary columns (kept unscaled):", binary_cols)

    continuous_cols = [c for c in feature_names if c not in binary_cols]
    print("Continuous columns count (to impute+scale):", len(continuous_cols))

    cont_imputer = SimpleImputer(strategy='median')
    bin_imputer  = SimpleImputer(strategy='most_frequent')
    scaler = StandardScaler()

    Xtr_cont = pd.DataFrame(cont_imputer.fit_transform(X_train_df_full[continuous_cols]), index=X_train_df_full.index, columns=continuous_cols) if continuous_cols else pd.DataFrame(index=X_train_df_full.index)
    Xtr_bin  = pd.DataFrame(bin_imputer.fit_transform(X_train_df_full[binary_cols]), index=X_train_df_full.index, columns=binary_cols) if binary_cols else pd.DataFrame(index=X_train_df_full.index)
    Xtr_cont_scaled = pd.DataFrame(scaler.fit_transform(Xtr_cont), index=Xtr_cont.index, columns=Xtr_cont.columns) if continuous_cols else Xtr_cont

    Xte_cont = pd.DataFrame(cont_imputer.transform(X_test_df_full.reindex(continuous_cols, axis=1, fill_value=np.nan)), index=X_test_df_full.index, columns=continuous_cols) if continuous_cols else pd.DataFrame(index=X_test_df_full.index)
    Xte_bin  = pd.DataFrame(bin_imputer.transform(X_test_df_full.reindex(binary_cols, axis=1, fill_value=np.nan)), index=X_test_df_full.index, columns=binary_cols) if binary_cols else pd.DataFrame(index=X_test_df_full.index)
    Xte_cont_scaled = pd.DataFrame(scaler.transform(Xte_cont), index=Xte_cont.index, columns=Xte_cont.columns) if continuous_cols else Xte_cont

    Xtr_scaled_full = pd.concat([Xtr_cont_scaled, Xtr_bin], axis=1)[ [c for c in feature_names if c in (list(Xtr_cont_scaled.columns)+list(Xtr_bin.columns))] ]
    Xte_scaled_full = pd.concat([Xte_cont_scaled, Xte_bin], axis=1)[ [c for c in feature_names if c in (list(Xte_cont_scaled.columns)+list(Xte_bin.columns))] ]

    Xtr_scaled_full = Xtr_scaled_full.reindex(columns=feature_names)
    Xte_scaled_full = Xte_scaled_full.reindex(columns=feature_names)

    # Save preproc artifacts
    joblib.dump({'cont_imputer': cont_imputer, 'bin_imputer': bin_imputer, 'scaler': scaler, 'binary_cols': binary_cols, 'feature_order': feature_names}, OUT_DIR / "preproc_bundle.joblib")
    pd.DataFrame({'feature': feature_names}).to_csv(OUT_DIR / "all_feature_names.csv", index=False)

    X_train = Xtr_scaled_full.values.astype(np.float32)
    X_test = Xte_scaled_full.values.astype(np.float32)
    y_train_time = train_df['time'].values.astype(np.float32); y_train_event = train_df['event'].values.astype(int)
    y_test_time = test_df['time'].values.astype(np.float32); y_test_event = test_df['event'].values.astype(int)

    expr_indices = [feature_names.index(c) for c in expr_cols] if len(expr_cols)>0 else []
    mut_indices = [feature_names.index(c) for c in mut_cols] if len(mut_cols)>0 else []
    clin_indices = [feature_names.index(c) for c in clin_cols] if len(clin_cols)>0 else []

    # run CV on the fixed config
    res = run_cv_fixed(BEST_CFG_OVERRIDES, X_train, y_train_time, y_train_event, feature_names, expr_indices, mut_indices, clin_indices, device=DEVICE, n_folds=N_FOLDS, epochs=EPOCHS, lr=LR, batch_size=BATCH_SIZE, out_root=OUT_DIR)

    out_dir = res['out_dir']
    best_checkpoint = Path(res['meta']['best_model_checkpoint'])
    print("Best checkpoint:", best_checkpoint)

    # Evaluate best model on held-out test set
    best_cfg = BEST_CFG_OVERRIDES
    model_best = MMWrapperSimple(expr_indices, mut_indices, clin_indices,
                                 best_cfg.get("expr_layers", []), best_cfg.get("mut_layers", []), best_cfg.get("clin_layers", []), best_cfg.get("merged_layers", []),
                                 best_cfg.get("expr_dropouts", 0.35), best_cfg.get("mut_dropouts", 0.35), best_cfg.get("clin_dropouts", 0.35), best_cfg.get("merged_dropouts", 0.35)).to(DEVICE)
    state = torch.load(str(best_checkpoint), map_location=DEVICE)
    model_best.load_state_dict(state)
    model_best.eval()

    # ====================== V12 ADDITION ======================
    final_full_model_path = OUT_DIR / "final_best_full_model.pt"

    torch.save({
        "model": model_best,
        "expr_idx": expr_indices,
        "mut_idx": mut_indices,
        "clin_idx": clin_indices,
        "feature_names": feature_names,
        "config": BEST_CFG_OVERRIDES
        }, final_full_model_path)

    print("Final FULL model saved to:", final_full_model_path)
# =========================================================


    preds_test = []
    with torch.no_grad():
        test_loader = DataLoader(TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test_time, dtype=torch.float32), torch.tensor(y_test_event, dtype=torch.float32)), batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
        for xb, yt, ye in test_loader:
            xb = xb.to(DEVICE)
            out_eval = model_best(xb)
            preds_test.append(out_eval.detach().cpu().numpy())
    preds_test = np.concatenate(preds_test) if preds_test else np.array([])

    try:
        test_c = float(concordance_index_ipcw(make_structured_array(y_train_time, y_train_event), make_structured_array(y_test_time, y_test_event), preds_test)[0])
    except Exception:
        test_c = np.nan
    print("Test concordance (IPCW):", test_c)

    # compute median train time and binary labels for test
    median_train_t = int(np.median(y_train_time))
    y_test_binary = ((y_test_event == 1) & (y_test_time <= median_train_t)).astype(int)

    # Save test predictions
    multimodal_best_dir = out_dir
    pd.DataFrame({'patient': test_df.index, 'time': y_test_time, 'event': y_test_event, 'risk': preds_test}).to_csv(multimodal_best_dir / "test_predictions.csv", index=False)

    # produce ROC/PR for test and save inside plots (as additional files)
    try:
        save_roc_pr(y_test_binary, preds_test, str(multimodal_best_dir / "plots" / "test"), title_prefix="Test")
    except Exception as e:
        print("Could not produce test ROC/PR plots:", e)

    # load best-fold train/val preds/times/events for metrics
    best_fold = int(res['meta']['best_fold'])
    train_preds = res.get('train_preds', np.array([]))
    train_times = res.get('train_times', np.array([]))
    train_events = res.get('train_events', np.array([]))
    train_bin = res.get('train_bin', np.array([]))
    val_preds = res.get('val_preds', np.array([]))
    val_times = res.get('val_times', np.array([]))
    val_events = res.get('val_events', np.array([]))
    val_bin = res.get('val_bin', np.array([]))

    # compute metrics for final_summary using correct arrays (avoid shape mismatches)
    try:
        if train_preds.size and train_times.size and train_events.size:
            train_c_best = float(concordance_index_ipcw(make_structured_array(y_train_time, y_train_event), make_structured_array(train_times, train_events), train_preds)[0])
        else:
            train_c_best = np.nan
    except Exception:
        train_c_best = np.nan

    try:
        val_c_best = float(res['meta']['best_fold_concordance'])
    except Exception:
        val_c_best = np.nan

    train_auroc = roc_auc_score(train_bin, train_preds) if (train_preds.size and train_bin.sum()>0 and train_bin.sum()<len(train_bin)) else np.nan
    val_auroc = roc_auc_score(val_bin, val_preds) if (val_preds.size and val_bin.sum()>0 and val_bin.sum()<len(val_bin)) else np.nan
    train_pr = average_precision_score(train_bin, train_preds) if (train_preds.size and train_bin.sum()>0) else np.nan
    val_pr = average_precision_score(val_bin, val_preds) if (val_preds.size and val_bin.sum()>0) else np.nan

    test_auroc = roc_auc_score(y_test_binary, preds_test) if (preds_test.size and y_test_binary.sum()>0 and y_test_binary.sum()<len(y_test_binary)) else np.nan
    test_pr = average_precision_score(y_test_binary, preds_test) if (preds_test.size and y_test_binary.sum()>0) else np.nan

    final_summary = {
        'best_cfg': str(BEST_CFG_OVERRIDES),
        'mean_val_concordance': float(res['meta']['mean_val_concordance']),
        'best_fold': best_fold,
        'best_fold_concordance': float(res['meta']['best_fold_concordance']),
        'best_fold_train_concordance': train_c_best,
        'best_fold_train_auroc': train_auroc,
        'best_fold_val_auroc': val_auroc,
        'best_fold_train_pr_auc': train_pr,
        'best_fold_val_pr_auc': val_pr,
        'test_concordance': test_c,
        'test_auroc': test_auroc,
        'test_pr_auc': test_pr,
        'median_train_time': median_train_t,
        'model_checkpoint': str(best_checkpoint)
    }
    pd.DataFrame([final_summary]).to_csv(multimodal_best_dir / "final_summary.csv", index=False)

    print("V11 (fixed) complete. Results in:", multimodal_best_dir)
    print("final_summary.csv saved with full metrics.")
    print("All done.")

if __name__ == "__main__":
    main()


