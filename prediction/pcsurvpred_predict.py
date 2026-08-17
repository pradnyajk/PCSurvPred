#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PCSurvPred: Pancreatic Cancer Survival Prediction

Inference script for generating patient-level risk scores from:
    1. Transcriptomic expression data
    2. Somatic mutation data
    3. Clinical data

The script uses the trained PCSurvPred model and the fitted preprocessing
objects saved in the model/ directory.
"""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import joblib
import torch
import torch.nn as nn


# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

MODEL_DIR = PROJECT_ROOT / "model"

MODEL_FILE = MODEL_DIR / "pcsurvpred_model.pt"
PREPROCESSING_FILE = MODEL_DIR / "pcsurvpred_preprocessing.joblib"


# ---------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------
# Model utilities
# ---------------------------------------------------------------------

def _expand_dropout_spec(drop_spec, n_layers, default=0.35):
    """
    Expand a scalar or list/tuple dropout specification to one value
    per layer.
    """
    if isinstance(drop_spec, (list, tuple, np.ndarray)):
        if len(drop_spec) >= n_layers:
            return list(drop_spec[:n_layers])

        pad_value = float(drop_spec[-1]) if len(drop_spec) > 0 else default

        return list(drop_spec) + [pad_value] * (
            n_layers - len(drop_spec)
        )

    return [float(drop_spec)] * n_layers


def _norm_layer(num_features):
    return nn.LayerNorm(num_features)


class MMWrapperSimple(nn.Module):
    """
    Multimodal MLP architecture used by PCSurvPred.

    The architecture is reconstructed from the configuration stored
    in the trained model checkpoint.
    """

    def __init__(
        self,
        expr_idx,
        mut_idx,
        clin_idx,
        expr_layers,
        mut_layers,
        clin_layers,
        merged_layers,
        expr_dropouts=0.35,
        mut_dropouts=0.35,
        clin_dropouts=0.35,
        merged_dropouts=0.35,
    ):
        super().__init__()

        self.expr_idx = expr_idx
        self.mut_idx = mut_idx
        self.clin_idx = clin_idx

        # Expression branch
        if len(expr_idx) > 0 and expr_layers:
            edrops = _expand_dropout_spec(
                expr_dropouts,
                len(expr_layers),
                default=0.35,
            )

            layers = []
            prev = len(expr_idx)

            for h, d in zip(expr_layers, edrops):
                layers.extend(
                    [
                        nn.Linear(prev, h),
                        _norm_layer(h),
                        nn.ReLU(inplace=True),
                        nn.Dropout(d),
                    ]
                )
                prev = h

            self.expr_net = nn.Sequential(*layers)
            self.expr_out = expr_layers[-1]

        else:
            self.expr_net = None
            self.expr_out = 0

        # Mutation branch
        if len(mut_idx) > 0 and mut_layers:
            mdrops = _expand_dropout_spec(
                mut_dropouts,
                len(mut_layers),
                default=0.35,
            )

            layers = []
            prev = len(mut_idx)

            for h, d in zip(mut_layers, mdrops):
                layers.extend(
                    [
                        nn.Linear(prev, h),
                        _norm_layer(h),
                        nn.ReLU(inplace=True),
                        nn.Dropout(d),
                    ]
                )
                prev = h

            self.mut_net = nn.Sequential(*layers)
            self.mut_out = mut_layers[-1]

        else:
            self.mut_net = None
            self.mut_out = 0

        # Clinical branch
        if len(clin_idx) > 0 and clin_layers:
            cdrops = _expand_dropout_spec(
                clin_dropouts,
                len(clin_layers),
                default=0.35,
            )

            layers = []
            prev = len(clin_idx)

            for h, d in zip(clin_layers, cdrops):
                layers.extend(
                    [
                        nn.Linear(prev, h),
                        _norm_layer(h),
                        nn.ReLU(inplace=True),
                        nn.Dropout(d),
                    ]
                )
                prev = h

            self.clin_net = nn.Sequential(*layers)
            self.clin_out = clin_layers[-1]

        else:
            self.clin_net = None
            self.clin_out = 0

        # Merged branch
        merged_in = int(
            self.expr_out +
            self.mut_out +
            self.clin_out
        )

        if merged_in == 0:
            self.head = nn.Sequential(
                nn.Linear(1, 1)
            )

        else:
            mdrops = _expand_dropout_spec(
                merged_dropouts,
                len(merged_layers),
                default=0.35,
            )

            layers = []
            prev = merged_in

            for h, d in zip(merged_layers, mdrops):
                layers.extend(
                    [
                        nn.Linear(prev, h),
                        _norm_layer(h),
                        nn.ReLU(inplace=True),
                        nn.Dropout(d),
                    ]
                )
                prev = h

            layers.append(nn.Linear(prev, 1))

            self.head = nn.Sequential(*layers)


    def forward(self, x_concat):

        out_parts = []

        # Expression
        if self.expr_net is not None and len(self.expr_idx) > 0:
            x_expr = x_concat[:, self.expr_idx]
            out_expr = self.expr_net(x_expr)
            out_parts.append(out_expr)

        # Mutation
        if self.mut_net is not None and len(self.mut_idx) > 0:
            x_mut = x_concat[:, self.mut_idx]
            out_mut = self.mut_net(x_mut)
            out_parts.append(out_mut)

        # Clinical
        if self.clin_net is not None and len(self.clin_idx) > 0:
            x_clin = x_concat[:, self.clin_idx]
            out_clin = self.clin_net(x_clin)
            out_parts.append(out_clin)

        if len(out_parts) == 0:
            cat = torch.zeros(
                (x_concat.shape[0], 1),
                device=x_concat.device,
            )
        else:
            cat = torch.cat(out_parts, dim=1)

        return self.head(cat).squeeze(-1)

# ---------------------------------------------------------------------
# Load model and preprocessing artifacts
# ---------------------------------------------------------------------

def load_pc_survpred():
    """
    Load the trained PCSurvPred model and preprocessing bundle.
    """

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_FILE}"
        )

    if not PREPROCESSING_FILE.exists():
        raise FileNotFoundError(
            f"Preprocessing file not found: {PREPROCESSING_FILE}"
        )

    # Load portable model checkpoint
    checkpoint = torch.load(
        MODEL_FILE,
        map_location="cpu",
        weights_only=False,
    )

    required_keys = {
        "state_dict",
        "expr_idx",
        "mut_idx",
        "clin_idx",
        "feature_names",
        "config",
    }

    missing_keys = required_keys - set(checkpoint.keys())

    if missing_keys:
        raise KeyError(
            "Model checkpoint is missing required keys: "
            + ", ".join(sorted(missing_keys))
        )

    # Extract metadata
    expr_idx = list(checkpoint["expr_idx"])
    mut_idx = list(checkpoint["mut_idx"])
    clin_idx = list(checkpoint["clin_idx"])

    feature_names = list(checkpoint["feature_names"])
    config = checkpoint["config"]

    # Reconstruct model architecture
    model = MMWrapperSimple(
        expr_idx=expr_idx,
        mut_idx=mut_idx,
        clin_idx=clin_idx,
        expr_layers=config["expr_layers"],
        mut_layers=config["mut_layers"],
        clin_layers=config["clin_layers"],
        merged_layers=config["merged_layers"],
        expr_dropouts=config["expr_dropouts"],
        mut_dropouts=config["mut_dropouts"],
        clin_dropouts=config["clin_dropouts"],
        merged_dropouts=config["merged_dropouts"],
    )

    # Load trained weights
    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True,
    )

    model.to(DEVICE)
    model.eval()

    # Load preprocessing bundle
    preprocessing = joblib.load(
        PREPROCESSING_FILE
    )

    required_preprocessing_keys = {
        "cont_imputer",
        "bin_imputer",
        "scaler",
        "binary_cols",
        "feature_order",
    }

    missing_preprocessing_keys = (
        required_preprocessing_keys
        - set(preprocessing.keys())
    )

    if missing_preprocessing_keys:
        raise KeyError(
            "Preprocessing bundle is missing required keys: "
            + ", ".join(sorted(missing_preprocessing_keys))
        )

    # Basic consistency checks
    if len(feature_names) != len(preprocessing["feature_order"]):
        raise ValueError(
            "Mismatch between model feature names and "
            "preprocessing feature order: "
            f"{len(feature_names)} vs "
            f"{len(preprocessing['feature_order'])}"
        )

    if len(expr_idx) + len(mut_idx) + len(clin_idx) != len(feature_names):
        raise ValueError(
            "Mismatch in modality feature counts: "
            f"expression={len(expr_idx)}, "
            f"mutation={len(mut_idx)}, "
            f"clinical={len(clin_idx)}, "
            f"total={len(feature_names)}"
        )

    return (
        model,
        preprocessing,
        feature_names,
        expr_idx,
        mut_idx,
        clin_idx,
    )
# ---------------------------------------------------------------------
# Clinical data preprocessing
# ---------------------------------------------------------------------

def robust_read_clinical(path):
    """
    Read the clinical data using the same flexible loading strategy
    used during model training.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Clinical file not found: {path}"
        )

    # Attempt 1: CSV with first column as index
    try:
        df = pd.read_csv(path, index_col=0)

        cols_lower = [str(c).lower() for c in df.columns]

        for cand in [
            "sample",
            "barcode",
            "bcr_patient_barcode",
            "patient",
            "submitter_id",
            "case_id",
            "id",
        ]:
            if cand in cols_lower:
                try:
                    df = df.set_index(
                        [
                            c
                            for c in df.columns
                            if str(c).lower() == cand
                        ][0]
                    )
                    break
                except Exception:
                    pass

        return df

    except Exception:
        pass

    # Attempt 2: automatic separator detection
    try:
        df = pd.read_csv(
            path,
            sep=None,
            engine="python",
        )

        cols_lower = [str(c).lower() for c in df.columns]

        for cand in [
            "sample",
            "barcode",
            "bcr_patient_barcode",
            "patient",
            "submitter_id",
            "case_id",
            "id",
        ]:
            if cand in cols_lower:
                try:
                    df = df.set_index(
                        [
                            c
                            for c in df.columns
                            if str(c).lower() == cand
                        ][0]
                    )
                    break
                except Exception:
                    pass

        return df

    except Exception:
        pass

    # Attempt 3: tab-delimited file
    try:
        df = pd.read_csv(
            path,
            sep="\t",
            engine="python",
        )

        cols_lower = [str(c).lower() for c in df.columns]

        for cand in [
            "sample",
            "barcode",
            "bcr_patient_barcode",
            "patient",
            "submitter_id",
            "case_id",
            "id",
        ]:
            if cand in cols_lower:
                try:
                    df = df.set_index(
                        [
                            c
                            for c in df.columns
                            if str(c).lower() == cand
                        ][0]
                    )
                    break
                except Exception:
                    pass

        return df

    except Exception as exc:
        raise RuntimeError(
            f"Unable to read clinical file: {path}"
        ) from exc


def process_clinical_df(clin_df):
    """
    Reproduce the clinical feature construction used during training.
    """

    if clin_df is None:
        return None

    df = clin_df.copy()

    cols_lower = [str(c).lower() for c in df.columns]

    # -------------------------------------------------------------
    # Identify gender column
    # -------------------------------------------------------------

    gender_col = None

    for cand in [
        "demographic.gender",
        "gender",
        "sex",
        "patient.gender",
    ]:
        for i, c in enumerate(cols_lower):
            if cand in c:
                gender_col = df.columns[i]
                break

        if gender_col is not None:
            break

    # -------------------------------------------------------------
    # Identify numeric clinical candidates
    # -------------------------------------------------------------

    numeric_candidates = []

    for i, c in enumerate(cols_lower):
        if (
            "age" in c
            or "days" in c
            or "follow_up" in c
            or "time" in c
        ):
            numeric_candidates.append(
                df.columns[i]
            )

    out = pd.DataFrame(index=df.index)

    # -------------------------------------------------------------
    # Encode gender
    # Female = 1
    # Male   = 0
    # -------------------------------------------------------------

    if gender_col is not None:

        g = (
            df[gender_col]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        female_mask = g.str.contains(
            r"female|f\b|fem",
            regex=True,
            na=False,
        )

        male_mask = g.str.contains(
            r"male|m\b|masc",
            regex=True,
            na=False,
        )

        if pd.api.types.is_numeric_dtype(
            df[gender_col]
        ):

            out["C_demographic.gender"] = (
                pd.to_numeric(
                    df[gender_col],
                    errors="coerce",
                )
            )

        else:

            val = pd.Series(
                data=np.nan,
                index=df.index,
            )

            val[female_mask] = 1
            val[
                ~female_mask & male_mask
            ] = 0

            # Fallback based on first character
            if val.isna().all():

                first = g.str[0]

                val[first == "f"] = 1
                val[first == "m"] = 0

            out["C_demographic.gender"] = (
                val.astype("float")
            )

    # -------------------------------------------------------------
    # Numeric clinical features
    # -------------------------------------------------------------

    for col in numeric_candidates:

        if col == gender_col:
            continue

        s = pd.to_numeric(
            df[col],
            errors="coerce",
        )

        out[f"C_{col}"] = s

    # -------------------------------------------------------------
    # Remove clinical columns containing no information
    # -------------------------------------------------------------

    drop_cols = out.columns[
        out.isna().all()
    ].tolist()

    if drop_cols:
        out = out.drop(
            columns=drop_cols
        )

    # -------------------------------------------------------------
    # Normalize column names exactly as training
    # -------------------------------------------------------------

    out.columns = [
        str(c)
        .replace(" ", ".")
        .replace("/", ".")
        .replace("\\", ".")
        for c in out.columns
    ]

    return out

# ---------------------------------------------------------------------
# Patient/sample identifier handling
# ---------------------------------------------------------------------

def normalize_patient_token(sample_id):
    """
    Convert a TCGA sample/barcode identifier to the patient-level token
    used during model development.

    Example:
        TCGA-AB-1234-01A
        -> TCGA-AB-1234
    """

    if pd.isna(sample_id):
        return ""

    s = str(sample_id).strip()
    parts = s.split("-")

    if len(parts) >= 3:
        return "-".join(parts[:3]).upper()

    return s[:12].upper()


def read_matrix_file(path):
    """
    Read expression or mutation matrix.

    The first column is treated as the sample identifier, consistent
    with the training pipeline.
    """

    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    try:
        df = pd.read_csv(
            path,
            index_col=0,
        )
    except Exception:
        try:
            df = pd.read_table(
                path,
                sep=None,
                engine="python",
                index_col=0,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Unable to read matrix file: {path}"
            ) from exc

    if df.empty:
        raise ValueError(
            f"Input file contains no data: {path}"
        )

    # Convert feature values to numeric where possible
    for col in df.columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    return df


def prepare_expression_df(expr_df):
    """
    Prepare transcriptomic expression data.

    Expression feature names are kept unchanged, matching training.
    """

    expr = expr_df.copy()

    expr.index = [
        normalize_patient_token(i)
        for i in expr.index
    ]

    expr = expr[
        expr.index != ""
    ]

    # If multiple samples map to the same patient, retain
    # the first occurrence, matching the training pipeline's
    # first-row selection.
    expr = expr[
        ~expr.index.duplicated(
            keep="first"
        )
    ]

    return expr


def prepare_mutation_df(mut_df):
    """
    Prepare somatic mutation data.

    Mutation feature names receive the M_ prefix, exactly as
    in the training pipeline.
    """

    mut = mut_df.copy()

    mut.index = [
        normalize_patient_token(i)
        for i in mut.index
    ]

    mut = mut[
        mut.index != ""
    ]

    mut = mut[
        ~mut.index.duplicated(
            keep="first"
        )
    ]

    mut.columns = [
        "M_" + str(c)
        if not str(c).startswith("M_")
        else str(c)
        for c in mut.columns
    ]

    return mut

# ---------------------------------------------------------------------
# Match modalities and construct the multimodal feature matrix
# ---------------------------------------------------------------------

def match_modalities_for_prediction(
    expr_df,
    mut_df,
    clin_df,
):
    """
    Match expression, mutation, and clinical data at the patient level
    and construct the multimodal feature matrix.

    Unlike training, survival data are not required for prediction.
    """

    expr_tokens = pd.Series(
        [
            normalize_patient_token(i)
            for i in expr_df.index
        ],
        index=expr_df.index,
        name="patient_token",
    )

    mut_tokens = pd.Series(
        [
            normalize_patient_token(i)
            for i in mut_df.index
        ],
        index=mut_df.index,
        name="patient_token",
    )

    clin_tokens = pd.Series(
        [
            normalize_patient_token(i)
            for i in clin_df.index
        ],
        index=clin_df.index,
        name="patient_token",
    )

    expr_set = set(expr_tokens.unique())
    mut_set = set(mut_tokens.unique())
    clin_set = set(clin_tokens.unique())

    common_patients = sorted(
        expr_set
        .intersection(mut_set)
        .intersection(clin_set)
    )

    if len(common_patients) == 0:
        raise RuntimeError(
            "No common patient tokens found across "
            "expression, mutation, and clinical data."
        )

    print(
        f"Matched patients: {len(common_patients)}"
    )

    rows = []

    for patient in common_patients:

        row = {
            "patient_token": patient
        }

        # -------------------------------------------------------------
        # Expression
        # -------------------------------------------------------------

        expr_rows = [
            idx
            for idx, token in expr_tokens.items()
            if token == patient
        ]

        if expr_rows:
            r = expr_df.loc[expr_rows[0]]

            for col, value in r.items():
                row[str(col)] = value

        # -------------------------------------------------------------
        # Mutation
        # -------------------------------------------------------------

        mut_rows = [
            idx
            for idx, token in mut_tokens.items()
            if token == patient
        ]

        if mut_rows:
            r = mut_df.loc[mut_rows[0]]

            for col, value in r.items():

                col_name = str(col)

                if not col_name.startswith("M_"):
                    col_name = "M_" + col_name

                row[col_name] = value

        # -------------------------------------------------------------
        # Clinical
        # -------------------------------------------------------------

        clin_rows = [
            idx
            for idx, token in clin_tokens.items()
            if token == patient
        ]

        if clin_rows:
            r = clin_df.loc[clin_rows[0]]

            if hasattr(r, "items"):

                for col, value in r.items():

                    col_name = str(col)

                    if not col_name.startswith("C_"):
                        col_name = "C_" + col_name

                    row[col_name] = value

        rows.append(row)

    combined = (
        pd.DataFrame
        .from_records(rows)
        .set_index("patient_token")
    )

    # Convert all feature values to numeric
    for col in combined.columns:
        combined[col] = pd.to_numeric(
            combined[col],
            errors="coerce",
        )

    # Drop columns containing no information
    all_nan_cols = combined.columns[
        combined.isna().all()
    ].tolist()

    if all_nan_cols:
        print(
            "Dropping all-NaN input columns:",
            len(all_nan_cols),
        )

        combined = combined.drop(
            columns=all_nan_cols
        )

    return combined
# ---------------------------------------------------------------------
# Apply saved preprocessing and enforce the trained feature order
# ---------------------------------------------------------------------

def apply_saved_preprocessing(
    combined_df,
    preprocessing,
    feature_names,
):
    """
    Apply the preprocessing fitted during model training.

    Continuous features:
        median imputation -> StandardScaler

    Binary clinical features:
        most-frequent imputation -> no scaling

    The final matrix is reindexed to the exact feature order used
    during model training.
    """

    df = combined_df.copy()

    binary_cols = list(
        preprocessing["binary_cols"]
    )

    feature_order = list(
        preprocessing["feature_order"]
    )

    # -------------------------------------------------------------
    # Ensure all required model features exist.
    #
    # Missing features are represented as NaN so that the saved
    # training-time imputers can handle them.
    # -------------------------------------------------------------

    df = df.reindex(
        columns=feature_order,
        fill_value=np.nan,
    )

    # Ensure numeric values
    for col in df.columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce",
        )

    continuous_cols = [
        c
        for c in feature_order
        if c not in binary_cols
    ]

    # -------------------------------------------------------------
    # Continuous features:
    # median imputation followed by saved StandardScaler
    # -------------------------------------------------------------

    if continuous_cols:

        X_cont = pd.DataFrame(
            preprocessing["cont_imputer"].transform(
                df.reindex(
                    columns=continuous_cols,
                )
            ),
            index=df.index,
            columns=continuous_cols,
        )

        X_cont_scaled = pd.DataFrame(
            preprocessing["scaler"].transform(
                X_cont
            ),
            index=df.index,
            columns=continuous_cols,
        )

    else:

        X_cont_scaled = pd.DataFrame(
            index=df.index
        )

    # -------------------------------------------------------------
    # Binary clinical features:
    # most-frequent imputation, no scaling
    # -------------------------------------------------------------

    if binary_cols:

        X_bin = pd.DataFrame(
            preprocessing["bin_imputer"].transform(
                df.reindex(
                    columns=binary_cols,
                )
            ),
            index=df.index,
            columns=binary_cols,
        )

    else:

        X_bin = pd.DataFrame(
            index=df.index
        )

    # -------------------------------------------------------------
    # Combine and restore exact training feature order
    # -------------------------------------------------------------

    X_scaled = pd.concat(
        [
            X_cont_scaled,
            X_bin,
        ],
        axis=1,
    )

    X_scaled = X_scaled.reindex(
        columns=feature_order
    )

    # -------------------------------------------------------------
    # Final validation
    # -------------------------------------------------------------

    if X_scaled.shape[1] != len(feature_names):
        raise ValueError(
            "Unexpected feature count after preprocessing: "
            f"{X_scaled.shape[1]} "
            f"(expected {len(feature_names)})"
        )

    if list(X_scaled.columns) != list(feature_names):
        raise ValueError(
            "Feature ordering mismatch between the model "
            "checkpoint and preprocessing bundle."
        )

    if X_scaled.isna().any().any():
        remaining_nan = int(
            X_scaled.isna().sum().sum()
        )

        raise ValueError(
            "NaN values remain after applying the saved "
            f"preprocessing pipeline: {remaining_nan}"
        )

    return X_scaled.astype(
        np.float32
    )
# ---------------------------------------------------------------------
# Generate risk predictions
# ---------------------------------------------------------------------

def predict_risk_scores(
    model,
    X,
):
    """
    Generate PCSurvPred risk scores for the supplied patients.

    Higher scores correspond to higher predicted risk according to
    the trained model.
    """

    if X.empty:
        raise ValueError(
            "No samples available for prediction."
        )

    X_tensor = torch.tensor(
        X.to_numpy(dtype=np.float32),
        dtype=torch.float32,
        device=DEVICE,
    )

    model.eval()

    with torch.no_grad():
        risk_scores = model(
            X_tensor
        )

    risk_scores = (
        risk_scores
        .detach()
        .cpu()
        .numpy()
        .reshape(-1)
    )

    if len(risk_scores) != len(X):
        raise RuntimeError(
            "Number of predictions does not match "
            "number of input patients."
        )

    return pd.Series(
        risk_scores,
        index=X.index,
        name="risk_score",
    )
# ---------------------------------------------------------------------
# Main prediction workflow
# ---------------------------------------------------------------------

def run_prediction(
    expression_file,
    mutation_file,
    clinical_file,
    output_file,
):
    """
    Run the complete PCSurvPred inference pipeline.
    """

    print("=" * 70)
    print("PCSurvPred - Pancreatic Cancer Survival Prediction")
    print("=" * 70)

    print(f"Device: {DEVICE}")
    print()

    # -------------------------------------------------------------
    # Load model and preprocessing
    # -------------------------------------------------------------

    print("Loading model and preprocessing artifacts...")

    (
        model,
        preprocessing,
        feature_names,
        expr_idx,
        mut_idx,
        clin_idx,
    ) = load_pc_survpred()

    print(
        f"Model features: {len(feature_names):,}"
    )
    print(
        f"Expression features: {len(expr_idx):,}"
    )
    print(
        f"Mutation features: {len(mut_idx):,}"
    )
    print(
        f"Clinical features: {len(clin_idx):,}"
    )
    print()

    # -------------------------------------------------------------
    # Read input data
    # -------------------------------------------------------------

    print("Reading input data...")

    expr_raw = read_matrix_file(
        expression_file
    )

    mut_raw = read_matrix_file(
        mutation_file
    )

    clin_raw = robust_read_clinical(
        clinical_file
    )

    print(
        f"Expression matrix: {expr_raw.shape}"
    )
    print(
        f"Mutation matrix: {mut_raw.shape}"
    )
    print(
        f"Clinical matrix: {clin_raw.shape}"
    )
    print()

    # -------------------------------------------------------------
    # Prepare individual modalities
    # -------------------------------------------------------------

    print("Preparing modalities...")

    expr_df = prepare_expression_df(
        expr_raw
    )

    mut_df = prepare_mutation_df(
        mut_raw
    )

    clin_df = process_clinical_df(
        clin_raw
    )

    if clin_df is None or clin_df.empty:
        raise ValueError(
            "Clinical preprocessing produced no features."
        )

    print(
        f"Prepared expression data: {expr_df.shape}"
    )
    print(
        f"Prepared mutation data: {mut_df.shape}"
    )
    print(
        f"Prepared clinical data: {clin_df.shape}"
    )
    print()

    # -------------------------------------------------------------
    # Match patients and construct multimodal matrix
    # -------------------------------------------------------------

    print(
        "Matching patients across modalities..."
    )

    combined_df = match_modalities_for_prediction(
        expr_df,
        mut_df,
        clin_df,
    )

    print(
        f"Matched multimodal matrix: "
        f"{combined_df.shape}"
    )
    print()

    # -------------------------------------------------------------
    # Apply saved preprocessing
    # -------------------------------------------------------------

    print(
        "Applying saved preprocessing..."
    )

    X_processed = apply_saved_preprocessing(
        combined_df,
        preprocessing,
        feature_names,
    )

    print(
        f"Processed feature matrix: "
        f"{X_processed.shape}"
    )
    print()

    # -------------------------------------------------------------
    # Generate predictions
    # -------------------------------------------------------------

    print(
        "Generating risk predictions..."
    )

    risk_scores = predict_risk_scores(
        model,
        X_processed,
    )

    # -------------------------------------------------------------
    # Create output
    # -------------------------------------------------------------

    predictions = pd.DataFrame(
        {
            "patient": risk_scores.index,
            "risk_score": risk_scores.values,
        }
    )

    predictions.to_csv(
        output_file,
        index=False,
    )

    print()
    print(
        f"Predictions saved to: {output_file}"
    )

    print()
    print("Prediction summary:")
    print(
        f"Patients: {len(predictions):,}"
    )
    print(
        f"Minimum risk score: "
        f"{predictions['risk_score'].min():.6f}"
    )
    print(
        f"Maximum risk score: "
        f"{predictions['risk_score'].max():.6f}"
    )
    print(
        f"Mean risk score: "
        f"{predictions['risk_score'].mean():.6f}"
    )

    print("=" * 70)

    return predictions
# ---------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "PCSurvPred: pancreatic cancer survival "
            "risk prediction using multimodal data."
        )
    )

    parser.add_argument(
        "--expression",
        required=True,
        type=Path,
        help=(
            "Path to the transcriptomic expression "
            "matrix CSV file."
        ),
    )

    parser.add_argument(
        "--mutation",
        required=True,
        type=Path,
        help=(
            "Path to the somatic mutation "
            "matrix CSV file."
        ),
    )

    parser.add_argument(
        "--clinical",
        required=True,
        type=Path,
        help=(
            "Path to the clinical data CSV file."
        ),
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help=(
            "Path where the prediction CSV "
            "will be saved."
        ),
    )

    args = parser.parse_args()

    # Create output directory if necessary
    args.output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_prediction(
        expression_file=args.expression,
        mutation_file=args.mutation,
        clinical_file=args.clinical,
        output_file=args.output,
    )


if __name__ == "__main__":
    main()
