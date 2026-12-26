"""Backend for the Lahore accessibility-gap app: loading, validation and prediction (no Streamlit code here)."""
import json
import math
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Low", "Moderate", "High"]
CENTRE = (31.5497, 74.3436)          # approximate centre of Lahore, used only for descriptive charts
LOW_CONFIDENCE = 0.60


class AppDataError(Exception):
    """Raised with a friendly message when a required file is missing or unusable."""


# ------------------------------------------------------------------ loading
def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        raise AppDataError(f"Required file not found: {path.relative_to(ROOT)}")
    except json.JSONDecodeError:
        raise AppDataError(f"File is not valid JSON: {path.relative_to(ROOT)}")


def load_info():
    return _read_json(ROOT / "models" / "model_info.json")


def load_columns():
    return _read_json(ROOT / "data" / "clean" / "columns.json")


def load_data():
    path = ROOT / "data" / "clean" / "lahore_grid_clean.csv"
    if not path.exists():
        raise AppDataError("Clean dataset not found: data/clean/lahore_grid_clean.csv")
    df = pd.read_csv(path)
    needed = set(load_info()["features_used"]) | {"cell_id", "lat", "lon", "row", "col", "risk_class"}
    missing = needed - set(df.columns)
    if missing:
        raise AppDataError(f"Clean dataset is missing columns: {sorted(missing)}")
    return df


_MODEL_CLASSES = {"Logistic Regression": LogisticRegression, "KNN": KNeighborsClassifier,
                  "SVM (RBF)": SVC, "Random Forest": RandomForestClassifier}


def _rebuild_model(df, info):
    """Fallback if the saved pickle cannot be loaded (e.g. different scikit-learn version):
    rebuild the same pipeline with the tuned hyper-parameters and fit it on the clean dataset."""
    feats = info["features_used"]
    log_cols = [c for c in feats if not c.endswith(("_prop", "_share"))]
    pre = ColumnTransformer([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), log_cols)],
                            remainder="passthrough", verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    params = info["best_params"]
    clf_params = {k.split("__", 1)[1]: v for k, v in params.items() if k.startswith("clf__")}
    cls = _MODEL_CLASSES[info["model"]]
    if info["model"] != "KNN":
        clf_params["class_weight"] = info.get("class_weight")
    if info["model"] in ("Random Forest", "SVM (RBF)"):
        clf_params["random_state"] = info.get("random_state", 42)
    if info["model"] == "SVM (RBF)":
        clf_params["probability"] = True
    k = params.get("select__k", "all")
    k = "all" if k == "all" else min(int(k), len(feats))
    pipe = Pipeline([("pre", pre), ("scale", StandardScaler()),
                     ("select", SelectKBest(partial(mutual_info_classif, random_state=42), k=k)),
                     ("clf", cls(**clf_params))])
    y = df["risk_class"].map({c: i for i, c in enumerate(CLASSES)}).values
    return pipe.fit(df[feats], y)


def load_model(df=None):
    """Return (model, source) where source is 'saved model' or 'rebuilt at start-up'."""
    info = load_info()
    path = ROOT / "models" / "final_model.joblib"
    try:
        return joblib.load(path), "saved model"
    except Exception:                       # missing file, version mismatch, corrupted pickle ...
        if df is None:
            df = load_data()
        return _rebuild_model(df, info), "rebuilt at start-up (saved model could not be loaded)"


def test_mask(df, block_cells=None):
    """Re-create the spatial hold-out split used in notebook 03 (4 km blocks, 20 % of blocks, seed 42)."""
    cell = int(load_columns().get("cell_size_m", 500))
    blk = block_cells or max(1, round(4000 / cell))
    groups = ((df.row // blk) * 1000 + (df.col // blk)).values
    y = df["risk_class"].map({c: i for i, c in enumerate(CLASSES)}).values
    _, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(df, y, groups=groups))
    mask = np.zeros(len(df), dtype=bool)
    mask[te] = True
    return mask


def add_predictions(df, model):
    feats = load_info()["features_used"]
    proba = model.predict_proba(df[feats])
    out = df.copy()
    for i, c in enumerate(CLASSES):
        out[f"p_{c}"] = proba[:, i]
    out["pred_class"] = [CLASSES[i] for i in proba.argmax(axis=1)]
    out["confidence"] = proba.max(axis=1)
    out["held_out"] = test_mask(out)
    return out


# ------------------------------------------------------------------ input validation and prediction
INPUT_FIELDS = ["pop_total", "building_count", "small_building_share", "nbr_pop_mean", "nbr_building_count_mean"]


def feature_ranges(df):
    return {c: (float(df[c].min()), float(df[c].max())) for c in INPUT_FIELDS}


def validate_inputs(values, ranges):
    """values: dict field -> number or None. Returns (clean_values or None, errors, warnings). Never raises."""
    errors, warnings, clean = [], [], {}
    for f in INPUT_FIELDS:
        v = values.get(f)
        if v is None or (isinstance(v, str) and not v.strip()):
            errors.append(f"'{f}' is missing - please enter a value.")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            errors.append(f"'{f}' must be a number (got {v!r}).")
            continue
        if not math.isfinite(v):
            errors.append(f"'{f}' must be a finite number.")
            continue
        if v < 0:
            errors.append(f"'{f}' cannot be negative.")
            continue
        if f == "small_building_share" and v > 1:
            errors.append("'small_building_share' is a share between 0 and 1.")
            continue
        if f in ("building_count",) and abs(v - round(v)) > 1e-9:
            errors.append("'building_count' must be a whole number.")
            continue
        lo, hi = ranges[f]
        if v > hi or v < lo:
            warnings.append(f"'{f}' = {v:g} is outside the range seen in the training data ({lo:g} to {hi:g}); "
                            "the prediction is an extrapolation and should not be trusted.")
        clean[f] = v
    if errors:
        return None, errors, warnings
    return clean, errors, warnings


def build_feature_row(clean):
    row = dict(clean)
    row["pop_per_building"] = clean["pop_total"] / (clean["building_count"] + 1)      # same definition as in cleaning
    return pd.DataFrame([row])


def predict_one(model, clean):
    feats = load_info()["features_used"]
    X = build_feature_row(clean)
    missing = [f for f in feats if f not in X.columns]
    if missing:
        raise AppDataError(f"The model needs features that the app cannot derive: {missing}")
    proba = model.predict_proba(X[feats])[0]
    i = int(np.argmax(proba))
    return {"label": CLASSES[i], "confidence": float(proba[i]), "proba": dict(zip(CLASSES, map(float, proba))),
            "low_confidence": bool(proba[i] < LOW_CONFIDENCE)}


# ------------------------------------------------------------------ lookups and helpers
def nearest_cell(df, lat, lon, max_km=1.5):
    """Nearest populated grid cell to a coordinate. Returns (row, distance_km) or (None, distance_km)."""
    if lat is None or lon is None or not (math.isfinite(lat) and math.isfinite(lon)):
        return None, None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None, None
    dy = (df.lat - lat) * 111.2
    dx = (df.lon - lon) * 111.2 * math.cos(math.radians(lat))
    d = np.hypot(dx, dy)
    i = int(d.argmin())
    return (df.iloc[i], float(d.iloc[i])) if d.iloc[i] <= max_km else (None, float(d.iloc[i]))


def km_from_centre(df):
    dy = (df.lat - CENTRE[0]) * 111.2
    dx = (df.lon - CENTRE[1]) * 111.2 * math.cos(math.radians(CENTRE[0]))
    return np.hypot(dx, dy)
