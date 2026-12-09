"""
Two models on the 6 features aminor, ip, bvac, te_ped, ne_ped, d_ped_te
plus one coupled quantity:
  forward : (6 features, te_slope) -> beta_n
  inverse : (6 features, beta_n)   -> te_slope

Train:   python -m betan_predictor.bidirectional train
Predict: from betan_predictor.bidirectional import predict_betan, predict_te_slope
"""
import glob
import os
import sys

import h5py
import joblib
import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = r"C:\Users\AMBAMANDA\Projects\dev_karhu\data\db_aug"
MODEL_DIR = "model_bidirectional"

# Feature order -> scalar name in each h5 file's "scalars" group
BASE_KEYS = [
    "radius",              # aminor
    "ip",
    "bvac",
    "te_pedestal_height",  # te_ped
    "ne_pedestal_height",  # ne_ped
    "te_pedestal_width",   # d_ped_te
]
TE_SLOPE_KEY = "te_a1"     # te_slope_coefficient
BETAN_KEY = "betan"


def load_dataset(data_dir=DATA_DIR):
    """Return (base features, te_slope, betan) concatenated over all h5 files."""
    keys = BASE_KEYS + [TE_SLOPE_KEY, BETAN_KEY]
    cols = {k: [] for k in keys}
    for path in sorted(glob.glob(os.path.join(data_dir, "*.h5"))):
        with h5py.File(path, "r") as f:
            for k in keys:
                cols[k].append(f["scalars"][k][:])
    arr = np.column_stack([np.concatenate(cols[k]) for k in keys])
    ok = np.isfinite(arr).all(axis=1)
    arr = arr[ok]
    return arr[:, :len(BASE_KEYS)], arr[:, -2], arr[:, -1]


def _build_pipeline():
    return make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=500,
                     early_stopping=True, random_state=42),
    )


def train(data_dir=DATA_DIR, model_dir=MODEL_DIR):
    base, te_slope, betan = load_dataset(data_dir)
    print("samples:", len(betan))
    tasks = {
        "betan": (np.c_[base, te_slope], betan),
        "te_slope": (np.c_[base, betan], te_slope),
    }
    os.makedirs(model_dir, exist_ok=True)
    for name, (F, t) in tasks.items():
        F_tr, F_te, t_tr, t_te = train_test_split(F, t, test_size=0.2, random_state=42)
        model = _build_pipeline().fit(F_tr, t_tr)
        pred = model.predict(F_te)
        print(f"{name}: R2={r2_score(t_te, pred):.4f} "
              f"RMSE={np.sqrt(mean_squared_error(t_te, pred)):.4f}")
        joblib.dump(model, os.path.join(model_dir, f"{name}_model.pkl"))


def _predict(name, features, other, model_dir):
    model = joblib.load(os.path.join(model_dir, f"{name}_model.pkl"))
    cols = [np.atleast_1d(v) for v in (*features, other)]
    return model.predict(np.column_stack(cols))


def predict_betan(aminor, ip, bvac, te_ped, ne_ped, d_ped_te, te_slope,
                  model_dir=MODEL_DIR):
    features = (aminor, ip, bvac, te_ped, ne_ped, d_ped_te)
    return _predict("betan", features, te_slope, model_dir)


def predict_te_slope(aminor, ip, bvac, te_ped, ne_ped, d_ped_te, betan,
                     model_dir=MODEL_DIR):
    features = (aminor, ip, bvac, te_ped, ne_ped, d_ped_te)
    return _predict("te_slope", features, betan, model_dir)


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        train()
    else:
        print(__doc__)
