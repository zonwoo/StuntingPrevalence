"""models.py — SVR (default & berbobot h) dan GBDT loss absolut + early stopping pada inner-val."""
import numpy as np
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from . import reconstruct


def make_svr(C=1.0, gamma="scale", epsilon=0.1):
    return SVR(kernel="rbf", C=C, gamma=gamma, epsilon=epsilon)


def fit_svr(model, X, y, weights=None):
    model.fit(X, y, sample_weight=weights)
    return model


def gbdt_fit(X, y, X_val, val_ctx, weights=None, max_iter=300, lr=0.05, depth=3, leaf=5):
    """GBDT loss absolut; pilih jumlah pohon terbaik via early stopping pada inner-val (level MAE)."""
    def _new(n):
        return GradientBoostingRegressor(loss="absolute_error", n_estimators=n,
                                         learning_rate=lr, max_depth=depth,
                                         min_samples_leaf=leaf, random_state=42)
    m = _new(max_iter)
    m.fit(X, y, sample_weight=weights)
    best = (float("inf"), max_iter)
    for i, preds in enumerate(m.staged_predict(X_val), start=1):
        lev = [reconstruct.reconstruct(yl, rr, hh)
               for yl, rr, hh in zip(val_ctx["y_last"], preds, val_ctx["h"])]
        mae = float(np.mean(np.abs(np.array(lev) - np.array(val_ctx["y_target"]))))
        if mae < best[0]:
            best = (mae, i)
    n_iter = best[1]
    m2 = _new(n_iter)
    m2.fit(X, y, sample_weight=weights)
    return m2, n_iter
