"""hpo.py — random search, Bayesian (TPE via optuna), PSO (implementasi sendiri).

Ruang cari TERKUNCI (ASUMSI di protocol_lock.md):
  SVR RBF: C log-uniform [0.1,100], gamma log-uniform [1e-4,1], epsilon log-uniform [1e-3,1].
Anggaran B = 60 evaluasi per origin. TPE = tafsir 'Bayesian search' (disetujui pengguna).
"""
import math, time, random
import numpy as np
from sklearn.svm import SVR
from . import reconstruct

BOUNDS = {"C": (0.1, 100.0), "gamma": (1e-4, 1.0), "epsilon": (1e-3, 1.0)}
KEYS = ["C", "gamma", "epsilon"]
B_EVALS = 60


def _log_uniform(rng, lo, hi):
    return math.exp(rng.uniform(math.log(lo), math.log(hi)))


def objective(params, X, y, w, X_val, val_ctx):
    """MAE LEVEL pada inner-val (bukan metrik uji)."""
    m = SVR(kernel="rbf", C=params["C"], gamma=params["gamma"], epsilon=params["epsilon"])
    m.fit(X, y, sample_weight=w)
    rr = m.predict(X_val)
    lev = [reconstruct.reconstruct(yl, r, h) for yl, r, h in
           zip(val_ctx["y_last"], rr, val_ctx["h"])]
    return float(np.mean(np.abs(np.array(lev) - np.array(val_ctx["y_target"]))))


def random_search(X, y, w, X_val, val_ctx, n=B_EVALS, seed=42):
    rng = random.Random(seed)
    best = (float("inf"), None)
    curve, evals = [], 0
    t0 = time.time()
    for _ in range(n):
        p = {k: _log_uniform(rng, *BOUNDS[k]) for k in KEYS}
        mae = objective(p, X, y, w, X_val, val_ctx)
        evals += 1
        if mae < best[0]:
            best = (mae, p)
        curve.append(best[0])
    return {"best_params": best[1], "best_mae": best[0], "curve": curve,
            "n_evals": evals, "seconds": time.time() - t0, "method": "random"}


def bayesian_tpe(X, y, w, X_val, val_ctx, n=B_EVALS, n_startup=10, seed=42):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup)
    study = optuna.create_study(direction="minimize", sampler=sampler)
    curve = []
    state = {"best": float("inf")}

    def _obj(trial):
        p = {"C": trial.suggest_float("C", *BOUNDS["C"], log=True),
             "gamma": trial.suggest_float("gamma", *BOUNDS["gamma"], log=True),
             "epsilon": trial.suggest_float("epsilon", *BOUNDS["epsilon"], log=True)}
        mae = objective(p, X, y, w, X_val, val_ctx)
        state["best"] = min(state["best"], mae)
        curve.append(state["best"])
        return mae

    t0 = time.time()
    study.optimize(_obj, n_trials=n, show_progress_bar=False)
    return {"best_params": study.best_params, "best_mae": study.best_value,
            "curve": curve, "n_evals": n, "seconds": time.time() - t0,
            "method": "bayesian_tpe"}


def pso_search(X, y, w, X_val, val_ctx, n_particles=10, n_iter=6, seed=42):
    """PSO 10 partikel × 6 iterasi = 60 evaluasi; seed tetap."""
    rng = random.Random(seed)
    lo = [math.log(BOUNDS[k][0]) for k in KEYS]
    hi = [math.log(BOUNDS[k][1]) for k in KEYS]
    dim = len(KEYS)

    def to_params(pos):
        return {k: math.exp(pos[j]) for j, k in enumerate(KEYS)}

    pos = [[rng.uniform(lo[j], hi[j]) for j in range(dim)] for _ in range(n_particles)]
    vel = [[0.0] * dim for _ in range(n_particles)]
    pbest = [p[:] for p in pos]
    pbest_val = [float("inf")] * n_particles
    gbest, gbest_val = pos[0][:], float("inf")
    curve, evals = [], 0
    w_inertia, c1, c2 = 0.5, 1.5, 1.5
    t0 = time.time()
    for _ in range(n_iter):
        for i in range(n_particles):
            mae = objective(to_params(pos[i]), X, y, w, X_val, val_ctx)
            evals += 1
            if mae < pbest_val[i]:
                pbest_val[i], pbest[i] = mae, pos[i][:]
            if mae < gbest_val:
                gbest_val, gbest = mae, pos[i][:]
        curve.append(gbest_val)
        for i in range(n_particles):
            for j in range(dim):
                r1, r2 = rng.random(), rng.random()
                vel[i][j] = (w_inertia * vel[i][j]
                             + c1 * r1 * (pbest[i][j] - pos[i][j])
                             + c2 * r2 * (gbest[j] - pos[i][j]))
                pos[i][j] = min(hi[j], max(lo[j], pos[i][j] + vel[i][j]))
    return {"best_params": to_params(gbest), "best_mae": gbest_val, "curve": curve,
            "n_evals": evals, "seconds": time.time() - t0, "method": "pso"}
