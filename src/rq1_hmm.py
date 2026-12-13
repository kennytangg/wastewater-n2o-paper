"""RQ1: recurring N2O turnover states from a Gaussian hidden Markov model (HMM).

Observations every 5 min: log N2O level, its change, DO, and the changes in NO3 and NH4.
Fitted separately per period (a model trained on one period does not transfer: sensor scales differ).
K (number of states) is chosen by held-out log-likelihood on a time-blocked split (last 25% of the period)
and by stability across random seeds, not by BIC (BIC keeps falling with ~10^5 observations).

Method follows Rabiner (1989, Proc. IEEE 77:257): lambda = (A, B, pi) (eqs 7-11); Gaussian emissions (eqs 49-51,
one diagonal Gaussian per state); Baum-Welch/EM fitting (eqs 36-40c); log P(O|lambda) by the scaled forward
procedure (eqs 18-21, 103); Viterbi decoding (eqs 30-35); multiple sequences (eqs 106-110); several random
starts because EM finds a local maximum (Sec. V.C); mean dwell = dt / (1 - a_ii) (eq 6).
"""
import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture

FEATURES = ["log_n2o", "d_log_n2o", "DO", "d_NO3", "d_NH4"]
MAX_GAP_MIN = 15


def features(g: pd.DataFrame):
    """Feature matrix and HMM sequence lengths (a data gap starts a new sequence)."""
    g = g.sort_values("time")
    gap = g["time"].diff().dt.total_seconds().div(60).fillna(0) > MAX_GAP_MIN
    seq = gap.cumsum()
    log_n2o = np.log1p(g["N2O"] * 100)  # 0 stays 0; compresses the right tail
    X = pd.DataFrame({
        "log_n2o": log_n2o,
        "d_log_n2o": log_n2o.groupby(seq).diff().fillna(0),
        "DO": g["DO"],
        "d_NO3": g["NO3"].groupby(seq).diff().fillna(0),
        "d_NH4": g["NH4"].groupby(seq).diff().fillna(0),
    }, index=g.index)
    lengths = seq.value_counts(sort=False).sort_index().to_numpy()
    return X, lengths


def _standardise(X: pd.DataFrame, ref: pd.DataFrame):
    mu, sd = ref.mean(), ref.std()
    return ((X - mu) / sd).to_numpy(), mu, sd


def _split(X, lengths, frac=0.75):
    cut = int(len(X) * frac)
    ends = np.cumsum(lengths)
    k = np.searchsorted(ends, cut)          # cut at a sequence boundary
    cut = ends[k] if k < len(ends) else ends[-1]
    return cut, lengths[: k + 1], lengths[k + 1:]


def fit_hmm(Z, lengths, k, seed):
    m = GaussianHMM(n_components=k, covariance_type="diag", n_iter=100, tol=1e-3, random_state=seed)
    return m.fit(Z, lengths)


def select_k(X: pd.DataFrame, lengths, ks=(2, 3, 4, 5, 6), seeds=(0, 1, 2)) -> pd.DataFrame:
    cut, len_tr, len_te = _split(X, lengths)
    Ztr, mu, sd = _standardise(X.iloc[:cut], X.iloc[:cut])
    Zte = ((X.iloc[cut:] - mu) / sd).to_numpy()
    rows = []
    for k in ks:
        lls, means = [], []
        for s in seeds:
            m = fit_hmm(Ztr, len_tr, k, s)
            lls.append(m.score(Zte, len_te) / len(Zte))
            means.append(m.means_[np.argsort(m.means_[:, 0])])
        spread = np.mean([np.abs(a - means[0]).mean() for a in means[1:]])
        rows.append({"K": k, "heldout_ll_per_obs": np.mean(lls), "ll_sd_seeds": np.std(lls),
                     "state_mean_spread_seeds": spread})
    return pd.DataFrame(rows)


def signature_order(means: np.ndarray, occupancy: np.ndarray) -> np.ndarray:
    """Order states by biological signature (columns: log_n2o, d_log_n2o, ...), for K = 4:
    0 quiet = the most-occupied state among those at the lowest N2O level; 1 production = most positive
    N2O change; 2 consumption = most negative N2O change; 3 = the remaining, unit-specific state."""
    k = len(means)
    low = np.flatnonzero(means[:, 0] <= means[:, 0].min() + 0.1)  # standardised units
    quiet = int(low[np.argmax(occupancy[low])])
    rest = [i for i in range(k) if i != quiet]
    prod = max(rest, key=lambda i: means[i, 1]); rest.remove(prod)
    cons = min(rest, key=lambda i: means[i, 1]); rest.remove(cons)
    rest.sort(key=lambda i: means[i, 0])
    return np.array([quiet, prod, cons, *rest])


def describe(df_unit: pd.DataFrame, k: int, seeds=(0, 1, 2, 3, 4)):
    """Fit on the full period (best log-likelihood over several EM starts); return the model,
    per-row states, a state summary table and the transition matrix, in signature order."""
    X, lengths = features(df_unit)
    Z, mu, sd = _standardise(X, X)
    m = max((fit_hmm(Z, lengths, k, s) for s in seeds), key=lambda mm: mm.score(Z, lengths))
    states = pd.Series(m.predict(Z, lengths), index=X.index)
    order = signature_order(m.means_, np.bincount(states, minlength=k))
    relabel = {old: new for new, old in enumerate(order)}
    states = states.map(relabel)
    means = pd.DataFrame(m.means_[order] * sd.to_numpy() + mu.to_numpy(), columns=FEATURES)
    g = df_unit.loc[X.index]
    summary = means.assign(
        N2O_mgL=lambda d: np.expm1(d["log_n2o"]) / 100,
        share_time=np.bincount(states, minlength=k) / len(states),
        share_aerated=g.groupby(states.values)["aerated_best"].mean().reindex(range(k)).to_numpy(),
        mean_dwell_min=5 / (1 - np.diag(m.transmat_)[order]),
    )
    trans = pd.DataFrame(m.transmat_[np.ix_(order, order)])
    return m, states, summary, trans


def _visit_stats(st: pd.Series):
    switches = float((st != st.shift(1)).mean())
    run_id = (st != st.shift(1)).cumsum()
    mean_visit_min = float(st.groupby(run_id).size().mean() * 5)
    return switches, mean_visit_min


def static_baseline(df_unit: pd.DataFrame, k: int = 4, seeds=(0, 1, 2)) -> dict:
    """Compare the K-state HMM against static diagonal GMM and k-means on the same features."""
    X, lengths = features(df_unit)
    cut, len_tr, len_te = _split(X, lengths)
    Ztr, mu, sd = _standardise(X.iloc[:cut], X.iloc[:cut])
    Zte = ((X.iloc[cut:] - mu) / sd).to_numpy()
    gmm_lls = [GaussianMixture(n_components=k, covariance_type="diag", random_state=s).fit(Ztr).score(Zte)
               for s in seeds]
    hmm_lls = [fit_hmm(Ztr, len_tr, k, s).score(Zte, len_te) / len(Zte) for s in seeds]

    Z, _, _ = _standardise(X, X)
    _, st_hmm, _, _ = describe(df_unit, k)
    st_gmm = pd.Series(
        GaussianMixture(n_components=k, covariance_type="diag", n_init=5, random_state=0).fit_predict(Z),
        index=X.index,
    )
    st_km = pd.Series(
        KMeans(n_clusters=k, n_init=5, random_state=0).fit_predict(Z),
        index=X.index,
    )
    sw_hmm, vis_hmm = _visit_stats(st_hmm)
    sw_gmm, vis_gmm = _visit_stats(st_gmm)
    sw_km, vis_km = _visit_stats(st_km)
    return {
        "hmm_ll_per_obs": float(np.mean(hmm_lls)),
        "gmm_ll_per_obs": float(np.mean(gmm_lls)),
        "ll_gain_hmm_vs_gmm": float(np.mean(hmm_lls) - np.mean(gmm_lls)),
        "hmm_switch_rate": sw_hmm,
        "gmm_switch_rate": sw_gmm,
        "kmeans_switch_rate": sw_km,
        "hmm_mean_visit_min": vis_hmm,
        "gmm_mean_visit_min": vis_gmm,
        "kmeans_mean_visit_min": vis_km,
        "ari_hmm_gmm": float(adjusted_rand_score(st_hmm, st_gmm)),
        "ari_hmm_kmeans": float(adjusted_rand_score(st_hmm, st_km)),
    }


def high_episodes(df_unit: pd.DataFrame, threshold: float = 0.3, min_hours: float = 3.0) -> dict:
    """Count non-parametric sustained high-N2O episodes (> threshold for >= min_hours) without any model."""
    g = df_unit.sort_values("time").reset_index(drop=True)
    hi = g["N2O"] > threshold
    gap = g["time"].diff().dt.total_seconds().div(60).fillna(0) > MAX_GAP_MIN
    run_id = ((hi != hi.shift(1)) | gap).cumsum()
    days = len(g) * 5 / (60 * 24)
    eps = []
    ep_rows = 0
    for _, r in g[hi].groupby(run_id[hi]):
        dur_h = len(r) * 5 / 60
        if dur_h >= min_hours:
            ep_rows += len(r)
            eps.append((dur_h, float(r["N2O"].median()), bool((r["N2O"] >= 1.5).any())))
    eps_df = pd.DataFrame(eps, columns=["dur_h", "med_n2o", "has_ge15"])
    return {
        "share_above_threshold": float(hi.mean()),
        "share_in_episodes": float(ep_rows / len(g)),
        "n_episodes": int(len(eps_df)),
        "episodes_per_100d": float(len(eps_df) / days * 100),
        "median_duration_h": float(eps_df["dur_h"].median()) if len(eps_df) else 0.0,
        "median_level_mgNL": float(eps_df["med_n2o"].median()) if len(eps_df) else 0.0,
        "episodes_with_ge15": int(eps_df["has_ge15"].sum()) if len(eps_df) else 0,
    }


def restart_stability(df_unit: pd.DataFrame, k: int = 4, seeds=range(15), high_threshold: float = 0.25) -> dict:
    """Check across random EM starts how often K=4 isolates a high-N2O state (mean >= high_threshold)."""
    X, lengths = features(df_unit)
    Z, mu, sd = _standardise(X, X)
    high_count, best_ll, best_has_high = 0, -1e18, False
    for s in seeds:
        m = fit_hmm(Z, lengths, k, s)
        ll = m.score(Z, lengths) / len(Z)
        n2o_means = np.expm1(m.means_[:, 0] * sd["log_n2o"] + mu["log_n2o"]) / 100
        has_hi = bool((n2o_means >= high_threshold).any())
        if has_hi:
            high_count += 1
        if ll > best_ll:
            best_ll, best_has_high = ll, has_hi
    return {
        "n_seeds": int(len(list(seeds))),
        "seeds_with_high_state": int(high_count),
        "best_ll_has_high": bool(best_has_high),
    }
