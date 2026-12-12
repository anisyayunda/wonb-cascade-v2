"""WONB-Cascade v2: triage by clinical findings, request biopsy only when needed.

Changes vs v1 (see README):
  1. Stage 1 averages WONB with a logistic regression (both on clinical findings only).
  2. The deferral threshold is set by "how much accuracy may we lose compared with
     biopsying everyone" (eps), estimated on out-of-fold predictions of the
     training data, instead of a target accuracy among skipped patients.
  3. Optional conservative mode (bootstrap upper bound) for a safety margin.

Usage:
    from derm_model_v2 import CascadeV2, load
    X, y, clinical = load("dermatology_database_1.csv")
    m = CascadeV2(clinical, eps=0.01).fit(X, y)
    m.triage(X_clinical_only)      # -> labels, confidence, needs_biopsy
    m.diagnose(X_full)             # -> final labels (biopsy columns used only where flagged)
    m.set_policy(eps=0.02)         # change the trade-off without refitting
Run `python derm_model_v2.py` to repeat the validation (nested, ~5 min per call, resumable).
"""
import os, pickle, sys, time, warnings
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from derm_model import load, tuned_wonb   # v1 classifier (WONB) and data loader

warnings.filterwarnings("ignore")


def _lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegressionCV(Cs=[.03, .1, .3, 1, 3], cv=4, max_iter=3000))


class _Stage1:
    """Average of WONB and logistic regression probabilities (clinical columns)."""
    def __init__(self, cols): self.cols = cols
    def fit(self, X, y):
        self.w, self.l = tuned_wonb().fit(X[self.cols], y), _lr().fit(X[self.cols], y)
        self.classes_ = self.w.classes_
        return self
    def predict_proba(self, X):
        return (self.w.predict_proba(X[self.cols]) + self.l.predict_proba(X[self.cols])) / 2


def _loss_curve(order, d):
    return np.cumsum(d[order]) / len(order)


def pick_threshold(conf, hit1, hit2, eps, conservative=False, B=300, q=80, seed=0):
    """Largest set of most-confident patients that stage 1 may handle while the estimated
    accuracy loss versus always using stage 2 stays <= eps."""
    n = len(conf)
    d = hit2.astype(float) - hit1.astype(float)       # >0: stage 1 wrong where stage 2 is right
    order = np.argsort(-conf)
    curve = _loss_curve(order, d)
    if conservative:
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(B):
            idx = rng.integers(0, n, n)
            boots.append(_loss_curve(idx[np.argsort(-conf[idx])], d))
        curve = np.percentile(boots, q, axis=0)
    ok = np.where(curve <= eps)[0]
    return conf[order][ok.max()] if len(ok) else np.inf


class CascadeV2:
    def __init__(self, clinical_cols, eps=0.01, conservative=False, inner_folds=5, seed=7):
        self.clinical_cols, self.eps, self.conservative = clinical_cols, eps, conservative
        self.inner_folds, self.seed = inner_folds, seed

    def fit(self, X, y):
        self.all_cols = list(X.columns)
        n, K = len(y), len(np.unique(y))
        oof1, oof2 = np.zeros((n, K)), np.zeros((n, K))
        for a, b in StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed).split(X, y):
            oof1[b] = _Stage1(self.clinical_cols).fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])
            oof2[b] = tuned_wonb().fit(X.iloc[a][self.all_cols], y[a]).predict_proba(X.iloc[b][self.all_cols])
        self.classes_ = np.unique(y)
        self._conf = oof1.max(1)
        self._hit1 = self.classes_[oof1.argmax(1)] == y
        self._hit2 = self.classes_[oof2.argmax(1)] == y
        self.stage1_ = _Stage1(self.clinical_cols).fit(X, y)
        self.stage2_ = tuned_wonb().fit(X[self.all_cols], y)
        return self.set_policy(self.eps, self.conservative)

    def set_policy(self, eps=None, conservative=None):
        """Re-pick the threshold without refitting any model."""
        self.eps = self.eps if eps is None else eps
        self.conservative = self.conservative if conservative is None else conservative
        self.threshold_ = pick_threshold(self._conf, self._hit1, self._hit2, self.eps, self.conservative)
        return self

    def triage(self, X):
        """Clinical findings only. Returns (stage-1 labels, confidence, needs_biopsy)."""
        p = self.stage1_.predict_proba(X)
        return self.classes_[p.argmax(1)], p.max(1), p.max(1) < self.threshold_

    def diagnose(self, X):
        """Full table. Biopsy columns are used only for patients flagged by triage."""
        labels, _, biopsy = self.triage(X)
        labels = labels.copy()
        if biopsy.any():
            labels[biopsy] = self.stage2_.predict(X[biopsy][self.all_cols])
        return labels, biopsy


POLICIES = {"eps=1.0pt": dict(eps=0.01), "eps=1.0pt conservative": dict(eps=0.01, conservative=True),
            "eps=2.0pt": dict(eps=0.02), "eps=2.0pt conservative": dict(eps=0.02, conservative=True)}


def validate(seed=300, repeats=4, budget=270, path="dermatology_database_1.csv"):
    X, y, clinical = load(path)
    cache = f"validation_v2_{seed}.pkl"
    done = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    t0 = time.time()
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed).split(X, y))
    for i, (tr, te) in enumerate(splits):
        if i in done: continue
        if time.time() - t0 > budget: break
        m = CascadeV2(clinical).fit(X.iloc[tr], y[tr])
        rec = {"te": te, "always": m.stage2_.predict(X.iloc[te][m.all_cols])}
        for name, kw in POLICIES.items():
            m.set_policy(**{"eps": kw["eps"], "conservative": kw.get("conservative", False)})
            rec[name] = m.diagnose(X.iloc[te])
        done[i] = rec; pickle.dump(done, open(cache, "wb"))
    print(f"folds finished: {len(done)}/{len(splits)}")
    if len(done) < len(splits): return
    rows = []
    for name in ["always biopsy"] + list(POLICIES):
        per = []
        for r in range(repeats):
            pred, bio = np.zeros(len(y), int), np.zeros(len(y), bool)
            for i in range(5 * r, 5 * r + 5):
                f = done[i]
                if name == "always biopsy": pred[f["te"]], bio[f["te"]] = f["always"], True
                else: pred[f["te"]], bio[f["te"]] = f[name]
            per.append(((pred == y).mean(), bio.mean()))
        a = np.array(per); rows.append({"policy": name, "accuracy": a[:, 0].mean(), "acc_sd": a[:, 0].std(ddof=1),
                                       "biopsy_rate": a[:, 1].mean()})
    out = pd.DataFrame(rows); base = out.loc[0, "accuracy"]; out["loss_vs_always"] = base - out["accuracy"]
    print(out.round(4).to_string(index=False)); out.to_csv("validation_v2_summary.csv", index=False)


if __name__ == "__main__":
    validate(path=sys.argv[1] if len(sys.argv) > 1 else "dermatology_database_1.csv")
