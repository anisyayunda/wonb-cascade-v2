"""Biopsy-on-demand cascade built on a Weighted Ordinal Naive Bayes (WONB).

Stage 1 looks only at clinical findings (examination + age) and diagnoses when confident.
Otherwise the patient is flagged for biopsy and stage 2 uses all findings.

The deferral threshold is set from one number, eps: how much accuracy we are willing to lose
compared with biopsying everybody, estimated on out-of-fold predictions of the training data.

Usage:
    from derm_cascade import BiopsyCascade, load
    X, y, clinical = load("dermatology_database_1.csv")
    m = BiopsyCascade(clinical, eps=0.01).fit(X, y)
    labels, confidence, needs_biopsy = m.triage(X[clinical])   # clinical findings only
    final, needs_biopsy = m.diagnose(X)                        # biopsy columns used only where flagged
    m.set_policy(eps=0.02, conservative=True)                  # change the trade-off, no refit

Run `python derm_cascade.py [csv]` to repeat the validation (resumable, ~5 min per call).
"""
import os, pickle, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


class WONB(ClassifierMixin, BaseEstimator):
    """Naive Bayes for graded (0-3) findings with three changes:
    1. ordinal smoothing: a count at grade g also lends `spread**|g-h|` to grade h;
    2. one non-negative weight per feature, learned by minimising log-loss and
       shrunk towards 1 (plain naive Bayes) with strength `shrink`;
    3. weights are learned on out-of-fold likelihoods, so a feature is not
       rewarded for memorising its own training rows.
    The last column may be age if `has_age` (binned into quartiles; NaN = no evidence).
    """

    def __init__(self, spread=0.2, alpha=0.5, shrink=0.03, learn_weights=True,
                 crossfit=True, has_age=True):
        self.spread = spread
        self.alpha = alpha
        self.shrink = shrink
        self.learn_weights = learn_weights
        self.crossfit = crossfit
        self.has_age = has_age

    def _encode(self, X):
        X = np.array(X, dtype=float)
        if self.has_age:
            age = X[:, -1]
            X[:, -1] = np.where(np.isnan(age), -1, np.searchsorted(self.age_cuts_, age))
        return X.astype(int)

    def _tables(self, G, y):
        K = len(self.classes_)
        onehot = np.eye(4)[np.clip(G, 0, 3)] * (G >= 0)[..., None]   # n, d, grade
        counts = np.einsum("nk,ndg->kdg", np.eye(K)[y], onehot)
        grades = np.arange(4)
        kernel = float(self.spread) ** np.abs(grades[:, None] - grades[None, :])
        kernel /= kernel.sum(axis=1, keepdims=True)
        counts = counts @ kernel + self.alpha
        logp = np.log(counts / counts.sum(axis=2, keepdims=True))
        prior = np.log(np.bincount(y, minlength=K) / len(y))
        return logp, prior

    @staticmethod
    def _evidence(G, logp):
        d = np.arange(G.shape[1])
        E = logp[:, d, np.clip(G, 0, 3)]             # k, n, d
        return np.where(G >= 0, E, 0).transpose(1, 0, 2)

    def fit(self, X, y):
        X = np.array(X, dtype=float)
        self.classes_, y = np.unique(y, return_inverse=True)
        if self.has_age:
            self.age_cuts_ = np.nanquantile(X[:, -1], [.25, .5, .75])
        G = self._encode(X)
        n, d = G.shape
        self.logp_, self.prior_ = self._tables(G, y)
        self.weights_ = np.ones(d)
        if not self.learn_weights:
            return self
        if self.crossfit:
            E = np.empty((n, len(self.classes_), d))
            prior = np.empty((n, len(self.classes_)))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(G, y):
                logp, p = self._tables(G[tr], y[tr])
                E[te], prior[te] = self._evidence(G[te], logp), p
        else:
            E = self._evidence(G, self.logp_)
            prior = np.tile(self.prior_, (n, 1))
        Y = np.eye(len(self.classes_))[y]

        def loss(w):
            z = prior + E @ w
            lp = z - logsumexp(z, axis=1, keepdims=True)
            value = -(Y * lp).sum() / n + self.shrink * ((w - 1) ** 2).sum()
            grad = np.einsum("nk,nkd->d", np.exp(lp) - Y, E) / n + 2 * self.shrink * (w - 1)
            return value, grad

        self.weights_ = minimize(loss, np.ones(d), jac=True, method="L-BFGS-B",
                                 bounds=[(0, None)] * d).x
        return self

    def predict_proba(self, X):
        E = self._evidence(self._encode(X), self.logp_)
        return softmax(self.prior_ + E @ self.weights_, axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


def tuned_wonb(**kw):
    grid = {"spread": [0.05, 0.2, 0.5], "alpha": [0.1, 0.5, 1.0]}
    if kw.get("learn_weights", True):
        grid["shrink"] = [0.003, 0.03, 0.3]
    return GridSearchCV(WONB(**kw), grid, cv=StratifiedKFold(4, shuffle=True, random_state=1),
                        scoring="neg_log_loss")


def load(path):
    df = pd.read_csv(path)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")   # '?' -> NaN
    y = df.pop("class").to_numpy()
    cols = list(df.columns)
    clinical = cols[:11] + ["age"]                          # age stays last
    return df[cols], y, clinical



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


class BiopsyCascade:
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


EPS_GRID = [0.0025, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04]
PRESETS = {"eps=1.0pt": (0.01, False), "eps=1.0pt conservative": (0.01, True),
           "eps=2.0pt": (0.02, False), "eps=2.0pt conservative": (0.02, True)}


def validate(seed=300, repeats=4, budget=270, path="dermatology_database_1.csv"):
    """Fully nested: thresholds are chosen only from each training fold."""
    X, y, clinical = load(path)
    cache = f"validation_{seed}.pkl"
    done = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}
    t0 = time.time()
    splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=seed).split(X, y))
    for i, (tr, te) in enumerate(splits):
        if i in done: continue
        if time.time() - t0 > budget: break
        m = BiopsyCascade(clinical).fit(X.iloc[tr], y[tr])
        rec = {"te": te, "always": m.stage2_.predict(X.iloc[te][m.all_cols])}
        for key in [(e, False) for e in EPS_GRID] + [(e, True) for e in (0.01, 0.02)]:
            m.set_policy(*key); rec[key] = m.diagnose(X.iloc[te])
        done[i] = rec; pickle.dump(done, open(cache, "wb"))
    print(f"folds finished: {len(done)}/{len(splits)}")
    if len(done) < len(splits): return

    def run(key):
        per = []
        for r in range(repeats):
            pred, bio = np.zeros(len(y), int), np.zeros(len(y), bool)
            for i in range(5 * r, 5 * r + 5):
                f = done[i]
                if key == "always": pred[f["te"]], bio[f["te"]] = f["always"], True
                else: pred[f["te"]], bio[f["te"]] = f[key]
            per.append(((pred == y).mean(), bio.mean()))
        return np.array(per)

    base_r = run("always")[:, 0]; base = base_r.mean(); rows = []
    for name, key in [("biopsy for everyone", "always")] + [(k, v) for k, v in PRESETS.items()]:
        a = run(key); rows.append({"policy": name, "biopsy_rate": a[:, 1].mean(), "accuracy": a[:, 0].mean(),
                                   "accuracy_sd": a[:, 0].std(ddof=1), "loss_vs_biopsy_all": base - a[:, 0].mean(),
                                   "worst_repeat_loss": (base_r - a[:, 0]).max()})
    out = pd.DataFrame(rows); print(out.round(4).to_string(index=False)); out.to_csv("validation_summary.csv", index=False)

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for cons, lab, mk in [(False, "threshold from eps", "o"), (True, "conservative", "s")]:
        keys = [(e, cons) for e in EPS_GRID if (e, cons) in done[0]]
        pts = np.array([run(k)[:, ::-1].mean(0) for k in keys]) * 100
        ax.plot(pts[:, 0], pts[:, 1], marker=mk, label=lab)
    ax.axhline(base * 100, color="k", ls=":", label="biopsy for everyone")
    ax.set(xlabel="Patients sent to biopsy (%)", ylabel="Overall accuracy (%)",
           title="Biopsy rate vs accuracy (nested repeated CV)"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("tradeoff.png", dpi=160)


if __name__ == "__main__":
    validate(path=sys.argv[1] if len(sys.argv) > 1 else "dermatology_database_1.csv")
