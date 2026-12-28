"""Run the notebook's own code, then turn its trained models into the interactive 3D page.

    python build_3d.py

Every number and every point in breast_cancer_3d.html comes from the objects the
notebook creates (X_train, stage1, stage2, probs, ...). Nothing is typed in by hand.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve

HERE = Path(__file__).resolve().parent
nb = json.loads((HERE / "breast_cancer_classification.ipynb").read_text(encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

# ---------- 1. execute the notebook code ----------
ns = {"display": lambda *a, **k: None}
for i, src in enumerate(cells, 1):
    print(f"cell {i}/{len(cells)}")
    exec(compile(src, f"<notebook cell {i}>", "exec"), ns)

X, y = ns["X"], ns["y"]
X_train, X_test, y_train, y_test = (ns[k] for k in ("X_train", "X_test", "y_train", "y_test"))
SEED = ns["SEED"]

# the same split, but on row numbers, so each patient keeps an id
idx_tr, idx_te = ns["train_test_split"](np.arange(len(y)), test_size=0.20, stratify=y, random_state=SEED)
assert np.array_equal(X[idx_te], X_test)

# ---------- 2. 30 features -> 3 axes (PCA fitted on training data only) ----------
scaler = ns["stage1"]["LogReg"].named_steps["scaler"]
pca = PCA(3).fit(scaler.transform(X_train))
P = pca.transform(scaler.transform(X))
S = 1 / np.abs(P).max() * 14          # scene units

# ---------- 3. SMOTE points and the two real patients each one lies between ----------
Z_train = scaler.transform(X_train)
Xs, ys = ns["SMOTE"](random_state=SEED).fit_resample(Z_train, y_train)
synth = Xs[len(Z_train):]
mal = np.where(y_train == 0)[0]
M = Z_train[mal]
D = np.linalg.norm(M[:, None] - M[None], axis=2)
nn = np.argsort(D, axis=1)[:, 1:6]
A = np.repeat(np.arange(len(M)), 5); B = nn.ravel()
seg = M[B] - M[A]
parents = []
for s in synth:
    t = np.clip(((s - M[A]) * seg).sum(1) / (seg ** 2).sum(1), 0, 1)
    d = np.linalg.norm(M[A] + t[:, None] * seg - s, axis=1)
    k = d.argmin()
    assert d[k] < 1e-6, "synthetic point is not on a neighbour segment"
    parents.append([int(idx_tr[mal[A[k]]]), int(idx_tr[mal[B[k]]])])

# ---------- 4. logistic-regression boundary inside the 3D view ----------
def plane(pipe):
    w, b = pipe.named_steps["model"].coef_[0], pipe.named_steps["model"].intercept_[0]
    # each pipeline fits its scaler on the same X_train, so the feature space is shared
    n = pca.components_ @ w
    c = float(b + w @ pca.mean_)
    return {"n": n.tolist(), "c": c * S}

keys = ["S1 LogReg", "S1 ANN", "S2 LogReg", "S2 ANN"]
r = lambda a, k=4: np.round(np.asarray(a, float), k).tolist()
res = ns["results"]
ann = ns["stage1"]["ANN"].named_steps["model"]
lr = ns["stage1"]["LogReg"].named_steps["model"]
order = np.argsort(-np.abs(lr.coef_[0]))[:8]

def roc(k):
    f, t, _ = roc_curve((y_test == 0).astype(int), ns["probs"][k])
    return [r(f), r(t)]

# raw measurements (5 significant digits) and every trained model, so the page can
# score any patient itself, with the same scaler and weights as the notebook
sig = lambda a: [[float(f"{v:.5g}") for v in row] for row in np.atleast_2d(a)]
def export(pipe):
    sc, m = pipe.named_steps["scaler"], pipe.named_steps["model"]
    W, b = (m.coefs_, m.intercepts_) if hasattr(m, "coefs_") else ([m.coef_.T], [m.intercept_])
    return {"mean": [float(f"{v:.8g}") for v in sc.mean_], "scale": [float(f"{v:.8g}") for v in sc.scale_],
            "W": [r(w, 5) for w in W], "b": [r(v, 5) for v in b]}

# pick the notebook lines shown beside each step
def grab(start, end=None, extra=0):
    for c in cells:
        L = c.split("\n")
        for i, line in enumerate(L):
            if start in line:
                j = i if end is None else next(k for k in range(i, len(L)) if end in L[k])
                return "\n".join(L[i:j + 1 + extra])
    raise SystemExit(f"notebook line not found: {start}")

data = {
    "pos": r(P * S, 3), "y": y.tolist(), "radius": r(X[:, 0], 2),
    "test": idx_te.tolist(),
    "var": r(pca.explained_variance_ratio_, 4),
    "synth": r(pca.transform(synth) * S, 3), "parents": parents,
    "plane": {"S1": plane(ns["stage1"]["LogReg"]), "S2": plane(ns["stage2"]["LogReg"])},
    "p": {k: r(ns["probs"][k], 6) for k in keys},
    "metrics": {k: {m.replace("test_", ""): float(res.loc[k, m]) for m in
                    ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc",
                     "train_accuracy", "FN (missed malignant)", "FP (false alarm)"]} for k in keys},
    "roc": {k: roc(k) for k in keys},
    "ann": {"W": [r(w, 4) for w in ann.coefs_], "b": [r(b, 4) for b in ann.intercepts_],
            "x": r(scaler.transform(X_test), 4)},
    "X": sig(X),
    "models": {f"{s_} {m_}": export(ns[f"stage{s_[1]}"][m_]) for s_ in ("S1", "S2") for m_ in ("LogReg", "ANN")},
    "features": [str(f) for f in ns["data"].feature_names],
    "coef": [[str(ns["data"].feature_names[i]), round(float(-lr.coef_[0][i]), 3)] for i in order],
    "code": {
        "data": grab("data = load_breast_cancer()", "X, y ="),
        "split": grab("X_train, X_test, y_train", "stratify=y"),
        "lr": grab("def make_lr", "return") + "\n\n" + grab("def stage1_pipeline", "return"),
        "ann": grab("def make_ann", "random_state=seed"),
        "errors": grab("tn_b, fp_b", None),
        "smote": grab("def stage2_pipeline", '("model", model)'),
        "threshold": grab("p_te = pipe.predict_proba", None),
        "verdict": grab("results = pd.concat", None),
    },
}
data["metrics"] = {k: {("FN" if a.startswith("FN") else "FP" if a.startswith("FP") else a): b
                       for a, b in v.items()} for k, v in data["metrics"].items()}

blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
(HERE / "web" / "results.json").write_text(json.dumps(data), encoding="utf-8")

# ---------- 5. build the single-file page ----------
tpl = (HERE / "web" / "template.html").read_text(encoding="utf-8")
three = (HERE / "web" / "three.min.js").read_text(encoding="utf-8")
html = tpl.replace("/*__THREE__*/", three).replace("/*__DATA__*/null", blob)
(HERE / "breast_cancer_3d.html").write_text(html, encoding="utf-8")
print("PCA variance kept in 3D:", round(float(sum(data["var"])), 3))
print(res[["test_accuracy", "test_recall", "FN (missed malignant)", "FP (false alarm)"]])
print("built breast_cancer_3d.html", len(html) // 1024, "KB")
