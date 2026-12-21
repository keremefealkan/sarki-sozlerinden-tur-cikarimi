"""BoW / TF-IDF ozellikleriyle modelleri egitir, dogrulama macro F1'ine gore en iyisini secer.

Test seti burada kullanilmaz; bkz. evaluate.py.
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
VEC = dict(ngram_range=(1, 2), min_df=5, max_features=200_000, dtype=np.float32,
           lowercase=False, token_pattern=r"\S+")

train, val = (pd.read_pickle(f"data/{s}.pkl") for s in ("train", "val"))
y, y_val = train.genre.to_numpy(), val.genre.to_numpy()


def fit_one(features, name, params, model, X, X_val):
    start = time.time()
    model.fit(X, y)
    pred = model.predict(X_val)
    row = {"ozellik": features, "model": name, "parametre": params,
           "accuracy": accuracy_score(y_val, pred), "macro_f1": f1_score(y_val, pred, average="macro"),
           "sure_sn": round(time.time() - start, 1),
           "yakinsadi": bool(np.max(getattr(model, "n_iter_", 0)) < getattr(model, "max_iter", 1))}
    print(row, flush=True)
    return row, model


def candidates(svm_iter):
    for a in (0.1, 1.0):
        yield "Naive Bayes", f"alpha={a}", MultinomialNB(alpha=a)
    for c in (0.1, 0.5):
        yield "Linear SVM", f"C={c}", LinearSVC(C=c, max_iter=svm_iter, random_state=SEED)
    for c in (0.5, 2.0):
        yield "Logistic Regression", f"C={c}", LogisticRegression(C=c, max_iter=400)


rows, best = [], None
# Linear SVM olceklenmemis BoW sayilarinda 40 dakikada yakinsamadi; bu yuzden orada tur sayisi sinirli.
# Yakinsama durumu tabloda "yakinsadi" sutununa yazilir.
for features, cls, extra, svm_iter in (("TF-IDF", TfidfVectorizer, {"sublinear_tf": True}, 1000),
                                       ("BoW", CountVectorizer, {}, 100)):
    vec = cls(**VEC, **extra)
    X = vec.fit_transform(train.text)  # yalnizca egitim verisi
    X_val = vec.transform(val.text)
    print(features, X.shape, f"nnz={X.nnz:,}", flush=True)
    if features == "TF-IDF":
        rows.append(fit_one("-", "Rastgele tahmin", "", DummyClassifier(strategy="uniform", random_state=SEED),
                            X, X_val)[0])
    # Is parcaciklari matrisi paylasir, bellek kopyalanmaz.
    for row, model in joblib.Parallel(n_jobs=6, backend="threading")(
            joblib.delayed(fit_one)(features, *c, X, X_val) for c in candidates(svm_iter)):
        rows.append(row)
        if best is None or row["macro_f1"] > best[0]["macro_f1"]:
            best = row, Pipeline([("vec", vec), ("clf", model)])

Path("models").mkdir(exist_ok=True)
joblib.dump(best[1], "models/genre_model.joblib", compress=3)
table = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
table.to_csv("outputs/model_comparison.csv", index=False)
Path("outputs/best_model.json").write_text(json.dumps(best[0], indent=2, ensure_ascii=False), encoding="utf-8")
print(table.to_string(index=False))
print("secilen:", best[0])
