"""Secilen modeli test setinde olcer; tablo ve grafikleri outputs/ altina yazar."""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score)

OUT = Path("outputs")
model = joblib.load("models/genre_model.joblib")
vec, clf = model.named_steps["vec"], model.named_steps["clf"]
test = pd.read_pickle("data/test.pkl")
labels = list(clf.classes_)

X = vec.transform(test.text)
pred = clf.predict(X)
metrics = {"model": type(clf).__name__, "accuracy": accuracy_score(test.genre, pred),
           "macro_f1": f1_score(test.genre, pred, average="macro"),
           "tur_bazinda": classification_report(test.genre, pred, output_dict=True)}
(OUT / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(classification_report(test.genre, pred, digits=3))

# Karisiklik matrisi (satir toplamina gore yuzde)
cm = confusion_matrix(test.genre, pred, labels=labels)
pd.DataFrame(cm, index=labels, columns=labels).to_csv(OUT / "confusion_matrix.csv")
pct = cm / cm.sum(axis=1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(6.5, 5.5))
sns.heatmap(pct, annot=True, fmt=".1f", cmap="Blues", xticklabels=labels, yticklabels=labels,
            vmin=0, vmax=100, cbar_kws={"label": "Gerçek türün yüzdesi"}, ax=ax)
ax.set(xlabel="Tahmin edilen tür", ylabel="Gerçek tür", title="Karışıklık matrisi (test seti, %)")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=200)
print(pd.DataFrame(pct.round(1), index=labels, columns=labels))

# Ayirt edici kelimeler. Naive Bayes icin diger siniflarin ortalamasina gore log-olasilik farki.
weights = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_ - clf.feature_log_prob_.mean(axis=0)
names = vec.get_feature_names_out()
top = {g: [(names[i], round(float(weights[k, i]), 3)) for i in np.argsort(weights[k])[::-1][:20]]
       for k, g in enumerate(labels)}
(OUT / "top_words.json").write_text(json.dumps(top, indent=1, ensure_ascii=False), encoding="utf-8")
fig, axes = plt.subplots(2, 3, figsize=(10, 8))
axes.flat[-1].axis("off")
for ax, g in zip(axes.flat, labels):
    words, values = zip(*top[g][:12][::-1])
    ax.barh(words, values, color="#2a78d6")
    ax.set_title(g)
    ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Her tür için en ayırt edici kelimeler (model katsayısı)")
fig.tight_layout()
fig.savefig(OUT / "top_words.png", dpi=200)
for g in labels:
    print(g, "->", ", ".join(w for w, _ in top[g][:12]))

# Sinif dagilimi: ham ve temiz veri
stats = json.loads((OUT / "data_stats.json").read_text(encoding="utf-8"))
clean = {g: sum(stats["bolme"][s][g] for s in ("train", "val", "test")) for g in labels}
fig, ax = plt.subplots(figsize=(6.5, 4))
bars = ax.bar(labels, [clean[g] for g in labels], color="#2a78d6")
ax.bar_label(bars, labels=[f"{clean[g]:,}".replace(",", ".") for g in labels], padding=3)
ax.margins(y=0.12)
ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}".replace(",", "."))
ax.spines[["top", "right"]].set_visible(False)
ax.set(ylabel="Şarkı sayısı", title="Temizlik sonrası sınıf dağılımı")
fig.tight_layout()
fig.savefig(OUT / "class_distribution.png", dpi=200)

# Hata analizi: dogruluk soz uzunluguna gore + modelin en emin oldugu hatalar
test["pred"], test["dogru"] = pred, pred == test.genre
by_len = test.groupby(pd.cut(test.n, [0, 40, 80, 160, 320, 10_000]), observed=True).dogru.agg(["mean", "size"])
by_len.to_csv(OUT / "accuracy_by_length.csv")
print(by_len)
scores = clf.predict_proba(X) if hasattr(clf, "predict_proba") else clf.decision_function(X)
test["skor"] = scores.max(axis=1)
# Her gercek/tahmin cifti icin modelin en emin oldugu iki hata
errors = (test[~test.dogru].sort_values("skor", ascending=False).groupby(["genre", "pred"]).head(2)
          .sort_values(["genre", "pred"]))
errors.assign(Lyric=errors.Lyric.str[:100])[["genre", "pred", "skor", "Lyric"]].to_csv(
    OUT / "error_examples.csv", index=False, encoding="utf-8-sig")
for r in errors.itertuples():
    print(f"gercek={r.genre} tahmin={r.pred} skor={r.skor:.2f} {r.Lyric[:100]!r}")
