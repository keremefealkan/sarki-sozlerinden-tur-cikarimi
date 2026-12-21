"""Ham veriyi inceler: sinif dagilimi, uzunluk, tekrarlar, train/test cakismasi, dil."""
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

tr = pd.read_csv("data/raw/cleaned_train_lyrics.csv", index_col=0)
te = pd.read_csv("data/raw/cleaned_test_lyrics.csv", index_col=0)
norm = {}
for name, d in (("train", tr), ("test", te)):
    print(f"\n=== {name} {d.shape}\nbos deger:\n{d.isna().sum()}")
    print(pd.DataFrame({"n": d.genre.value_counts(), "oran": d.genre.value_counts(normalize=True).round(3)}))
    d["key"] = (d.Lyric.fillna("").str.lower().str.replace(r"[^\w\s]", "", regex=True)
                .str.replace(r"\s+", " ", regex=True).str.strip())
    d["n_words"] = d.key.str.split().str.len()
    print(d.n_words.describe(percentiles=[.01, .05, .25, .5, .75, .95, .99]).round(1))
    print(d.groupby("genre").n_words.median())
    print("birebir tekrar:", d.Lyric.duplicated().sum(), "| normalize tekrar:", d.key.duplicated().sum())
    g = d.groupby("key").genre.nunique()
    print("birden fazla turde gecen soz:", (g > 1).sum())
print("\ntest sozlerinden train'de de olan:", te.key.isin(set(tr.key)).sum(), "/", len(te))
a = pd.concat([tr, te])
a["stop"] = [sum(w in ENGLISH_STOP_WORDS for w in k.split()) / max(len(k.split()), 1) for k in a.key]
print("\nIngilizce stopword orani dagilimi:\n", a.stop.describe(percentiles=[.01, .02, .05, .1, .5]).round(3))
low = a[a.stop < .2]
print("stopword orani < .2:", len(low))
for s in low.sample(min(12, len(low)), random_state=0).itertuples():
    print(f"  [{s.genre}] {s.stop:.2f} {s.Lyric[:110]!r}")
print("\nkisa (<20 kelime):", (a.n_words < 20).sum())
