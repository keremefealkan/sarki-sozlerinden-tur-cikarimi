"""Ham veriyi temizler, tekrarlari siler ve %80/%10/%10 stratified boler."""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from preprocess import is_english_word, preprocess

SEED = 42
MIN_TOKENS = 20
MIN_ENGLISH = 0.5
Path("outputs").mkdir(exist_ok=True)
stats = {}

df = pd.concat([pd.read_csv(f"data/raw/cleaned_{s}_lyrics.csv", usecols=["Lyric", "genre"])
                for s in ("train", "test")], ignore_index=True)
df["genre"] = df.genre.str.lower()
stats["ham"] = len(df)
df["text"] = [preprocess(t) for t in df.Lyric]

tokens = df.text.str.split()
df["n"] = tokens.str.len()
df["english"] = [sum(map(is_english_word, t)) / max(len(t), 1) for t in tokens]
del tokens


def drop(name, mask):
    global df
    stats[name] = int(mask.sum())
    stats[name + "_tur"] = {k: int(v) for k, v in df.genre[mask].value_counts().items()}
    print(f"{name}: {stats[name]} {stats[name + '_tur']}")
    for s in df[mask].sample(min(5, int(mask.sum())), random_state=1).itertuples():
        print(f"    [{s.genre}] {s.text[:90]!r}")
    df = df[~mask]


drop("kisa", df.n < MIN_TOKENS)
drop("asiri_uzun", df.n > df.n.quantile(.999))
drop("ingilizce_degil", df.english < MIN_ENGLISH)
# Ayni soz farkli turlerde gecerse dogru etiket bilinemez: tum kopyalar atilir.
drop("celiskili_etiket", df.groupby("text").genre.transform("nunique") > 1)
drop("tekrar", df.duplicated("text"))

df = df[["Lyric", "text", "genre", "n"]].reset_index(drop=True)
train, rest = train_test_split(df, test_size=.2, stratify=df.genre, random_state=SEED)
val, test = train_test_split(rest, test_size=.5, stratify=rest.genre, random_state=SEED)
sets = {"train": train, "val": val, "test": test}
assert not set(train.text) & set(rest.text) and not set(val.text) & set(test.text)
stats["temiz"] = len(df)
stats["bolme"] = {k: {"toplam": len(v), **{g: int(c) for g, c in v.genre.value_counts().items()}}
                  for k, v in sets.items()}
stats["medyan_kelime"] = df.groupby("genre").n.median().to_dict()
for k, v in sets.items():
    v.reset_index(drop=True).to_pickle(f"data/{k}.pkl")
Path("outputs/data_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps({k: stats[k] for k in ("ham", "temiz", "bolme", "medyan_kelime")}, indent=1))
