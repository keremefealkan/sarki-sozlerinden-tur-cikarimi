"""Metin on isleme. Egitim ve demo ayni fonksiyonu kullanir."""
import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

for _path, _pkg in (("corpora/stopwords", "stopwords"), ("corpora/wordnet", "wordnet")):
    try:
        nltk.data.find(_path)
    except LookupError:
        try:
            nltk.data.find(_path + ".zip")
        except LookupError:
            nltk.download(_pkg, quiet=True)

# Veri setinde kesme isaretleri silinmis ("dont", "im"). Girdi de liste de ayni bicime getirilir.
STOPWORDS = {w.replace("'", "") for w in set(stopwords.words("english")) | ENGLISH_STOP_WORDS}
STOPWORDS |= {"im", "ive", "id", "ill", "youre", "youve", "youll", "youd", "hes", "shes", "theyre",
              "weve", "theyve", "thats", "theres", "whats", "cant", "dont", "wont", "aint", "lets"}

# Soz sitelerinin ekledigi yazilar. Turlere esit dagilmadiklari icin (ornegin "You might also like"
# yalnizca country'de var) silinmezlerse model turu sozden degil kaynaktan ogrenir.
_SITE_TEXT = re.compile(r"\[[^\]]{0,200}\]"
                        r"|See [^\[\]]{1,60}? LiveGet tickets as low as ?\d*"
                        r"|You might also like"
                        r"|Scriptural References?", re.IGNORECASE)
SITE_LABELS = {"verse", "chorus", "prechorus", "postchorus", "prehook", "hook", "intro", "outro", "bridge",
               "refrain", "interlude", "instrumental", "solo", "repeat", "lyric", "commercial", "liveget",
               "incomprehensible"}
# Sansurlu yazim da kaynaga gore degisiyor; acik bicime cevrilir.
_UNCENSOR = {"fck": "fuck", "fcking": "fuck", "fckin": "fuck", "fking": "fuck", "fcked": "fuck",
             "sht": "shit", "btch": "bitch"}

_APOSTROPHE = re.compile(r"['’‘`´]")
_WORD = re.compile(r"[^\W\d_]+")
_lemmatizer = WordNetLemmatizer()


@lru_cache(maxsize=None)
def normalize_token(token):
    """Kelimenin kokunu dondurur; kelime atilacaksa None dondurur."""
    token = _UNCENSOR.get(token, token)
    if len(token) < 2 or token in STOPWORDS:
        return None
    lemma = _lemmatizer.lemmatize(_lemmatizer.lemmatize(token, "v"), "n")
    return None if len(lemma) < 2 or lemma in STOPWORDS or lemma in SITE_LABELS else lemma


@lru_cache(maxsize=None)
def is_english_word(token):
    return bool(wordnet.synsets(token))


def preprocess(text):
    """Site etiketlerini silme, kucuk harf, noktalama/rakam temizligi, stopword cikarma, lemmatization."""
    tokens = _WORD.findall(_APOSTROPHE.sub("", _SITE_TEXT.sub(" ", text)).lower())
    return " ".join(t for t in map(normalize_token, tokens) if t)
