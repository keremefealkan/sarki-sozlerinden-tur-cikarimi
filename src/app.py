"""Gradio demosu: soz gir, tur tahminini gor. Calistirma: python src/app.py"""
from html import escape
from pathlib import Path

import gradio as gr
import joblib
import numpy as np

from preprocess import preprocess

ROOT = Path(__file__).resolve().parent.parent
pipeline = joblib.load(ROOT / "models" / "genre_model.joblib")
vec, clf = pipeline.named_steps["vec"], pipeline.named_steps["clf"]
words = vec.get_feature_names_out()

SHORT_TEXT = 40  # test setinde basarinin en dusuk oldugu uzunluk grubu
NAMES = {"country": "Country", "metal": "Metal", "pop": "Pop", "rap": "Rap", "rock": "Rock"}


def message(title, body):
    return f'<div class="result empty" role="status"><h2>{title}</h2><p>{body}</p></div>'


EMPTY = message("Sonuç burada görünecek", "Sözü yapıştırıp <b>Türü tahmin et</b> düğmesine basın.")


def percent(p):
    """Yuvarlama yuzunden %100 veya %0 gostermek yanlis bir kesinlik izlenimi verir."""
    return "&gt;%99" if p > 0.99 else "&lt;%1" if p < 0.01 else f"%{p * 100:.0f}"


def scores(x):
    """Sinif olasiliklari. LinearSVC olasilik vermez; karar skorlarina softmax uygulanir."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(x)[0]
    s = clf.decision_function(x)[0]
    e = np.exp(s - s.max())
    return e / e.sum()


def key_words(x, k, limit=8):
    """k turunu diger turlerin ortalamasina gore en cok destekleyen kelimeler."""
    weights = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_
    gain = x.data * (weights[k, x.indices] - weights[:, x.indices].mean(axis=0))
    return [words[x.indices[i]] for i in np.argsort(gain)[::-1][:limit] if gain[i] > 0]


def predict(lyrics):
    if not (lyrics or "").strip():
        return message("Henüz söz girilmedi", "Önce soldaki kutuya İngilizce bir şarkı sözü yapıştırın.")
    text = preprocess(lyrics)
    x = vec.transform([text]).tocsr()
    if not x.nnz:
        return message("Tanınan kelime bulunamadı", "Model yalnızca İngilizce sözlerle eğitildi. "
                       "İngilizce bir şarkı sözü deneyin.")
    probs = scores(x)
    order = np.argsort(probs)[::-1]
    first, second = (NAMES[clf.classes_[i]] for i in order[:2])

    notes = []
    if probs[order[0]] < 0.5:
        notes.append(f"Model kararsız: en yakın ikinci tür {second}.")
    if len(text.split()) <= SHORT_TEXT:
        notes.append("Söz kısa. Sözün tamamı girildiğinde tahmin daha güvenilir olur.")
    rows = "".join(
        f'<li class="{"top" if i == order[0] else ""}"><span class="name">{NAMES[clf.classes_[i]]}</span>'
        f'<span class="track"><span class="fill" style="width:{probs[i] * 100:.1f}%"></span></span>'
        f'<span class="pct">{percent(probs[i])}</span></li>' for i in order)
    chips = "".join(f"<li>{escape(w)}</li>" for w in key_words(x, order[0]))
    return (f'<div class="result" role="status"><p class="caption">Tahmin edilen tür</p>'
            f'<h2 class="genre">{first}</h2>'
            + "".join(f'<p class="note">{n}</p>' for n in notes)
            + f'<ul class="bars">{rows}</ul>'
            + (f'<h3>Tahmini en çok destekleyen kelimeler</h3><ul class="chips">{chips}</ul>'
               '<p class="caption">Kelimeler kök biçimleriyle gösterilir.</p>' if chips else "")
            + "</div>")


FONT = [gr.themes.Font(name) for name in ("Segoe UI", "system-ui", "sans-serif")]
THEME = gr.themes.Base(primary_hue="teal", neutral_hue="slate", font=FONT, radius_size="lg").set(
    body_background_fill="*neutral_100", body_background_fill_dark="*neutral_950",
    button_primary_background_fill="*primary_700", button_primary_background_fill_hover="*primary_800",
    button_primary_background_fill_dark="*primary_700", button_primary_background_fill_hover_dark="*primary_600",
    body_text_color_subdued="*neutral_600", body_text_color_subdued_dark="*neutral_400",
    input_placeholder_color="*neutral_500", input_background_fill="white", input_background_fill_dark="*neutral_900",
    input_border_color="*neutral_300", input_border_width="1px",
    button_primary_text_color="white", button_primary_text_color_dark="white",
)

with gr.Blocks(title="Şarkı Sözlerinden Tür Çıkarımı") as demo:
    gr.HTML('<header class="head"><h1>Şarkı Sözlerinden Tür Çıkarımı</h1>'
            "<p>İngilizce bir şarkı sözünün türünü, içindeki kelimelerin dağılımından tahmin eder.</p></header>", padding=False)
    with gr.Row(equal_height=True):
        with gr.Column(scale=6, min_width=320, elem_classes="card"):
            lyrics_box = gr.Textbox(lines=16, max_lines=16, label="Şarkı sözü (İngilizce)", elem_classes="lyrics",
                                    placeholder="Sözün tamamını buraya yapıştırın",
                                    html_attributes=gr.InputHTMLAttributes(spellcheck=False))
            with gr.Row(elem_classes="actions"):
                submit = gr.Button("Türü tahmin et", variant="primary", scale=3)
                clear = gr.Button("Temizle", scale=1, min_width=100)
        with gr.Column(scale=5, min_width=320, elem_classes="card"):
            result = gr.HTML(EMPTY, padding=False)

    submit.click(predict, lyrics_box, result, show_progress="hidden")
    clear.click(lambda: ("", EMPTY), None, [lyrics_box, result], show_progress="hidden")

if __name__ == "__main__":
    demo.launch(inbrowser=True, theme=THEME, css_paths=Path(__file__).with_name("style.css"), footer_links=[])
