# Şarkı Sözlerinden Tür Çıkarımı

İngilizce şarkı sözünün türünü (country, metal, pop, rap, rock) kelime dağılımından tahmin eder.

## Kurulum

Python 3.12 veya üstü gerekir (paketlerin alt sınırı). Python 3.14 ve Windows 11 ile denendi.
Windows'ta komutları PowerShell'e yazın; yönetici olarak açmanız gerekmez. `git clone` öncesinde `cd $HOME\Desktop` ile masaüstüne geçin, yoksa `Permission denied` hatası alınabilir.

```
git clone https://github.com/keremefealkan/sarki-sozlerinden-tur-cikarimi
cd sarki-sozlerinden-tur-cikarimi
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Mac ve Linux'ta `.venv\Scripts\python` yerine `.venv/bin/python` yazın (bu sistemlerde denenmedi).

## Demo

Eğitilmiş model `models/genre_model.joblib` dosyasındadır; demo için veri setine gerek yoktur.

```
.venv\Scripts\python src/app.py
```

Sayfa tarayıcıda kendiliğinden açılır; açılmazsa terminalde yazan yerel adresi tarayıcıya yazın.
Demo çalışırken terminali kapatmayın; durdurmak için `Ctrl+C` tuşlarına basın. Sözü yapıştırıp **Türü tahmin et** düğmesine basın.
Sayfa tahmin edilen türü, beş türün olasılığını ve tahmini en çok destekleyen kelimeleri gösterir.
İlk açılışta NLTK sözlükleri indirildiği için internet gerekir.

![Demo arayüzü](ekran_goruntuleri/01_demo_country.png)

## Sonuçları yeniden üretme

Veri seti depoda yoktur. [English Music Lyrics 5 Genres (500k)](https://www.kaggle.com/datasets/d3stron/english-music-lyrics-5-genres-500k)
(Anurag Ghosh, Kaggle'da belirtilen lisans: MIT) sayfasından indirin ve iki CSV dosyasını `data/raw/` altına koyun.
Komutları proje klasöründe, bu sırayla çalıştırın:

| Komut | Görevi |
|---|---|
| `.venv\Scripts\python src/explore.py` | Ham veriyi inceler |
| `.venv\Scripts\python src/prepare_data.py` | Temizler, tekrarları siler, %80/%10/%10 böler |
| `.venv\Scripts\python src/train.py` | Modelleri eğitir, doğrulama setine göre en iyisini kaydeder |
| `.venv\Scripts\python src/evaluate.py` | Seçilen modeli test setinde ölçer, grafikleri üretir |

Tablolar ve grafikler `outputs/` klasörüne yazılır. Ön işleme `src/preprocess.py` içindedir;
eğitim ve demo aynı fonksiyonu kullanır. Demo ekran görüntüleri `ekran_goruntuleri/` klasöründedir.
