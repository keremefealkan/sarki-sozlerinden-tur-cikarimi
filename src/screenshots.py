"""Demoyu baslatir, ornek sozleri dener ve ekran goruntulerini ekran_goruntuleri/ altina kaydeder.

Ek gereksinim: pip install playwright (bilgisayardaki Chrome kullanilir).
Ornek sozler bu proje icin yazilmistir; gercek sarkilardan alinmamistir.
"""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

OUT = Path("ekran_goruntuleri")
PORT = 7871
SAMPLES = {
    "country": "Daddy's old truck is parked by the river\nDirt road dust on my worn out boots\n"
               "Whiskey on the porch and a steel guitar\nThis little town still knows my roots",
    "rap": "Yo, I grab the mic, spit bars on the beat\nHomies on the block, we running the street\n"
           "Stack that cash, haters watch me flow\nRhymes so sick, got the whole hood know",
    "metal": "Blood and ashes cover the throne\nDemons rise from the burning grave\n"
             "Darkness devours flesh and bone\nEternal torment, no soul to save",
    "belirsiz": "I was waiting for you in the rain last night\nThinking about the things we said\n"
                "Every time you go I lose the light\nAnd your voice keeps playing in my head",
}


def wait_for_port(process, limit=120):
    end = time.time() + limit
    while time.time() < end:
        if process.poll() is not None:
            raise RuntimeError("Demo baslamadan kapandi.")
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", PORT)) == 0:
                return
        time.sleep(0.3)
    raise TimeoutError("Demo acilmadi.")


def open_page(browser, width=1200, height=800, **options):
    page = browser.new_page(viewport={"width": width, "height": height}, **options)
    page.goto(f"http://127.0.0.1:{PORT}")
    page.get_by_role("button", name="Türü tahmin et").wait_for()
    return page


def submit(page, lyrics, expected=".genre"):
    page.get_by_label("Şarkı sözü (İngilizce)").fill(lyrics)
    page.get_by_role("button", name="Türü tahmin et").click()
    page.locator(expected).wait_for()


def shoot(page, name):
    page.wait_for_timeout(400)
    page.screenshot(path=OUT / f"{name}.png", full_page=True)
    page.close()


OUT.mkdir(exist_ok=True)
env = {**os.environ, "GRADIO_SERVER_PORT": str(PORT), "GRADIO_ANALYTICS_ENABLED": "False"}
app = subprocess.Popen([sys.executable, "src/app.py"], env=env)
try:
    wait_for_port(app)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for i, (name, lyrics) in enumerate(SAMPLES.items(), 1):
            page = open_page(browser)
            submit(page, lyrics)
            print(name, "->", page.locator(".genre").inner_text(), "|",
                  page.locator(".bars").inner_text().replace("\n", " "))
            shoot(page, f"{i:02d}_demo_{name}")

        page = open_page(browser)
        submit(page, "12345 !!! ???", "text=Tanınan kelime bulunamadı")
        shoot(page, "05_demo_gecersiz_girdi")

        page = open_page(browser, color_scheme="dark")
        submit(page, SAMPLES["country"])
        shoot(page, "06_demo_koyu_tema")

        page = open_page(browser, width=390, height=844)
        submit(page, SAMPLES["belirsiz"])
        overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
        print("mobil yatay tasma (px):", overflow)
        shoot(page, "07_demo_mobil")

        page = open_page(browser)
        submit(page, SAMPLES["rap"])
        page.get_by_role("button", name="Temizle").click()
        page.get_by_text("Sonuç burada görünecek").wait_for()
        assert page.get_by_label("Şarkı sözü (İngilizce)").input_value() == ""
        print("Temizle dugmesi calisiyor")
        page.close()
        browser.close()
finally:
    app.terminate()
