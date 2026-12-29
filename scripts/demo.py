"""Record the actual web app in a clean browser context against a local, read-only corpus."""

import argparse
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
import imageio_ffmpeg
import uvicorn
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "docs" / "media"
QUESTION = "Что такое ХвостРадар в Авито?"
TAXI = "Сколько минут ждать машину после заказа такси?"
FPS = 20

# Chromium screenshots omit the system pointer. Follow the actual mouse events.
POINTER = """
addEventListener('DOMContentLoaded', () => {
  const pointer = document.createElement('div');
  pointer.id = 'recording-pointer';
  pointer.style.cssText = 'pointer-events:none;position:fixed;z-index:9999;inset:0 auto auto 0;transform:translate(-80px,-80px);filter:drop-shadow(0 1px 3px #000)';
  pointer.innerHTML = '<svg width="23" height="27" viewBox="0 0 23 27"><path stroke="#000" stroke-width="1.5" stroke-linejoin="round" fill="white" d="M1 1L4 22L9 16L13 25L17 23L13 14L21 14Z"/></svg>';
  document.body.append(pointer);
  addEventListener('mousemove', e => pointer.style.transform = 'translate('+e.clientX+'px,'+e.clientY+'px)');
  addEventListener('mousedown', () => pointer.firstChild.firstChild.setAttribute('fill','#00ff41'));
  addEventListener('mouseup', () => pointer.firstChild.firstChild.setAttribute('fill','white'));
});
"""


@contextmanager
def local_app(qwen, *, docs=False):
    sys.path.insert(0, str(ROOT))
    from techrag import __version__
    from techrag.web.api import create_app

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(create_app(enable_llm=qwen), access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 100
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("TechRAG startup failed")
                time.sleep(0.1)
            with httpx.Client(base_url=url, trust_env=False, timeout=180) as client:
                info = client.get("/health").raise_for_status().json()
                print(
                    {k: info[k] for k in ("version", "articles", "sections", "generation", "docs_bge")},
                    flush=True,
                )
                assert info["version"] == __version__ and info["articles"] >= 10000
                assert info["generation"] == qwen and info["bge_rerank"] and info["russian"]
                # Load the models using a different question before recording.
                warm = (
                    client.get(
                        "/ask",
                        params={
                            "q": "Как разбить строку на части?"
                            if docs
                            else "Какая кодировка используется в TextDecoder по умолчанию?",
                            "scope": "docs" if docs else "articles",
                            "mode": "bm25" if docs else "bge_rerank",
                            "deep_docs": docs,
                            "generate_answer": qwen,
                        },
                    )
                    .raise_for_status()
                    .json()
                )
                assert warm["generation_status"] != "error"
            yield url, info
        finally:
            server.should_exit = True
            thread.join(75)
            if thread.is_alive():
                raise RuntimeError("Server did not stop")


def record(page, stream, qwen):
    start = time.monotonic()
    frames = 0
    x, y = 1140, 620

    def capture(seconds):
        nonlocal frames
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            image = page.screenshot(type="jpeg", quality=96)
            while frames <= (time.monotonic() - start) * FPS:
                stream.write(image)
                frames += 1
            time.sleep(max(0, start + frames / FPS - time.monotonic()))

    def move(tx, ty, seconds=0.45):
        nonlocal x, y
        t0 = time.monotonic()
        while True:
            p = min(1, (time.monotonic() - t0) / seconds)
            f = p * p * (3 - 2 * p)
            page.mouse.move(x + (tx - x) * f, y + (ty - y) * f)
            capture(0.01)
            if p == 1:
                break
        x, y = tx, ty

    def point(selector, offset=0.5):
        box = page.locator(selector).first.bounding_box()
        assert box, selector
        tx = box["x"] + box["width"] * offset
        ty = box["y"] + box["height"] * 0.5
        assert 0 < ty < 720, (selector, box)
        move(tx, ty)

    def click(selector, offset=0.5):
        point(selector, offset)
        page.mouse.down()
        capture(0.1)
        page.mouse.up()
        capture(0.38)

    def scroll(selector, top=55):
        page.locator(selector).first.evaluate(
            "(e,top)=>window.scrollBy({top:e.getBoundingClientRect().top-top,behavior:'smooth'})", top
        )
        capture(0.95)

    def type_query(text):
        click("#question", 0.08)
        for letter in text:
            page.keyboard.insert_text(letter)
            capture(0.055)
        capture(0.65)

    def search():
        click("#send")
        deadline = time.monotonic() + 120
        while not page.is_enabled("#send"):
            if time.monotonic() > deadline:
                raise TimeoutError(page.inner_text("#status"))
            capture(0.1)
        assert page.is_visible("#output"), page.inner_text("#status")
        capture(0.45)

    def select_articles():
        if page.is_visible("#scopes"):
            click('[data-scope="articles"]')

    capture(1.7)
    select_articles()
    type_query(QUESTION)
    if qwen:
        click("#ai")
        capture(0.5)
    search()
    assert "ХвостРадар" in page.inner_text("#answer")
    if qwen:
        assert "Qwen3" in page.inner_text("#heading")
        quote = page.locator("#refs blockquote").first.text_content()
        assert quote in page.locator("#refs details p").first.text_content()
    assert page.locator("#refs article a").first.get_attribute("href").startswith("https://habr.com/")
    scroll("#output", 78)
    move(1145, 410)
    capture(4.4)
    click("#answer a")
    capture(0.75)
    assert page.is_visible("#refs details[open]")
    move(1152, 555)
    capture(3.2)
    scroll("header", 32)
    click(".brand")
    page.wait_for_selector("#send:enabled")
    capture(0.6)
    select_articles()
    type_query(TAXI)
    click("#expert")
    scroll("#search-area", 56)
    for field, value in [("mode", "bge_rerank"), ("view", "fragments"), ("compare", "bm25_ru")]:
        point("#" + field, 0.68)
        page.select_option("#" + field, value)
        capture(0.8)
    search()
    scroll("#output", 45)
    move(1175, 485)
    capture(3.5)
    columns = page.locator("#refs.compare > div")
    assert columns.count() == 2
    titles = columns.first.locator("article a").all_text_contents()
    print(titles, flush=True)
    assert len(titles) == 5 and "DeepETA" in titles[1]
    scroll("#refs.compare > div:first-child article:nth-of-type(2)", 185)
    point("#refs.compare > div:first-child article:nth-of-type(2) a", 0.38)
    capture(3.0)
    scroll("header", 32)
    click(".brand")
    page.wait_for_selector("#send:enabled")
    capture(1.55)
    print(f"Recorded {frames / FPS:.2f} seconds", flush=True)


def record_docs(page, stream, url):
    """Two ten-second walkthroughs. Cut model waiting time, keep real answers and citations."""
    for question, speed, target in [
        ("Как узнать длину списка в Python?", "fast", "#len"),
        (
            "Как удалить повторяющиеся строки из DataFrame в pandas?",
            "deep",
            "#pandas.DataFrame.drop_duplicates",
        ),
    ]:
        page.goto(url)
        page.wait_for_selector("#send:enabled")
        page.click('[data-scope="docs"]')
        page.select_option("#speed", speed)
        page.check("#ai")
        assert page.is_checked("#expand")
        page.locator("#question").focus()
        page.mouse.move(1100, 620)
        frames = 0

        def capture_until(end):
            nonlocal frames
            image = page.screenshot(type="jpeg", quality=96)
            for _ in range(frames, end):
                stream.write(image)
            frames = end

        capture_until(FPS)
        for i, letter in enumerate(question, 1):
            page.keyboard.insert_text(letter)
            capture_until(FPS + round(2 * FPS * i / len(question)))
        page.hover("#send")
        capture_until(3 * FPS + FPS // 2)
        page.click("#send")
        capture_until(4 * FPS)
        page.wait_for_selector("#send:enabled", timeout=300000)
        assert "Qwen3" in page.inner_text("#heading"), page.inner_text("#status")
        print(question, page.inner_text("#answer"), flush=True)
        link = page.locator(f'#refs article a[href$="{target}"]').first
        assert link.count(), page.inner_text("#refs")[:300]
        source = link.locator("xpath=ancestor::article")
        assert source.locator("blockquote").count()
        page.locator("#output").evaluate(
            "e=>window.scrollBy({top:e.getBoundingClientRect().top-38,behavior:'instant'})"
        )
        page.mouse.move(1150, 620)
        capture_until(8 * FPS)
        link.hover()
        capture_until(10 * FPS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--qwen", action="store_true", help="Include local Qwen inference")
    mode.add_argument("--offline", action="store_true", help="Use quotes without loading Qwen")
    mode.add_argument("--docs", action="store_true", help="Record the README search in Python and pandas")
    args = parser.parse_args()
    MEDIA.mkdir(parents=True, exist_ok=True)
    with (
        tempfile.TemporaryDirectory(dir=ROOT) as folder,
        local_app(args.qwen or args.docs, docs=args.docs) as (url, info),
        sync_playwright() as pw,
    ):
        temp = Path(folder)
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1280, "height": 720}, device_scale_factor=1.5)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.add_init_script(POINTER)
        page.goto(url)
        page.wait_for_selector("#send:enabled")
        assert "v" + info["version"] in page.inner_text("#counts")
        page.screenshot(path=temp / "preview.png")
        if args.docs:
            assert info["docs_bge"] and info["api_vectors"] and "docs" in info["scopes"]
        video = "python-search.mp4" if args.docs else "Демо.mp4"
        print("Recording", flush=True)
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-f",
            "image2pipe",
            "-framerate",
            str(FPS),
            "-vcodec",
            "mjpeg",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "15",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-metadata",
            "title=TechRAG " + info["version"],
            str(temp / video),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder, encoder.stdin:
            if args.docs:
                record_docs(page, encoder.stdin, url)
            else:
                record(page, encoder.stdin, args.qwen)
        if encoder.returncode:
            raise RuntimeError("Video encoding failed")
        if args.docs:
            outputs = (video, "python-search.gif")
            subprocess.run(
                [
                    command[0],
                    "-v",
                    "error",
                    "-i",
                    str(temp / video),
                    "-filter_complex",
                    "fps=10,scale=1088:-2:flags=lanczos,split[a][b];"
                    "[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
                    "-loop",
                    "0",
                    str(temp / outputs[1]),
                ],
                check=True,
            )
        else:
            outputs = (video, "preview.png", "guide-search.png")
            page.set_viewport_size({"width": 1360, "height": 920})
            if page.is_visible("#scopes"):
                page.click('[data-scope="articles"]')
            page.check("#expert")
            page.select_option("#mode", "bge_rerank")
            page.select_option("#view", "fragments")
            page.fill("#question", TAXI)
            page.click("#send")
            page.wait_for_selector("#refs article", timeout=120000)
            assert "DeepETA" in page.locator("#refs article a").nth(1).inner_text()
            page.evaluate(
                "window.scrollTo({top:document.querySelector('#output').offsetTop-62,behavior:'instant'})"
            )
            page.locator("#recording-pointer").evaluate("e=>e.remove()")
            page.screenshot(path=temp / "guide-search.png", scale="css")
        page.set_viewport_size({"width": 375, "height": 812})
        assert page.evaluate("document.body.scrollWidth <= innerWidth")
        assert not errors, errors
        browser.close()
        for name in outputs:
            staged = MEDIA / f"capture.tmp.{name}"
            shutil.copyfile(temp / name, staged)
            staged.replace(MEDIA / name)


if __name__ == "__main__":
    main()
