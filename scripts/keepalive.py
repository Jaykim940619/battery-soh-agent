"""데모 앱을 실제 브라우저로 방문한다. 절전 화면이면 깨우는 버튼을 누르고 앱이 뜰 때까지 기다린다.

Streamlit Community Cloud는 12시간 동안 방문이 없는 앱을 재운다. 질문을 보내지 않으므로 LLM 비용은 들지 않는다.
"""
import os
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

URL = os.environ["APP_URL"]
APP_TEXT = os.environ.get("APP_TEXT", "배터리 진단 Agent")
WAKE_TEXT = "get this app back up"
TIMEOUT = int(os.environ.get("WAKE_TIMEOUT", 240))


def find_text(page, text):
    for frame in page.frames:
        try:
            if frame.get_by_text(text).count() > 0:
                return frame
        except Exception:
            continue
    return None


def launch(p):
    """러너에 설치된 Chrome을 쓴다. 없으면 Chromium을 내려받아 쓴다. 시스템 패키지 설치는 하지 않는다."""
    try:
        return p.chromium.launch(channel="chrome")
    except Exception as e:
        print("설치된 Chrome을 쓰지 못함:", type(e).__name__)
        subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=True)
        return p.chromium.launch()


def main():
    with sync_playwright() as p:
        browser = launch(p)
        page = browser.new_page()
        page.goto(URL, wait_until="domcontentloaded", timeout=60000)
        woke, deadline = False, time.time() + TIMEOUT
        while time.time() < deadline:
            if find_text(page, APP_TEXT):
                print("앱이 열려 있음" + (" (절전에서 깨움)" if woke else ""))
                page.wait_for_timeout(5000)
                browser.close()
                return 0
            frame = find_text(page, WAKE_TEXT)
            if frame and not woke:
                frame.get_by_text(WAKE_TEXT).first.click()
                woke = True
                print("절전 화면 확인, 깨우는 버튼을 누름")
            page.wait_for_timeout(5000)
        print("제한 시간 안에 앱이 뜨지 않음")
        browser.close()
        return 1


if __name__ == "__main__":
    sys.exit(main())