"""General-purpose Windows desktop vision agent powered by Ollama and Faster-Whisper GPU."""

import base64
import ctypes
import io
import re
import json
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter
from urllib.parse import quote_plus

import keyboard
import mss
import numpy as np
import pyautogui
import pygetwindow as gw
import requests
import sounddevice as sd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from Backend.stt import SAMPLE_RATE, load_whisper_model, transcribe_mixed_speech

pyautogui.FAILSAFE = True
with mss.MSS() as _sct:
    _PRIMARY_MON = dict(_sct.monitors[1])
SCREEN_W = _PRIMARY_MON["width"]
SCREEN_H = _PRIMARY_MON["height"]
SCREEN_LEFT = _PRIMARY_MON["left"]
SCREEN_TOP = _PRIMARY_MON["top"]

SYSTEM_PROMPT = """You are a general-purpose Windows desktop vision agent.
Look at the current screenshot, window context, and the user's goal, then output ONLY a single valid JSON object.

Coordinates (x, y) are normalized from 0 to 1000, where (0, 0) is top-left and (1000, 1000) is bottom-right.

Available JSON actions:
1. Click the exact center of a UI element:
   {"action": "click", "target": "Search box", "x": 500, "y": 500, "reason": "short reason"}
2. Double-click the exact center of a UI element:
   {"action": "double_click", "target": "File icon", "x": 500, "y": 500, "reason": "short reason"}
3. Scroll down/up (negative = down, positive = up):
   {"action": "scroll", "amount": -500, "reason": "short reason"}
4. Type text into the focused input (set "enter": true to submit):
   {"action": "type", "text": "hello", "enter": true, "reason": "short reason"}
5. Press a keyboard shortcut:
   {"action": "hotkey", "keys": ["ctrl", "l"], "reason": "short reason"}
6. Bring a background or minimized window to the front (pick a matching name from Open windows):
   {"action": "focus_window", "title": "App Name", "reason": "short reason"}
7. Launch an app or run a Windows command if the target app is not open:
   {"action": "shell", "command": "start notepad", "reason": "short reason"}
8. Wait for an app/page to finish loading:
   {"action": "wait", "seconds": 3, "reason": "short reason"}
9. Task completed and verified on screen:
   {"action": "done", "verified": true, "message": "short summary of what is visible confirming completion"}
10. Open or focus a specific browser tab:
    {"action": "browser_tab", "title": "Exact YouTube video title", "reason": "short reason"}

Rules:
- If the target window is NOT visible on screen but appears in "Open windows", use "focus_window" first.
- If the target app is not in "Open windows" at all, use "shell" to launch it.
- To search or enter text in a field, click the input first, then on the next step use "type".
- Inspect the NEW screenshot after acting to verify the goal succeeded before returning "done".
- Return ONLY JSON, no markdown or extra text."""

def capture_screen_b64() -> str:
    """Capture primary monitor and encode as 1280x720 JPEG base64."""
    with mss.MSS() as sct:
        shot = sct.grab(sct.monitors[1])
        img = Image.frombytes("RGB", shot.size, shot.rgb)
        img.thumbnail((1280, 720))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("utf-8")

def _find_matching_window(title_query: str):
    """Find best matching window by exact substring, then app suffix, then token overlap."""
    query = title_query.strip().lower()
    if not query:
        return None

    windows = [w for w in gw.getAllWindows() if (w.title or "").strip()]
    for win in windows:
        if query in win.title.lower():
            return win

    parts = [p.strip().lower() for p in title_query.split(" - ") if p.strip()]
    for part in reversed(parts):
        for win in windows:
            if part in win.title.lower():
                return win

    tokens = [t for t in query.replace("-", " ").split() if len(t) > 2]
    if not tokens:
        return None

    best_win = None
    best_score = 0
    for win in windows:
        low = win.title.lower()
        score = sum(1 for tok in tokens if tok in low)
        if score > best_score:
            best_score = score
            best_win = win
    return best_win if best_score > 0 else None


def focus_window(title_query: str) -> bool:
    """Restore and focus the best matching open window."""
    win = _find_matching_window(title_query)
    if win is None:
        print(f"  -> No open window matching '{title_query}'")
        return False

    title = win.title.strip()
    try:
        hwnd = getattr(win, "_hWnd", None)
        if win.isMinimized:
            win.restore()
            if hwnd:
                ctypes.windll.user32.ShowWindow(hwnd, 9)
        pyautogui.press("alt")
        try:
            win.activate()
        except Exception:
            if hwnd:
                ctypes.windll.user32.SetForegroundWindow(hwnd)
        time.sleep(0.8)
        print(f"  -> Focused window: {title}")
        return True
    except Exception as exc:
        print(f"  -> Could not focus '{title}': {exc}")
        return False

def _normalize_browser_title(title: str) -> str:
    """Normalize a browser tab/window title for reliable matching."""
    title = (title or "").lower()
    title = re.sub(r"\s*[-–—]\s*(brave|google chrome|chromium|microsoft edge|opera)(\s*$)", "", title)
    title = re.sub(r"\b(youtube)\b", " ", title)
    title = re.sub(r"[^a-z0-9]+", " ", title)
    return " ".join(title.split())


def extract_browser_tab_query(text: str) -> str:
    """Extract the requested tab name from a natural-language goal."""
    query = re.sub(
        r"^(?:please\s+)?(?:open|go\s+to|find|show|play|search\s+for|switch\s+to)\s+",
        "",
        (text or "").strip(),
        flags=re.I,
    )
    query = re.sub(
        r"\b(?:a\s+|an\s+|the\s+)?(?:youtube\s+)?(?:tab|video|page|window)\b",
        "",
        query,
        flags=re.I,
    )
    query = re.sub(r"\b(?:in|on)\s+(?:brave|chrome|chromium|edge|youtube)\b.*$", "", query, flags=re.I)
    query = re.sub(r"^(?:in\s+|on\s+)?(?:brave|chrome|chromium|edge)\b", "", query, flags=re.I)
    query = re.sub(r"\b(?:youtube)\b", "", query, flags=re.I)
    query = " ".join(query.split()).strip(" ,.!?-")
    for prefix in ("for ", "of ", "about ", "named ", "titled ", "called ", "a ", "an ", "the "):
        if query.lower().startswith(prefix):
            query = query[len(prefix):].strip()
    return " ".join(query.split()).strip(" ,.!?-")


def _browser_windows() -> list:
    browser_markers = (" - brave", " - google chrome", " - chromium", " - microsoft edge", " - opera")
    windows = []
    for win in gw.getAllWindows():
        title = (win.title or "").strip()
        if title and title.lower().endswith(browser_markers):
            windows.append(win)
    return windows


def open_or_focus_browser_tab(
    title_query: str,
    guard: HumanTakeoverGuard | None = None,
) -> bool:
    """Focus an existing browser tab by cycling tabs, or open a YouTube search tab."""
    query = (title_query or "").strip()
    if not query:
        print("  -> No browser tab title/query provided")
        return False

    browser_windows = _browser_windows()
    if not browser_windows:
        print("  -> No supported browser window is open")
        return False

    browser = browser_windows[0]
    try:
        hwnd = getattr(browser, "_hWnd", None)
        if browser.isMinimized:
            browser.restore()
            if hwnd:
                ctypes.windll.user32.ShowWindow(hwnd, 9)
        if guard is not None:
            guard.begin_ai_action()
        pyautogui.press("alt")
        try:
            browser.activate()
        except Exception:
            if hwnd:
                ctypes.windll.user32.SetForegroundWindow(hwnd)

        normalized_query = _normalize_browser_title(query)
        query_tokens = set(normalized_query.split())
        seen_titles = set()
        best_match = None
        best_score = -1

        # Chromium exposes one tab name at a time through its OS window title.
        # Cycle through tabs and rank the title instead of matching the browser name.
        for _ in range(25):
            time.sleep(0.18)
            active = gw.getActiveWindow()
            active_title = (active.title or "").strip() if active else ""
            if active_title in seen_titles:
                break
            seen_titles.add(active_title)

            normalized_title = _normalize_browser_title(active_title)
            if normalized_title == normalized_query:
                best_match = active_title
                best_score = 100
                break
            if normalized_title and normalized_query:
                title_tokens = set(normalized_title.split())
                score = len(query_tokens & title_tokens)
                if normalized_query in normalized_title:
                    score += 20
                if score > best_score:
                    best_score = score
                    best_match = active_title
            pyautogui.hotkey("ctrl", "tab")

        if best_match is not None and best_score >= 1:
            if gw.getActiveWindow() is None or _normalize_browser_title(
                gw.getActiveWindow().title or ""
            ) != _normalize_browser_title(best_match):
                # Return to the best tab by cycling again.
                for _ in range(25):
                    time.sleep(0.18)
                    active = gw.getActiveWindow()
                    active_title = (active.title or "").strip() if active else ""
                    if _normalize_browser_title(active_title) == _normalize_browser_title(best_match):
                        break
                    pyautogui.hotkey("ctrl", "tab")
            print(f"  -> Focused browser tab: {best_match}")
            return True

        # No tab matched: open a dedicated YouTube search tab for the requested title.
        pyautogui.hotkey("ctrl", "t")
        time.sleep(0.35)
        pyautogui.hotkey("ctrl", "l")
        time.sleep(0.15)
        url = f"https://www.youtube.com/results?search_query={quote_plus(query)}"
        pyautogui.write(url, interval=0.005)
        pyautogui.press("enter")
        time.sleep(0.8)
        print(f"  -> Opened YouTube search tab for: {query}")
        return True
    except Exception as exc:
        print(f"  -> Could not resolve browser tab '{query}': {exc}")
        return False
    finally:
        if guard is not None:
            guard.end_ai_action()

def auto_focus_target_window(goal: str, guard: HumanTakeoverGuard | None = None) -> bool:
    """Bring the most relevant open window for the user's goal to the front before capturing."""
    browser_goal = re.search(
        r"\b(brave|chrome|chromium|edge|youtube|browser|tab)\b",
        goal or "",
        flags=re.I,
    )
    if browser_goal:
        tab_query = extract_browser_tab_query(goal)
        if tab_query:
            print(f"[Window] Resolving browser tab: '{tab_query}'")
            return open_or_focus_browser_tab(tab_query, guard=guard)
    stop_words = {
        "in", "on", "the", "a", "an", "and", "or", "for", "to", "of",
        "open", "play", "search", "find", "click", "video", "browser",
        "window", "tab", "one", "some", "me", "my", "please", "app",
    }
    goal_tokens = [
        t.strip(".,!?\"'").lower()
        for t in goal.split()
        if len(t.strip(".,!?\"'")) > 2 and t.strip(".,!?\"'").lower() not in stop_words
    ]
    if not goal_tokens:
        return False

    windows = [w for w in gw.getAllWindows() if (w.title or "").strip()]
    best_win = None
    best_score = 0
    for win in windows:
        low = win.title.lower()
        score = sum(1 for tok in goal_tokens if tok in low)
        if score > best_score:
            best_score = score
            best_win = win

    if best_win is None or best_score == 0:
        return False

    print(f"[Window] Bringing '{best_win.title.strip()}' to front before screenshot...")
    if guard is not None:
        guard.begin_ai_action()
    try:
        return focus_window(best_win.title.strip())
    finally:
        if guard is not None:
            guard.end_ai_action()
