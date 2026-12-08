"""Push-to-talk dictation: hold Ctrl+Option, speak, release → text pastes at the cursor.

Transcribes with ElevenLabs' hosted Scribe v3, given the terms in `keyterms.txt`
(names and identifiers to recognise; edit it any time, the next dictation reads
it). The key comes from ELEVENLABS_API_KEY in the environment, else from `.env`
next to this file. No local model, so the
daemon is light: mic stream, hotkey listener, menu bar icon. The icon shows
liveness: … starting, 🎤 ready, 🔴 recording, ⏳ transcribing, ⚠️ mic unavailable
(auto-retrying). The mic stream is held open for the daemon's lifetime (macOS
shows its mic-in-use indicator the whole time); audio is discarded in software
unless the hotkey is held — the menu bar 🔴 is the recording signal.

A failed transcription keeps its audio in `failed/` and posts a notification;
`uv run dictate.py --file failed/<name>` retries it.

macOS permissions (one-time, for the terminal app you launch this from):
  - System Settings → Privacy & Security → Microphone        (recording)
  - System Settings → Privacy & Security → Input Monitoring  (global hotkey listener)
  - System Settings → Privacy & Security → Accessibility     (synthesized Cmd+V)

Usage:
    uv sync
    uv run dictate.py
    uv run dictate.py --device 2      # specific mic; see `uv run python -m sounddevice`
    uv run dictate.py --file a.wav    # transcribe one file, print + copy to clipboard
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import numpy as np
import Quartz  # ships with pynput's macOS backend (pyobjc-framework-Quartz)
import rumps
import sounddevice as sd
import soundfile as sf
from pynput import keyboard

MODEL = "scribe_v3"
STT_URL = "https://api.elevenlabs.io/v1/speech-to-text"
SR = 16000
MIN_DURATION_S = 0.3
MAX_DURATION_S = 30 * 60.0  # hard backstop against runaway recordings
RELEASE_POLL_S = 2.0  # while recording, verify the hotkey is still physically held
PASTE_DELAY_S = 0.08  # let user's Ctrl+Option lift before synthesizing Cmd+V
# Upload size, not an API cap (Scribe takes files up to 5 GB): 16 kHz PCM_16 WAV
# is ~1.9 MB/min, so recordings up to ~13 min go up as WAV and longer ones as MP3
# (~0.23 MB/min, 30 min ≈ 7 MB).
MAX_WAV_BYTES = 24_000_000
HERE = Path(__file__).resolve().parent
FAILED_DIR = HERE / "failed"
KEYTERMS_FILE = HERE / "keyterms.txt"
KEY_NAME = "ELEVENLABS_API_KEY"

# Scribe v3 settings. `no_verbatim` is what makes it usable for dictation: without
# it Scribe writes fillers, false starts and drawn-out letters («а-а-а», «иии»),
# and a hesitant reading scored 19.8% word errors against 3.8% with it. English
# is named as a secondary language because the API documents that for mixed
# speech. Measured on 2026-12-01 the difference is within the spread between
# runs: with keyterms.txt 2.8, 3.9 and 3.7% against 2.8, 4.2 and 5.6% for Russian
# alone, and without keyterms the other way round (6.6, 5.3, 7.5 against 5.7,
# 5.1, 6.5). Asked for Russian alone, Scribe also keeps English terms in Latin
# and transcribes an utterance spoken wholly in English.
FORM = {
    "model_id": MODEL,
    "language_code": "ru",
    "secondary_language_codes": ["en"],  # a list goes up as the field repeated
    "no_verbatim": "true",
    "tag_audio_events": "false",
    "diarize": "false",
}
RETRY_DELAYS_S = (0.5, 2.0)  # after a connection error, a 429 or a 5xx

_api_key: str | None = None  # set in main() once the key is known


def load_api_key() -> str | None:
    """ELEVENLABS_API_KEY from the environment, else from `.env` next to this file."""
    key = os.environ.get(KEY_NAME, "").strip()
    if key:
        return key
    try:
        lines = (HERE / ".env").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        name, sep, value = line.strip().removeprefix("export ").partition("=")
        if sep and name.strip() == KEY_NAME:
            return value.strip().strip("'\"") or None
    return None


def load_keyterms() -> list[str]:
    """The terms in keyterms.txt, one a line, `#` lines being comments. Read on
    every request, so an edit applies to the next dictation. A line the API
    would reject is skipped with a warning (its limits: 50 characters, 5 words,
    none of <>{}[]\\, 1000 terms): one bad line must not fail every dictation."""
    try:
        lines = KEYTERMS_FILE.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    except UnicodeDecodeError as e:  # saved in another encoding: dictate without terms
        print(f"  (keyterms.txt is not UTF-8, no terms sent: {e})", file=sys.stderr, flush=True)
        return []
    terms: list[str] = []
    for line in lines:
        term = line.strip()
        if not term or term.startswith("#") or term in terms:
            continue
        if len(term) > 50 or len(term.split()) > 5 or set(term) & set("<>{}[]\\"):
            print(f"  (keyterms.txt: skipped {term!r} — over 50 characters or 5 words, "
                  "or has one of <>{}[]\\)", file=sys.stderr, flush=True)
            continue
        terms.append(term)
    return terms[:1000]


def notify(message: str) -> None:
    """macOS notification: the daemon's Terminal window is usually out of sight.
    The message goes in as argv, so quotes in it can't break the AppleScript."""
    try:
        subprocess.run(
            ["osascript", "-e", "on run argv", "-e",
             'display notification (item 1 of argv) with title "stt"',
             "-e", "end run", message],
            timeout=5,
        )
    except Exception:
        pass


def pick_macbook_mic() -> int | None:
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0 and "macbook" in d["name"].lower():
            return i
    return None


def held_modifiers() -> tuple[bool, bool]:
    """(ctrl, opt) from the OS's live modifier state — ground truth even when
    pynput's release events get lost (the reason the old 60s hard cap existed).
    CombinedSessionState (not HIDSystemState): it includes synthesized events
    (key remappers), which physical-HID state would miss, falsely cutting off
    recordings for remapped hotkeys."""
    flags = Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateCombinedSessionState)
    return (bool(flags & Quartz.kCGEventFlagMaskControl),
            bool(flags & Quartz.kCGEventFlagMaskAlternate))


_REPETITION_RE = re.compile(r"(.{2,8}?)\1{6,}", re.DOTALL)


def looks_collapsed(text: str) -> bool:
    """Detect repetition collapse: a short n-gram repeating many times."""
    return bool(_REPETITION_RE.search(text))


# Serializes requests so overlapping dictations (one recorded while the previous
# is still in flight) paste in the order they were spoken.
_TRANSCRIBE_LOCK = threading.Lock()


def transcribe(audio_path: Path, duration_s: float, *, timeout: float | None = None,
               retry_delays: tuple[float, ...] = RETRY_DELAYS_S) -> tuple[str, list[str]]:
    """(text, detected languages). Connection errors, 429 and 5xx are retried
    after each of `retry_delays`; any other refusal raises httpx.HTTPStatusError
    with the API's reason in it. The default timeout scales with the recording
    so long uploads finish."""
    form = dict(FORM)
    keyterms = load_keyterms()
    if keyterms:
        form["keyterms"] = keyterms
    if timeout is None:
        timeout = 30 + duration_s
    with _TRANSCRIBE_LOCK:
        for delay in (*retry_delays, None):
            try:
                with audio_path.open("rb") as f:
                    r = httpx.post(STT_URL, headers={"xi-api-key": _api_key}, data=form,
                                   files={"file": (audio_path.name, f)}, timeout=timeout)
            except httpx.TransportError:
                if delay is None:
                    raise
            else:
                if r.status_code == 200:
                    body = r.json()
                    lang = body.get("language_code")
                    return (body.get("text") or "").strip(), [lang] if lang else []
                if delay is None or (r.status_code != 429 and r.status_code < 500):
                    raise httpx.HTTPStatusError(f"{r.status_code}: {r.text[:300]}",
                                                request=r.request, response=r)
            time.sleep(delay)
    raise AssertionError("unreachable")


def write_upload(audio: np.ndarray) -> Path:
    """Temp file for the API: WAV while it fits under the upload cap, else MP3."""
    fmt = "wav" if len(audio) * 2 + 44 <= MAX_WAV_BYTES else "mp3"
    with tempfile.NamedTemporaryFile(suffix=f".{fmt}", delete=False) as f:
        path = Path(f.name)
    sf.write(str(path), audio, SR, format=fmt.upper())
    return path


def keep_failed(path: Path) -> Path:
    """Move a failed upload into failed/ so the dictation isn't lost."""
    try:
        FAILED_DIR.mkdir(exist_ok=True)
        # The temp file's random stem keeps two failures in one second apart.
        dest = FAILED_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-{path.stem}{path.suffix}"
        shutil.move(path, dest)
        return dest
    except OSError:
        return path


def paste(text: str) -> None:
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
    time.sleep(PASTE_DELAY_S)
    # Use hardware key code 9 (V on US layout) instead of `keystroke "v"`,
    # which depends on the active keyboard layout. Under Cyrillic layouts,
    # `keystroke "v"` misfires because there's no Latin V on the layout.
    subprocess.run(
        ["osascript", "-e",
         'tell application "System Events" to key code 9 using command down'],
        check=True,
    )


class Dictator:
    """Persistent-stream design: one sd.InputStream opened at startup and held
    for the daemon's lifetime; recording is gated in software via `collecting`
    (the audio callback discards frames otherwise). The previous per-dictation
    open/close kept the orange mic indicator truthful, but PortAudio deadlocks
    inside macOS's audio HAL when an open races the previous dictation's async
    close — observed twice in one day under memory pressure. With no open/close
    per dictation, that deadlock class is gone; the stream is never closed
    (process exit releases the mic).
    """

    def __init__(self, device: int | None) -> None:
        self.device = device
        self.state = "loading"  # loading | ready | recording | transcribing | error
        self.collecting = False
        self.ctrl_down = False
        self.opt_down = False
        self.chunks: list[np.ndarray] = []
        self.lock = threading.Lock()
        self.rec_started = 0.0
        self.timeout_timer: threading.Timer | None = None
        self.stream: sd.InputStream | None = None

    def _audio_cb(self, indata, frames, time_info, status) -> None:
        if status:
            print(f"  ({status})", file=sys.stderr, flush=True)
        if self.collecting:
            self.chunks.append(indata.copy())

    def open_stream(self) -> None:
        """Open the persistent input stream, retrying with backoff until it
        succeeds. Runs once at startup; the stream is never closed after."""
        delay = 1.0
        while True:
            try:
                stream = sd.InputStream(
                    samplerate=SR, channels=1, device=self.device, callback=self._audio_cb
                )
                stream.start()
            except Exception as e:
                self.state = "error"
                print(f"  ✗ mic open failed: {e!r} — retrying in {delay:.0f}s",
                      file=sys.stderr, flush=True)
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
                continue
            self.stream = stream
            self.state = "loading"  # API check still pending; main flow flips to ready
            return

    def _start(self) -> None:
        with self.lock:
            if self.collecting:
                return
            if self.stream is None:
                print("  (mic not ready yet — dictation ignored)", file=sys.stderr, flush=True)
                return
            self.chunks = []
            self.collecting = True
            self.state = "recording"
            self.rec_started = time.time()
            self.timeout_timer = threading.Timer(RELEASE_POLL_S, self._watchdog_fire)
            self.timeout_timer.daemon = True
            self.timeout_timer.start()
        print("● recording…", file=sys.stderr, flush=True)

    def _watchdog_fire(self) -> None:
        """Recording length is unbounded while the hotkey is physically held.
        This poll exists for the case the old 60s hard cap covered — pynput
        losing release events — but checks the OS's live modifier state, so it
        stops within RELEASE_POLL_S of a genuinely lost release instead of
        cutting off legitimate long dictations."""
        with self.lock:
            if not self.collecting:
                return
            try:
                ctrl, opt = held_modifiers()
            except Exception:
                ctrl = opt = True  # can't read HID state — trust pynput's events
            elapsed = time.time() - self.rec_started
            if ctrl and opt and elapsed < MAX_DURATION_S:
                self.timeout_timer = threading.Timer(RELEASE_POLL_S, self._watchdog_fire)
                self.timeout_timer.daemon = True
                self.timeout_timer.start()
                return
            # Resync pynput's stale flags so the next real press can start.
            self.ctrl_down, self.opt_down = ctrl, opt
        reason = (f"max duration {MAX_DURATION_S:.0f}s reached"
                  if elapsed >= MAX_DURATION_S else
                  "hotkey no longer held but release events never arrived")
        print(f"  ⏱ {reason}, forcing stop", file=sys.stderr, flush=True)
        self._stop_and_transcribe()

    def _stop_and_transcribe(self) -> None:
        with self.lock:
            if not self.collecting:
                return  # another caller (other modifier release / timer) already claimed
            self.collecting = False
            if self.timeout_timer is not None:
                self.timeout_timer.cancel()
                self.timeout_timer = None
            chunks = self.chunks
            self.chunks = []

        self.state = "transcribing"
        try:
            if not chunks:
                print("  (no audio)", file=sys.stderr, flush=True)
                return
            audio = np.concatenate(chunks, axis=0)
            duration = len(audio) / SR
            if duration < MIN_DURATION_S:
                print(f"  (too short: {duration:.2f}s)", file=sys.stderr, flush=True)
                return

            tmp = write_upload(audio)
            t0 = time.time()
            try:
                text, langs = transcribe(tmp, duration)
            except Exception as e:
                kept = keep_failed(tmp)
                print(f"  ✗ transcription failed: {e!r} — audio kept at {kept}",
                      file=sys.stderr, flush=True)
                notify(f"Transcription failed ({type(e).__name__}). "
                       f"Audio kept: {kept.name} — retry with dictate.py --file")
                return
            dt = time.time() - t0
            print(f"  {duration:.1f}s audio → {dt:.1f}s round trip "
                  f"[{','.join(langs) or '?'}]: {text!r}", file=sys.stderr, flush=True)
            if text and looks_collapsed(text):
                # Could be a model collapse OR the user genuinely repeating a
                # word — indistinguishable here. Don't splat suspect text into
                # the active field, but don't destroy it either.
                subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
                print("  ⚠ repetition detected — auto-paste suppressed; "
                      "text is in the clipboard (Cmd+V if it was real)",
                      file=sys.stderr, flush=True)
            elif text:
                paste(text)
            # Only now: an error above leaves the audio in $TMPDIR, not deleted.
            tmp.unlink(missing_ok=True)
        except Exception as e:
            import traceback
            print(f"  ✗ transcribe/paste error: {e!r}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
        finally:
            # A new recording may have started while we were decoding.
            self.state = "recording" if self.collecting else "ready"

    def _log_modifier(self, action: str, key) -> None:
        side = "L" if key in (keyboard.Key.ctrl, keyboard.Key.alt) else "R"
        name = "ctrl" if key in (keyboard.Key.ctrl, keyboard.Key.ctrl_r) else "opt"
        print(f"  {action} {name}({side}) → ctrl={self.ctrl_down} opt={self.opt_down}",
              file=sys.stderr, flush=True)

    def on_press(self, key) -> None:
        if key in (keyboard.Key.ctrl, keyboard.Key.ctrl_r):
            self.ctrl_down = True
        elif key in (keyboard.Key.alt, keyboard.Key.alt_r):
            self.opt_down = True
        else:
            return
        self._log_modifier("press  ", key)
        if self.ctrl_down and self.opt_down and not self.collecting:
            self._start()

    def on_release(self, key) -> None:
        was_collecting = self.collecting
        if key in (keyboard.Key.ctrl, keyboard.Key.ctrl_r):
            self.ctrl_down = False
        elif key in (keyboard.Key.alt, keyboard.Key.alt_r):
            self.opt_down = False
        else:
            return
        self._log_modifier("release", key)
        if was_collecting and not (self.ctrl_down and self.opt_down):
            threading.Thread(target=self._stop_and_transcribe, daemon=True).start()


def check_api() -> None:
    """Surface a bad key or a refused request at launch rather than at the first
    dictation: half a second of silence goes through the very call a dictation
    makes, keyterms included. Only a key the API calls invalid is fatal; any
    other refusal (a quota, a permission, a bad keyterm) is reported and the
    daemon stays up, and a network blip shouldn't keep it down either. One
    attempt of ten seconds: dictations wait behind this call, and at login the
    network may not be up yet."""
    tmp = write_upload(np.zeros(SR // 2, dtype=np.float32))
    try:
        transcribe(tmp, 0.5, timeout=10, retry_delays=())
    except httpx.HTTPStatusError as e:
        if "invalid_api_key" in e.response.text:
            print(f"✗ ElevenLabs rejected the API key: {e}", file=sys.stderr, flush=True)
            notify("ElevenLabs rejected the API key — dictation stopped.")
            os._exit(1)
        print(f"  ✗ ElevenLabs refused the test request: {e}", file=sys.stderr, flush=True)
        notify(f"ElevenLabs refused the test request ({e.response.status_code}) — "
               "see the stt terminal.")
    except Exception as e:
        print(f"  (startup API check inconclusive: {e!r})", file=sys.stderr, flush=True)
    finally:
        tmp.unlink(missing_ok=True)


def transcribe_file(path: Path) -> int:
    """--file: transcribe one recording (e.g. from failed/), print, copy to clipboard."""
    try:
        duration = sf.info(str(path)).duration
    except Exception:
        duration = 600.0  # a format libsndfile can't read: allow a generous timeout
    text, langs = transcribe(path, duration)
    print(f"[{','.join(langs) or '?'}] {text}")
    subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
    return 0


def main() -> int:
    global _api_key
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--device", type=int, help="Input device index")
    ap.add_argument("--file", type=Path,
                    help="Transcribe this audio file, print it, copy it to the clipboard, exit")
    args = ap.parse_args()

    _api_key = load_api_key()
    if not _api_key:
        print(f"✗ no {KEY_NAME} — export it or add {KEY_NAME}=… to {HERE / '.env'}",
              file=sys.stderr)
        notify(f"No {KEY_NAME} — dictation not started.")
        return 1
    if args.file:
        return transcribe_file(args.file)

    device = args.device
    if device is None:
        device = pick_macbook_mic()
    if device is not None:
        print(f"mic: [{device}] {sd.query_devices(device)['name']}", file=sys.stderr)
    else:
        print("mic: system default", file=sys.stderr)

    d = Dictator(device=device)
    listener = keyboard.Listener(on_press=d.on_press, on_release=d.on_release)
    listener.start()

    def bring_up() -> None:
        d.open_stream()  # blocks (with retry) until the persistent mic stream is held
        check_api()
        if d.state == "loading":
            d.state = "ready"
        n_terms = len(load_keyterms())
        print(f"ready ({MODEL}, {n_terms} keyterms) — hold Ctrl+Option to "
              "dictate. Quit via the 🎤 menu bar icon or Ctrl+C in this terminal.",
              file=sys.stderr, flush=True)
        if n_terms > 100:
            print("  (over 100 keyterms: every dictation is billed as at least 20 s of audio)",
                  file=sys.stderr, flush=True)

    threading.Thread(target=bring_up, daemon=True).start()

    # Menu bar status item: … starting, 🎤 ready, 🔴 recording, ⏳ transcribing.
    # NSApp's run loop owns the main thread from app.run() on; the poll timer
    # runs on that loop, so title updates stay on the main thread (AppKit rule).
    # Everything exits via os._exit — portaudio's close hangs on macOS and
    # Python cleanup would zombie the process.
    icons = {"loading": "…", "ready": "🎤", "recording": "🔴",
             "transcribing": "⏳", "error": "⚠️"}
    app = rumps.App("stt", title=icons["loading"], quit_button=None)
    app.menu = [rumps.MenuItem("Quit stt", callback=lambda _: os._exit(0))]
    signal.signal(signal.SIGINT, lambda *_: os._exit(0))

    def tick(_timer) -> None:
        title = icons[d.state]
        if app.title != title:
            app.title = title

    rumps.Timer(tick, 0.25).start()
    app.run()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
