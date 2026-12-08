# stt

Push-to-talk dictation for macOS: hold **Ctrl+Option**, speak, release, and the text is pasted at the cursor.

Speech goes to ElevenLabs [Scribe v3](https://elevenlabs.io/docs/overview/capabilities/speech-to-text) together with your own list of terms (projects, products, acronyms), so they come out spelled right. It is set up for Russian with English mixed in. One Python file, no local model.

## Setup

You need macOS, [uv](https://docs.astral.sh/uv/) and an [ElevenLabs API key](https://elevenlabs.io/app/settings/api-keys).

```sh
git clone https://github.com/poddubnyoleg/stt && cd stt
cp .env.example .env                    # paste your key into it
cp keyterms.example.txt keyterms.txt    # replace with your own terms
uv run dictate.py
```

Grant the terminal app you launch it from three permissions in System Settings → Privacy & Security, then start it again:

- **Microphone**, to record
- **Input Monitoring**, for the hotkey
- **Accessibility**, for the paste

## Use

The menu bar icon shows the state: … starting, 🎤 ready, 🔴 recording, ⏳ transcribing, ⚠️ microphone unavailable. Quit from its menu.

- The text is pasted through the clipboard, so it replaces what you had copied.
- The microphone stays open while the daemon runs, so macOS shows its indicator all the time. Audio is dropped unless the hotkey is held.
- If a transcription fails, the recording is kept in `failed/`, and `uv run dictate.py --file failed/<name>` retries it.
- It uses the MacBook's built-in microphone if there is one. `uv run python -m sounddevice` lists the devices and `--device N` picks one.
- To dictate in another language, change `language_code` in `FORM` at the top of `dictate.py`.

## Dictionary

`keyterms.txt` holds one term per line and is read on every dictation, so an edit applies to the next one. Put there the names a recognizer cannot guess. Keep it at 100 terms or under: past that, ElevenLabs bills every request as at least 20 s of audio.

On my three test recordings the dictionary cut word errors from 5–7% to 3–4%. The recordings use terms from it, so that is the gain on speech with listed terms. The API answers in about 2 s for a 10 s recording.

## Start at login

Add `scripts/stt-dictate.command` to System Settings → General → Login Items. It opens in Terminal, so the daemon gets Terminal's permissions; a bare LaunchAgent gets silence from the microphone.
