# ONE FOR ALL Voice: the contest notebook

**Team SIX7 · Gradium × TensorTonic Voice Challenge (20 Nov – 20 Dec 2026)**

This notebook is the voice core of [ONE FOR ALL](../../README.md), and it is the build the judges see. Everything runs
inside the TensorTonic contest notebook, and every sound it plays comes from a live Gradium call.

| File | What it is |
|---|---|
| `one_for_all_voice.ipynb` | The notebook: 13 code cells and 13 explanation cells |
| `one_for_all_voice.py` | The same notebook as a plain Python file (`# %%` cells), easy to read in a diff |

## Who it is for and what it does

People who listen to text they can't afford to mishear:

* **Pharmacies and clinics** reading prescriptions and appointments to patients ("5 mg PO BID × 7 days" →
  "five milligrams by mouth, twice a day, for seven days").
* **Billing and support lines** reading invoice numbers, amounts and account digits back to callers.
* **Restaurants, airlines and booking desks** whose callers change their minds mid-call. The agent keeps the change
  and what was said before, with the caller's own words as proof.
* **People who listen instead of read:** low-vision users, people on the move, learners who want a formula explained aloud.

1. **Say it right (Reader).** `speakable()` rewrites the spans that voices usually get wrong, and only those:
   money (`$40.70` → "forty dollars and seventy cents"), dates, times, phone numbers, one-time codes, account numbers,
   booking codes (`6XK9QZ` → "six X K nine Q Z"), drug directions (`PO BID` → "by mouth twice a day"), units, Greek
   letters, powers of ten, fractions and code. It returns a list of every rewrite, so you can see why each line sounds
   the way it does. Gradium then reads the text. For two passages the notebook also reads the raw text, so you can
   hear the difference.
2. **Talk back (voice agent).** The three callers in `conversations.jsonl` arrive as audio clips, which are made with
   Gradium TTS in a separate caller voice. For each line:
   * Gradium **speech-to-text** hears the clip. The agent works only from that transcript.
   * **E-BRAIN memory** stores each fact with the quote that proves it. "Actually make that five people" is a recorded
     *replace* (the old value stays in the history). A conflicting value without a correction becomes a *dispute*.
   * The answer is built from memory, made speakable, and spoken with Gradium **streaming TTS** in a voice designed for
     the assistant.
   * **Barge-in:** when the caller cuts in (`interrupt_after_ms`), the agent's audio is cut at that moment, and the word
     timestamps from the stream tell it what the caller heard. "Go on" resumes the unheard part, "too fast" slows the
     voice (`padding_bonus`), and "repeat the time" reads the fact back from memory with its quote.
3. **Try it yourself (section 12).** Set `MY_TEXT` to any text and `MY_CALL` to your own caller lines
   (`booking`, `support` or `tutor`), then run the cell. You get the rewrites, the audio, a speech-to-text check,
   the agent's spoken replies and what E-BRAIN remembered, with its proof. About 600 credits as written.
4. **Findings.** Every request is logged with its `X-Gradium-Session-Id`. Each spoken line is checked with a
   speech-to-text round trip, and lines that match poorly are printed as candidate findings, with both session IDs.

## Gradium features used

| Feature | Where |
|---|---|
| Catalog voices (`GET /voices/`) | Section 3: narrator, assistant and caller roles |
| Voice design (`/voice-generator/generate`, `/voices/from-embedding`) | Section 3: the assistant's own voice, saved and reused so it stays consistent |
| Pronunciation dictionary (`/pronunciations/`) | Section 5, and tested in section 9 with raw names |
| Text-to-speech over HTTP | Reader and caller clips |
| Streaming text-to-speech over WebSocket, with word timestamps | Agent replies, time to first audio, barge-in |
| Speed (`json_config.padding_bonus`) | Slower replies after "too fast" |
| Speech-to-text (`/speech/asr`) | Hearing callers, round-trip checks |
| Credits (`/usages/credits`) | Section 11: credits used, by Gradium's own count |

## How to run it on TensorTonic

1. Paste your Gradium key in the **Gradium** tab of the notebook. It is read as `GRADIUM_API_KEY` and never printed.
2. Copy the cells of `one_for_all_voice.ipynb` into your contest notebook, in order. The data files
   `passages.jsonl` and `conversations.jsonl` are already in the working folder.
3. Press **Run all**. The first cell installs `requests`, `num2words` and `websocket-client`. Packages are not kept
   between sessions, so this cell runs each time.
4. To submit, press **Save Version → Save & Run All**, then **Submit project** on the contest page.

It also runs in Jupyter on your own computer: set `GRADIUM_API_KEY` and put the two `.jsonl` files next to the notebook.
Without them, it uses a short built-in sample.

## Settings (first code cell)

| Setting | Default | Meaning |
|---|---|---|
| `CREDIT_BUDGET` | `20_000` | Hard stop for one run. It counts TTS at 1 credit per character and STT at 3 credits per second, and skips any request that would go past the budget |
| `USE_CACHE` | `False` | `True` reuses audio saved in `ofa_runs/cache/` while you develop. **Keep it `False` for the judged run**: contest rule 6 requires live Gradium speech |
| `PLAY_AUDIO` | `True` | Show audio players under the cells |
| `USE_STREAMING` | `True` | Agent replies over the WebSocket. If streaming fails, the notebook uses HTTP |
| `DESIGN_VOICE` | `True` | Design the assistant's voice once and save it to `ofa_runs/designed_voice.json`. If voice design fails, a catalog voice is used |

A full run makes about 50 Gradium requests and uses about **5–8K credits**. The contest gives each participant 145K.

## Built to keep going

* `gradium()` retries network errors, 429s and 5xx errors with backoff. A wrong or expired key gives one clear message.
* Every optional feature (voice design, pronunciation dictionary, streaming) falls back to a simpler path and prints why.
  Those messages are useful findings too.
* A failed turn is skipped with its error, and the rest of the conversation continues.
* The full log is saved to `ofa_runs/run.json`, and each conversation's memory to `ofa_runs/memory-<id>.json`.
  Files in the working folder are kept between sessions.

## Writing findings

Section 10 prints candidate findings: the text sent, the TTS and STT session IDs, and what came back. **Listen before
you file one.** A low match can be the transcriber's fault rather than the voice's. Gradium speech-to-text also writes
numbers as digits, which the score allows for by running both texts through `speakable()` first. For each confirmed
finding, enter what you sent, the session ID, what you expected and what you heard in the **Findings** tab (1 to 5
findings). The pronunciation-dictionary test in section 9 is a good candidate, whatever the result.

## Limits

* The agent's understanding is rule-based, like E-BRAIN's `mvp-1` engine. It covers the three sample scenarios
  (booking, invoice support, attention tutor) and lines like them (section 12), not open conversation. That keeps answers exact and makes no paid model calls.
* The respellings for names in `NAMES` are our best guesses. Check them by ear.
* The notebook has no live microphone, so callers are audio files, as the contest describes.

## Team

**Daksh Garg** ([@thedgarg31](https://github.com/thedgarg31)) and **Jai Vardhan** ([@jvsing](https://github.com/jvsing))
built ONE FOR ALL together. **Aryan Balhara** made smaller contributions.
