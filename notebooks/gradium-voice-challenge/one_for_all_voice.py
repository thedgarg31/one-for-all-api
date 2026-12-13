# %% [markdown]
# # ONE FOR ALL Voice — Team SIX7
#
# **Gradium × TensorTonic Voice Challenge (20 Nov – 20 Dec 2026)**
#
# **Who it's for.** Anyone who has to *hear* text that was written to be read:
#
# - **Pharmacies and clinics** that read prescriptions and appointment details to patients over the phone
#   or through an app. "5 mg PO BID × 7 days" must come out as "five milligrams by mouth, twice a day,
#   for seven days", never as letters and symbols.
# - **Billing and support lines** that read invoice numbers, amounts and account digits back to callers,
#   so the caller can check them and type them.
# - **Restaurants, airlines and booking desks** whose callers change their minds mid-call ("actually, make
#   that five"). The agent keeps the change *and* what was said before, with the caller's own words as proof.
# - **People who listen instead of read**: low-vision users, people on the move, and learners who want a
#   paper or a formula explained aloud.
#
# A misread dose, a misheard account number or a lost correction means a wrong dose, a wrong payment or a
# wrong booking. ONE FOR ALL is built to make those mistakes rare, and visible when they happen.
# Section 12 lets you try it on your own text and your own call.
#
# ONE FOR ALL is a voice-first assistant. This notebook is its voice core, built on Gradium:
#
# 1. **Say it right — Reader.** A *speakable-text* layer rewrites invoices, prescriptions, bookings,
#    papers and code into words a voice cannot get wrong, then Gradium reads it aloud.
#    Every rewrite is listed, so you can see why each line sounds the way it does.
# 2. **Talk back — voice agent.** Callers arrive as audio clips. Gradium speech-to-text hears them,
#    an **E-BRAIN** memory keeps every fact *with the quote that proves it* (and shows corrections
#    instead of silently overwriting them), and Gradium streaming text-to-speech answers.
#    When a caller barges in, the agent cuts its own audio and remembers only what the caller actually heard.
# 3. **Evidence for Gradium.** Every request is logged with its `X-Gradium-Session-Id`, and a
#    speech-to-text round trip flags lines that may have been spoken wrong, ready for the Findings tab.
#
# Gradium features used: catalog voices, **voice design**, **pronunciation dictionary**, **streaming TTS
# (WebSocket)** with word timestamps, speed control (`padding_bonus`), **speech-to-text**, credits API.
#
# **Before you run:** save your Gradium key in the **Gradium** tab (it is read as `GRADIUM_API_KEY`).
# Then use **Run all**. A full run costs roughly 5–8K credits; the `CREDIT_BUDGET` guard stops it earlier.
#
# Team SIX7 · Daksh Garg & Jai Vardhan, with contributions from Aryan Balhara.

# %%
# Packages are not kept between sessions, so this cell installs them every time.
!pip install -q requests num2words websocket-client

# %% [markdown]
# ## 1 · Settings and a careful Gradium client
#
# One function, `gradium()`, makes every HTTP call. It retries network errors, 429s and 5xx errors,
# refuses to go past the credit budget, and writes one ledger row (label, status, session ID) per request.

# %%
import base64
import difflib
import hashlib
import io
import json
import os
import re
import time
import wave
from dataclasses import dataclass, field

import requests
import IPython.display as ipd

API = "https://api.gradium.ai/api"
WS_TTS = "wss://api.gradium.ai/api/speech/tts"
WORKDIR = "ofa_runs"                 # files here are kept between sessions
os.makedirs(WORKDIR, exist_ok=True)

CREDIT_BUDGET = 20_000   # hard stop for one run (TTS = 1 credit/char, STT = 3 credits/second)
USE_CACHE = False        # True only while developing, to save credits. Keep False for Save & Run All:
                         # judged speech must come from live Gradium calls.
PLAY_AUDIO = True        # set False to run silently
USE_STREAMING = True     # agent replies over the streaming WebSocket (falls back to POST)
DESIGN_VOICE = True      # create the assistant's voice with Gradium voice design (falls back to catalog)


class GradiumError(RuntimeError):
    def __init__(self, message, status=None, session_id=None):
        super().__init__(message)
        self.status = status
        self.session_id = session_id


LEDGER = []                                   # one row per Gradium request
SPENT = {"tts_chars": 0, "stt_seconds": 0.0}  # what this run has used, by our own count


def estimated_spend():
    return int(SPENT["tts_chars"] + 3 * SPENT["stt_seconds"])


def check_budget(cost, what):
    if estimated_spend() + cost > CREDIT_BUDGET:
        raise GradiumError(f"Skipped {what}: it would pass CREDIT_BUDGET ({CREDIT_BUDGET:,}). "
                           f"Spent so far about {estimated_spend():,}. Raise the budget to continue.")


def _key():
    key = os.environ.get("GRADIUM_API_KEY", "").strip()
    if not key:
        raise GradiumError("GRADIUM_API_KEY is not set. Save your key in the Gradium tab of the notebook, "
                           "then run this cell again.")
    return key


def gradium(method, path, *, label, retries=2, headers=None, **kw):
    """Make one Gradium HTTP request. Retries transient failures and logs the session ID."""
    hdrs = {"x-api-key": _key(), **(headers or {})}
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            r = requests.request(method, API + path, headers=hdrs, timeout=120, **kw)
        except (requests.ConnectionError, requests.Timeout) as e:
            if attempt < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            LEDGER.append({"label": label, "path": path, "status": "network error", "session_id": None,
                           "ms": int((time.time() - t0) * 1000), "note": str(e)[:120]})
            raise GradiumError(f"{label}: network error after {retries + 1} tries ({e})") from None
        sid = r.headers.get("X-Gradium-Session-Id")
        row = {"label": label, "path": path, "status": r.status_code, "session_id": sid,
               "ms": int((time.time() - t0) * 1000), "note": ""}
        if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
            row["note"] = "retried"
            LEDGER.append(row)
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text[:200])
            except ValueError:
                detail = r.text[:200]
            row["note"] = str(detail)[:120]
            LEDGER.append(row)
            if r.status_code in (401, 403):
                raise GradiumError("Gradium refused the key (status %d). Check the key in the Gradium tab."
                                   % r.status_code, r.status_code, sid)
            raise GradiumError(f"{label}: HTTP {r.status_code}: {detail}", r.status_code, sid)
        LEDGER.append(row)
        return r


def wav_seconds(data):
    try:
        with wave.open(io.BytesIO(data)) as w:
            frames = w.getnframes()
            if 0 < frames < 2**31 - 1:
                return frames / w.getframerate()
            return (len(data) - 44) / (w.getframerate() * w.getsampwidth() * w.getnchannels())
    except Exception:
        return len(data) / (24_000 * 2)   # assume 24 kHz 16-bit mono


def pcm_to_wav(pcm, rate, channels=1, width=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def cut_wav(data, seconds):
    """Keep only the first `seconds` of a WAV clip (used when a caller barges in)."""
    with wave.open(io.BytesIO(data)) as w:
        rate, width, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
        pcm = w.readframes(w.getnframes())
    keep = int(seconds * rate) * width * ch
    return pcm_to_wav(pcm[:keep], rate, ch, width)


@dataclass
class Clip:
    audio: bytes
    text: str
    session_id: str = None
    seconds: float = 0.0
    words: list = field(default_factory=list)   # [(word, start_s, stop_s)] when streamed
    first_audio_ms: int = None                  # time to first audio chunk when streamed

    def play(self, title=None):
        if title:
            print(title)
        print(f"   session ID: {self.session_id}   ({self.seconds:.1f} s)")
        if PLAY_AUDIO and self.audio:
            ipd.display(ipd.Audio(self.audio))


print("Client ready. Budget:", f"{CREDIT_BUDGET:,}", "credits. Cache:", "on" if USE_CACHE else "off (live calls only)")

# %% [markdown]
# ## 2 · Speech in and out
#
# * `tts()` — Gradium text-to-speech over HTTP (`only_audio`, WAV).
# * `tts_stream()` — Gradium streaming text-to-speech over WebSocket. It measures time to first audio and
#   collects word timestamps, which is how the agent knows exactly which words a caller heard before cutting in.
# * `stt()` — Gradium speech-to-text on a WAV clip.

# %%
TTS_PATHS = ["/post/speech/tts", "/speech/tts"]   # the starter notebook's path first, then the documented one
STT_PATHS = ["/speech/asr", "/post/speech/asr"]


def _cache_path(kind, *parts):
    h = hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
    return os.path.join(WORKDIR, "cache", f"{kind}-{h}")


def tts(text, voice_uid, *, label, json_config=None):
    """Text-to-speech over HTTP. Returns a Clip."""
    cpath = _cache_path("tts", text, voice_uid, json_config)
    if USE_CACHE and os.path.exists(cpath + ".wav"):
        audio = open(cpath + ".wav", "rb").read()
        return Clip(audio, text, "cached (no live call)", wav_seconds(audio))
    check_budget(len(text), label)
    body = {"voice_id": voice_uid, "text": text, "output_format": "wav", "only_audio": True}
    if json_config:
        body["json_config"] = json.dumps(json_config)
    last = None
    for path in TTS_PATHS:
        try:
            r = gradium("post", path, label=label, json=body)
            break
        except GradiumError as e:
            last = e
            if e.status not in (404, 405):
                raise
    else:
        raise last
    SPENT["tts_chars"] += len(text)
    clip = Clip(r.content, text, r.headers.get("X-Gradium-Session-Id"), wav_seconds(r.content))
    if USE_CACHE:
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        open(cpath + ".wav", "wb").write(r.content)
    return clip


def tts_stream(text, voice_uid, *, label, json_config=None, pronunciation_id=None):
    """Streaming text-to-speech over WebSocket, with word timestamps. Falls back to tts()."""
    if not USE_STREAMING:
        return tts(text, voice_uid, label=label, json_config=json_config)
    try:
        import websocket   # websocket-client
    except ImportError:
        return tts(text, voice_uid, label=label, json_config=json_config)
    check_budget(len(text), label)
    setup = {"type": "setup", "voice_id": voice_uid, "model_name": "default", "output_format": "pcm"}
    if json_config:
        setup["json_config"] = json_config
    if pronunciation_id:
        setup["pronunciation_id"] = pronunciation_id
    t0 = time.time()
    row = {"label": label + " (stream)", "path": "ws:/speech/tts", "status": None, "session_id": None,
           "ms": 0, "note": ""}
    try:
        ws = websocket.create_connection(WS_TTS, header=[f"x-api-key: {_key()}"], timeout=60)
        try:
            hs = {k.lower(): v for k, v in (ws.getheaders() or {}).items()}
            ws.send(json.dumps(setup))
            ready = json.loads(ws.recv())
            if ready.get("type") == "error":
                raise GradiumError(f"{label}: stream setup refused: {ready.get('message')}")
            rate = int(ready.get("sample_rate") or 48_000)
            sid = hs.get("x-gradium-session-id") or ready.get("request_id")
            # Split only at whitespace (the server joins text messages with one space).
            for chunk in re.findall(r"\S+(?:\s+\S+){0,11}", text):
                ws.send(json.dumps({"type": "text", "text": chunk}))
            ws.send(json.dumps({"type": "end_of_stream"}))
            pcm, words, first_ms = bytearray(), [], None
            while True:
                msg = json.loads(ws.recv())
                kind = msg.get("type")
                if kind == "audio":
                    if first_ms is None:
                        first_ms = int((time.time() - t0) * 1000)
                    pcm += base64.b64decode(msg["audio"])
                elif kind == "text":
                    words.append((msg.get("text", ""), msg.get("start_s"), msg.get("stop_s")))
                elif kind == "error":
                    raise GradiumError(f"{label}: stream error {msg.get('code')}: {msg.get('message')}")
                elif kind == "end_of_stream":
                    break
        finally:
            ws.close()
    except GradiumError as e:
        row.update(status="error", note=str(e)[:120], ms=int((time.time() - t0) * 1000))
        LEDGER.append(row)
        print("   streaming failed, using HTTP instead:", e)
        return tts(text, voice_uid, label=label, json_config=json_config)
    except Exception as e:  # network or protocol problem: keep the demo going
        row.update(status="error", note=f"{type(e).__name__}: {e}"[:120], ms=int((time.time() - t0) * 1000))
        LEDGER.append(row)
        print("   streaming failed, using HTTP instead:", type(e).__name__, e)
        return tts(text, voice_uid, label=label, json_config=json_config)
    SPENT["tts_chars"] += len(text)
    audio = pcm_to_wav(bytes(pcm), rate)
    row.update(status=200, session_id=sid, ms=int((time.time() - t0) * 1000),
               note=f"first audio {first_ms} ms")
    LEDGER.append(row)
    return Clip(audio, text, sid, len(pcm) / (rate * 2), words, first_ms)


def stt(audio, *, label, language="en"):
    """Speech-to-text on a WAV clip. Returns (transcript, session_id)."""
    secs = wav_seconds(audio)
    check_budget(3 * secs, label)
    last = None
    for path in STT_PATHS:
        try:
            r = gradium("post", path, label=label, data=audio, headers={"Content-Type": "audio/wav"},
                        params={"json_config": json.dumps({"language": language})})
            break
        except GradiumError as e:
            last = e
            if e.status not in (404, 405):
                raise
    else:
        raise last
    SPENT["stt_seconds"] += secs
    parts = []
    for line in r.text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("type") == "text" and msg.get("text"):
            parts.append(msg["text"].strip())
    return " ".join(parts).strip(), r.headers.get("X-Gradium-Session-Id")


print("tts(), tts_stream() and stt() ready.")

# %% [markdown]
# ## 3 · Credits and voices
#
# Three roles: a **narrator** for the Reader, the **assistant** for the agent, and a **caller** whose voice
# makes the incoming audio clips. With `DESIGN_VOICE`, the assistant's voice is designed from a prompt with
# Gradium voice design and saved, so later runs reuse the same voice and it stays consistent.

# %%
def credits():
    try:
        return gradium("get", "/usages/credits", label="credits").json()
    except GradiumError as e:
        print("Credits not available:", e)
        return None


START_CREDITS = credits()
if START_CREDITS:
    print(f"Credits remaining: {START_CREDITS.get('remaining_credits'):,} of "
          f"{START_CREDITS.get('allocated_credits'):,} ({START_CREDITS.get('plan_name') or 'plan'})")

catalog = gradium("get", "/voices/", label="voices",
                  params={"include_catalog": "true", "language": "en", "limit": 100}).json()
english = [v for v in catalog if (v.get("language") or "").startswith("en")] or catalog
print(f"{len(english)} English voices in the catalog.")


def by_name(name, exclude=()):
    for v in english:
        if v["name"].lower().startswith(name.lower()) and v["uid"] not in exclude:
            return v
    return None


used = set()
VOICES = {}
for role, preferred in [("narrator", "Marlowe"), ("assistant", "Lydia"), ("caller", "Warren")]:
    v = by_name(preferred, used) or next(v for v in english if v["uid"] not in used)
    VOICES[role] = v
    used.add(v["uid"])


def designed_assistant_voice():
    """Design the assistant's voice once with Gradium voice design, then reuse it from disk."""
    store = os.path.join(WORKDIR, "designed_voice.json")
    if os.path.exists(store):
        return json.load(open(store))
    prompt = ("A warm, calm, clear Indian English voice of a helpful assistant in her thirties, "
              "speaking at a steady pace, friendly but precise with numbers and names.")
    gen = gradium("post", "/voice-generator/generate", label="voice design",
                  json={"prompt": prompt, "language": "en", "n_samples": 1}).json()
    emb = gen["embeddings"][0]
    for _ in range(20):                       # wait until the embedding is ready
        if emb.get("ready", True):
            break
        time.sleep(2)
        found = gradium("get", "/voice-generator/embeddings", label="voice design status",
                        params={"embedding_id": emb["embedding_id"]}).json()
        items = found if isinstance(found, list) else found.get("embeddings", [found])
        emb = items[0] if items else emb
    voice = gradium("post", "/voices/from-embedding", label="voice design save",
                    json={"voxium_embedding_id": emb["embedding_id"], "name": "ONE FOR ALL assistant",
                          "description": prompt}).json()
    voice = {"uid": voice["uid"], "name": voice.get("name", "ONE FOR ALL assistant"), "designed": True}
    json.dump(voice, open(store, "w"))
    return voice


if DESIGN_VOICE:
    try:
        VOICES["assistant"] = designed_assistant_voice()
    except (GradiumError, KeyError, IndexError, ValueError) as e:
        print("Voice design not used, keeping the catalog voice:", e)

for role, v in VOICES.items():
    print(f"  {role:<9} {v['name']:<28} {v['uid']}{'  (designed)' if v.get('designed') else ''}")

# %% [markdown]
# ## 4 · The speakable-text layer (Say it right)
#
# Voices get hard text wrong in predictable places: money, dates, times, IDs, phone numbers, drug
# directions, units, math and code. `speakable()` rewrites only those spans into plain words and returns
# a list of every rewrite. Everything else is left to Gradium.

# %%
from num2words import num2words

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]
MON = {m[:3].lower(): m for m in MONTHS}
WEEKDAY = {d[:3]: d for d in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]}
FRACTION = {"½": (1, 2), "¼": (1, 4), "¾": (3, 4), "⅓": (1, 3), "⅔": (2, 3)}
DIGIT = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
GREEK = {"α": "alpha", "β": "beta", "γ": "gamma", "δ": "delta", "ε": "epsilon", "θ": "theta", "λ": "lambda",
         "μ": "mu", "η": "eta", "σ": "sigma", "τ": "tau", "φ": "phi", "π": "pi", "ω": "omega", "Δ": "delta",
         "∇": "nabla", "ρ": "rho", "κ": "kappa"}
SYMBOLS = {"≪": " much less than ", "≫": " much greater than ", "≤": " less than or equal to ",
           "≥": " greater than or equal to ", "≈": " approximately ", "±": " plus or minus ", "∈": " in ",
           "ℝ": " R ", "→": " to ", "√": " square root of ", "‖": " ", "≠": " not equal to ", "∞": " infinity "}
SUB = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
SUPER = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")

# Words the listener should hear in full. Kind-specific entries apply only to that kind of text.
ABBREV = {
    "all": {"Dr.": "Doctor", "Apt": "Apartment", "St,": "Street,", "St.": "Street", "Dept.": "Department",
            "Ref. no.": "reference number", "NB:": "Note:", "POC:": "Point of contact:", "w/": "with",
            "incl.": "including", "Intl.": "International", "approx.": "approximately", "vs.": "versus",
            "YoY": "year over year", "QoQ": "quarter over quarter", "e.g.": "for example", "i.e.": "that is",
            "et al.": "and colleagues", "PST": "Pacific time", "EST": "Eastern time", "IST": "India time",
            "CA": "California", "NY": "New York", "dep": "departs", "arr": "arrives", "FY": "fiscal year ", "/hr": " per hour", "&&": " and then "},
    "prescription": {"PO": "by mouth", "BID": "twice a day", "TID": "three times a day", "QID": "four times a day",
                     "qHS": "at bedtime", "PRN": "as needed", "ER": "extended release", "Rx:": "Prescription:",
                     "INR": "I N R", "nocte": "at night", "NKDA": "no known drug allergies", "ph.": "phone"},
}
UNITS = {"mm": "millimeters", "lb": "pounds", "tsp": "teaspoons", "tbsp": "tablespoons", "GiB": "gibibytes",
         "hrs": "hours", "h": "hours", "mg": "milligrams", "mcg": "micrograms", "ml": "milliliters", "mL": "milliliters", "kg": "kilograms",
         "km": "kilometers", "GB": "gigabytes", "TB": "terabytes", "ms": "milliseconds", "min": "minutes"}
# Respellings for names voices often miss. Gradium also gets these as a pronunciation dictionary (section 5).
NAMES = {"Nguyễn": "Nwin", "Siobhan": "Shi-vawn", "Xóchitl": "So-cheel", "Thiruvananthapuram":
         "Thiru-vanan-tha-puram", "Nwachukwu": "Nwa-choo-kwoo", "Tchouaffé": "Choo-a-fay",
         "Nkemelu": "N-keh-meh-loo", "Marais": "Ma-ray", "Hôtel": "Hotel"}


def say_digits(s):
    return " ".join(DIGIT[int(c)] if c.isdigit() else c for c in s if not c.isspace())


def say_number(s):
    s = s.replace(",", "")
    try:
        return num2words(float(s)) if "." in s else num2words(int(s))
    except (ValueError, OverflowError):
        return say_digits(s)


def say_fraction(m):
    if m.group(3):
        n, d = FRACTION[m.group(3)]
        lead = " and " if m.start() > 0 and m.string[m.start() - 1].isdigit() else ""
    else:
        n, d, lead = int(m.group(1)), int(m.group(2)), ""
    den = {2: "half", 4: "quarter"}.get(d) or num2words(d, to="ordinal")
    return f"{lead}{num2words(n)} {den}{'s' if n > 1 else ''} "


def say_money(amount, scale=""):
    amount = amount.replace(",", "")
    scale_word = {"K": " thousand", "M": " million", "B": " billion", "T": " trillion"}.get(scale.upper(), "")
    if scale_word:
        return f"{say_number(amount)}{scale_word} dollars"
    dollars, _, cents = amount.partition(".")
    words = f"{num2words(int(dollars))} dollar{'s' if int(dollars) != 1 else ''}"
    if cents and int(cents[:2].ljust(2, '0')):
        c = int(cents[:2].ljust(2, "0"))
        words += f" and {num2words(c)} cent{'s' if c != 1 else ''}"
    return words


def say_time(h, m, ampm=None):
    h, m = int(h), int(m)
    if ampm is None:
        ampm = "a.m." if h < 12 else "p.m."
    else:
        ampm = "a.m." if ampm.lower().startswith("a") else "p.m."
    h12 = h % 12 or 12
    mins = "" if m == 0 else (f" oh {num2words(m)}" if m < 10 else f" {num2words(m)}")
    return f"{num2words(h12)}{mins} {ampm}"


def say_date(mo, d, y=None):
    out = f"{MONTHS[int(mo) - 1]} {num2words(int(d), to='ordinal')}"
    if y:
        y = int(y) + (2000 if int(y) < 100 else 0)
        out += f", {num2words(y, to='year')}"
    return out


def spell_id(tok):
    """INV-2026-00417 -> 'I N V, two zero two six, zero zero four one seven'."""
    groups = [g for g in re.split(r"[-_/#]", tok) if g]
    return ", ".join(" ".join(DIGIT[int(c)] if c.isdigit() else c.upper() for c in g) for g in groups)


def speakable(text, kind="all"):
    """Rewrite hard spans into words. Returns (spoken_text, [(rule, original, spoken)])."""
    changes = []

    def sub(rule, pattern, repl, s, flags=0):
        def _r(m):
            out = repl(m) if callable(repl) else m.expand(repl)
            if out != m.group(0):
                changes.append((rule, m.group(0).strip(), out.strip()))
            return out
        return re.sub(pattern, _r, s, flags=flags)

    s = text
    # Names and abbreviations (longest first, whole tokens only).
    for name, spoken in NAMES.items():
        s = sub("name", rf"(?<!\w){re.escape(name)}(?!\w)", lambda m, sp=spoken: sp, s)
    table = {**ABBREV["all"], **ABBREV.get(kind, {})}
    for k in sorted(table, key=len, reverse=True):
        left = r"(?<![\w.])" if k[0].isalnum() else ""
        right = r"(?!\w)" if k[-1].isalnum() else ""
        s = sub("abbreviation", left + re.escape(k) + right, lambda m, v=table[k]: v, s)
    s = sub("symbol", r"#\s?(?=[A-Z0-9-]*\d)", lambda m: "number ", s)
    s = sub("symbol", r"(?<=\s)@(?=\s)", lambda m: "at", s)
    s = sub("symbol", r"~(?=\$?\d)", lambda m: "about ", s)
    s = sub("abbreviation", r"\b([A-Z][a-z]+) St\b(?![.\w])", lambda m: f"{m.group(1)} Street", s)
    # Code spans: read identifiers so a listener could type them.
    s = sub("code", r"`([^`]+)`", lambda m: " " + m.group(1).replace("::", " colon colon ").replace("_", " underscore ")
            .replace(".", " dot ").replace("/", " slash ").replace("=", " equals ") + " ", s)
    # URLs and emails.
    s = sub("email", r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", lambda m: m.group(0).replace("@", " at ").replace(".", " dot "), s)
    # Phone numbers and one-time codes: digit by digit.
    s = sub("phone", r"\+\d[\d ()\-]{7,}\d", lambda m: "plus " + ", ".join(
        say_digits(g) for g in re.findall(r"\d+", m.group(0))), s)
    s = sub("phone", r"\((\d{3})\)\s?(\d{3})-(\d{4})\b", lambda m: ", ".join(say_digits(g) for g in m.groups()), s)
    s = sub("code digits", r"\b(OTP|PIN|code)\s+(\d{3,4}(?:\s\d{3})?)\b", lambda m: f"{m.group(1)} {say_digits(m.group(2))}", s)
    # Money.
    s = sub("money", r"\$\s?(\d[\d,]*(?:\.\d+)?)(?:\s?([KMBT])\b)?", lambda m: say_money(m.group(1), m.group(2) or ""), s)
    s = sub("money", r"\bUSD\s?(\d[\d,]*(?:\.\d+)?)\b", lambda m: say_money(m.group(1)), s)
    s = sub("money", r"₹\s?(\d[\d,]*(?:\.\d+)?)(?:\s?(lakh|crore)\b)?", lambda m: f"{say_number(m.group(1))} "
            + (m.group(2) + " " if m.group(2) else "") + "rupees", s)
    # Dates and times.
    s = sub("date", r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b", lambda m: say_date(m.group(1), m.group(2), m.group(3)), s)
    s = sub("date", r"\b(Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*\.?\s(0?[1-9]|1[0-2])/([0-2]?\d|3[01])\b(?!/)",
            lambda m: f"{WEEKDAY[m.group(1)]}, {say_date(m.group(2), m.group(3))}", s)
    s = sub("fraction", r"(?<![\d/])([1-9])/([2-9])(?![\d/])|([½¼¾⅓⅔])", lambda m: say_fraction(m), s)
    s = sub("date", r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s(\d{1,2})\b(?!:\d)",
            lambda m: f"{MON[m.group(1).lower()]} {num2words(int(m.group(2)), to='ordinal')}", s)
    s = sub("date", r"\b(?:(Mon|Tue|Wed|Thu|Fri|Sat|Sun)[a-z]*\.?\s)?(\d{1,2})\s(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b",
            lambda m: (WEEKDAY[m.group(1)] + ", " if m.group(1) else "") + f"{MON[m.group(3).lower()]} {num2words(int(m.group(2)), to='ordinal')}", s)
    s = sub("time", r"\b([01]?\d|2[0-3]):([0-5]\d)(?:\s?([ap])\.?m\b\.?)?(?![\d:])",
            lambda m: say_time(m.group(1), m.group(2), m.group(3)), s, flags=re.I)
    s = sub("power", r"\b(\d(?:\.\d+)?)e-(\d+)\b", lambda m: f"{say_number(m.group(1))} times ten to the minus {num2words(int(m.group(2)))}", s)
    # Identifiers that mix letters and digits: spell them.
    s = sub("identifier", r"(?<![\w.-])(?=[A-Z0-9-]*\d)(?=[A-Z0-9-]*[A-Z])[A-Z0-9]+(?:-[A-Z0-9]+)+(?![\w-])(?!\.\w)|(?<![\w.-])0x[0-9A-Fa-f]+(?:-\d+)?(?![\w-])",
            lambda m: spell_id(m.group(0)), s)
    s = sub("identifier", r"(?<![\w.-])(?=\w*\d)(?=\w*[A-Z])[A-Z0-9]{5,12}(?![\w-])(?!\.\w)", lambda m: spell_id(m.group(0)), s)
    s = sub("account", r"\b\d{8,}\b(?!,\d)", lambda m: ", ".join(say_digits(m.group(0)[i:i + 4])
                                                                 for i in range(0, len(m.group(0)), 4)), s)
    # Science and math.
    s = sub("power", r"(\d(?:\.\d+)?)\s?×\s?10([⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)", lambda m: f"{say_number(m.group(1))} times ten to the "
            f"{num2words(int(m.group(2).translate(SUPER)), to='ordinal')}", s)
    s = sub("times", r"×\s?(\d+)\s(days?|weeks?)", lambda m: f"for {m.group(1)} {m.group(2)}", s)
    s = sub("times", r"(\d)\s?×\s?(?=\d)", lambda m: f"{m.group(1)} by ", s)
    s = sub("times", r"(\d)\s?×\s", lambda m: f"{m.group(1)} ", s)
    s = sub("scale", r"(?<![\d,.])(\d{1,3}(?:,\d{3})*\.\d+|\d+(?=[kKMBT]\s(?:tokens|parameters|params|users|rows|steps|examples)))([kKMBT])\b",
            lambda m: f"{say_number(m.group(1))} {dict(k='thousand', K='thousand', M='million', B='billion', T='trillion')[m.group(2)]}", s)
    s = sub("percent", r"(\d+(?:\.\d+)?)\s?%", lambda m: f"{say_number(m.group(1))} percent", s)
    s = sub("degrees", r"(\d+(?:\.\d+)?)°\s?([NSEW])\b", lambda m: f"{say_number(m.group(1))} degrees "
            + dict(N="north", S="south", E="east", W="west")[m.group(2)], s)
    s = sub("units", r"(\d(?:[\d.,]*\d)?)\s?(mg|mcg|mL|ml|kg|km|GB|GiB|TB|ms|min|mm|lb|tsp|tbsp|hrs|h)\b",
            lambda m: f"{m.group(1)} {UNITS[m.group(2)]}", s)
    s = sub("units", r"°\s?([FC])\b", lambda m: " degrees " + ("Fahrenheit" if m.group(1) == "F" else "Celsius"), s)
    s = sub("units", r"(milligrams)/(\d)", lambda m: f"{m.group(1)} and {m.group(2)}", s)
    s = sub("subscript", r"([A-Za-zα-ωΑ-Ω])([₀-₉]+)", lambda m: f"{m.group(1)} {m.group(2).translate(SUB)}", s)
    s = sub("power", r"²", lambda m: " squared", s)
    s = sub("power", r"³", lambda m: " cubed", s)
    s = sub("power", r"([⁰¹⁴-⁹⁻]+)", lambda m: f" to the power {m.group(1).translate(SUPER)}", s)
    s = sub("symbol", "|".join(map(re.escape, SYMBOLS)), lambda m: SYMBOLS[m.group(0)], s)
    s = sub("greek", "|".join(GREEK), lambda m: f" {GREEK[m.group(0)]} ", s)
    s = sub("number", r"\b\d{1,3}(?:,\d{3}){2,}\b", lambda m: say_number(m.group(0)), s)
    return tidy(s), changes


def tidy(s):
    s = re.sub(r"\s{2,}", " ", s).replace(" ,", ",").replace(" .", ".")
    return re.sub(r"(?<=\.)\.(?!\.)", "", s).strip()


def show_changes(changes, limit=14):
    for rule, a, b in changes[:limit]:
        print(f"   {rule:<12} {a!r:<34} -> {b}")
    if len(changes) > limit:
        print(f"   ... and {len(changes) - limit} more")


demo, ch = speakable("Total due $40.70 by 11/30/2026. Take 5 mg PO BID × 7 days. Call +1 (415) 555-0132.", "prescription")
print(demo)
show_changes(ch)

# %% [markdown]
# ## 5 · A Gradium pronunciation dictionary for names
#
# The same name respellings are stored in Gradium as a pronunciation dictionary. The streaming test below
# sends the **raw** names with the dictionary attached, so we can hear whether Gradium applies it.

# %%
PRON_ID = None
try:
    existing = gradium("get", "/pronunciations/", label="pronunciations list", params={"language": "en"}).json()
    for d in existing.get("dictionaries", []):
        if d.get("name") == "ofa-names":
            PRON_ID = d["uid"]
    if PRON_ID is None:
        made = gradium("post", "/pronunciations/", label="pronunciations create",
                       json={"name": "ofa-names", "language": "en", "description": "ONE FOR ALL name respellings",
                             "rules": [{"original": k, "rewrite": v, "case_sensitive": True} for k, v in NAMES.items()]}).json()
        PRON_ID = made["uid"]
    print("Pronunciation dictionary:", PRON_ID)
except (GradiumError, KeyError, ValueError) as e:
    print("Pronunciation dictionary not available, using local respellings only:", e)

# %% [markdown]
# ## 6 · Reader: hard text, read right
#
# Sample passages come from `passages.jsonl` (in the Files tab). For each one we show the rewrites, read the
# speakable version aloud, and check it with a Gradium speech-to-text round trip. For two passages we also
# read the **raw** text, so you can compare.

# %%
def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


PASSAGES = {p["id"]: p for p in load_jsonl("passages.jsonl")} if os.path.exists("passages.jsonl") else {}
if not PASSAGES:
    PASSAGES = {"inv-001": {"id": "inv-001", "kind": "invoice", "text":
                            "Invoice #INV-2026-00417. Total due $40.70 by 11/30/2026. Pay to account 50200012345678."}}

READ = ["inv-001", "rx-001", "bk-001", "num-002"]
COMPARE_RAW = {"inv-001", "rx-001"}
CHECKS = []   # speech-to-text round trips


def similarity(a, b):
    """Word-level similarity of two texts after both go through speakable() (so '$5' and 'five dollars' match)."""
    def norm(t):
        t = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: num2words(int(m.group(1)), to="ordinal"), speakable(t)[0])
        t = re.sub(r"\d", lambda m: f" {DIGIT[int(m.group(0))]} ", t.lower().replace("-", " "))
        return re.findall(r"[a-z]+", t)
    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


for pid in READ:
    p = PASSAGES.get(pid)
    if not p:
        continue
    spoken, changes = speakable(p["text"], p.get("kind", "all"))
    print(f"\n━━ {pid} ({p.get('kind')}) ━━\n{p['text']}\n")
    print(f"{len(changes)} rewrites:")
    show_changes(changes)
    try:
        if pid in COMPARE_RAW:
            tts(p["text"], VOICES["narrator"]["uid"], label=f"reader raw {pid}").play("▶ raw text, as given:")
        clip = tts(spoken, VOICES["narrator"]["uid"], label=f"reader {pid}")
        clip.play("▶ speakable text:")
        heard, sid = stt(clip.audio, label=f"reader check {pid}")
        score = similarity(spoken, heard)
        CHECKS.append({"id": pid, "tts_session": clip.session_id, "stt_session": sid, "sent": spoken,
                       "heard": heard, "score": round(score, 3)})
        print(f"   round trip: {score:.0%} match   (speech-to-text session {sid})")
        print(f"   heard: {heard[:240]}")
    except GradiumError as e:
        print("   skipped:", e)

# %% [markdown]
# ## 7 · E-BRAIN: memory with evidence
#
# A small version of the E-BRAIN rule engine (`mvp-1`). Every fact is saved with the exact quote that proves
# it. A new value never silently overwrites an old one: it becomes a **replace** (the caller corrected it),
# a **corroborate** (same value again) or a **dispute** (a different value without a correction, so the agent asks).

# %%
CORRECTION = re.compile(r"\b(actually|make that|instead|change (?:it|that)|sorry,? (?:i meant|it's)|no,)\b", re.I)


class Memory:
    def __init__(self, workspace):
        self.path = os.path.join(WORKDIR, f"memory-{workspace}.json")
        self.facts = {}     # key -> {"value", "status", "evidence": [...], "history": [...]}
        self.log = []

    def submit(self, key, value, quote, source):
        ev = {"quote": quote, "source": source}
        old = self.facts.get(key)
        if old is None:
            self.facts[key] = {"value": value, "status": "accepted", "evidence": [ev], "history": []}
            decision = "accept"
        elif str(old["value"]).lower() == str(value).lower():
            old["evidence"].append(ev)
            decision = "corroborate"
        elif CORRECTION.search(quote):
            old["history"].append({"value": old["value"], "evidence": old["evidence"]})
            old.update(value=value, status="accepted", evidence=[ev])
            decision = "replace"
        else:
            old["status"] = "disputed"
            old.setdefault("candidates", []).append({"value": value, "evidence": ev})
            decision = "dispute"
        self.log.append((decision, key, value, quote))
        print(f"   🧠 {decision:<11} {key} = {value!r}   ← “{quote}”")
        return decision

    def get(self, key, default=None):
        f = self.facts.get(key)
        return f["value"] if f else default

    def evidence(self, key):
        f = self.facts.get(key)
        return f["evidence"][-1]["quote"] if f else None

    def save(self):
        json.dump({"facts": self.facts, "log": self.log}, open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


m = Memory("demo")
m.submit("party_size", 4, "a table for four", "turn 1")
m.submit("party_size", 5, "Actually make that five people", "turn 2")
m.submit("party_size", 6, "we are six", "turn 3")
print("history kept:", m.facts["party_size"]["history"][0]["value"], "| status now:", m.facts["party_size"]["status"])

# %% [markdown]
# ## 8 · Talk back: the voice agent
#
# For each conversation in `conversations.jsonl`:
#
# 1. The caller's line becomes an audio clip (Gradium TTS, caller voice). This is the agent's **input**.
# 2. Gradium **speech-to-text** hears it. The agent works only from that transcript.
# 3. Facts go into E-BRAIN with their quotes. The answer is built from memory, made speakable, and spoken
#    with **streaming** TTS in the assistant's voice.
# 4. If the caller's next line has `interrupt_after_ms`, the caller barges in: the agent's audio is cut at
#    that moment, and its word timestamps tell it which words were heard. "Go on" resumes the rest;
#    "too fast" slows the voice with `padding_bonus`; "repeat" reads the fact back from memory.

# %%
NUM_WORDS = {w: i for i, w in enumerate(["zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
                                          "nine", "ten", "eleven", "twelve"])}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
KNOWLEDGE = {   # tutor answers, each with its source
    "softmax": ("Attention compares every query with every key. Q times K transpose gives a score for each pair. "
                "Dividing by the square root of d k keeps those scores in a sensible range, and softmax turns each "
                "row into weights that add up to one. Those weights then mix the value vectors.",
                "Vaswani et al., Attention Is All You Need, 2017, section 3.2.1"),
    "d_k": ("d k is the size of each key vector, the number of numbers in one key. In the original Transformer it is 64.",
            "Vaswani et al., 2017, section 3.2.2"),
    "sqrt": ("Because a dot product of two long vectors grows with their length. With d k of 64, scores can get so "
             "large that softmax puts almost all weight on one key and learning stalls. Dividing by the square "
             "root of d k keeps the spread of the scores near one.",
             "Vaswani et al., 2017, footnote 4"),
}


def to_int(word):
    word = word.lower().strip(".,")
    return int(word) if word.isdigit() else NUM_WORDS.get(word)


HOUR = r"\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve"
MINUTE = {"fifteen": 15, "thirty": 30, "forty-five": 45, "forty five": 45}


def find_time(t):
    """'at 8', '8:30', 'at eight thirty', '7 pm' -> 'HH:MM'. Restaurant hours: 5 to 11 without am/pm means evening."""
    m = re.search(rf"\b(?:at\s+|and\s+|an\s+)({HOUR})(?:[:.](\d{{2}})|\s+(fifteen|thirty|forty[- ]five))?\s*([ap]\.?m\.?)?(?!\w)", t, re.I) \
        or re.search(r"\b(\d{1,2})[:.](\d{2})()\s*([ap]\.?m\.?)?", t, re.I)
    if not m:
        return None
    h = to_int(m.group(1))
    if h is None or h > 23:
        return None
    mins = int(m.group(2)) if m.group(2) else MINUTE.get((m.group(3) or "").lower().replace("-", " ").replace("forty five", "forty-five"), 0)
    ampm = (m.group(4) or "").lower()
    if ampm.startswith("p") and h < 12:
        h += 12
    elif not ampm and 5 <= h <= 11:
        h += 12
    return f"{h:02d}:{mins:02d}"


class Agent:
    def __init__(self, conv_id, scenario):
        self.mem = Memory(conv_id)
        self.scenario = scenario
        self.unheard = ""          # words the caller did not hear because they cut in
        self.speed = 0.0           # padding_bonus: positive is slower

    def understand(self, heard):
        """Turn a transcript into memory updates and a reply (rule-based, no paid model call)."""
        t, low, mem = heard, heard.lower(), self.mem
        # Conversation controls first.
        if re.search(r"\b(too fast|slow down|slower)\b", low):
            self.speed = 1.0
        if re.search(r"\b(go on|carry on|continue)\b", low) and self.unheard:
            rest, self.unheard = self.unheard, ""
            return "Of course. As I was saying, " + rest
        self.unheard = ""
        if re.search(r"\b(repeat|read (?:it|that) back|say that again)\b", low):
            if mem.get("time"):
                h, mi = mem.get("time").split(":")
                return (f"Sure. Your table is for {num2words(mem.get('party_size', 0))} on {mem.get('day', 'the day you chose')}, "
                        f"at {say_time(h, mi)}. I have that from when you said: “{mem.evidence('time')}”.")
            return "I don't have a time yet. What time would you like?"

        if self.scenario == "booking":
            m = re.search(r"\b(?:for|make (?:that|it))\s+(\w+)(?:\s+people)?", low)
            if m and to_int(m.group(1)) is not None:
                mem.submit("party_size", to_int(m.group(1)), m.group(0), t)
            for d in DAYS:
                if d.lower() in low:
                    mem.submit("day", d, d, t)
            tm = find_time(t)
            if tm:
                mem.submit("time", tm, t[:60], t)
            spelled = re.search(r"(?<![A-Za-z])((?:[A-Za-z][\s.,-]+){3,}[A-Za-z])(?![A-Za-z])", t)
            if spelled:
                name = re.sub(r"[\s-]", "", spelled.group(1)).capitalize()
                mem.submit("name", name, spelled.group(1), t)
                h, mi = mem.get("time", "20:00").split(":")
                return (f"Thank you. That's {' '.join(name.upper())}, {name}. A table for "
                        f"{num2words(mem.get('party_size', 0))} on {mem.get('day', 'Friday')} at {say_time(h, mi)} is booked. "
                        f"See you then!")
            if mem.facts.get("party_size") and mem.facts["party_size"]["history"]:
                h, mi = mem.get("time", "20:00").split(":")
                return (f"No problem, I've changed it to {num2words(mem.get('party_size'))} people at "
                        f"{say_time(h, mi)}. I kept the earlier booking for "
                        f"{num2words(mem.facts['party_size']['history'][-1]['value'])} in the history.")
            if mem.get("party_size"):
                h, mi = mem.get("time", "20:00").split(":")
                return (f"Lovely. I can offer a table for {num2words(mem.get('party_size'))} on "
                        f"{mem.get('day', 'that day')} at {say_time(h, mi)}. We hold tables for fifteen minutes, "
                        f"and there's free parking behind the restaurant. May I have a name for the booking?")
            return "Happy to help with a booking. For how many people, and when?"

        if self.scenario == "support":
            compact = re.sub(r"[^A-Z0-9]", "", t.upper())          # "I-N-V-2-026-00417" -> "INV202600417"
            inv = re.search(r"INV(\d{4})(\d{3,6})", compact)
            if inv:
                quote = re.search(r"I[\s.-]*N[\s.-]*V[\w\s.-]*?\d(?:[\s.-]*\d)*", t, re.I)
                mem.submit("invoice", f"INV-{inv.group(1)}-{inv.group(2)}", quote.group(0) if quote else t[:40], t)
            m = re.search(r"(\d+)\s+(?:gpu\s+)?hours?", low) or re.search(r"\b(\w+)\s+gpu hours?", low)
            if m and to_int(m.group(1)) is not None:
                mem.submit("hours_used", to_int(m.group(1)), m.group(0), t)
            acct = re.search(r"ending\s+(\d{4}|(?:\w+\s){3}\w+)", low)
            if acct:
                mem.submit("account_last4", acct.group(1), acct.group(0), t)
            if "refund" in low:
                rate, billed, used = 12.49, 3, mem.get("hours_used", 2)
                refund = round((billed - used) * rate * 1.08625, 2)
                when = "within five to seven business days"
                return (f"For invoice {mem.get('invoice', 'INV-2026-00417')}, you were billed for {billed} hours and used "
                        f"{used}, so the refund is ${refund:.2f}, including tax. It will reach the account ending "
                        f"{mem.get('account_last4', '4471')} {when}.")
            if mem.get("invoice"):
                return (f"Thanks. I've found invoice {mem.get('invoice')}. It bills three GPU hours at $12.49 an hour, "
                        f"$40.70 with tax, but you used {mem.get('hours_used', 'fewer')} hours. "
                        f"So you are owed a refund for the difference, and I can start it now.")
            return "I'm sorry about that. Can you give me the invoice number?"

        # tutor
        if re.search(r"what is d|what's d", low):
            topic = "d_k"
        elif "square root" in low or "why divide" in low:
            topic = "sqrt"
        else:
            topic = "softmax"
        ans, src = KNOWLEDGE[topic]
        mem.submit(f"explained {topic}", src, t[:60], t)
        return ans + " Want me to go deeper?"

    def say(self, text, label):
        spoken, _ = speakable(text)
        cfg = {"padding_bonus": self.speed} if self.speed else None
        return tts_stream(spoken, VOICES["assistant"]["uid"], label=label, json_config=cfg,
                          pronunciation_id=PRON_ID)


def heard_before(clip, cut_s):
    """Split the agent's words into what the caller heard before cutting in, and the rest.
    Gradium's stream timestamps each text piece (a phrase or a word) with start_s and stop_s."""
    words = clip.text.split()
    timed = [w for w in clip.words if w[1] is not None and w[2] is not None]
    if timed:
        n = 0
        for piece, start, stop in timed:
            k = len(piece.split())
            if stop <= cut_s:
                n += k
            else:
                if start < cut_s:   # cut in the middle of this piece: share it out by time
                    n += int(k * (cut_s - start) / max(stop - start, 1e-6))
                break
    else:   # no timestamps: estimate from the length of the clip
        n = int(len(words) * min(cut_s / max(clip.seconds, 0.1), 1.0))
    return " ".join(words[:n]), " ".join(words[n:])


CONVERSATIONS = load_jsonl("conversations.jsonl") if os.path.exists("conversations.jsonl") else []
TALK = []   # per-turn results

for conv in CONVERSATIONS:
    print(f"\n════ {conv['id']} · {conv['scenario']} ════")
    agent, last_reply = Agent(conv["id"], conv["scenario"]), None
    for i, turn in enumerate(conv["turns"], 1):
        try:
            if last_reply is not None and turn.get("interrupt_after_ms"):
                cut = turn["interrupt_after_ms"] / 1000
                heard, rest = heard_before(last_reply, cut)
                agent.unheard = rest
                print(f"   ✂ caller cut in after {cut:.1f} s. Caller heard: “{heard}”")
                if PLAY_AUDIO:
                    ipd.display(ipd.Audio(cut_wav(last_reply.audio, cut)))
            caller = tts(turn["text"], VOICES["caller"]["uid"], label=f"{conv['id']} caller {i}")
            caller.play(f"📞 caller {i}: {turn['text']}")
            heard, stt_sid = stt(caller.audio, label=f"{conv['id']} hear {i}")
            print(f"   👂 heard: {heard}   (speech-to-text session {stt_sid})")
            reply_text = tidy(agent.understand(heard or turn["text"]))
            reply = agent.say(reply_text, label=f"{conv['id']} reply {i}")
            reply.play(f"🤖 agent: {reply_text}")
            if reply.first_audio_ms is not None:
                print(f"   first audio after {reply.first_audio_ms} ms (streaming)")
            TALK.append({"conv": conv["id"], "turn": i, "said": turn["text"], "heard": heard, "stt_session": stt_sid,
                         "reply": reply_text, "tts_session": reply.session_id,
                         "match": round(similarity(turn["text"], heard), 3)})
            last_reply = reply
        except GradiumError as e:
            print(f"   turn {i} skipped: {e}")
            last_reply = None
    agent.mem.save()

# %% [markdown]
# ## 9 · Pronunciation dictionary test (streaming)
#
# The **raw** list of names (no local respellings) is streamed with the Gradium pronunciation dictionary attached.
# Listen, and compare with the speech-to-text transcript.

# %%
names_text = PASSAGES.get("name-003", {}).get("text") or "Please route the ticket to Thiruvananthapuram, cc Nguyễn."
try:
    clip = tts_stream(names_text, VOICES["narrator"]["uid"], label="names with dictionary", pronunciation_id=PRON_ID)
    clip.play(f"▶ {names_text}")
    heard, sid = stt(clip.audio, label="names check")
    CHECKS.append({"id": "name-003 (dictionary)", "tts_session": clip.session_id, "stt_session": sid,
                   "sent": names_text, "heard": heard, "score": round(similarity(names_text, heard), 3)})
    print("   heard:", heard)
except GradiumError as e:
    print("skipped:", e)

# %% [markdown]
# ## 10 · Findings helper
#
# Lines whose speech-to-text round trip matched poorly are **candidates** for findings. Listen to each one first:
# a low score can be the transcriber's fault, not the voice's. Copy confirmed ones into the **Findings** tab
# with what you sent, the session ID, what you expected and what came out.

# %%
print("Possible findings (round trip below 90%):")
for c in sorted(CHECKS + [{"id": f"{t['conv']} caller {t['turn']}", "tts_session": None, "stt_session": t["stt_session"],
                           "sent": t["said"], "heard": t["heard"], "score": t["match"]} for t in TALK],
                key=lambda c: c["score"]):
    if c["score"] < 0.9:
        print(f"\n• {c['id']}  match {c['score']:.0%}")
        print(f"  TTS session: {c['tts_session']}   STT session: {c['stt_session']}")
        print(f"  sent : {c['sent'][:200]}")
        print(f"  heard: {c['heard'][:200]}")

json.dump({"ledger": LEDGER, "checks": CHECKS, "talk": TALK}, open(os.path.join(WORKDIR, "run.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print(f"\nSaved the full log to {WORKDIR}/run.json")

# %% [markdown]
# ## 11 · Run summary

# %%
ok = [r for r in LEDGER if isinstance(r["status"], int) and 200 <= r["status"] < 300 and r["note"] != "retried"]
bad = [r for r in LEDGER if r not in ok]
print(f"Gradium requests: {len(LEDGER)} ({len(ok)} ok, {len(bad)} failed or retried)")
print(f"Estimated credits this run: {estimated_spend():,}  "
      f"(TTS {SPENT['tts_chars']:,} chars, STT {SPENT['stt_seconds']:.0f} s)")
end = credits()
if START_CREDITS and end:
    print(f"Credits by Gradium's count: {START_CREDITS['remaining_credits'] - end['remaining_credits']:,} used, "
          f"{end['remaining_credits']:,} left")
streams = [r for r in LEDGER if r["path"].startswith("ws:") and r["status"] == 200]
if streams:
    firsts = [int(re.search(r"\d+", r["note"]).group()) for r in streams if re.search(r"\d+", r["note"])]
    if firsts:
        print(f"Streaming: {len(streams)} replies, median first audio {sorted(firsts)[len(firsts) // 2]} ms")
print("\nSession IDs (for findings):")
for r in ok:
    if r["session_id"]:
        print(f"  {r['label']:<34} {r['status']!s:<6} {r['session_id']}")
for r in bad:
    print(f"  ⚠ {r['label']}: {r['status']} {r['note']}")

# %% [markdown]
# ## 12 · Try it yourself
#
# Change the two settings below and run this cell on its own (Shift + Enter) after a full run.
#
# - `MY_TEXT` is any text to read aloud: paste an invoice line, a prescription, a booking or a formula.
#   You see every rewrite, hear the result, and get a speech-to-text check.
# - `MY_CALL` is a phone call you write yourself, one caller line per item. `scenario` picks the agent:
#   `"booking"` (a restaurant table), `"support"` (an invoice refund) or `"tutor"` (attention in Transformers).
#   Each line is spoken in the caller's voice, heard by Gradium speech-to-text, and answered from E-BRAIN memory.
#
# The agent follows rules, not a language model, so it understands lines like the examples best.
# This cell costs about 600 credits as written.

# %%
MY_TEXT = ("Your appointment with Dr. Siobhan Marais is on Tue 12/15 at 3:45 PM. "
           "Copay: $25.50. Ref #APT-2026-0091. Take 10 mg PO qHS.")
MY_CALL = {"scenario": "booking",
           "lines": ["Hi, can I get a table for two on Saturday at 7 pm?",
                     "Sorry, make that three people.",
                     "Can you repeat that back to me?"]}

mine_from = len(LEDGER)
spoken, changes = speakable(MY_TEXT, "prescription")
print(f"━━ Your text ━━\n{MY_TEXT}\n\n{len(changes)} rewrites:")
show_changes(changes)
print(f"\nSpoken as: {spoken}")
try:
    clip = tts(spoken, VOICES["narrator"]["uid"], label="my text")
    clip.play("▶ your text:")
    heard, sid = stt(clip.audio, label="my text check")
    print(f"   round trip: {similarity(spoken, heard):.0%} match. Heard: {heard}")
except GradiumError as e:
    print("   skipped:", e)

print(f"\n════ Your call · {MY_CALL['scenario']} ════")
agent = Agent("my-call", MY_CALL["scenario"])
for i, line in enumerate(MY_CALL["lines"], 1):
    try:
        caller = tts(line, VOICES["caller"]["uid"], label=f"my call caller {i}")
        caller.play(f"📞 you: {line}")
        heard, stt_sid = stt(caller.audio, label=f"my call hear {i}")
        print(f"   👂 heard: {heard}")
        reply_text = tidy(agent.understand(heard or line))
        reply = agent.say(reply_text, label=f"my call reply {i}")
        reply.play(f"🤖 agent: {reply_text}")
    except GradiumError as e:
        print(f"   line {i} skipped: {e}")
agent.mem.save()
print("\nWhat E-BRAIN remembers, with proof:")
for key, fact in agent.mem.facts.items():
    before = f"   (before: {', '.join(str(h['value']) for h in fact['history'])})" if fact["history"] else ""
    print(f"   {key:<14} {fact['value']!s:<10} ← “{fact['evidence'][-1]['quote']}”{before}")
print("\nSession IDs from this cell:")
for r in LEDGER[mine_from:]:
    print(f"   {r['label']:<24} {r['status']!s:<6} {r['session_id']}")
