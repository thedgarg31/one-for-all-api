<div align="center">

# ONE FOR ALL · API

**The voice and brain of ONE FOR ALL · Team SIX7 · OFA Labs**

Gradium × TensorTonic Voice Challenge, 20 Nov – 20 Dec 2026

</div>

> Fork of [`OFA-Labs/one-for-all-api`](https://github.com/OFA-Labs/one-for-all-api).

This repository is the backend of **ONE FOR ALL**: the voice agent that hears, remembers and answers. It also holds
our **contest notebook**, which is the judged entry for the challenge.

## One project, three repositories

**ONE FOR ALL** is Team SIX7's voice-first assistant for the
**[Gradium × TensorTonic Voice Challenge](https://www.tensortonic.com/contests/gradium-voice-challenge)**
(20 Nov – 20 Dec 2026). It is one product split across three repositories:

| Repository | Part | What it does |
|---|---|---|
| [`one-for-all-web`](https://github.com/thedgarg31/one-for-all-web) | **Face** | Next.js web app: voice workspace, Reader mode, Caps Lock dictation, approvals, history |
| [`one-for-all-api`](https://github.com/thedgarg31/one-for-all-api) | **Voice and brain** | Backend and the **contest notebook**: Gradium text-to-speech (HTTP and streaming), speech-to-text, voice design, pronunciation dictionary, the voice agent |
| [`ebrain`](https://github.com/thedgarg31/ebrain-SNH-AI-03-Hackhathon-2026-) | **Memory** | E-BRAIN: evidence-backed, conflict-aware memory. Every fact keeps the quote that proves it, and corrections are shown, never silently overwritten |

```mermaid
flowchart LR
  caller(["Caller audio / pasted text"]) --> web["one-for-all-web<br/>Reader · voice workspace"]
  web --> api["one-for-all-api<br/>voice agent"]
  api -- "speech-to-text" --> gradium[("Gradium")]
  api -- "facts + quotes" --> ebrain["E-BRAIN<br/>memory engine"]
  ebrain -- "answer + evidence" --> api
  api -- "speakable text → streaming TTS" --> gradium
  gradium -- "voice" --> web
```

**The judged entry** is our TensorTonic contest notebook. Its source is in
[`one-for-all-api/notebooks/gradium-voice-challenge`](https://github.com/thedgarg31/one-for-all-api/tree/main/notebooks/gradium-voice-challenge),
with its own README.

### Team SIX7

| Who | Contribution |
|---|---|
| **Daksh Garg** ([@thedgarg31](https://github.com/thedgarg31)) | Co-built the whole project with Jai: voice pipeline, agent, frontend, memory, notebook and docs |
| **Jai Vardhan** ([@jvsing](https://github.com/jvsing)) | Co-built the whole project with Daksh: voice pipeline, agent, frontend, memory, notebook and docs |
| **Aryan Balhara** | Smaller contributions |

Daksh and Jai worked on the code together and often pushed from Jai's GitHub account, so the commit history
shows `jvsing` for work done by both of them.

## What is in this repository

| Path | What it is | Status |
|---|---|---|
| [`notebooks/gradium-voice-challenge/`](notebooks/gradium-voice-challenge/) | **ONE FOR ALL Voice**, the TensorTonic contest notebook (`.ipynb`, plus a `.py` copy that is easy to review), with its own [README](notebooks/gradium-voice-challenge/README.md) | Working |
| Voice agent service (Pipecat + Gradium, LangGraph orchestrator) | The always-on version of the notebook's agent, serving `one-for-all-web` | Planned, see the [product spec](https://github.com/thedgarg31/one-for-all-web/blob/main/docs/SPEC_ITERATION_1.md) |

## The notebook in one minute

1. **Say it right (Reader).** A speakable-text layer rewrites money, dates, times, IDs, phone numbers, drug directions,
   units, maths and code into plain words. It lists every rewrite, then Gradium reads the text aloud.
2. **Talk back (voice agent).** Callers arrive as audio clips. Gradium speech-to-text hears them, and E-BRAIN memory keeps
   each fact with its quote. Gradium streaming TTS answers in a designed voice. When a caller barges in, the agent cuts
   its audio and remembers only the words the caller actually heard.
3. **Evidence.** Every Gradium request is logged with its session ID. A speech-to-text round trip flags possible
   mispronunciations for the Findings tab.

Gradium features used: catalog voices, voice design, pronunciation dictionaries, streaming TTS with word timestamps,
speed control, speech-to-text and the credits API.

## Run it

Open the notebook on TensorTonic or in Jupyter, set `GRADIUM_API_KEY`, and run all cells. A full run costs about 5–8K
Gradium credits, and the `CREDIT_BUDGET` setting stops it before it can spend more. See the
[notebook README](notebooks/gradium-voice-challenge/README.md).

## Licence

All rights reserved by Team SIX7 unless a file says otherwise.
