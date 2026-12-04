# ARIA X

A voice assistant that runs in the browser, remembers what you tell it, and sends each request to one of eight agents. Built with FastAPI and React.

It works without any API keys. In that mode it uses rule-based replies and the browser's own speech recognition, which is enough to try routing, memory, reminders and the voice UI. Add an OpenAI or Anthropic key (or point it at a local Ollama model) and it becomes a normal LLM assistant with the same routing and memory around it.

![ARIA X dashboard](docs/screenshot.png)

The two parts I spent the most time on, intent routing and memory retrieval, have their own evaluation in [docs/report.md](docs/report.md). Short version:

- A small local classifier (TF-IDF + logistic regression, about 1 ms) handles two thirds of requests by itself and gets 99% of those right on a held-out set. Only the uncertain third would go to an LLM for routing.
- Adding recency to memory search the way the Generative Agents paper does helped with one kind of embedding and badly hurt another. A relevance gate plus a small "is this a question about the past?" check made it work across all three embedders I tried. The held-out results also show the embedder matters more than the scoring.

## What it does

- Talk or type. Speech-to-text uses Whisper when an OpenAI key is set, otherwise the browser's Web Speech API. Replies are spoken with ElevenLabs, OpenAI TTS or the browser's voice, in that order of preference.
- Optional wake word ("Aria, ...") in Chrome and Edge, using continuous browser recognition.
- On first run it asks your name, and greets you by name after that.
- Every message goes through a three-stage router (rules, classifier, LLM) to one of: conversation, research, coding, document, task, memory, vision, planning.
- Facts you mention ("I live in Pune", "my sister is called Meera", "remember that ...") are stored and pulled back into later conversations. A new home or job replaces the old one. You can see and delete memories in the side panel, or say "forget ...".
- Reminders and a to-do list from plain speech: "remind me in 20 minutes to check the oven", "what's on my list", "mark the plumber task as done". Times are read in your browser's timezone.
- Research questions look things up on Wikipedia and cite the pages.
- Attach a photo or screenshot and ask about it (needs an OpenAI or Anthropic key).
- LLM providers fall back in order (OpenAI, Anthropic, Ollama, offline), so one provider being down doesn't break the assistant.
- Each reply shows which agent handled it, how it was routed, which model answered and how long it took. Useful for debugging, and for the experiments.

## How a message is handled

```mermaid
flowchart LR
    U[Browser<br/>voice or text] -- websocket --> R{Router}
    R -- rule --> A
    R -- classifier, p >= 0.55 --> A
    R -- unsure --> L[LLM picks label] --> A
    A[Agent] --> M[(Memory<br/>search)]
    M --> A
    A -- needs model --> C[LLM chain<br/>OpenAI / Anthropic / Ollama / offline]
    A -- tool result --> S
    C -- streamed tokens --> S[Reply + save]
    S -- websocket --> U
```

Before the agent runs, the orchestrator extracts any facts from the message, retrieves the most relevant memories, loads the last few messages of the session and detects the tone (frustrated users get shorter replies). Task and memory requests are answered directly by their agents without an LLM call.

## Running it

You need Python 3.11+ and Node 22+. Docker is optional.

### Windows (PowerShell)

```powershell
git clone https://github.com/Aranya2801/ARIA-X-Advanced-Responsive-Intelligent-Assistant.git
cd ARIA-X-Advanced-Responsive-Intelligent-Assistant
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
powershell -ExecutionPolicy Bypass -File scripts\dev.ps1
```

### macOS / Linux

```bash
git clone https://github.com/Aranya2801/ARIA-X-Advanced-Responsive-Intelligent-Assistant.git
cd ARIA-X-Advanced-Responsive-Intelligent-Assistant
./scripts/setup.sh
./scripts/dev.sh
```

Then open http://localhost:3000 and create an account. Use Chrome or Edge if you want voice without API keys; Firefox has no speech recognition.

Setup creates a `.env` from `.env.example`. Fill in whichever keys you have; all of them are optional. Set `SECRET_KEY` to something random, otherwise logins don't survive a restart.

### Docker

```bash
cp .env.example .env
docker compose up --build                        # http://localhost:3000
docker compose --profile monitoring up --build   # + Prometheus :9090, Grafana :3001
```

For PostgreSQL instead of SQLite, set `DATABASE_URL=postgresql+asyncpg://aria:aria_local_only@postgres:5432/aria` in `.env` and add `--profile postgres`.

## Configuration

All settings are environment variables (see `.env.example`, and `backend/aria/config.py` for the full list).

| Variable | Default | Notes |
|---|---|---|
| `LLM_PROVIDERS` | `["openai","anthropic","ollama","offline"]` | Order of fallback. Providers without a key are skipped. |
| `OPENAI_API_KEY` | empty | Chat, vision, Whisper, TTS |
| `ANTHROPIC_API_KEY` | empty | Chat, vision |
| `OLLAMA_URL` | empty | e.g. `http://localhost:11434` for local models |
| `ELEVENLABS_API_KEY` | empty | Nicer voice |
| `EMBEDDING_BACKEND` | `hashing` | `hybrid` is better offline but needs spaCy and `en_core_web_md` (`WITH_WORDVEC=1` in setup). `openai` uses text-embedding-3-small. |
| `ROUTER_THRESHOLD` | `0.55` | Below this classifier confidence, ask the LLM. Chosen by cross-validation, see the report. |
| `RESEARCH_ENABLED` | `true` | Wikipedia lookups |
| `DATABASE_URL` | SQLite in `backend/data/` | Any async SQLAlchemy URL |

## API

Interactive docs at http://localhost:8000/api/docs when the backend is running.

| Endpoint | What it does |
|---|---|
| `POST /api/auth/register`, `/api/auth/login` | Returns a JWT |
| `GET /api/greeting?tz=` | Greeting text, and whether onboarding is needed |
| `PATCH /api/users/me` | Set display name |
| `WS /ws/chat?token=&tz=` | Main chat channel. Streams `route`, `token` and `done` events. |
| `POST /api/chat` | Same as the websocket, but returns the whole reply. Handy for curl. |
| `GET/POST/DELETE /api/memories` | List, add, forget |
| `GET /api/memories/search?q=` | See what retrieval would return |
| `GET/PATCH/DELETE /api/tasks` | Reminders and to-dos |
| `GET /api/router/explain?text=` | Class probabilities for a sentence |
| `POST /api/voice/transcribe`, `/api/voice/speak` | Server STT/TTS. `speak` returns 204 if there's no TTS key, and the UI then uses the browser voice. |
| `GET /metrics` | Prometheus metrics |

## Project layout

```
backend/
  main.py                 app setup
  aria/
    orchestrator.py       one chat turn, start to finish
    nlu/router.py         three-stage intent router
    nlu/timeparse.py      "tomorrow at 9", "in 20 minutes"
    nlu/tone.py           word-list tone detection
    memory/               extraction, embeddings, scoring, storage
    agents/               one module per agent
    llm/                  providers, fallback chain, offline mode
    api/routes/           HTTP and websocket endpoints
    security/             JWT, bcrypt, rate limiting, headers
    voice.py              Whisper / ElevenLabs / OpenAI TTS
  data/intents/           router train/test sets
  data/memory_eval.json   memory benchmark
frontend/src/
  pages/                  login, onboarding, dashboard
  components/             orb animation, chat, side panel, input bar
  hooks/                  websocket and voice
eval/                     evaluation scripts and results
docs/report.md            experiments write-up
tests/                    unit and API tests
```

## Tests

```bash
pytest                       # 59 tests, about 6 s, no network needed
python eval/eval_router.py   # router experiments
python eval/eval_memory.py   # memory experiments
```

CI runs lint, tests, the router evaluation and the frontend build on every push.

## Known limitations

- Memory extraction is pattern-based. It catches common phrasings and explicit "remember that ..." but misses plenty. I chose that over an LLM extractor because a wrong memory is worse than a missing one.
- Reminders are stored and listed, but nothing pings you when they're due yet. That needs either the browser Notifications API with the tab open, or push notifications.
- The offline embedder only matches shared words; paraphrased questions ("who do I report to" for "my manager is Priya") often miss. Use `hybrid` or `openai`.
- Rate limiting is in memory, so it only works with a single backend process.
- Wake word detection depends on the browser's speech service, which in Chrome sends audio to Google.

## Next

- Due-reminder notifications
- Evaluate the LLM routing stage and OpenAI embeddings with real keys
- A local sentence encoder for memory (e.g. a small ONNX model) so offline mode handles paraphrases
- Streaming TTS, so speech starts before the full reply is generated

## License

MIT. See [LICENSE](LICENSE).
