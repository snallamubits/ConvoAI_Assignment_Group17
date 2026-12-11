# RecurTrack: Recurring Payment Tracker (Conversational AI, Assignment 1)

A task-oriented conversational assistant that finds recurring charges in bank/card statements,
asks you to confirm the ambiguous ones, applies your corrections, and estimates your monthly
total. BITS Pilani WILP, S1-26_AIMLCZG521, Appendix A project #17.

- **Repository:** https://github.com/snallamubits/ConvoAI_Assignment_Group17
- **Phase I submission:** tag `assignment-1`
- **Technical report:** `docs/04_RecurTrack_Technical_Report_Final.pdf`

All data is synthetic. The app never connects to a bank and never cancels or pays anything.

## Team (Group 17)

| ID | Member | Reg. No. | Module |
|---|---|---|---|
| M1 | Bharath M | 2025aa05641 | Hybrid NLP + LLM understanding (`src/recurtrack/nlu/`) |
| M2 | Rakeshkumar Pudi | 2025aa05763 | Ingestion + recurring-charge detection (`src/recurtrack/detection/`) |
| M3 | Saravanan Nallamuthu | 2025ab05285 | Dialogue manager (`src/recurtrack/dialogue/`) |
| M4 | Shweta Gaur | 2025aa05644 | Streamlit UI, LLM provider layer, integration (`src/recurtrack/ui/`, `llm/`, `api.py`) |

## 1. Setup (Python 3.12)

Run these from the repository root.

**macOS / Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## 2. Configuration (optional)

The app runs fully **without any API key**, using the offline NLP path. To enable the LLM for
low-confidence turns:

- **(a) With Gemini:** `cp .env.example .env`, then set `GOOGLE_API_KEY`. The model is pinned to `gemini-3.1-flash-lite`.
- **(a2) With Groq instead:** set `GROQ_API_KEY` (model pinned to `openai/gpt-oss-20b`). If only a Groq key is present, Groq is used automatically.
- **(b) Without any key:** set `LLM_PROVIDER=none` in `.env` (or leave the key unset: the app then falls back to the offline NLP path and says so in the sidebar). Everything, including all tests, runs offline. Tests always use a mock LLM.
- **(c) Mock LLM demo:** `LLM_PROVIDER=mock` uses a deterministic offline stand-in, so the LLM path can be shown without a key.

`.env` is git-ignored. Never commit it.

**Or paste the key in the app:** the sidebar has a masked "Gemini or Groq API key" field; the provider is detected from the key's prefix (`AIza…` Gemini, `gsk_…` Groq). After you press Enter the field is cleared and only "key set: ••••••••" is shown. The key is used for that browser session only: it is never written to disk, `.env` or the session database, and never logged. "Forget key" removes it.

## 3. Run the application

With the virtual environment active:

```bash
streamlit run src/recurtrack/ui/streamlit_app.py
```

Then open http://localhost:8501. Pick a sample statement (`student`, `salaried`, `family`) in the
sidebar, or upload a CSV with the columns `date, description, amount, txn_id, type`.

One-click start (creates `.venv` and installs dependencies on first run):

```bash
./run_app.sh            # macOS / Linux
```

On macOS you can also double-click `run_app.command` in Finder.

**Optional callable API (FastAPI):**

```bash
uvicorn recurtrack.api:app --port 8000
```

Interactive docs are at http://localhost:8000/docs. Endpoints: `/health`, `/chat`,
`/sessions/{id}/statement`, `/sessions/{id}`.

### Try the use cases

| Use case | Type in the chat |
|---|---|
| UC1 Load and list recurring charges | `load the salaried sample` |
| UC2 Missing information | (new session) `what are my subscriptions?` then `salaried` |
| UC3 Confirm ambiguous charges with context | `yes`, `it's quarterly`, `no, that's food` |
| UC4 Correction and undo | `I cancelled the gym`, `Spotify is actually ₹199`, `undo` |
| UC5 Follow-ups with references | `why did you flag Spotify?`, `how much was it in August?`, `and in October?` |
| UC6 What-if savings | `what if I cancel Netflix and Spotify?` |
| UC7 Summary and export | `summary`, `export as csv` |

## 4. Run the tests

```bash
pytest -v                               # full suite, offline, mock LLM
pytest tests/test_use_cases.py -v       # one test per use case (UC1–UC7)
pytest tests/test_edge_cases.py -v      # negative and edge cases (E1–E7)
```

Two tests check git settings (`.env` is ignored, no key-like strings in committed files), so
run the suite inside a git clone of the repository, not in a downloaded ZIP.

## 5. Reproduce the evaluation and evidence

```bash
python -m scripts.evaluate_detection    # detection precision / recall / F1 and stress tests
python -m scripts.evaluate_nlu          # intent classifier accuracy and threshold choice
python -m scripts.evaluate_llm_nlu --llm groq --min-interval 4   # needs GROQ_API_KEY
python -m scripts.run_transcripts       # scripted transcripts for all use cases
python -m scripts.build_evidence        # pytest log, junit.xml, metrics.json, versions.txt
```

Synthetic data can be regenerated with `python scripts/generate_statements.py` (seed 17) and
`python scripts/build_nlu_data.py`.

## 6. Repository layout

```
src/recurtrack/
  nlu/          M1  intents, entity rules, TF-IDF + LR classifier, merchant normaliser, hybrid policy
  detection/    M2  CSV validation, grouping, recurrence analysis, monthly normalisation, evidence
  dialogue/     M3  state, reference/slot policies, corrections/undo/what-if, responses, SQLite store
  llm/          M4  LLM client (retries, validation, circuit breaker), Gemini/Groq/mock providers
  ui/           M4  Streamlit app and UI components
  config.py, service.py, api.py   M4  settings, service wiring, FastAPI
  schemas.py, formatting.py       shared Pydantic contracts and money formatting
scripts/        data generation, evaluation, transcripts, evidence builder, secret scan
tests/          pytest suite (per module, end-to-end use cases, edge cases)
data/           synthetic statements, ground truth, merchant aliases, NLU train/eval sets
docs/           problem definition, architecture, diagrams, member documents, technical report
```

## Links

- GitHub: https://github.com/snallamubits/ConvoAI_Assignment_Group17
- Demonstration video (Microsoft Stream): https://teams.microsoft.com/l/meetingrecap?driveId=b%21oiKpNr4_JUCK1E_h3PYiW-otQHWT6CdOtFSEs9b_pyhycSAQadXNQbUXKGOykiCo&driveItemId=0126P53LKGTBHF5TEDOBGLOD7CMEYCLX4S&sitePath=https%3A%2F%2Fwilpbitspilaniacin0-my.sharepoint.com%2F%3Av%3A%2Fg%2Fpersonal%2F2025ab05285_wilp_bits-pilani_ac_in%2FIQBGmE5ezINwTLcP4mEwJd-SAXfJQE5-tVGlu12Rxc-O4L4&fileUrl=https%3A%2F%2Fwilpbitspilaniacin0-my.sharepoint.com%2Fpersonal%2F2025ab05285_wilp_bits-pilani_ac_in%2FDocuments%2FRecordings%2FConvoAI-Assignment1-Group17-Webinar-20261210_145754-Meeting+Recording.mp4%3Fweb%3D1&iCalUid=040000008200E00074C5B7101A82E00800000000E5FA6B02E088DD01000000000000000010000000294D196466716D439B6EBBE6EF34174B&threadId=19%3Ameeting_ZmVjOWZjZTYtMmE0NS00YmViLWEwZmYtZDczZWNjNTJmYTVi%40thread.v2&organizerId=c45a3763-0104-4d49-99f3-7ed9d91c5629&tenantId=e24ac094-efd8-4a6b-98d5-a129b32a8c9a&callId=b2ce3e58-c294-4329-b25f-75235ede63b2&threadType=Meeting&meetingType=Scheduled&subType=RecapSharingLink_RecapCore&recapType=RecordingAndTranscript
