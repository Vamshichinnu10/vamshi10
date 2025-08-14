# AI Resume Analyzer

FastAPI app that analyzes a resume against a job description using TF‑IDF similarity, keyword/skill gaps, and optional LLM suggestions.

## Quick start

```bash
# from /workspace
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open http://localhost:8000 in your browser.

## API

- POST `/api/analyze`

```json
{
  "resume_text": "...",
  "job_description": "...",
  "use_llm": false,
  "model": "gpt-4o-mini"
}
```

## Optional LLM suggestions

Set env vars:

```bash
export RESANALYZER_USE_OPENAI=1
export OPENAI_API_KEY=sk-...
# optional
export OPENAI_MODEL=gpt-4o-mini
```

Then enable the checkbox in the UI or set `use_llm: true` in the API.

## Docker

```bash
docker build -t resume-analyzer .
docker run --rm -p 8000:8000 resume-analyzer
```

## Tests

```bash
pytest -q
```