from fastapi import FastAPI, File, UploadFile, Form, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional
import os

from .core import (
	analyze_resume,
	extract_text_from_bytes,
	maybe_generate_llm_suggestions,
)

app = FastAPI(title="AI Resume Analyzer", version="0.1.0")

static_dir = os.path.join(os.path.dirname(__file__), "static")
templates_dir = os.path.join(os.path.dirname(__file__), "templates")

app.mount("/static", StaticFiles(directory=static_dir), name="static")
templates = Jinja2Templates(directory=templates_dir)


class AnalyzeRequest(BaseModel):
	resume_text: Optional[str] = None
	job_description: str
	use_llm: Optional[bool] = False
	model: Optional[str] = None


@app.get("/health")
async def health():
	return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
	return templates.TemplateResponse("index.html", {"request": request})


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(
	request: Request,
	job_description: str = Form(...),
	resume_text: Optional[str] = Form(None),
	use_llm: Optional[bool] = Form(False),
	model: Optional[str] = Form(None),
	resume_file: Optional[UploadFile] = File(None),
):
	if not job_description or job_description.strip() == "":
		raise HTTPException(status_code=400, detail="Job description is required")

	resume_text_final: Optional[str] = None
	if resume_file is not None:
		file_bytes = await resume_file.read()
		resume_text_final = extract_text_from_bytes(file_bytes, resume_file.filename)
	elif resume_text:
		resume_text_final = resume_text

	if not resume_text_final or resume_text_final.strip() == "":
		raise HTTPException(status_code=400, detail="Provide a resume file or paste resume text")

	result = analyze_resume(resume_text_final, job_description)

	llm_output: Optional[str] = None
	if use_llm:
		try:
			llm_output = maybe_generate_llm_suggestions(resume_text_final, job_description, model=model)
		except Exception as e:
			llm_output = f"LLM suggestions unavailable: {e}"

	return templates.TemplateResponse(
		"results.html",
		{
			"request": request,
			"result": result,
			"llm_output": llm_output,
			"resume_excerpt": (resume_text_final[:1000] + ("..." if len(resume_text_final) > 1000 else "")),
			"job_excerpt": (job_description[:1000] + ("..." if len(job_description) > 1000 else "")),
		},
	)


@app.post("/api/analyze")
async def api_analyze(payload: AnalyzeRequest):
	job_description = payload.job_description
	resume_text = payload.resume_text
	use_llm = bool(payload.use_llm)
	model = payload.model

	if not job_description or job_description.strip() == "":
		raise HTTPException(status_code=400, detail="Job description is required")
	if not resume_text or resume_text.strip() == "":
		raise HTTPException(status_code=400, detail="Resume text is required")

	result = analyze_resume(resume_text, job_description)

	if use_llm:
		try:
			result["llm_suggestions"] = maybe_generate_llm_suggestions(resume_text, job_description, model=model)
		except Exception as e:
			result["llm_suggestions"] = f"LLM suggestions unavailable: {e}"

	return JSONResponse(result)