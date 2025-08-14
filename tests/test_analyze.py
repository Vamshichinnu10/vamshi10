import base64

from app.core import analyze_resume, extract_text_from_bytes


def test_text_extraction_txt():
	content = "Hello World!".encode("utf-8")
	text = extract_text_from_bytes(content, "resume.txt")
	assert "Hello World" in text


def test_analysis_similarity_and_skills():
	resume = "Experienced Python developer with AWS and Docker. Built REST APIs with FastAPI and CI/CD pipelines."
	job = "We need a Python engineer to build REST APIs on FastAPI, deploy on AWS using Docker, and manage CI/CD."
	res = analyze_resume(resume, job)
	assert res["similarity"] > 0.3
	assert "python" in res["resume_skills"]
	assert "aws" in res["resume_skills"]
	assert "docker" in res["resume_skills"]
	assert res["skills_coverage"] >= 0.5