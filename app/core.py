import io
import os
import re
import math
from collections import Counter
from typing import Dict, List, Optional, Tuple, Iterable


SKILLS = [
	"python", "java", "javascript", "typescript", "sql", "nosql", "mongodb", "mysql", "postgresql", "postgres",
	"aws", "azure", "gcp", "google cloud", "cloud", "docker", "kubernetes", "linux", "git",
	"machine learning", "deep learning", "data science", "nlp", "natural language processing",
	"tensorflow", "pytorch", "scikit-learn", "sklearn", "pandas", "numpy",
	"spark", "hadoop", "etl", "airflow",
	"rest", "rest api", "rest apis", "graphql", "api",
	"ci/cd", "cicd", "jenkins", "github actions", "gitlab ci",
	"terraform", "ansible", "kafka", "redis",
	"react", "node", "node.js", "nodejs", "vue", "angular",
	"django", "flask", "fastapi",
	"tableau", "power bi", "looker",
]

# Minimal English stopword list for basic filtering
STOPWORDS = {
	"a","an","the","and","or","but","if","while","this","that","to","of","in","on","for","with","as",
	"by","at","from","into","it","is","are","be","was","were","been","being","we","you","they","i","he","she",
	"them","his","her","our","their","your","yours","ours","about","across","after","against","among","around",
	"because","before","between","both","during","each","few","more","most","other","some","such","no","nor","not",
	"too","very","can","will","just","should","could","would","may","might","than","then","there","here","so",
}


def _normalize_text(text: str) -> str:
	return re.sub(r"\s+", " ", text).strip()


def extract_text_from_bytes(file_bytes: bytes, filename: Optional[str]) -> str:
	if not file_bytes:
		return ""
	name_lower = (filename or "").lower()
	if name_lower.endswith(".pdf"):
		try:
			from pdfminer.high_level import extract_text as pdf_extract_text
			return _normalize_text(pdf_extract_text(io.BytesIO(file_bytes)) or "")
		except Exception:
			return _normalize_text(file_bytes.decode("utf-8", errors="replace"))
	elif name_lower.endswith(".docx"):
		try:
			import docx  # type: ignore
			doc = docx.Document(io.BytesIO(file_bytes))
			return _normalize_text("\n".join(p.text for p in doc.paragraphs))
		except Exception:
			return _normalize_text(file_bytes.decode("utf-8", errors="replace"))
	else:
		return _normalize_text(file_bytes.decode("utf-8", errors="replace"))


def _tokenize(text: str) -> List[str]:
	text = text.lower()
	# keep words and techy tokens like c++, c#, node.js, ci/cd
	tokens = re.findall(r"[a-z0-9][a-z0-9\+\.#/-]*", text)
	return [t for t in tokens if t not in STOPWORDS and len(t) >= 2]


def _bigrams(tokens: List[str]) -> Iterable[str]:
	for i in range(len(tokens) - 1):
		yield f"{tokens[i]} {tokens[i+1]}"


def _term_multiplier(term: str) -> float:
	t = term.lower()
	if t in SKILLS:
		return 2.0
	# simple plural normalization for phrases, e.g. "rest apis" -> "rest api"
	if t.endswith("s") and t[:-1] in SKILLS:
		return 1.8
	# normalize dashes/underscores to space and retry
	norm = t.replace("-", " ").replace("_", " ")
	if norm in SKILLS:
		return 1.6
	return 1.0


def _tfidf_vectors(text_a: str, text_b: str) -> Tuple[Dict[str, float], Dict[str, float], List[str]]:
	tokens_a = _tokenize(text_a)
	tokens_b = _tokenize(text_b)

	# unigrams + bigrams for shallow context
	terms_a = tokens_a + list(_bigrams(tokens_a))
	terms_b = tokens_b + list(_bigrams(tokens_b))

	freq_a = Counter(terms_a)
	freq_b = Counter(terms_b)

	vocab = sorted(list(set(freq_a.keys()) | set(freq_b.keys())))

	# document frequency across two docs
	df: Dict[str, int] = {}
	for term in vocab:
		df_count = int(term in freq_a) + int(term in freq_b)
		df[term] = df_count

	# idf with smoothing
	N = 2
	idf: Dict[str, float] = {t: math.log((N + 1) / (df[t] + 1)) + 1.0 for t in vocab}

	vec_a: Dict[str, float] = {}
	vec_b: Dict[str, float] = {}
	for t in vocab:
		fa = float(freq_a.get(t, 0))
		fb = float(freq_b.get(t, 0))
		if fa > 0:
			vec_a[t] = fa * idf[t] * _term_multiplier(t)
		if fb > 0:
			vec_b[t] = fb * idf[t] * _term_multiplier(t)

	return vec_a, vec_b, vocab


def _cosine(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
	if not vec_a or not vec_b:
		return 0.0
	# dot product
	dot = 0.0
	if len(vec_a) < len(vec_b):
		for k, v in vec_a.items():
			dot += v * vec_b.get(k, 0.0)
	else:
		for k, v in vec_b.items():
			dot += v * vec_a.get(k, 0.0)

	norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
	norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
	if norm_a == 0.0 or norm_b == 0.0:
		return 0.0
	return dot / (norm_a * norm_b)


def _get_top_terms(vec: Dict[str, float], top_n: int = 25) -> List[str]:
	return [t for t, _ in sorted(vec.items(), key=lambda kv: kv[1], reverse=True)[:top_n]]


def _find_skills(text: str) -> List[str]:
	text_lower = text.lower()
	found: List[str] = []
	for skill in SKILLS:
		# Pre-boundary: not preceded by word-ish chars or + # -
		# Post-boundary: end of string, or a non word-ish char, or a dot not followed by an alnum (to allow sentence-ending '.')
		pattern = (
			r"(?<![\w\+\#-])" + re.escape(skill) + r"(?=$|[^A-Za-z0-9\+\#\-]|(?:\.(?![A-Za-z0-9])))"
		)
		if re.search(pattern, text_lower):
			found.append(skill)
	return sorted(list(dict.fromkeys(found)))


def _compute_similarity_and_keywords(resume_text: str, job_text: str) -> Tuple[float, List[str], List[str], List[str]]:
	vec_r, vec_j, vocab = _tfidf_vectors(resume_text, job_text)
	sim = float(_cosine(vec_r, vec_j))
	resume_keywords = _get_top_terms(vec_r, top_n=25)
	job_keywords = _get_top_terms(vec_j, top_n=25)

	resume_text_lower = resume_text.lower()
	missing_keywords = [kw for kw in job_keywords if kw not in resume_text_lower]
	return sim, resume_keywords, job_keywords, missing_keywords


def analyze_resume(resume_text: str, job_description: str) -> Dict:
	resume_text = _normalize_text(resume_text)
	job_description = _normalize_text(job_description)

	similarity, resume_keywords, job_keywords, missing_keywords = _compute_similarity_and_keywords(
		resume_text, job_description
	)

	resume_skills = _find_skills(resume_text)
	job_skills = _find_skills(job_description)
	missing_skills = [s for s in job_skills if s not in resume_skills]
	skills_coverage = float(0.0 if len(job_skills) == 0 else (len(job_skills) - len(missing_skills)) / len(job_skills))

	result: Dict = {
		"similarity": round(similarity, 4),
		"top_resume_keywords": resume_keywords,
		"top_job_keywords": job_keywords,
		"missing_keywords": missing_keywords,
		"resume_skills": resume_skills,
		"job_skills": job_skills,
		"missing_skills": missing_skills,
		"skills_coverage": round(skills_coverage, 4),
		"resume_char_count": len(resume_text),
		"job_char_count": len(job_description),
	}

	result["suggestions"] = _generate_simple_suggestions(result)
	return result


def _generate_simple_suggestions(result: Dict) -> List[str]:
	suggestions: List[str] = []
	if result.get("similarity", 0.0) < 0.3:
		suggestions.append("Tailor your resume to the job description; include more relevant keywords.")
	if result.get("missing_keywords"):
		missing_preview = ", ".join(result["missing_keywords"][:8])
		suggestions.append(f"Consider adding relevant context around: {missing_preview}.")
	if result.get("missing_skills"):
		missing_skills_preview = ", ".join(result["missing_skills"][:8])
		suggestions.append(f"Highlight experience or training for: {missing_skills_preview}.")
	if result.get("resume_char_count", 0) > 12000:
		suggestions.append("Your resume seems long; consider condensing to 1-2 pages with focused bullet points.")
	return suggestions


def maybe_generate_llm_suggestions(resume_text: str, job_description: str, model: Optional[str] = None) -> str:
	use_openai = os.getenv("RESANALYZER_USE_OPENAI", "0") == "1"
	api_key = os.getenv("OPENAI_API_KEY")
	if not (use_openai and api_key):
		raise RuntimeError("OpenAI not enabled. Set RESANALYZER_USE_OPENAI=1 and OPENAI_API_KEY.")

	model_name = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
	from openai import OpenAI  # imported lazily

	client = OpenAI(api_key=api_key)
	prompt = (
		"You are an expert resume coach. Given a resume and a job description, provide a concise, actionable, 5-bullet list "
		"of improvements that will materially increase the candidate's match. Focus on missing impact metrics, relevant keywords, "
		"skill gaps, and phrasing. Keep it under 120 words."
	)
	messages = [
		{"role": "system", "content": prompt},
		{"role": "user", "content": f"Resume:\n{resume_text}\n\nJob Description:\n{job_description}"},
	]
	resp = client.chat.completions.create(model=model_name, messages=messages, temperature=0.2, max_tokens=220)
	return resp.choices[0].message.content.strip() if resp and resp.choices else ""