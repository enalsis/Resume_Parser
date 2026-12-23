# Resume parser and job recommendations

[Project report and demo guide](PROJECT_REPORT.md) covers the problem, agent design, implementation, evaluation, and presentation walkthrough.

The Ahmad Adil sample uses fictional contact details, qualifications, and work history.

Upload TXT or text-based PDF resumes or paste text. Press **Try a sample** and then **Parse resumes** for a walkthrough.

- Leave job descriptions blank to explore 11 illustrative role profiles from `agent/rules.py`. These are examples, not live openings. A role needs at least one matching required skill to appear.
- Paste one or more job descriptions to rank them for each resume. Separate descriptions with a line containing only `---`. Select a job above the results to compare candidates.
- Review required and preferred skills, experience gaps, and extraction warnings. Download JSON for all recommendations or CSV for the selected comparison.

## Run locally

Use Python 3.12 or newer. Run these commands in the extracted project folder on Linux or macOS. Install [Ollama](https://ollama.com/) for AI extraction or skip the model download and switch off **Use AI extraction** for local rules.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen3.5:9b
streamlit run app.py
```

The preferred installed model is [Qwen 3.5 9B](https://ollama.com/library/qwen3.5:9b). The Ollama adapter requests schema-constrained JSON with thinking disabled for this model. Choose `qwen3.5:4b` for a smaller download. Installed Qwen 2.5 models and OpenAI-compatible servers are also supported. Resume and job text go to the configured server. Keep the address local for private processing.

Turn off AI extraction to use local rules only. These rules also work when Ollama is unavailable. They recognize contacts, common skills, some date ranges, and labeled languages and certifications. They can combine company and title and do not parse education. Use the model for richer fields.

## Interpretation and limits

Required skills contribute 60%, preferred skills 15%, and experience 25%. Weights are redistributed over available components. Experience uses the union of dated work intervals, capped at today. Missing dates can lower scores. A minimum is estimated from the first numeric year requirement. Unrecognized descriptions are skipped.

Matching checks keywords and common aliases across resume text. A mention can be incidental or negated. Text checks cannot establish proficiency, confirm which dates belong to a role, or distinguish all required and optional qualifications. Different postings can have very different levels of detail. Review the source before making decisions.

Scanned PDFs need OCR first. Only the first 9,000 characters of each input go to the model. Local resume keyword matching uses the full text.

## Tests

```bash
python tests/test_pipeline.py
python -m unittest discover -s tests
python tests/evaluate_matching.py
streamlit run tests/demo_app.py
```

The evaluation script compares the matcher with literal search on 16 synthetic skill examples. The demo script opens a separate preloaded comparison with simulated model responses. Run each Streamlit command separately. The default local URL is http://localhost:8501.
