# Resume parser and job recommendation agent

Define the problem → design the agent (roles, tools, memory, planning approach) → implement it → test and evaluate it → report and demo

## 1. Define the problem

A job seeker comparing several postings needs to know which roles match their resume, which requirements lack evidence, and what to review before applying. A recruiter may want to compare several resumes against the same posting. Manually comparing different layouts, skill abbreviations, and overlapping work dates makes these tasks difficult.

The agent accepts pasted text, TXT files, and text-based PDFs. It produces structured candidate records, ranked job matches, and a breakdown of the evidence behind each score. When no posting is supplied, it suggests roles from 11 example profiles.

Success means a user can trace a score to the skills and dates in the source, see when extraction failed, and compare roles without re-entering the resume. A score is a review aid. It cannot establish competence or predict hiring outcomes.

## 2. Design the agent

### Roles and tools

One Python agent coordinates these responsibilities. Each role describes a processing step within the same application.

| Role | Responsibility | Tools |
| --- | --- | --- |
| Reader | Extract text and flag unreadable files | Python, pypdf |
| Extractor | Identify resume fields and job requirements | Qwen 3.5 9B through Ollama, JSON schemas, local extraction rules |
| Verifier | Check proposed fields against source text and compute work duration | Regular expressions, skill aliases, date interval merging |
| Recommender | Compare each resume with eligible roles and explain gaps | Weighted Python scoring and sorting |
| Presenter | Show results, change the selected job, and export records | Streamlit, pandas, JSON, CSV |

### Memory

Streamlit session state keeps parsed candidates, source text, job requirements, rankings, warnings, and run details across dashboard interactions. This lets users switch comparisons without asking the model to parse the same resume again. The application has no long-term candidate database or learning loop. Downloads create separate copies. Resume and posting text go to the configured model server when AI extraction is enabled.

### Planning approach

The agent follows a fixed workflow with conditional branches.

1. Read each posting once. Skip descriptions with no recognized scoring criteria and show a warning.
2. Read each resume. Skip unreadable inputs and continue with the remaining files.
3. Use the configured model when available. Fall back to local rules when AI is disabled or unavailable.
4. Verify fields and merge overlapping work intervals.
5. Rank supplied postings. If the job input was blank, use built-in profiles that share at least one required skill with the resume.
6. Present results for human review. The agent does not submit applications or make hiring decisions.

## 3. Implement it

| File | Implementation |
| --- | --- |
| [app.py](app.py) | Input handling, model selection, session state, dashboard, and downloads |
| [agent/llm.py](agent/llm.py) | Ollama and OpenAI-compatible clients, schema requests, and JSON retries |
| [agent/resume.py](agent/resume.py) | Resume and job parsing, verification, date calculations, scoring, and ranking |
| [agent/rules.py](agent/rules.py) | Offline extraction, skill vocabulary, and role profiles |
| [agent/charts.py](agent/charts.py) | Dashboard charts |
| [agent/samples.py](agent/samples.py) | Sample resume and posting for the walkthrough |

### Worked scoring example

The Backend Engineer sample illustrates how the score is calculated.

| Component | Evidence | Points |
| --- | --- | ---: |
| Required skills | Python, SQL, Docker, and REST APIs found. Kubernetes missing. | 4/5 × 60 = 48 |
| Preferred skills | AWS found. Terraform missing. | 1/2 × 15 = 7.5 |
| Experience | Dated work history covers at least the five years requested. | 1 × 25 = 25 |
| Total | Python rounds 80.5 to the nearest even integer. | **80/100** |

When a component is absent, the scorer divides the points earned by the total available weight and converts the result to a percentage. A perfect score on a short posting may therefore reflect very few criteria.

## 4. Test and evaluate it

Run both commands from the project root after completing the [local setup](README.md#run-locally).

```bash
python tests/test_pipeline.py
python -m unittest discover -s tests
```

| Check | Observed result |
| --- | --- |
| [Pipeline checks](tests/test_pipeline.py) with simulated model output | Passed. Checked contact extraction, unsupported fields, overlapping dates, skills, and scoring. |
| [Recommendation and dashboard tests](tests/test_recommendations.py) | All three passed. Covered offline ranking, field verification, switching postings, skipping unrecognized descriptions, and role suggestions. |
| Streamlit demo with two simulated candidates | Passed. Candidate B scored 85% and Ahmad Adil scored 55% for the demo posting. |
| Local Qwen 3.5 9B walkthrough using the built-in sample | Returned two jobs, four of five required skills, and an 80% match. The first run omitted location, headline, and profile link. Requiring those fields in the schema recovered them on the repeat run. |

These checks establish behavior on a small set of examples. They do not measure accuracy across occupations or resume formats. Keyword matching can count a negated skill, and the model sees only the first 9,000 characters of each input. Image-only PDFs require OCR outside the app.

For a broader evaluation, collect consented, anonymized resumes and postings with human-reviewed labels. Compare local rules and Qwen on the same held-out examples. Measure skill precision and recall, absolute error in years of experience, and the fraction of the top three recommendations judged relevant. Record failures separately for each format and occupation.

## 5. Report and demo

**Main finding.** On the built-in sample, the agent identified Kubernetes as the missing required skill and Terraform as the missing preference. The score breakdown lets the user see why these gaps have different effects.

### Live walkthrough

1. From the project root, run `streamlit run app.py`. Select Ollama and `qwen3.5:9b` for the model demonstration.
2. Click **Try a sample**, then **Parse resumes**. Review the contact details, employment dates, and skill gaps against the worked example.
3. Append the following block to the job description, including the separator, and parse again.

   ```text
   ---
   Frontend Developer
   Required: HTML, CSS, React, JavaScript.
   Preferred: TypeScript.
   ```

4. Compare the rankings. The sample lists JS, which the matcher recognizes as JavaScript. Switch the selected posting to inspect its missing skills.
5. Clear the job descriptions and parse again to show suggested roles. Open the JSON tab and download the results.

### Repeatable classroom demo

Run `streamlit run tests/demo_app.py` to open a preloaded comparison with simulated model output. Open **All candidates** and compare Candidate B with Ahmad Adil. This demo uses a different posting from the live walkthrough, so Ahmad Adil's score differs. Use it to demonstrate the dashboard independently of model availability.
