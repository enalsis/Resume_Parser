"""Resume parser agent dashboard. Run: streamlit run app.py   (needs Streamlit >= 1.67)"""
import json
import re
from datetime import datetime

import pandas as pd
import streamlit as st

from agent import charts
from agent import samples
from agent.llm import PROVIDERS, RECOMMENDED, SUGGESTED_MODELS, make_llm
from agent.resume import Candidate, ResumeAgent, extract_text

st.set_page_config(page_title="Resume parser agent", page_icon=":material/badge:", layout="wide")
BADGE = {"Strong fit": "green", "Possible fit": "orange", "Weak fit": "red"}


@st.cache_data(ttl=10, show_spinner=False)
def installed_models(provider: str, host: str) -> list[str]:
    return make_llm(provider, "", host).list_models()


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    use_ai = st.toggle("Use AI extraction", value=True)
    llm = None
    model_used = "Local rules"
    if not use_ai:
        st.caption("Offline mode recognizes common skills, contacts and dated roles. Enable AI for more detailed work history and education.")
    else:
        st.header("AI model")
        provider = st.selectbox("Provider", list(PROVIDERS), help="Ollama is the simplest. LM Studio, llama.cpp and vLLM use the OpenAI-compatible option.")
        host = st.text_input("Server address", PROVIDERS[provider][1], key=f"host_{provider}")
        options = installed_models(provider, host) or SUGGESTED_MODELS
        default = next((m for m in RECOMMENDED if m in options), options[0])        # best installed recommended model
        model = st.selectbox("Model", options, index=options.index(default), accept_new_options=True, key=f"model_{provider}",
                             help="Models installed on your server. Type a name to use another one.")
        llm = make_llm(provider, model or default, host)
        ok, msg = llm.status()
        if ok:
            st.success("Model is ready", icon=":material/check_circle:")
        else:
            st.warning(msg, icon=":material/error:")
        with st.expander("Which model is best?"):
            st.markdown("Resume text is sent to the selected server. Use localhost for local processing.")
            for m, why in RECOMMENDED.items():
                st.markdown(f"- `{m}` — {why}")
            st.caption("Install one with `ollama pull qwen3.5:9b`.")

        if ok:
            model_used = f"{provider} · {model}"
        else:
            llm = None
            st.info("Local rules will be used while the model is unavailable.")

# ---------------------------------------------------------------- input
st.title(":material/badge: Resume parser agent")
st.caption("Find role ideas from a resume or compare job descriptions against your skills and work history.")

with st.container(border=True):
    st.button("Try a sample", icon=":material/science:", on_click=lambda: st.session_state.update(pasted=samples.RESUME, jd=samples.JOB),
              help="Fills in an example resume and job description.")
    a, b = st.columns(2)
    files = a.file_uploader("Resumes (TXT or PDF)", type=["txt", "pdf"], accept_multiple_files=True,
                            help="Upload one or many. Scanned (image-only) PDFs are not supported.")
    pasted = a.text_area("…or paste resume text", height=100, key="pasted", placeholder="Paste a resume here")
    jd = b.text_area("Job descriptions (optional)", height=230, key="jd",
                     help="Separate postings with --- on its own line. Leave blank for illustrative role suggestions.", placeholder="Paste a job description to get a match % for each candidate.\ne.g. 3+ years Python, SQL, Docker. Nice to have: AWS.")
    run = st.button("Parse resumes", type="primary", icon=":material/play_arrow:",
                    disabled=not (files or pasted.strip()))

if run:
    inputs = [(f.name, f.getvalue()) for f in files or []]
    if pasted.strip():
        inputs.append(("pasted_resume.txt", pasted.encode()))
    agent = ResumeAgent(llm)
    cands: list[Candidate] = []
    with st.status("Parsing…", expanded=True) as status:
        jobs, notices = [], []
        for block in re.split(r"(?m)^[ \t]*---+[ \t]*\r?$", jd):
            if block.strip():
                job = agent.parse_job(block)
                if job["required"] or job["preferred"] or job["min_years"]:
                    jobs.append(job)
                else:
                    notices.append(f"Skipped {job['title']} because no skills or minimum years were recognized.")
        recommendations = []
        for i, (fname, data) in enumerate(inputs, 1):
            st.write(f"[{i}/{len(inputs)}] Parsing {fname}…")
            try:
                text = extract_text(data, fname)
            except Exception as e:  # noqa: BLE001 - corrupt/encrypted PDF
                notices.append(f"Skipped {fname} ({type(e).__name__}).")
                continue
            if not text.strip():
                notices.append(f"No readable text in {fname}. Scanned PDFs need OCR.")
                continue
            c = agent.parse(fname, text)
            recommendations.append(agent.recommend(c, jobs if jd.strip() else None))
            cands.append(c)
        status.update(label="Done", state="complete", expanded=False)
    st.session_state.update(cands=cands, jobs=jobs, recommendations=recommendations, notices=notices,
                            made=datetime.now(), model_used=model_used, submitted_jd=jd)

for notice in st.session_state.get("notices", []):
    st.warning(notice)
cands = st.session_state.get("cands")
if not cands:
    st.info("Upload or paste a resume and press **Parse resumes** to see recommendations.")
    st.stop()
jobs = st.session_state.jobs
rankings = st.session_state.recommendations
job = None
if jobs:
    index = st.selectbox("Compare candidates for", range(len(jobs)),
                         format_func=lambda i: f"{i+1}. {jobs[i]['title']} · {jobs[i]['extraction']}")
    job = jobs[index]
    for candidate in cands:
        ResumeAgent().score(candidate, job)
if jd != st.session_state.submitted_jd:
    st.info("Showing previous results. Parse again to apply edited job descriptions.")
scored = job is not None

# ---------------------------------------------------------------- table of all candidates
rows = []
for c in cands:
    d = c.data
    rows.append({"name": d["name"], "file": c.filename, "email": d["email"], "phone": d["phone"], "location": d["location"],
                 "years": d["years_experience"], "skills": len(d["skills"]), "jobs": len(d["experience"]),
                 "score": c.fit["score"] if c.fit else None, "fit": c.fit["label"] if c.fit else ""})
df = pd.DataFrame(rows)
df["candidate_id"] = df.index + 1
if scored:
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
by_name = {f"{i}. {r['name']} · {r['file']}": c for i, (r, c) in enumerate(zip(rows, cands), 1)}

head = st.columns([5, 2], vertical_alignment="center")
head[0].subheader(f"{len(cands)} resume{'s' if len(cands) != 1 else ''}" + (f" · scored for {job['title']}" if scored else ""))
head[0].caption(f"Parsed {st.session_state['made']:%d %b %Y, %H:%M} · {st.session_state['model_used']}")
export = {"job": job, "candidates": [{"file": c.filename, **c.data, "fit": c.fit, "recommendations": ranking} for c, ranking in zip(cands, rankings)]}
head[1].download_button("Download all JSON", json.dumps(export, indent=2), "resumes.json", "application/json",
                        type="primary", icon=":material/data_object:", width="stretch")

k = st.columns(4)
k[0].metric("Candidates", len(df), border=True, height="stretch")
if scored:
    k[1].metric("Best match", f"{int(df['score'].max())}%", df.iloc[0]["name"], delta_color="off", border=True, height="stretch")
    k[2].metric("Strong fits", int((df["fit"] == "Strong fit").sum()), border=True, height="stretch")
    k[3].metric("Average match", f"{df['score'].mean():.0f}%", border=True, height="stretch")
else:
    k[1].metric("Avg experience", f"{df['years'].mean():.1f} yrs", border=True, height="stretch")
    k[2].metric("Avg skills found", f"{df['skills'].mean():.0f}", border=True, height="stretch")
    k[3].metric("With email", int((df["email"] != "").sum()), border=True, height="stretch")

tab_cand, tab_over, tab_json, tab_tech = st.tabs(["Candidate match" if scored else "Candidate", "All candidates", "JSON", "Technical details"])

# ================================================================ overview
selected_from_chart = None
with tab_over:
    if scored:
        c1, c2 = st.columns([1.3, 1])
        with c1, st.container(border=True):
            st.markdown("**Match % per candidate**")
            ev = st.echarts_chart(charts.ranking(df.assign(name=df["name"] + " (" + df["file"] + ")")), height=max(240, 44 * len(df) + 40),
                                  key="rank", on_select="rerun", alt="Candidates ranked by fit score")
            idx = [i for g in (ev.selection.selected or []) for i in g.get("data_indices", [])]
            order = df.sort_values("score", kind="stable").reset_index(drop=True)
            if idx and idx[0] < len(order):
                r = order.iloc[idx[0]]
                selected_from_chart = f"{r['candidate_id']}. {r['name']} · {r['file']}"
                st.caption(f"Selected: {r['name']}. Open the Candidate tab for details.")
            else:
                st.caption("Click a bar to select a candidate.")
        with c2, st.container(border=True):
            st.markdown("**Required skills matched**")
            sm = pd.DataFrame([{"name": c.data["name"] + f" ({c.filename})", "matched": len(c.fit["matched_required"]),
                                "missing": len(c.fit["missing_required"])} for c in cands if c.fit])
            st.echarts_chart(charts.skills_match(sm), height=max(240, 44 * len(sm) + 60), alt="Matched and missing required skills per candidate")
        st.markdown(f"**Job:** {job['title']} · required: {', '.join(job['required']) or 'none found'}"
                    + (f" · preferred: {', '.join(job['preferred'])}" if job["preferred"] else "")
                    + (f" · {job['min_years']:g}+ years" if job["min_years"] else ""))
    else:
        c1, c2 = st.columns(2)
        with c1, st.container(border=True):
            st.markdown("**Years of experience**")
            st.echarts_chart(charts.hbar(df.assign(name=df["name"] + " (" + df["file"] + ")"), "name", "years"), height=max(240, 44 * len(df) + 40),
                             alt="Years of experience per candidate")
        with c2, st.container(border=True):
            st.markdown("**Most common skills**")
            sk = pd.Series([s.title() if s.islower() else s for c in cands for s in c.data["skills"]]).value_counts().head(12)
            if len(sk):
                st.echarts_chart(charts.hbar(pd.DataFrame({"skill": sk.index, "count": sk.values}), "skill", "count"), height=340,
                                 alt="Most common skills across resumes")
            else:
                st.caption("No skills found.")
        st.caption("Add a job description and parse again to get a match % and a ranking.")
    st.dataframe(df.rename(columns=str.title), hide_index=True, alt="All candidates",
                 column_config={"Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d")} if scored else None)
    st.download_button("Download table (CSV)", df.to_csv(index=False), "candidates.csv", "text/csv", icon=":material/table:")

# ================================================================ one candidate
with tab_cand:
    keys = list(by_name)
    start = keys.index(selected_from_chart) if selected_from_chart in keys else 0
    pick = st.selectbox("Candidate", keys, index=start)
    c = by_name[pick]
    d = c.data
    ranking = rankings[keys.index(pick)]
    if ranking:
        st.subheader("Recommended jobs" if jobs else "Suggested roles")
        st.caption("Ranked by coverage of the supplied descriptions." if jobs else
                   "Illustrative skill profiles, not live vacancies. Only roles with a required skill in common appear.")
        table = [{"Role": r["job"]["title"], "Match": r["score"],
                  "Required skills found": ", ".join(r["matched_required"]) or "—",
                  "Required skills not found": ", ".join(r["missing_required"]) or "—",
                  "Preferred skills found": ", ".join(r["matched_preferred"]) or "—",
                  "Years short": r["years_gap"]} for r in ranking]
        st.dataframe(table, hide_index=True, alt="Ranked roles and skill gaps",
                     column_config={"Match": st.column_config.ProgressColumn(format="%d%%", min_value=0, max_value=100)})
    elif not st.session_state.submitted_jd.strip():
        st.info("No required skills matched the built-in roles. Try pasting relevant job descriptions.")
    top = st.columns([3, 1.4], vertical_alignment="top")
    with top[0]:
        st.markdown(f"### {d['name']}")
        if d["headline"]:
            st.write(d["headline"])
        info = [x for x in (d["email"], d["phone"], d["location"]) if x]
        st.caption(" · ".join(info) or "No contact details found")
        if d["links"]:
            st.caption(" · ".join(d["links"]))
        st.caption(f"{d['years_experience']:g} years of experience (overlaps not double counted) · file: {c.filename}")
        for w in c.warnings:
            st.warning(w, icon=":material/warning:")
    if c.fit:
        f = c.fit
        with top[1], st.container(border=True):
            st.metric(f"Match for {job['title']}", f"{f['score']}%", f["label"], delta_color="off")
            st.progress(f["score"] / 100)
    if c.fit:
        with st.container(border=True):
            st.markdown(f"#### How well does {d['name']} match this job?")
            st.write(f["verdict"])
            g1, g2, g3 = st.columns(3)
            with g1:
                st.markdown("**Required skills**")
                st.caption(f"{len(f['matched_required'])} of {len(job['required'])} found in the resume")
                if f["matched_required"]:
                    st.markdown(" ".join(f":green-badge[:material/check: {x}]" for x in f["matched_required"]))
                if f["missing_required"]:
                    st.markdown(" ".join(f":red-badge[:material/close: {x}]" for x in f["missing_required"]))
                if not job["required"]:
                    st.caption("No required skills were found in the job description.")
            with g2:
                st.markdown("**Experience**")
                if job["min_years"]:
                    st.caption(f"Has {f['years']:g} years · job wants {job['min_years']:g}+ years")
                    st.progress(min(1.0, f["years"] / job["min_years"]))
                    st.markdown(f":red[{f['years_gap']:g} years short]" if f["years_gap"] else ":green[Enough experience]")
                else:
                    st.caption(f"Has {f['years']:g} years. The job description does not state a minimum.")
            with g3:
                st.markdown("**Nice-to-have skills**")
                if job["preferred"]:
                    st.caption(f"{len(f['matched_preferred'])} of {len(job['preferred'])} found")
                    st.markdown(" ".join(f":green-badge[{x}]" for x in f["matched_preferred"]) + " " +
                                " ".join(f":gray-badge[{x}]" for x in f["missing_preferred"]))
                else:
                    st.caption("None listed in the job description.")
            if f["to_do"]:
                st.markdown("**Gaps to review**")
                for t in f["to_do"]:
                    st.markdown(f"- {t}")
            st.caption(f["rationale"])
    l, r = st.columns([1.4, 1])
    with l, st.container(border=True):
        st.markdown("**Experience**")
        if not d["experience"]:
            st.caption("None confirmed in the text.")
        for j in d["experience"]:
            when = " – ".join(x for x in (j["start"], j["end"]) if x)
            st.markdown(f"**{j['title'] or 'Role'}** · {j['company']}" + (f"  \n:small[{when}]" if when else ""))
            for h in j["highlights"][:5]:
                st.markdown(f"- {h}")
    with r:
        with st.container(border=True):
            st.markdown("**Skills**")
            st.write(", ".join(d["skills"]) or "None confirmed in the text.")
        with st.container(border=True):
            st.markdown("**Education**")
            for e in d["education"] or []:
                st.markdown(f"**{e['school']}**  \n:small[{', '.join(x for x in (e['degree'], e['field'], e['year']) if x)}]")
            if not d["education"]:
                st.caption("None confirmed in the text.")
        if d["certifications"] or d["languages"]:
            with st.container(border=True):
                if d["certifications"]:
                    st.markdown("**Certifications**  \n" + "  \n".join(d["certifications"]))
                if d["languages"]:
                    st.markdown("**Languages**  \n" + ", ".join(d["languages"]))
    st.download_button("Download this candidate (JSON)", json.dumps({"file": c.filename, **d, "fit": c.fit}, indent=2), f"{d['name'] or 'candidate'}.json",
                       "application/json", icon=":material/data_object:", key=f"dl_{pick}")

# ================================================================ JSON
with tab_json:
    st.caption("Review extracted fields and ranked roles against the source text.")
    st.json(export, expanded=2)

# ================================================================ technical
with tab_tech:
    prop = sum(c.stats["proposed"] for c in cands)
    kept = sum(c.stats["kept"] for c in cands)
    t = st.columns(3)
    t[0].metric("Fields checked", prop, border=True)
    t[1].metric("Confirmed in the text", kept, border=True)
    t[2].metric("Confirmation rate", f"{100 * kept / prop:.0f}%" if prop else "n/a", border=True)
    with st.expander("How it works", expanded=True):
        st.markdown("`read TXT/PDF → extract fields → regex finds email/phone → each skill, company, school, quote must appear in the resume → "
                    "years of experience computed from dates → match % = required skills 60% + preferred 15% + experience 25% (weights re-balanced if a part is missing)`")
        st.markdown("Extraction uses local rules or the selected model. matching and scoring are plain code, so the same input gives the same score.")
    with st.expander("Resume text as read"):
        for c in cands:
            st.markdown(f"**{c.filename}** ({len(c.text):,} characters)")
            st.code(c.text[:3000] or "(empty)", language=None)
