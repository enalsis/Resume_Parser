"""Seeds fake parsed resumes (no LLM) and runs the real app.py. For manual and automated UI checks."""
import runpy
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

if "cands" not in st.session_state:
    from agent.resume import ResumeAgent
    from test_pipeline import RESUME, FakeLLM

    agent = ResumeAgent(FakeLLM())
    job = agent.parse_job("Backend Engineer. Required: Python, SQL, Kubernetes, Rust. Nice to have: AWS. 5+ years experience.")
    a = agent.parse("ahmad_adil.txt", RESUME)
    b = agent.parse("candidate_b.txt", RESUME.replace("Ahmad Adil", "Candidate B").replace("ahmad.adil", "candidate.b").replace("SQL, Docker", "Kubernetes, Rust"))
    for c in (a, b):
        agent.score(c, job)
    st.session_state.update(cands=[a, b], jobs=[job], submitted_jd="", recommendations=[agent.recommend(c, [job]) for c in (a,b)], made=datetime.now(), model_used="Demo · fake")
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
