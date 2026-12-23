"""Offline test: fake LLM, real verification and scoring. Run: python tests/test_pipeline.py"""
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.resume import ResumeAgent, extract_text, parse_ym, years_of_experience  # noqa: E402

RESUME = """Ahmad Adil
ahmad.adil@example.com | +1 (555) 123-4567 | Berlin, Germany
Senior Backend Engineer

EXPERIENCE
Acme Corp - Senior Engineer, Jan 2019 - Present
- Built a Python and Docker based payment service handling 2M requests per day
Globex - Developer, Mar 2016 - Dec 2018
- Maintained SQL reports for finance

EDUCATION
TU Berlin, BSc Computer Science, 2015

SKILLS: Python, SQL, Docker, Git
"""


class FakeLLM:
    def json(self, system, user, schema=None, retries=1):
        if "required_skills" in (schema or {}).get("properties", {}):
            return {"title": "Backend Engineer", "required_skills": ["Python", "SQL", "Kubernetes", "Rust"], "preferred_skills": ["AWS"], "min_years": 0}
        return {"name": "Ahmad Adil", "headline": "Senior Backend Engineer", "location": "Berlin, Germany",
                "skills": ["Python", "SQL", "Docker", "Git", "Haskell"],                       # Haskell is invented
                "experience": [
                    {"company": "Acme Corp", "title": "Senior Engineer", "start": "Jan 2019", "end": "Present",
                     "highlights": ["Built a Python and Docker based payment service handling 2M requests per day", "Led a team of 40 engineers"]},
                    {"company": "Globex", "title": "Developer", "start": "Mar 2016", "end": "Dec 2018", "highlights": []},
                    {"company": "Initech", "title": "Manager", "start": "2010", "end": "2012", "highlights": []}],   # invented job
                "education": [{"school": "TU Berlin", "degree": "BSc", "field": "Computer Science", "year": "2015"},
                              {"school": "MIT", "degree": "PhD", "field": "AI", "year": "2020"}],   # invented school
                "certifications": [], "languages": [], "links": []}

    def chat(self, *a, **k):
        return "Strong Python background. Missing Kubernetes."


def test_parse_and_verify():
    c = ResumeAgent(FakeLLM()).parse("ahmad_adil.txt", RESUME)
    d = c.data
    assert d["email"] == "ahmad.adil@example.com" and d["phone"].startswith("+1")
    assert d["skills"] == ["Python", "SQL", "Docker", "Git"], d["skills"]
    assert [j["company"] for j in d["experience"]] == ["Acme Corp", "Globex"]
    assert d["experience"][0]["highlights"] == ["Built a Python and Docker based payment service handling 2M requests per day"]
    assert [e["school"] for e in d["education"]] == ["TU Berlin"]
    assert c.stats["kept"] < c.stats["proposed"]


def test_years_and_fit():
    assert years_of_experience([{"start": "Jan 2020", "end": "Dec 2020"}, {"start": "Jun 2020", "end": "Jun 2021"}], date(2026, 1, 1)) == 1.4
    assert parse_ym("Present", date(2026, 5, 1)) == (2026, 5)
    agent = ResumeAgent(FakeLLM())
    c = agent.parse("ahmad_adil.txt", RESUME)
    job = agent.parse_job("Backend Engineer. Required: Python, SQL, Kubernetes, Rust. Nice to have: AWS. 5+ years experience.")
    assert job["min_years"] == 5 and job["required"] == ["Python", "SQL", "Kubernetes", "Rust"]
    fit = agent.score(c, job)
    assert fit["matched_required"] == ["Python", "SQL"] and fit["missing_required"] == ["Kubernetes", "Rust"]
    assert 0 < fit["score"] < 75 and fit["components"]["Experience"] == 100


def test_txt_reader():
    assert extract_text("héllo".encode(), "a.txt") == "héllo"


if __name__ == "__main__":
    test_parse_and_verify(); test_years_and_fit(); test_txt_reader()
    print("OK")


def test_plain_advice():
    agent = ResumeAgent(FakeLLM())
    c = agent.parse("ahmad_adil.txt", RESUME)
    fit = agent.score(c, agent.parse_job("Required: Python, SQL, Kubernetes, Rust. Nice to have: AWS. 12+ years experience."))
    assert fit["years_gap"] > 0 and any("Kubernetes" in t for t in fit["to_do"]) and any("more year" in t for t in fit["to_do"])
    assert "matches" in fit["verdict"]


if __name__ == "__main__":
    test_plain_advice()
    print("OK2")
