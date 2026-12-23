"""Small synthetic diagnostic for skill evidence, independent of LLM extraction."""
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.resume import ResumeAgent

# A positive label requires an affirmative claim of skill or use.
CASES = [
    ("Skills: Python, SQL", "Python", True),
    ("Built reports with SQL", "SQL", True),
    ("Maintained Docker images", "Docker", True),
    ("Skills: JS", "JavaScript", True),
    ("Deployed on K8s", "Kubernetes", True),
    ("Managed Postgres databases", "PostgreSQL", True),
    ("Built services on Amazon Web Services", "AWS", True),
    ("Used Py to automate reports", "Python", True),
    ("Skills: JavaScript", "Java", False),
    ("Skills: MySQL", "SQL", False),
    ("Skills: C++", "C", False),
    ("python@example.com", "Python", False),
    ("No experience with Kubernetes", "Kubernetes", False),
    ("Planning to learn Rust", "Rust", False),
    ("Skills: Excel", "Docker", False),
    ("Skills: React", "Angular", False),
]


def evaluate():
    agent = ResumeAgent()
    counts = {name: dict(TP=0, FP=0, TN=0, FN=0) for name in ("literal", "agent")}
    for snippet, skill, expected in CASES:
        candidate = agent.parse("case.txt", "Sample Person\n" + snippet)
        job = dict(title="Probe", required=[skill], preferred=[], min_years=0)
        predictions = {
            "literal": bool(re.search(r"(?<![\w+#])" + re.escape(skill) + r"(?![\w+#])", snippet, re.I)),
            "agent": bool(agent.score(candidate, job)["matched_required"]),
        }
        for name, positive in predictions.items():
            counts[name][("T" if positive == expected else "F") + ("P" if positive else "N")] += 1
            if positive != expected:
                print(name, skill, snippet)
    for name, c in counts.items():
        tp = c["TP"]
        print(name, c, "precision %.1f%% recall %.1f%% F1 %.1f%%" % (
            100*tp/(tp+c["FP"]), 100*tp/(tp+c["FN"]), 200*tp/(2*tp+c["FP"]+c["FN"])))


if __name__ == "__main__":
    evaluate()
