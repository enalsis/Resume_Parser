import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest

from agent import samples
from agent.llm import OllamaLLM
from agent.resume import ResumeAgent, parse_ym


class Recommendations(unittest.TestCase):
    def test_local(self):
        agent = ResumeAgent()
        candidate = agent.parse("sample.txt", samples.RESUME)
        self.assertEqual(len(candidate.data["experience"]), 2)
        self.assertEqual(agent.recommend(candidate)[0]["job"]["title"], "Backend engineer")
        jobs = [agent.parse_job(text) for text in ["Required: Rust", samples.JOB, "unknown"]]
        first, second = agent.recommend(candidate, jobs)
        self.assertEqual(first["missing_required"], ["Kubernetes"])
        self.assertEqual(first["missing_preferred"], ["Terraform"])
        self.assertEqual(second["score"], 0)
        self.assertIsNone(candidate.fit)

    def test_verification(self):
        model = OllamaLLM()
        with patch.object(model, "json", return_value={
            "experience": [{"title": "Engineer", "company": "Invented"}],
            "education": [{"school": "College", "degree": "PhD"}],
            "headline": "CEO", "skills": 42,
        }):
            data = ResumeAgent(model).parse("a", "Ahmad Adil\nEngineer 2020-02 - 2022-02\nCollege").data
        self.assertEqual(data["phone"], "")
        self.assertEqual(data["experience"][0]["company"], "")
        self.assertEqual(data["education"][0]["degree"], "")
        self.assertEqual(data["headline"], "")
        self.assertEqual(parse_ym("2020-09"), (2020, 9))

    def test_dashboard(self):
        with patch("agent.llm.OllamaLLM.status", return_value=(False, "Offline")), patch("agent.llm.OllamaLLM.list_models", return_value=[]):
            app = AppTest.from_file("../app.py").run()
            app.toggle[0].set_value(False).run()
            app.button[0].click().run()
            app.text_area(key="jd").set_value(samples.JOB + "\n---\nCloud\nRequired: Kubernetes\n---\nUnknown").run()
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.session_state.jobs), 2)
            self.assertEqual(len(app.session_state.notices), 1)
            app.selectbox[0].set_value(1).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state.cands[0].fit["score"], 0)
            app.text_area(key="jd").set_value("").run()
            app.button[1].click().run()
            self.assertFalse(app.exception)
            self.assertTrue(app.session_state.recommendations[0])
