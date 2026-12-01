"""Automated tests for SeniorShield FastAPI backend and verdict parser."""

import unittest
from fastapi.testclient import TestClient

from backend.main import app
from backend.parser import parse_model_output


class TestParser(unittest.TestCase):
    def test_parses_strict_scam_output(self) -> None:
        raw = (
            "[SCAM] Banks never ask for KYC updates through random text links. "
            "Do not click the link and delete this message."
        )
        parsed = parse_model_output(raw)
        self.assertEqual(parsed.verdict, "SCAM")
        self.assertIn("KYC", parsed.explanation)
        self.assertIn("delete this message", parsed.action_step)

    def test_parses_strict_safe_output(self) -> None:
        raw = (
            "[SAFE] This is a standard delivery update with no request for money or OTPs. "
            "You can check your order calmly."
        )
        parsed = parse_model_output(raw)
        self.assertEqual(parsed.verdict, "SAFE")
        self.assertIn("delivery update", parsed.explanation)
        self.assertIn("check your order", parsed.action_step)


class TestApiEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_root_serves_html(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("SeniorShield Checker", res.text)

    def test_health_endpoint(self) -> None:
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn(data["effective_mode"], ("demo", "hf_api", "local_peft"))

    def test_analyze_scam_with_base_comparison(self) -> None:
        res = self.client.post(
            "/analyze-message",
            json={
                "message": "URGENT: Your SBI KYC expired. Click http://fake-kyc.xyz now!",
                "compare_base": True,
                "mode": "demo",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["finetuned"]["verdict"], "SCAM")
        self.assertTrue(data["finetuned"]["has_strict_tag"])
        self.assertIsNotNone(data["base_model"])
        self.assertFalse(data["base_model"]["has_strict_tag"])

    def test_analyze_legitimate_link_edge_case(self) -> None:
        res = self.client.post(
            "/analyze-message",
            json={
                "message": "Your Amazon order #408-9921 is out for delivery. Track at https://www.amazon.in/orders",
                "compare_base": False,
                "mode": "demo",
            },
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["finetuned"]["verdict"], "SAFE")
        self.assertIsNone(data["base_model"])

    def test_rejects_blank_message(self) -> None:
        res = self.client.post("/analyze-message", json={"message": "   "})
        self.assertEqual(res.status_code, 422)


if __name__ == "__main__":
    unittest.main()
