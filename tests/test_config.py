import os
import unittest
from pathlib import Path

from anyharness.config import load_config

ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_repo_config(self):
        old = os.environ.pop("OLLAMA_HOST", None)
        try:
            config = load_config(ROOT / "anyharness.toml")
        finally:
            if old is not None:
                os.environ["OLLAMA_HOST"] = old
        self.assertEqual(config.provider, "ollama")
        self.assertEqual(config.model, "llama3.2")
        self.assertEqual(config.providers["ollama"].kind, "openai")
        self.assertEqual(config.providers["ollama"].base_url, "http://127.0.0.1:11434/v1")
        self.assertEqual(config.providers["anthropic"].kind, "anthropic")
        self.assertEqual(config.providers["anthropic"].api_key_env, "ANTHROPIC_API_KEY")
        self.assertEqual(config.providers["gemini"].kind, "gemini")
        self.assertEqual(config.providers["xai"].kind, "openai")
        self.assertTrue(config.providers["xai"].base_url.startswith("https://api.x.ai"))

    def test_ollama_host_overrides_base_url(self):
        old = os.environ.get("OLLAMA_HOST")
        os.environ["OLLAMA_HOST"] = "http://10.0.0.8:11434"
        try:
            config = load_config(ROOT / "anyharness.toml")
        finally:
            if old is None:
                os.environ.pop("OLLAMA_HOST", None)
            else:
                os.environ["OLLAMA_HOST"] = old
        self.assertEqual(config.providers["ollama"].base_url, "http://10.0.0.8:11434/v1")


if __name__ == "__main__":
    unittest.main()
