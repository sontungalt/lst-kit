import tempfile
import unittest
from pathlib import Path

from anyharness.skills import load_skills
from tests.helpers import make_worker

PACK = {
    "roblox-rojo",
    "roblox-lune",
    "roblox-selene",
    "game-vfx",
    "game-models",
    "game-shaders",
}


class SkillTests(unittest.TestCase):
    def test_pack_lists_names_without_bodies(self):
        index = load_skills([])
        self.assertTrue(PACK <= set(index.names()))
        catalog = index.catalog()
        self.assertIn("roblox-rojo:", catalog)
        self.assertNotIn("rojo serve", catalog)
        self.assertNotIn("process.exec", catalog)
        body = index.get("roblox-rojo").body
        self.assertIn("rojo serve", body)

    def test_user_skill_overrides_and_body_loads_on_demand(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "demo"
            folder.mkdir()
            (folder / "SKILL.md").write_text(
                "---\nname: demo\ndescription: When to use the demo skill\n---\nSECRET_BODY_LINE\n",
                encoding="utf-8",
            )
            plain = root / "plain-skill"
            plain.mkdir()
            (plain / "SKILL.md").write_text("# No frontmatter\nPLAIN_BODY\n", encoding="utf-8")
            index = load_skills([root], include_bundled=False)
            self.assertEqual(index.get("demo").description, "When to use the demo skill")
            self.assertEqual(index.get("plain-skill").description, "(no description)")
            self.assertNotIn("SECRET_BODY_LINE", index.catalog())

            provider_worker = make_worker(
                "w",
                ['TOOL load_skill\nARGS {"name": "demo"}', "FINAL\nused it"],
                root,
                skills=index,
            )
            provider_worker.run("use the demo skill")
            first = provider_worker.provider.calls[0]["messages"][0].content
            later = "\n".join(
                message.content for message in provider_worker.provider.calls[1]["messages"]
            )
            self.assertIn("When to use the demo skill", first)
            self.assertNotIn("SECRET_BODY_LINE", first)
            self.assertIn("SECRET_BODY_LINE", later)

    def test_same_name_first_path_wins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "roblox-rojo"
            folder.mkdir()
            (folder / "SKILL.md").write_text(
                "---\nname: roblox-rojo\ndescription: OVERRIDE ME\n---\ncustom\n",
                encoding="utf-8",
            )
            index = load_skills([root])
        self.assertEqual(index.get("roblox-rojo").description, "OVERRIDE ME")


if __name__ == "__main__":
    unittest.main()
