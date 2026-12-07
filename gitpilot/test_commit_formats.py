"""Tests for custom commit formats (%filename% ...), generic-message filtering, content peeks, tags and the new tools.
Run:  python -m unittest tests.test_commit_formats -v     (no internet, no AI, no GitHub needed)"""
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("GITPILOT_HOME", tempfile.mkdtemp(prefix="gitpilot-test-"))

from gitpilot import commit, gitops, publish as pub, tools  # noqa: E402


class FakeLLM:
    available = True

    def __init__(self, subjects):
        self.subjects, self.prompts = subjects, []

    def chat(self, messages, **kw):
        self.prompts.append(messages[0]["content"])
        n = len(self.subjects)
        return '{"commits":[' + ",".join(f'{{"id":{i},"subject":"{s}","body":"- does a thing"}}' for i, s in enumerate(self.subjects)) + "]}"


class TemplateTests(unittest.TestCase):
    def test_example_from_the_request(self):
        g = commit.plan_commits([("A", "example.txt")], template="%filename% to %format% File", fmt="Draft")
        self.assertEqual(g[0].subject, "example.txt to Draft File")

    def test_file_placeholder_forces_one_commit_per_file_and_counts(self):
        ch = [("A", "a.txt"), ("A", "src/b.py"), ("M", "c.md")]
        g = commit.plan_commits(ch, template="#%countcommit% %filename%", mode="single", start_count=4)
        self.assertEqual([x.subject for x in g], ["#5 a.txt", "#6 b.py", "#7 c.md"])

    def test_name_variants(self):
        g = commit.plan_commits([("A", "my_cool-file.txt")], template="%name% | %Name% | %ext% | %status%")
        self.assertEqual(g[0].subject, "my_cool-file | My Cool File | txt | Add")
        self.assertEqual(commit.pretty_name("example.txt"), "Example")

    def test_template_without_file_placeholder_keeps_the_grouping(self):
        g = commit.plan_commits([("A", "a.txt"), ("A", "b.txt")], template="Upload %format%", fmt="Draft", mode="single")
        self.assertEqual(len(g), 1)
        self.assertEqual(g[0].subject, "Upload Draft")

    def test_unknown_placeholder_warns_and_stays(self):
        w = []
        g = commit.plan_commits([("A", "a.txt")], template="%filenam% x", warn=w.append)
        self.assertEqual(g[0].subject, "%filenam% x")
        self.assertTrue(w)

    def test_template_beats_ai(self):
        llm = FakeLLM(["feat: something"])
        g = commit.plan_commits([("A", "a.txt")], template="%filename%", llm=llm)
        self.assertEqual(g[0].subject, "a.txt")
        self.assertEqual(llm.prompts, [])


class AIQualityTests(unittest.TestCase):
    def test_generic_messages_are_rejected(self):
        for s in ["chore(repo): initialize repository with meta files", "chore: update files", "feat: various changes"]:
            self.assertTrue(commit.weird(s), s)
        self.assertFalse(commit.weird("docs: add README with install steps"))

    def test_duplicate_subjects_fall_back_to_builtin(self):
        llm = FakeLLM(["docs: add readme notes", "docs: add readme notes"])
        w = []
        g = commit.plan_commits([("A", "README.md"), ("A", "src/a.py")], llm=llm, mode="folders", warn=w.append)
        self.assertEqual(len({x.subject for x in g}), 2)

    def test_ai_sees_a_peek_of_text_files_but_never_secrets(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "app.py"), "w").write("def start_server():\n    pass\nTOKEN = 'abcdefghijklmnopqrstuvwxyz0123456789ABCD'\n")
            llm = FakeLLM(["feat: add server entry point"])
            commit.plan_commits([("A", "app.py")], llm=llm, root=d)
            self.assertIn("def start_server", llm.prompts[0])
            self.assertNotIn("abcdefghijklmnop", llm.prompts[0])
            llm2 = FakeLLM(["feat: add server entry point"])
            commit.plan_commits([("A", "app.py")], llm=llm2, root=None)
            self.assertNotIn("def start_server", llm2.prompts[0])


class GitTests(unittest.TestCase):
    def test_commit_count_and_tag(self):
        with tempfile.TemporaryDirectory() as d:
            gitops.init(d)
            gitops.ensure_identity(d, "t", 1)
            self.assertEqual(gitops.commit_count(d), 0)
            open(os.path.join(d, "a.txt"), "w").write("x")
            gitops.stage(d, ["a.txt"])
            gitops.commit(d, "a.txt to Draft File")
            self.assertEqual(gitops.commit_count(d), 1)
            gitops.tag(d, "v1.0.0", "Release v1.0.0")
            self.assertEqual(gitops.tags(d), ["v1.0.0"])

    def test_only_filter(self):
        o = pub.PublishOptions(path=".", name="x", only=["./example.txt"])
        self.assertEqual(pub._only([("A", "example.txt"), ("A", "other.txt")], o), [("A", "example.txt")])
        o2 = pub.PublishOptions(path=".", name="x", only=[".gitignore"])
        self.assertEqual(pub._only([("A", ".gitignore")], o2), [("A", ".gitignore")])


class ToolTests(unittest.TestCase):
    def test_new_tools_exist_and_aliases_resolve(self):
        for n in ("delete_repo", "create_release", "list_commits", "list_tags", "list_releases", "delete_release", "delete_repo_file"):
            self.assertIn(n, tools.TOOLS)
        self.assertEqual(tools.resolve("add_tag", {"repo": "r", "tag_name": "v1"}), ("create_release", {"repo": "r", "tag": "v1"}))
        self.assertEqual(tools.resolve("delete_repository", {})[0], "delete_repo")
        self.assertIn("delete_repo", tools.LOCAL_CORE)

    def test_destructive_tools_ask_first(self):
        self.assertTrue(tools.TOOLS["delete_repo"].danger({"repo": "x"}))
        self.assertTrue(tools.TOOLS["delete_repo_file"].danger({"repo": "x", "path": "a"}))
        self.assertTrue(tools.TOOLS["create_release"].danger({"repo": "x", "tag": "v1"}))


if __name__ == "__main__":
    unittest.main()
