"""GitPilot tests.   Run from the GitPilot folder:   python -m unittest discover -s tests -v

They talk to a fake AI server (tests/mock_server.py) that imitates Groq / OpenAI / Ollama / llama-server and the ways they
fail, so no internet, API key or model is needed. Nothing touches your real ~/.gitpilot (a temp folder is used).
"""
import io
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

TMP = tempfile.mkdtemp(prefix="gitpilot-test-")
os.environ["GITPILOT_HOME"] = TMP           # must be set before gitpilot is imported
for _v in ("OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "HTTP_PROXY", "HTTPS_PROXY",
           "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_v, None)

from mock_server import MockServer                                  # noqa: E402
from gitpilot import agent as agent_mod, chats, commit, config, llamacpp, llm as llm_mod, ui   # noqa: E402
from gitpilot import cli, router, gh, stats as stats_mod, tools as tools_mod                                            # noqa: E402
from gitpilot.llm import LLM, LLMError, clean_reply, ollama_models  # noqa: E402

CLEAN_ENV = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "GROQ_API_KEY", "HTTP_PROXY", "HTTPS_PROXY")}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cfg_for(srv, **kw) -> dict:
    base = dict(config.DEFAULTS, provider="openai", model="llama3", base_url=srv.url, api_key="k")
    base.update(kw)
    return base


def user(text):
    return {"role": "user", "content": text}


class ServerCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = MockServer().start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.stop()

    def setUp(self):
        self.srv.reset()
        llm_mod.time.sleep = lambda s: None         # never really wait for retries in tests


# ----------------------------------------------------------------------------------------------------------------------
class RequestFormatTests(ServerCase):
    def test_normal_request(self):
        r = LLM(cfg_for(self.srv)).chat([user("hi")], system="SYS")
        self.assertEqual(r, "ready: hi")
        req = self.srv.log[-1]
        self.assertEqual(req["path"], "/v1/chat/completions")
        self.assertEqual(req["body"]["messages"][0], {"role": "system", "content": "SYS"})
        self.assertEqual(req["body"]["max_tokens"], 2048)
        self.assertIn("temperature", req["body"])
        self.assertEqual(req["headers"]["authorization"], "Bearer k")
        self.assertTrue(req["headers"]["user-agent"].startswith("GitPilot/"))

    def test_empty_400_is_recovered_and_remembered(self):
        """The exact failure from the Groq screenshot: HTTP 400 with no body."""
        self.srv.mode = "empty400_temp"
        llm = LLM(cfg_for(self.srv, model="openai/gpt-oss-120b"))
        self.assertEqual(llm.chat([user("hi")], system="s"), "ready: hi")
        self.assertEqual(len(self.srv.log), 2)
        self.assertNotIn("temperature", self.srv.log[-1]["body"])
        llm.chat([user("again")], system="s")
        self.assertEqual(len(self.srv.log), 3, "the working format must be remembered (no probing again)")

    def test_max_tokens_rejected(self):
        self.srv.mode = "empty400_max"
        self.assertEqual(LLM(cfg_for(self.srv)).chat([user("hi")]), "ready: hi")
        self.assertIn("max_completion_tokens", self.srv.log[-1]["body"])
        self.assertNotIn("max_tokens", self.srv.log[-1]["body"])

    def test_always_400_gives_a_readable_error(self):
        self.srv.mode = "empty400_always"
        with self.assertRaises(LLMError) as cm:
            LLM(cfg_for(self.srv, model="openai/gpt-oss-120b")).chat([user("hi")])
        msg = str(cm.exception)
        self.assertIn("400", msg)
        self.assertIn("empty response body", msg)
        self.assertIn("model name", msg)
        self.assertEqual(len(self.srv.log), 6, "all 6 request formats are tried once")

    def test_html_400(self):
        self.srv.mode = "html400"
        with self.assertRaises(LLMError) as cm:
            LLM(cfg_for(self.srv)).chat([user("hi")])
        self.assertIn("Bad Request", str(cm.exception))

    def test_system_role_unsupported_is_folded_into_user_message(self):
        self.srv.mode = "nosystem"
        self.assertTrue(LLM(cfg_for(self.srv, provider="ollama")).chat([user("hi")], system="BE NICE").startswith("ready:"))
        sent = self.srv.log[-1]["body"]["messages"]
        self.assertEqual([m["role"] for m in sent], ["user"])
        self.assertIn("BE NICE", sent[0]["content"])
        self.assertIn("hi", sent[0]["content"])

    def test_consecutive_user_messages_are_merged(self):
        self.srv.mode = "strict_roles"
        r = LLM(cfg_for(self.srv, provider="ollama")).chat([user("hi"), user("Hi")], system="s")
        self.assertEqual(r, "ready: hi\n\nHi")
        self.assertEqual([m["role"] for m in self.srv.log[-1]["body"]["messages"]], ["system", "user"])

    def test_url_forms(self):
        port = self.srv.port
        for base in (f"http://127.0.0.1:{port}", f"127.0.0.1:{port}/v1", f"http://127.0.0.1:{port}/v1/",
                     f"http://127.0.0.1:{port}/v1/chat/completions"):
            with self.subTest(base=base):
                self.srv.log.clear()
                self.assertEqual(LLM(cfg_for(self.srv, provider="ollama", base_url=base)).chat([user("x")]), "ready: x")
                self.assertEqual(self.srv.log[-1]["path"], "/v1/chat/completions")
        self.srv.log.clear()      # the cloud provider keeps the URL as typed (only a pasted full endpoint is shortened)
        LLM(cfg_for(self.srv, base_url=f"http://127.0.0.1:{port}/v1/chat/completions")).chat([user("x")])
        self.assertEqual(self.srv.log[-1]["path"], "/v1/chat/completions")

    def test_reasoning_models_get_more_output_tokens(self):
        LLM(cfg_for(self.srv, model="openai/gpt-oss-120b")).chat([user("hi")])
        self.assertEqual(self.srv.log[-1]["body"]["max_tokens"], 4096)
        LLM(cfg_for(self.srv, model="llama3")).chat([user("hi")], max_tokens=300)
        self.assertEqual(self.srv.log[-1]["body"]["max_tokens"], 300)

    def test_openai_host_uses_max_completion_tokens(self):
        llm = LLM(cfg_for(self.srv))
        ladder = llm._ladder("api.openai.com")
        self.assertEqual(ladder[0]["tok"], "max_completion_tokens")
        self.assertFalse(ladder[0]["temp"])
        self.assertEqual(llm._ladder("api.groq.com")[0]["tok"], "max_tokens")

    def test_anthropic(self):
        llm = LLM(cfg_for(self.srv, provider="anthropic", base_url=f"http://127.0.0.1:{self.srv.port}", model="claude-x"))
        self.assertEqual(llm.chat([user("hi")], system="SYS"), "ready (anthropic)")
        req = self.srv.log[-1]
        self.assertEqual(req["path"], "/v1/messages")
        self.assertEqual(req["headers"]["x-api-key"], "k")
        self.assertEqual(req["body"]["system"], "SYS")
        self.assertEqual(req["body"]["messages"], [user("hi")])


# ----------------------------------------------------------------------------------------------------------------------
class ErrorTests(ServerCase):
    def test_wrong_key_stops_at_once(self):
        self.srv.mode = "auth"
        with self.assertRaises(LLMError) as cm:
            LLM(cfg_for(self.srv, api_key="bad")).chat([user("hi")])
        self.assertIn("401", str(cm.exception))
        self.assertIn("Invalid API Key", str(cm.exception))
        self.assertIn("/setup", str(cm.exception))
        self.assertEqual(len(self.srv.log), 1, "a wrong key must not be retried in other formats")
        self.assertEqual(LLM(cfg_for(self.srv, api_key="good-key")).chat([user("hi")]), "ready: hi")

    def test_rate_limit(self):
        self.srv.mode = "rate429"
        with self.assertRaises(LLMError) as cm:
            LLM(cfg_for(self.srv)).chat([user("hi")])
        self.assertIn("429", str(cm.exception))
        self.assertEqual(len(self.srv.log), 3)

    def test_model_not_found(self):
        self.srv.mode = "model404"
        with self.assertRaises(LLMError) as cm:
            LLM(cfg_for(self.srv, model="nope")).chat([user("hi")])
        self.assertIn("model name", str(cm.exception))
        with self.assertRaises(LLMError) as cm:
            LLM(cfg_for(self.srv, provider="ollama", model="nope")).chat([user("hi")])
        self.assertIn("ollama pull nope", str(cm.exception))

    def test_not_json(self):
        self.srv.mode = "badjson"
        with self.assertRaises(LLMError) as cm:
            LLM(cfg_for(self.srv)).chat([user("hi")])
        self.assertIn("not JSON", str(cm.exception))

    def test_server_down(self):
        dead = f"http://127.0.0.1:{free_port()}/v1"
        with self.assertRaises(LLMError) as cm:
            LLM(cfg_for(self.srv, provider="ollama", base_url=dead)).chat([user("hi")])
        self.assertIn("Ollama is not running", str(cm.exception))
        with self.assertRaises(LLMError) as cm:
            LLM(cfg_for(self.srv, base_url=dead)).chat([user("hi")])
        self.assertIn("Cannot reach", str(cm.exception))

    def test_no_key_for_a_cloud_service_fails_before_any_request(self):
        cfg = cfg_for(self.srv, base_url="https://api.groq.com/openai/v1", api_key="")
        with self.assertRaises(LLMError) as cm:
            LLM(cfg).chat([user("hi")])
        self.assertIn("GROQ_API_KEY", str(cm.exception))
        self.assertIn("console.groq.com", str(cm.exception))
        self.assertEqual(self.srv.log, [])

    def test_empty_message_and_no_ai(self):
        with self.assertRaises(LLMError):
            LLM(cfg_for(self.srv)).chat([user("   ")])
        with self.assertRaises(LLMError):
            LLM(dict(config.DEFAULTS)).chat([user("hi")])

    def test_reasoning_model_that_ran_out_of_tokens(self):
        self.srv.mode = "reasoning_empty"
        with self.assertRaises(LLMError) as cm:
            LLM(cfg_for(self.srv, model="openai/gpt-oss-120b")).chat([user("hi")])
        self.assertIn("output tokens", str(cm.exception))

    def test_think_blocks_are_removed(self):
        self.srv.mode = "think"
        self.assertEqual(LLM(cfg_for(self.srv)).chat([user("hi")]), "ready")


class KeySafetyTests(ServerCase):
    def setUp(self):
        super().setUp()
        self._saved = {k: os.environ.get(k) for k in ("OPENAI_API_KEY", "GROQ_API_KEY")}
        os.environ["OPENAI_API_KEY"] = "sk-OPENAI-SECRET-0123456789"

    def tearDown(self):
        for k, v in self._saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v

    def test_openai_key_is_never_sent_to_another_service(self):
        LLM(cfg_for(self.srv, api_key="")).chat([user("hi")])
        self.assertNotIn("authorization", self.srv.log[-1]["headers"])
        groq = {"provider": "openai", "base_url": "https://api.groq.com/openai/v1", "api_key": ""}
        self.assertEqual(config.api_key(groq), "")
        os.environ["GROQ_API_KEY"] = "gsk_groq"
        self.assertEqual(config.api_key(groq), "gsk_groq")

    def test_openai_key_is_used_for_openai(self):
        self.assertTrue(config.api_key({"provider": "openai", "base_url": "", "api_key": ""}).startswith("sk-OPENAI"))
        self.assertTrue(config.api_key({"provider": "openai", "base_url": "https://api.openai.com/v1", "api_key": ""}).startswith("sk-OPENAI"))
        self.assertEqual(config.api_key({"provider": "openai", "base_url": "https://api.openai.com/v1", "api_key": "mine"}), "mine")


class ProxyTests(ServerCase):
    def test_broken_system_proxy_is_bypassed(self):
        proxy = MockServer().start()
        proxy.mode = "empty400_always"
        old = os.environ.get("HTTP_PROXY")
        os.environ["HTTP_PROXY"] = f"http://127.0.0.1:{proxy.port}"
        try:
            llm = LLM(cfg_for(self.srv))
            self.assertEqual(llm.chat([user("hi")]), "ready: hi")
            self.assertTrue(llm._direct)
            seen = len(proxy.log)
            self.assertGreater(seen, 0)
            llm.chat([user("again")])
            self.assertEqual(len(proxy.log), seen, "after the first failure it must connect directly")
        finally:
            proxy.stop()
            os.environ.pop("HTTP_PROXY", None)
            if old:
                os.environ["HTTP_PROXY"] = old


class ContextTests(ServerCase):
    def test_history_is_trimmed_for_local_models(self):
        history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"{i}:" + "x" * 6000} for i in range(40)]
        history.append(user("LAST QUESTION"))
        LLM(cfg_for(self.srv, provider="ollama")).chat(history, system="s" * 3000)
        sent = self.srv.log[-1]["body"]["messages"]
        self.assertEqual(sent[0]["role"], "system")
        self.assertEqual(sent[1]["role"], "user")
        self.assertEqual(sent[-1]["content"], "LAST QUESTION")
        self.assertLessEqual(sum(len(m["content"]) for m in sent[1:]), 15432)

    def test_context_overflow_error_shrinks_and_retries(self):
        self.srv.mode = "ctxlimit"
        history = [{"role": "user" if i % 2 == 0 else "assistant", "content": "y" * 2000} for i in range(30)] + [user("Q")]
        r = LLM(cfg_for(self.srv, provider="ollama")).chat(history, system="s" * 3000)
        self.assertEqual(r, "ready: Q")
        self.assertEqual(len(self.srv.log), 2)

    def test_fit_helper(self):
        msgs = [user("a" * 100), {"role": "assistant", "content": "b" * 100}, user("c" * 100)]
        out = llm_mod._fit(msgs, 150)
        self.assertEqual(out[0]["role"], "user")
        self.assertEqual(out[-1]["content"], "c" * 100)
        out = llm_mod._fit([user("z" * 1000)], 100)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0]["content"].endswith("z" * 100))


class HelperTests(ServerCase):
    def test_merge_roles(self):
        m = chats.merge_roles([{"role": "assistant", "content": "orphan"}, user("a"), user("b"), {"role": "assistant", "content": ""},
                               {"role": "assistant", "content": "c"}, {"role": "system", "content": "s"}])
        self.assertEqual(m, [user("a\n\nb"), {"role": "assistant", "content": "c"}, user("s")])
        self.assertEqual(chats.merge_roles([]), [])

    def test_clean_reply(self):
        self.assertEqual(clean_reply("<think>a\nb</think>\n\nanswer"), "answer")
        self.assertEqual(clean_reply("thinking...</think>answer"), "answer")
        self.assertEqual(clean_reply("<think>never ends"), "")
        self.assertEqual(clean_reply("plain"), "plain")
        self.assertEqual(clean_reply(None), "")

    def test_ollama_models(self):
        self.assertEqual(ollama_models(self.srv.url), ["llama3.1:latest", "qwen2.5:3b"])
        self.assertEqual(ollama_models(f"http://127.0.0.1:{self.srv.port}"), ["llama3.1:latest", "qwen2.5:3b"])
        self.assertIsNone(ollama_models(f"http://127.0.0.1:{free_port()}"))

    def test_is_local(self):
        for u in ("http://localhost:1/v1", "http://127.0.0.1/v1", "http://192.168.1.20:8080/v1", "http://10.0.0.5/v1", "http://pc.local/v1"):
            self.assertTrue(llamacpp.is_local(u), u)
        for u in ("https://api.groq.com/openai/v1", "https://8.8.8.8/v1", "https://xxxx.ngrok-free.app/v1"):
            self.assertFalse(llamacpp.is_local(u), u)


# ----------------------------------------------------------------------------------------------------------------------
class Script:
    """Stands in for the keyboard: answers the setup questions in order (None = just press Enter)."""

    def __init__(self, answers):
        self.answers, self.prompts = list(answers), []

    def ask(self, msg, default="", password=False):
        self.prompts.append(msg)
        a = self.answers.pop(0)
        return default if a is None else a

    def choose(self, msg, options, default=""):
        self.prompts.append(msg)
        a = self.answers.pop(0)
        return (default or options[0]) if a is None else a

    def confirm(self, msg, default=False):
        self.prompts.append(msg)
        a = self.answers.pop(0)
        return default if a is None else bool(a)


class WizardTests(ServerCase):
    def setUp(self):
        super().setUp()
        self.out = io.StringIO()
        self._file = ui.console.file
        ui.console.file = self.out
        ui.console.width = 400

    def tearDown(self):
        ui.console.file = self._file

    def run_wizard(self, answers, cfg=None):
        s = Script(answers)
        with mock.patch.object(ui, "ask", s.ask), mock.patch.object(ui, "choose", s.choose), mock.patch.object(ui, "confirm", s.confirm):
            result = cli.setup_wizard(cfg if cfg is not None else dict(config.DEFAULTS))
        self.assertEqual(s.answers, [], "the wizard asked fewer questions than expected")
        return result, " ".join(self.out.getvalue().split()), s

    def test_openai_compatible(self):
        self.srv.mode = "auth"
        cfg, out, s = self.run_wizard(["2", self.srv.url, "good-key", "openai/gpt-oss-120b"])
        self.assertEqual((cfg["provider"], cfg["base_url"], cfg["api_key"], cfg["model"]),
                         ("openai", self.srv.url, "good-key", "openai/gpt-oss-120b"))
        self.assertIn("Connected - the AI answered the test message", out)
        self.assertEqual(config.load()["model"], "openai/gpt-oss-120b")         # saved to disk

    def test_wrong_key_is_reported_clearly(self):
        self.srv.mode = "auth"
        cfg, out, _ = self.run_wizard(["2", self.srv.url, "wrong", "m"])
        self.assertIn("The test failed", out)
        self.assertIn("Invalid API Key", out)

    def test_saved_key_is_kept_when_you_press_enter(self):
        self.srv.mode = "auth"
        start = dict(config.DEFAULTS, provider="openai", base_url=self.srv.url, api_key="good-key", model="m1")
        cfg, out, s = self.run_wizard(["2", self.srv.url, "", None], start)
        self.assertEqual(cfg["api_key"], "good-key")
        self.assertEqual(cfg["model"], "m1")
        self.assertIn("Connected", out)

    def test_cloud_service_without_key_asks_again(self):
        cfg, out, s = self.run_wizard(["2", "https://api.groq.com/openai/v1", "", "", "openai/gpt-oss-120b"])
        self.assertIn("Cloud services need an API key", out)
        self.assertIn("console.groq.com", out)
        self.assertIn("The test failed", out)           # no crash: the test explains the missing key
        self.assertIn("GROQ_API_KEY", out)

    def test_pasted_full_endpoint_is_shortened(self):
        cfg, out, _ = self.run_wizard(["2", self.srv.url + "/chat/completions", "k", "m"])
        self.assertEqual(cfg["base_url"], self.srv.url)
        self.assertIn("Shortened the URL", out)

    def test_anthropic(self):
        cfg, out, _ = self.run_wizard(["1", "sk-ant-test", "claude-sonnet-5-5"], dict(config.DEFAULTS, base_url=""))
        self.assertEqual((cfg["provider"], cfg["api_key"], cfg["model"]), ("anthropic", "sk-ant-test", "claude-sonnet-5-5"))
        self.assertIn("The test failed", out)           # api.anthropic.com is unreachable here: must be explained, not crash

    def test_ollama_lists_installed_models(self):
        cfg, out, _ = self.run_wizard(["3", f"http://127.0.0.1:{self.srv.port}", "2"])
        self.assertEqual((cfg["provider"], cfg["model"], cfg["base_url"]), ("ollama", "qwen2.5:3b", self.srv.url))
        self.assertIn("llama3.1:latest", out)
        self.assertIn("Connected", out)

    def test_ollama_not_running(self):
        dead = f"http://127.0.0.1:{free_port()}"
        cfg, out, _ = self.run_wizard(["3", dead, None])
        self.assertIn("Ollama is not answering", out)
        self.assertIn("https://ollama.com", out)
        self.assertEqual(cfg["model"], "llama3.1")
        self.assertIn("The test failed", out)

    def test_no_ai(self):
        cfg, out, _ = self.run_wizard(["5"])
        self.assertEqual((cfg["provider"], cfg["model"]), ("none", ""))
        self.assertIn("Running without AI", out)

    def test_llamacpp_without_llama_server_explains_what_to_do(self):
        start = dict(config.DEFAULTS, llamacpp_port=free_port())
        for m in config.MODEL_DIR.rglob("*.gguf"):      # left over by another test
            m.unlink()
        exe = config.LLAMA_DIR / llamacpp.EXE
        if exe.exists():
            exe.unlink()
        cfg, out, _ = self.run_wizard(["4", "1", "", "", None, None], start)
        self.assertIn("the llama-cpp folder is empty", out)
        self.assertIn("Ollama (3)", out)
        self.assertIn("not set up yet", out)             # the test message, not a crash

    def test_llamacpp_link_mode(self):
        cfg, out, _ = self.run_wizard(["4", "2", self.srv.url, "", "local"])
        self.assertEqual((cfg["provider"], cfg["base_url"], cfg["model"], cfg["llamacpp_model"]), ("llamacpp", self.srv.url, "local", ""))
        self.assertIn("Reached", out)
        self.assertIn("Connected", out)


# ----------------------------------------------------------------------------------------------------------------------
@unittest.skipIf(os.name == "nt", "the fake llama-server is a Python script with a shebang line")
class ManagedLlamaCppTests(unittest.TestCase):
    """GitPilot starts llama-server itself, waits for the model, chats and stops it - with a fake llama-server."""

    def setUp(self):
        llm_mod.time.sleep = lambda s: None
        llamacpp.stop()
        for d in (config.LLAMA_DIR, config.MODEL_DIR):
            d.mkdir(parents=True, exist_ok=True)
        self.exe = config.LLAMA_DIR / llamacpp.EXE
        self.model = config.MODEL_DIR / "tiny" / "main.gguf"
        self.model.parent.mkdir(parents=True, exist_ok=True)
        self.model.write_bytes(b"GGUF")
        self.port = free_port()

    def tearDown(self):
        llamacpp.stop()
        if self.exe.exists():
            self.exe.unlink()

    def install_server(self, body: str):
        self.exe.write_text(f"#!{sys.executable}\n{body}", "utf-8")
        self.exe.chmod(self.exe.stat().st_mode | stat.S_IEXEC)

    def cfg(self, **kw):
        return dict(config.DEFAULTS, provider="llamacpp", model="local", llamacpp_model=str(self.model),
                    llamacpp_port=self.port, **kw)

    def test_start_chat_stop(self):
        self.install_server(f"import sys\nsys.path.insert(0, {HERE!r})\nimport time\ntime.sleep(1.0)\nfrom mock_server import MockServer\n"
                            "MockServer(int(sys.argv[sys.argv.index('--port') + 1])).serve_forever()\n")
        self.assertEqual([llamacpp.model_label(m) for m in llamacpp.find_models()], ["tiny/main.gguf"])
        self.assertEqual(llamacpp.find_server(self.cfg()), str(self.exe))
        llm = LLM(self.cfg())
        self.assertEqual(llm.chat([user("hi")], system="s"), "ready: hi")
        proc = llamacpp._proc
        self.assertIsNotNone(proc)
        self.assertIsNone(proc.poll(), "server must still be running")
        self.assertEqual(llm.chat([user("again")]), "ready: again")
        self.assertIs(llamacpp._proc, proc, "the same server process is reused")
        self.assertEqual(llamacpp.healthy(f"http://127.0.0.1:{self.port}/v1"), 200)
        llamacpp.stop()
        self.assertIsNotNone(proc.poll())
        self.assertEqual(llamacpp.healthy(f"http://127.0.0.1:{self.port}/v1", 1.0), 0)

    def test_server_is_started_with_api_key_and_localhost_cors(self):
        argv_file = config.HOME / "argv.txt"
        self.install_server(f"import sys\nopen({str(argv_file)!r}, 'w').write(' '.join(sys.argv))\nsys.path.insert(0, {HERE!r})\n"
                            "from mock_server import MockServer\nMockServer(int(sys.argv[sys.argv.index('--port') + 1])).serve_forever()\n")
        llm = LLM(self.cfg())
        llm.chat([user("hi")])
        argv = argv_file.read_text()
        self.assertIn("--api-key " + llamacpp.managed_key(), argv)
        self.assertIn("--cors-origins localhost", argv)
        self.assertIn("-np 1", argv)
        self.assertIn("--jinja", argv)

    def test_old_llama_server_without_cors_flag_still_starts(self):
        argv_file = config.HOME / "argv2.txt"
        self.install_server(f"import sys\nif '--cors-origins' in sys.argv:\n    print('error: invalid argument: --cors-origins')\n    sys.exit(1)\n"
                            f"open({str(argv_file)!r}, 'w').write(' '.join(sys.argv))\nsys.path.insert(0, {HERE!r})\n"
                            "from mock_server import MockServer\nMockServer(int(sys.argv[sys.argv.index('--port') + 1])).serve_forever()\n")
        self.assertEqual(LLM(self.cfg()).chat([user("hi")]), "ready: hi")
        argv = argv_file.read_text()
        self.assertNotIn("--cors-origins", argv)
        self.assertIn("--api-key", argv)

    def test_server_that_crashes(self):
        self.install_server("import sys\nprint('boom: cannot load model')\nsys.exit(3)\n")
        with self.assertRaises(LLMError) as cm:
            LLM(self.cfg()).chat([user("hi")])
        self.assertIn("exited (code 3)", str(cm.exception))
        self.assertIn("boom: cannot load model", str(cm.exception))

    def test_missing_server_binary(self):
        with mock.patch.object(llamacpp.shutil, "which", return_value=None), \
                mock.patch.object(llamacpp.Path, "home", return_value=config.MODEL_DIR):
            with self.assertRaises(LLMError) as cm:
                LLM(self.cfg()).chat([user("hi")])
        self.assertIn("llama-cpp folder", str(cm.exception))
        self.assertIn("is empty", str(cm.exception))

    def test_missing_model_file(self):
        self.model.unlink()
        with self.assertRaises(LLMError) as cm:
            LLM(self.cfg()).chat([user("hi")])
        self.assertIn("Model file not found", str(cm.exception))


# ----------------------------------------------------------------------------------------------------------------------
class AgentTests(ServerCase):
    def setUp(self):
        super().setUp()
        self.out = io.StringIO()
        self._file = ui.console.file
        ui.console.file = self.out
        ui.console.width = 400

    def tearDown(self):
        ui.console.file = self._file

    def agent(self):
        cfg = cfg_for(self.srv, provider="ollama")
        return agent_mod.Agent(cfg, LLM(cfg), chats.new())

    def test_failed_question_is_taken_back_and_not_sent_twice(self):
        a = self.agent()
        self.srv.mode = "empty400_always"
        a.turn("hi")
        self.assertEqual(a.chat.messages, [])
        self.assertIn("400", self.out.getvalue())
        self.srv.reset("strict_roles")
        a.turn("Hi")
        self.assertEqual([(m["role"], m["content"]) for m in a.chat.messages], [("user", "Hi"), ("assistant", "ready: Hi")])
        self.assertEqual([m["content"] for m in self.srv.log[-1]["body"]["messages"] if m["role"] == "user"], ["Hi"])

    def test_tool_call_loop(self):
        a = self.agent()
        self.srv.mode = "toolcall"
        a.turn("run the diagnostics tool")
        kinds = [(m["role"], m["kind"]) for m in a.chat.messages]
        self.assertEqual(kinds, [("user", "text"), ("assistant", "text"), ("user", "tool_result"), ("assistant", "text")])
        self.assertIn("check_setup", self.out.getvalue())
        self.assertIn("All done.", self.out.getvalue())

    def test_second_message_after_tool_call_keeps_roles_alternating(self):
        a = self.agent()
        self.srv.mode = "toolcall strict_roles"
        a.turn("run the diagnostics tool")
        self.srv.mode = "strict_roles"
        a.turn("thanks")
        roles = [m["role"] for m in self.srv.log[-1]["body"]["messages"]]
        self.assertTrue(all(x != y for x, y in zip(roles, roles[1:])), roles)

    def test_native_tool_calls_like_groq_gpt_oss(self):
        """The 2nd screenshot: Groq answered 'Tool choice is none, but model called a tool'."""
        self.srv.mode = "groqtools"
        cfg = cfg_for(self.srv, model="openai/gpt-oss-20b")      # provider "openai" = cloud: tools are declared
        a = agent_mod.Agent(cfg, LLM(cfg), chats.new())
        a.turn("what is my setup?")
        self.assertIn("tools", self.srv.log[0]["body"])
        self.assertEqual(self.srv.log[0]["body"]["tool_choice"], "auto")
        names = [t["function"]["name"] for t in self.srv.log[0]["body"]["tools"]]
        self.assertIn("publish_folder", names)
        self.assertIn("check_setup", self.out.getvalue())
        self.assertIn("All done.", self.out.getvalue())
        self.assertEqual([m["kind"] for m in a.chat.messages], ["text", "text", "tool_result", "text"])
        self.assertIn('"tool": "check_setup"', a.chat.messages[1]["content"])

    def test_server_that_rejects_tools_falls_back_quickly(self):
        self.srv.mode = "notools"
        cfg = cfg_for(self.srv)
        a = agent_mod.Agent(cfg, LLM(cfg), chats.new())
        a.turn("hello")
        self.assertEqual(len(self.srv.log), 2, "one rejected request with tools, then straight to the format without tools")
        self.assertNotIn("tools", self.srv.log[-1]["body"])
        self.assertIn("ready: hello", self.out.getvalue())

    def test_local_models_get_a_short_prompt_and_the_core_tools(self):
        cfg = cfg_for(self.srv, provider="ollama")
        a = agent_mod.Agent(cfg, LLM(cfg), chats.new())
        self.assertLess(len(a.system_prompt()), 3000)
        self.assertIn("CAN access", a.system_prompt())
        a.turn("hello")
        sent = [x["function"]["name"] for x in self.srv.log[-1]["body"]["tools"]]
        self.assertEqual(sorted(sent), sorted(tools_mod.LOCAL_CORE), "local models get the small core tool set, natively")

    def test_tool_schema_helpers(self):
        from gitpilot import tools
        self.assertEqual(tools.param_names("path, name, description='', commit_style='' (default CC; or gitmoji, simple), dry_run=false"),
                         ["path", "name", "description", "commit_style", "dry_run"])
        self.assertEqual(tools.param_names(""), [])
        self.assertEqual(LLM._native_calls([{"function": {"name": "tool", "arguments": '{"tool": "list_repos", "args": {"limit": 3}}'}},
                                            {"function": {"name": "x", "arguments": "not json"}}]),
                         '```tool\n{"tool": "list_repos", "args": {"limit": 3}}\n```\n```tool\n{"tool": "x", "args": {}}\n```')

    def test_ai_commit_messages(self):
        self.srv.mode = "commitjson"
        cfg = cfg_for(self.srv)
        groups = commit.plan_commits([("A", "src/a.py"), ("A", "docs/b.md"), ("A", "README.md")], llm=LLM(cfg), first=True, mode="folders")
        self.assertEqual({g.label for g in groups}, {"meta", "src/", "docs/"})
        self.assertTrue(all(g.subject.startswith("Add ") and ":" not in g.subject.split(" ")[0] for g in groups), [g.subject for g in groups])

    def test_ai_failure_falls_back_to_builtin_messages(self):
        self.srv.mode = "empty400_always"
        warnings = []
        groups = commit.plan_commits([("A", "src/a.py")], llm=LLM(cfg_for(self.srv)), first=True, warn=warnings.append)
        self.assertEqual(groups[0].subject, "Add a.py")      # plain default: no feat:/chore: prefix
        self.assertTrue(warnings and "failed" in warnings[0])


# ----------------------------------------------------------------------------------------------------------------------
class AppTests(ServerCase):
    """Runs GitPilot.py as a real program, exactly like double-clicking / typing `python GitPilot.py`."""

    def setUp(self):
        super().setUp()
        self.home = tempfile.mkdtemp(prefix="gitpilot-app-")
        self.write_cfg(provider="openai", base_url=self.srv.url, api_key="k", model="llama3")

    def write_cfg(self, **kw):
        with open(os.path.join(self.home, "config.json"), "w", encoding="utf-8") as f:
            json.dump(kw, f)

    def run_app(self, *args, stdin="", env_extra=None):
        env = dict(CLEAN_ENV, GITPILOT_HOME=self.home, **(env_extra or {}))
        p = subprocess.run([sys.executable, os.path.join(ROOT, "GitPilot.py"), *args], input=stdin, capture_output=True,
                           text=True, encoding="utf-8", errors="replace", env=env, timeout=120, cwd=ROOT)
        return p.returncode, " ".join((p.stdout + p.stderr).split())

    def test_ask(self):
        code, out = self.run_app("ask", "hello there")
        self.assertEqual(code, 0, out)
        self.assertIn("ready: hello there", out)

    def test_ask_with_error_shows_message_not_traceback(self):
        self.srv.mode = "empty400_always"
        code, out = self.run_app("ask", "hello")
        self.assertNotIn("Traceback", out)
        self.assertIn("API error 400", out)

    def test_test_command(self):
        code, out = self.run_app("test")
        self.assertEqual(code, 0, out)
        self.assertIn("Connected", out)
        self.srv.mode = "auth"
        code, out = self.run_app("test")
        self.assertEqual(code, 1, out)
        self.assertIn("The test failed", out)
        self.assertIn("Invalid API Key", out)

    def test_chat_loop(self):
        code, out = self.run_app(stdin="hi\n/test\n/model other-model\n/help\n/folders\n/nonsense\n/exit\n")
        self.assertEqual(code, 0, out)
        self.assertIn("ready: hi", out)
        self.assertIn("Connected", out)
        self.assertIn("openai:other-model", out)
        self.assertIn("Unknown command", out)
        self.assertIn("Bye", out)

    def test_chat_recovers_after_a_failed_message(self):
        self.srv.mode = "empty400_always"
        code, out = self.run_app(stdin="first\n/exit\n")
        self.assertIn("API error 400", out)
        self.assertEqual(code, 0, out)

    def test_doctor_without_and_with_ai(self):
        code, out = self.run_app("doctor")
        self.assertEqual(code, 0, out)
        self.assertIn("API key", out)
        self.write_cfg(provider="none")
        code, out = self.run_app("doctor")
        self.assertEqual(code, 0, out)
        self.assertIn("no AI configured", out)

    def test_no_ai_configured(self):
        self.write_cfg(provider="none")
        code, out = self.run_app("ask", "hi")
        self.assertEqual(code, 1, out)
        self.assertIn("No AI configured", out)
        code, out = self.run_app("test")
        self.assertEqual(code, 1, out)

    def test_other_commands_still_work(self):
        for cmd in (["folders"], ["memory"], ["chats"], ["home"], ["personality"], ["--version"]):
            code, out = self.run_app(*cmd)
            self.assertEqual(code, 0, (cmd, out))

    def test_publish_dry_run_with_ai_messages(self):
        self.srv.mode = "commitjson"
        proj = tempfile.mkdtemp(prefix="gitpilot-proj-")
        os.makedirs(os.path.join(proj, "src"))
        for name in ("src/app.py", "main.py", "README.md"):
            with open(os.path.join(proj, name), "w", encoding="utf-8") as f:
                f.write("x = 1\n")
        code, out = self.run_app("publish", proj, "--name", "demo", "--dry-run")
        self.assertEqual(code, 0, out)
        self.assertIn("Add ", out)
        self.assertNotIn("feat:", out)
        self.assertNotIn("failed", out)

    def test_llama_cpp_folder_ships_empty(self):
        names = sorted(os.listdir(os.path.join(ROOT, "llama-cpp")))
        self.assertEqual(names, ["README.txt"], f"llama-cpp/ must only contain README.txt, found {names}")


# ----------------------------------------------------------------------------------------------------------------------
class RouterTests(ServerCase):
    def test_route_table(self):
        cases = {
            "tell me my popular repo": ("list_repos", "popular"),
            "what is my most starred repository?": ("list_repos", "popular"),
            "my repos": ("list_repos", "repos"),
            "list all my repositories": ("list_repos", "repos"),
            "show repos": ("list_repos", "repos"),
            "my stats": ("total_stats", "total_stats"),
            "how many views do I have": ("total_stats", "total_stats"),
            "stats for hafiz/fire-notemaker": ("repo_stats", "repo_stats"),
            "views of the repo Fire-Notemaker": ("repo_stats", "repo_stats"),
            "issues in hafiz/fire-notemaker": ("list_issues", "issues"),
            "open issues of me/app": ("list_issues", "issues"),
            "tell me about hafiz/fire-notemaker": ("repo_info", "repo_info"),
            "am I logged in?": ("check_setup", "setup"),
            "doctor": ("check_setup", "setup"),
        }
        for text, (tool, view) in cases.items():
            with self.subTest(text=text):
                r = router.route(text)
                self.assertIsNotNone(r, text)
                self.assertEqual((r["tool"], r["view"]), (tool, view))
        self.assertEqual(router.route("stats for hafiz/fire-notemaker")["args"], {"repo": "hafiz/fire-notemaker"})
        self.assertEqual(router.route("views of the repo Fire-Notemaker")["args"], {"repo": "Fire-Notemaker"})

    def test_things_that_must_go_to_the_ai(self):
        for text in ("hi", "Hi", "why can't you use tool?", "create an issue in me/app", "delete my repo old-stuff", "close issue 3 in me/app",
                     "write a README for my project", "rename repo foo to bar", "/repos", "push my code to github", "explain git rebase", ""):
            with self.subTest(text=text):
                self.assertIsNone(router.route(text))

    def test_publish_route(self):
        r = router.route(r"publish C:\code\my app as my-app, public, MIT license, lowercase commits")
        self.assertEqual(r["tool"], "publish_folder")
        self.assertEqual(r["args"], {"path": r"C:\code\my app", "name": "my-app", "visibility": "public", "license": "mit",
                                     "commit_style": "lowercase"})
        r = router.route('publish "D:\\My Projects\\Fire Notes" as fire-notes private')
        self.assertEqual((r["args"]["path"], r["args"]["name"], r["args"]["visibility"]), (r"D:\My Projects\Fire Notes", "fire-notes", "private"))
        r = router.route("publish ./demo")
        self.assertEqual(r["args"], {"path": "./demo", "name": "demo"})
        self.assertIsNone(router.route("publish my project"))        # no folder path: the AI asks

    def _fake_github(self):
        repos = [
            {"nameWithOwner": "me/old", "stargazerCount": 2, "forkCount": 0, "isPrivate": False, "primaryLanguage": {"name": "Go"}, "updatedAt": "2024-01-01T00:00:00Z"},
            {"nameWithOwner": "me/star", "stargazerCount": 90, "forkCount": 4, "isPrivate": False, "primaryLanguage": {"name": "Python"}, "updatedAt": "2025-05-05T00:00:00Z"},
            {"nameWithOwner": "me/mid", "stargazerCount": 7, "forkCount": 1, "isPrivate": True, "primaryLanguage": None, "updatedAt": "2025-02-02T00:00:00Z"},
        ]
        patches = [mock.patch.object(gh, "installed", return_value=True), mock.patch.object(gh, "auth_ok", return_value=True),
                   mock.patch.object(gh, "whoami", return_value="me"), mock.patch.object(gh, "list_repos", return_value=repos),
                   mock.patch.object(gh, "issues", return_value=[{"number": 7, "title": "Crash | on start", "author": {"login": "bob"}, "labels": [{"name": "bug"}]}]),
                   mock.patch.object(gh, "repo_info", return_value={"full_name": "me/app", "description": "demo", "stargazers_count": 3, "topics": []})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        return repos

    def test_execute_popular_repos(self):
        self._fake_github()
        out, ok = router.execute(router.route("tell me my popular repo"))
        self.assertTrue(ok)
        lines = [l for l in out.splitlines() if l.startswith("| me/")]
        self.assertEqual([l.split("|")[1].strip() for l in lines], ["me/star", "me/mid", "me/old"])
        self.assertIn("most popular", out)
        out, ok = router.execute(router.route("my repos"))
        self.assertIn("You have 3 repos", out)

    def test_execute_issues_info_setup(self):
        self._fake_github()
        out, ok = router.execute(router.route("issues in me/app"))
        self.assertTrue(ok)
        self.assertIn("Crash / on start", out)            # the | in a title must not break the table
        out, ok = router.execute(router.route("tell me about me/app"))
        self.assertIn("**full_name:** me/app", out)
        out, ok = router.execute(router.route("am I logged in"))
        self.assertIn("logged in as me", out)

    def test_execute_stats(self):
        self._fake_github()
        row = {"repo": "me/star", "stars": 90, "forks": 4, "watchers": 1, "open_issues": 0, "views_14d": 5, "views_total": 50,
               "clones_14d": 2, "traffic": "ok"}
        with mock.patch.object(stats_mod, "totals", return_value={"totals": {"repos": 1, "stars": 90, "forks": 4, "views_14d": 5,
                               "views_total": 50, "clones_14d": 2}, "repos": [row]}), \
                mock.patch.object(stats_mod, "refresh", return_value=row), mock.patch.object(gh, "resolve", side_effect=lambda x: "me/" + x.split("/")[-1]):
            out, ok = router.execute(router.route("my stats"))
            self.assertIn("**Stars:** 90", out)
            self.assertIn("me/star", out)
            out, ok = router.execute(router.route("stats for me/star"))
            self.assertIn("**Views (tracked total):** 50", out)

    def test_github_problems_are_explained(self):
        with mock.patch.object(gh, "installed", return_value=False):
            out, ok = router.execute(router.route("my repos"))
        self.assertFalse(ok)
        self.assertIn("not installed", out)
        with mock.patch.object(gh, "installed", return_value=True), mock.patch.object(gh, "auth_ok", return_value=False):
            out, ok = router.execute(router.route("my repos"))
        self.assertIn("/login", out)
        with mock.patch.object(gh, "installed", return_value=True), mock.patch.object(gh, "auth_ok", return_value=True), \
                mock.patch.object(gh, "list_repos", side_effect=gh.GhError("HTTP 401: Bad credentials")):
            out, ok = router.execute(router.route("my repos"))
        self.assertFalse(ok)
        self.assertIn("Bad credentials", out)

    def test_agent_runs_shortcuts_without_asking_the_model(self):
        self._fake_github()
        buf = io.StringIO()
        old_file, ui.console.file = ui.console.file, buf
        ui.console.width = 400
        try:
            cfg = cfg_for(self.srv, provider="ollama")
            a = agent_mod.Agent(cfg, LLM(cfg), chats.new())
            self.assertTrue(a.turn("tell me my popular repo") is None)
        finally:
            ui.console.file = old_file
        self.assertEqual(self.srv.log, [], "the AI must not be called for an obvious request")
        self.assertIn("me/star", buf.getvalue())
        self.assertEqual([m["role"] for m in a.chat.messages], ["user", "assistant"])

    def test_works_with_no_ai_configured_in_the_chat(self):
        home = tempfile.mkdtemp(prefix="gitpilot-noai-")
        with open(os.path.join(home, "config.json"), "w") as f:
            json.dump({"provider": "none"}, f)
        p = subprocess.run([sys.executable, os.path.join(ROOT, "GitPilot.py")], input="my repos\nhello\n/exit\n", capture_output=True, text=True,
                           encoding="utf-8", errors="replace", env=dict(CLEAN_ENV, GITPILOT_HOME=home), timeout=120, cwd=ROOT)
        out = " ".join((p.stdout + p.stderr).split())
        self.assertEqual(p.returncode, 0, out)
        self.assertIn("list_repos", out)                    # the shortcut ran (gh itself may be missing here: then it says so)
        self.assertIn("No AI configured, so only simple requests work", out)        # "hello" needs an AI
        self.assertNotIn("Traceback", out)


class AutoContinueTests(AgentTests):
    """A reply cut off by the token limit is continued by itself; a tiny model that breaks llama-server's native tool format
    (HTTP 500 'peg-native format') is retried without the native tool list."""

    def test_cut_off_reply_is_continued_and_joined(self):
        self.srv.mode = "truncate"
        a = self.agent()
        a.turn("explain")
        want = "Here is how it works: GitPilot reads your repos and example commands finish the job. Done."
        self.assertEqual(a.chat.messages[-1]["content"], want)
        self.assertEqual(len(self.srv.log), 2)
        self.assertIn("continuing automatically", self.out.getvalue())

    def test_plain_chat_call_does_not_continue_unless_asked(self):
        self.srv.mode = "truncate"
        r = LLM(cfg_for(self.srv)).chat([user("explain")])
        self.assertEqual(len(self.srv.log), 1)
        self.assertTrue(len(r) < 60)

    def test_stitch_variants(self):
        st = llm_mod.stitch
        self.assertEqual(st("for exam", "for example."), "for example.")
        self.assertEqual(st("Sure thing, here is the list of repos", "the list of repos you own"), "Sure thing, here is the list of repos you own")
        self.assertEqual(st('```tool\n{"tool": "list_re', 'pos", "args": {}}\n```'), '```tool\n{"tool": "list_repos", "args": {}}\n```')
        self.assertEqual(st("It ends here.", "Next part."), "It ends here. Next part.")

    def test_peg_native_500_falls_back_to_text_tool_blocks(self):
        self.srv.mode = "pegfail toolcall"
        a = self.agent()
        a.turn("run the diagnostics tool")
        self.assertNotIn("peg-native", self.out.getvalue())
        self.assertEqual(a.chat.messages[-1]["content"], "All done.")
        self.assertNotIn("tools", self.srv.log[-1]["body"])

    def test_tool_block_without_closing_fence_still_runs(self):
        calls = agent_mod.parse_calls('Checking.\n```tool\n{"tool": "check_setup", "args": {}}')
        self.assertEqual(calls, [{"tool": "check_setup", "args": {}}])
        self.assertEqual(agent_mod.strip_calls('Checking.\n```tool\n{"tool": "check_setup", "args": {}}'), "Checking.")


class SkillsRemovedTests(unittest.TestCase):
    def test_no_skills_anywhere(self):
        self.assertFalse(os.path.exists(os.path.join(ROOT, "skills")))
        self.assertFalse(os.path.exists(os.path.join(ROOT, "gitpilot", "skills.py")))
        self.assertFalse(hasattr(config, "SKILLS_DIR"))
        self.assertNotIn("skill", " ".join(t for t in tools_mod.TOOLS))
        for name in ("agent", "cli", "commit", "tools", "config", "chats"):
            with open(os.path.join(ROOT, "gitpilot", name + ".py"), encoding="utf-8") as f:
                self.assertNotIn("skill", f.read().lower(), name)

    def test_old_chat_files_with_skills_still_load(self):
        config.ensure_dirs()
        (config.CHATS_DIR / "20200101-000000.json").write_text(json.dumps({
            "id": "20200101-000000", "title": "old", "created": 1.0, "active_skills": ["x"],
            "messages": [{"role": "user", "content": "hi", "ts": 1.0, "kind": "text"}]}), "utf-8")
        c = chats.load("20200101-000000")
        self.assertEqual((c.title, len(c.messages)), ("old", 1))

    def test_tool_schemas(self):
        full, local = tools_mod.openai_schemas(), tools_mod.openai_schemas(True)
        self.assertEqual(sorted(x["function"]["name"] for x in local), sorted(tools_mod.LOCAL_CORE))
        self.assertGreater(len(full), len(local))
        self.assertLess(len(json.dumps(local)), 4500, "the local tool list must stay small (slow CPUs read it token by token)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
