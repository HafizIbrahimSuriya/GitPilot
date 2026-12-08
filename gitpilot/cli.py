"""GitPilot command line: `python GitPilot.py` opens the chat; subcommands run one-off actions."""
from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path
from urllib.parse import urlparse

from rich.markup import escape

from . import APP_NAME, __version__, chats, config, gh, gitops, llamacpp, memory, providers, publish as pub, shell, stats, templates, ui, vault
from . import commit as commit_mod
from .agent import Agent
from .llm import LLM, LLMError, list_models, ollama_models, probe

SLASH = ["/help", "/setup", "/providers", "/use", "/model", "/models", "/test", "/new", "/chats", "/load", "/publish", "/repos",
         "/stats", "/issues", "/repo", "/commitformat", "/personality", "/login", "/doctor", "/clear", "/exit"]

HELP = [
    ("/repo", "menu: upload, commit format, tag, delete, commits ... (works without AI)"),
    ("/publish [folder]", "folder to GitHub repo, with commits"),
    ("/commitformat", "set your own commit message"),
    ("/repos", "list your repos"),
    ("/stats [repo]", "stars, forks, views, clones"),
    ("/issues <repo>", "open issues"),
    ("/model", "pick another model from your API's list"),
    ("/model <name>", "switch to a model by name or list number"),
    ("/setup", "choose provider, API key and model"),
    ("/providers", "list your saved providers (cloud and local)"),
    ("/use <name>", "switch to a saved provider and connect"),
    ("/test", "test the AI connection"),
    ("/chats  /load <n>", "saved chats / resume one"),
    ("/chats delete <n|all>", "delete one saved chat or all of them"),
    ("/personality", "show, set <text>, clear or edit the AI personality"),
    ("/new  /clear", "new chat / clear screen"),
    ("/login  /doctor", "GitHub login / check everything"),
    ("/exit", "quit"),
]


# ---------------- helpers ----------------
def _cut(t: str, n: int) -> str:
    return t if len(t) <= n else t[: n - 1].rstrip() + "…"


def _utf8() -> None:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def ensure_gh(interactive: bool = True) -> bool:
    if not gh.installed():
        ui.err("GitHub CLI (gh) is not installed. Run `python GitPilot.py doctor` for install help.")
        return False
    if gh.auth_ok():
        return True
    if interactive and ui.confirm("GitHub CLI is not logged in. Log in now (opens your browser, no token needed)?", True):
        return gh.login_interactive() and gh.auth_ok()
    return False


def _open_path(path) -> None:
    """Open a file/folder in the default app (editor / file manager)."""
    import os
    import subprocess

    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        ui.warn(f"Could not open it automatically ({e}). Open it yourself: {path}")


def _size_gb(p) -> str:
    try:
        return f"{p.stat().st_size / 1e9:.1f} GB"
    except OSError:
        return "?"


def _llamacpp_setup(cfg: dict) -> None:
    ui.console.print("\n  [accent]1[/] Start llama.cpp for me  [dim](llama.cpp in llama-cpp/, model in model/)[/]\n"
                     "  [accent]2[/] Enter a llama-server link manually  [dim](your own server, another PC, ngrok/Colab link...)[/]")
    if ui.choose("llama.cpp mode", ["1", "2"], "1") == "2":
        while True:
            url = llamacpp.normalize_url(ui.ask("llama-server link", cfg.get("base_url") or "http://localhost:8080"))
            if url:
                break
            ui.warn("Please type a link or a port number.")
        key = ui.ask_key("API key (Enter if none)")
        cfg.update(llamacpp_model="", base_url=url, api_key=key, model=ui.ask("Model name (any text works)", "local"))
        st_ = llamacpp.healthy(url, 8.0, key)
        if st_ == 200:
            ui.ok(f"Reached {url}")
        elif st_ == 503:
            ui.warn(f"{url} is up but still loading the model - wait a bit before chatting.")
        else:
            ui.warn(f"Saved {url}, but it is not reachable right now. Start the server or fix the link, then run /setup again.")
        return
    # --- model: pick from the model/ folder, or type a path ---
    models = llamacpp.find_models()
    model = ""
    if models:
        ui.console.print(f"\n  Models found in [accent]{escape(str(config.MODEL_DIR))}[/]:")
        for i, m in enumerate(models, 1):
            ui.console.print(f"  [accent]{i}[/] {escape(llamacpp.model_label(m))}  [dim]({_size_gb(m)})[/]")
        while True:
            pick = ui.ask("Which model? (number, or paste another .gguf path)", "1").strip().strip('"')
            if pick.isdigit() and 1 <= int(pick) <= len(models):
                model = str(models[int(pick) - 1])
                break
            if pick and not pick.isdigit():
                model = pick
                break
            ui.warn(f"Type a number from 1 to {len(models)}, or a path to a .gguf file.")
    else:
        ui.warn(f"No .gguf model found. Put one in {config.MODEL_DIR}{os.sep}<name>{os.sep}main.gguf  "
                f"and run setup again - or paste a path now.")
        model = ui.ask("Path to a .gguf file (Enter to skip)", "").strip().strip('"')
    if model and not Path(model).expanduser().is_file():
        ui.warn("That file does not exist - saved anyway, fix it later with setup.")
    # --- llama-server: auto-found in llama-cpp/ ---
    found = llamacpp.find_server(dict(cfg, llamacpp_bin=""))
    if found:
        ui.ok(f"Found llama-server: {found}")
        binary = ""        # auto-detect every time
    else:
        ui.warn(f"llama-server was not found - the llama-cpp folder is empty: {config.LLAMA_DIR}\n"
                "  Download a llama.cpp release from https://github.com/ggml-org/llama.cpp/releases and unzip it into that folder.")
        binary = ui.ask("…or paste the path to llama-server (Enter to skip)", "").strip().strip('"')
        if binary and not Path(binary).expanduser().exists():
            ui.warn("That path does not exist - saved anyway, fix it later with /setup.")
        if not binary:
            ui.warn("Without llama-server GitPilot cannot start a local model. Add llama.cpp to llama-cpp/ and run /setup again - "
                    "or choose Ollama (3) or a cloud API key (1-2).")
    ctx = ui.ask("Context size (tokens)", str(cfg.get("llamacpp_ctx", 8192)))
    ngl = ui.ask("GPU layers (0 = CPU only, 99 = all on GPU)", str(cfg.get("llamacpp_gpu_layers", 0)))
    cfg.update(llamacpp_model=str(Path(model).expanduser()) if model else "", llamacpp_bin=binary, model="local",
               base_url="", llamacpp_ctx=int(ctx) if ctx.isdigit() else 8192,
               llamacpp_gpu_layers=int(ngl) if ngl.isdigit() else 0)


def _is_local_url(url: str) -> bool:
    return llamacpp.is_local(url if "://" in url else "http://" + url)


def _pick_model(names: list, current: str) -> str:
    """Numbered model list. Type a number, a name, or part of a name to filter a long list."""
    shown = names
    while True:
        view = shown[:40]
        ui.section("Models")
        ui.menu(view, view.index(current) if current in view else -1)
        if len(shown) > len(view):
            ui.dim(f"{len(shown) - len(view)} more - type part of a name to filter")
        default = str(view.index(current) + 1) if current in view else "1"
        pick = ui.ask("Model (number or name)", default).strip()
        if pick.isdigit() and 1 <= int(pick) <= len(view):
            return view[int(pick) - 1]
        if pick in names:
            return pick
        matches = [n for n in names if pick.lower() in n.lower()]
        if len(matches) == 1:
            return matches[0]
        if matches:
            shown = matches
            continue
        ui.warn(f"No model matches '{pick}'.")
        shown = names


def choose_model(cfg: dict, free_default: str = "") -> str:
    """Fetch the model list from the provider and let the user pick by number; typing a name is the fallback."""
    for attempt in range(3):
        with ui.thinking("Loading models…"):
            names, why = list_models(cfg)
        if names:
            return _pick_model(names, cfg.get("model", ""))
        if "key was rejected" in why and attempt < 2:
            ui.err("The API key was rejected. Paste it again.")
            cfg["api_key"] = ui.ask_key("Paste API key")
            continue
        ui.warn(f"Could not load the model list: {why}")
        break
    return ui.ask("Model name", cfg.get("model") or free_default).strip()


def model_cmd(st, arg: str = "") -> None:
    arg = arg.strip()
    if st.cfg.get("provider") in ("none", "", None):
        ui.warn("No AI configured. Run /setup.")
        return
    if st.cfg.get("provider") == "llamacpp":
        ui.info(f"Local model: {st.llm.label}. Change it with /setup.")
        return
    if arg and not arg.isdigit():
        model = arg
    else:
        with ui.thinking("Loading models…"):
            names, why = list_models(st.cfg)
        if not names:
            ui.warn(f"Could not load the model list: {why}")
            return
        if arg:
            if not 1 <= int(arg) <= len(names):
                ui.warn(f"Pick a number from 1 to {len(names)}.")
                return
            model = names[int(arg) - 1]
        else:
            model = _pick_model(names, st.cfg.get("model", ""))
    st.cfg["model"] = model
    config.save(st.cfg)
    st.llm = LLM(st.cfg)
    st.swap(st.chat)
    ui.ok(f"Model: {st.llm.label}")


def test_connection(llm: LLM) -> bool:
    """Send one tiny message and report what happened in plain words. True when the AI answered."""
    if not llm.available:
        ui.warn("No AI configured. Run /setup.")
        return False
    cfg = llm.cfg
    try:
        with ui.thinking("Testing connection… (a local model may take a minute to load)"):
            r = llm.chat([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=200)
    except LLMError as e:
        ui.err(f"The test failed: {e}")
        return False
    except Exception as e:      # the test must never crash the app
        ui.err(f"The test failed unexpectedly: {type(e).__name__}: {e}")
        return False
    if r.strip():
        ui.ok("Connected.")
    else:
        ui.warn("The server is running but the model sent an EMPTY reply. Try a different model "
                f"(log: {config.HOME / 'llama-server.log'}).")
    if llm.provider == "llamacpp":
        name = str(cfg.get("llamacpp_model", "")).lower()
        if any(t in name for t in ("-vl-", "vision", "llava")):
            ui.warn("This is a vision (VL) model. For chat use a plain text model.")
        if any(t in name for t in ("1b", "iq1", "iq2", "iq3")):
            ui.warn("This model is very small / heavily compressed, so it may ignore instructions (it can answer a test with "
                    "'No'). For good chat and commit messages use a 3B+ model in Q4_K_M or better.")
    return bool(r.strip())


def setup_wizard(cfg: dict) -> dict:
    ui.section("Setup")
    ui.menu([("Anthropic", "Claude API key"), ("OpenAI-compatible", "OpenAI, OpenRouter, Groq, ..."),
             ("Ollama", "local"), ("llama.cpp", "local GGUF"), ("No AI", "built-in commit styles only")])
    pick = ui.choose("Choice", ["1", "2", "3", "4", "5"], "1")
    prov = {"1": "anthropic", "2": "openai", "3": "ollama", "4": "llamacpp", "5": "none"}[pick]
    old = dict(cfg)
    same = old.get("provider") == prov
    if not same:
        cfg["model"] = ""           # a model name from another provider would just fail
    cfg.update(provider=prov, base_url="", api_key="")
    if prov == "none":
        cfg["model"] = ""
    elif prov == "anthropic":
        saved = old.get("api_key", "") if same else ""
        hint = "Enter keeps saved" if saved else "Enter uses ANTHROPIC_API_KEY"
        cfg["api_key"] = ui.ask_key(f"Anthropic API key ({hint})", saved)
        cfg["model"] = choose_model(cfg, "claude-sonnet-5-5")
    elif prov == "openai":
        url = ui.ask("Base URL (ends in /v1)", (old.get("base_url") if same else "") or "https://api.openai.com/v1").strip().strip("\"'")
        for tail in ("/chat/completions", "/completions"):
            if url.rstrip("/").endswith(tail):
                url = url.rstrip("/")[: -len(tail)]
        url = url.rstrip("/")
        cfg["base_url"] = url
        saved = old.get("api_key", "") if same and (old.get("base_url") or "").rstrip("/") == url else ""
        env_name = config.env_key_name({"provider": "openai", "base_url": url})
        env_set = bool(env_name and os.environ.get(env_name))
        hint = ("Enter keeps saved" if saved else f"Enter uses ${env_name}" if env_set else "empty only for a local server")
        key = ui.ask_key(f"API key ({hint})", saved)
        if not key and not env_set and not _is_local_url(url):
            ui.warn("Cloud services need an API key.")
            key = ui.ask_key("API key")
        cfg["api_key"] = key
        cfg["model"] = choose_model(cfg, "gpt-4o-mini")
    elif prov == "ollama":
        url = llamacpp.normalize_url(ui.ask("Ollama URL", (old.get("base_url") if same else "") or "http://localhost:11434")) \
            or "http://localhost:11434/v1"
        cfg["base_url"] = url
        names = ollama_models(url)
        if names:
            cfg["model"] = _pick_model(names, cfg.get("model", ""))
        else:
            ui.warn(f"Ollama is not answering at {url}." if names is None else "Ollama has no models yet (ollama pull llama3.1).")
            cfg["model"] = ui.ask("Model name", cfg.get("model") or "llama3.1").strip()
    else:
        _llamacpp_setup(cfg)
    config.save(cfg)
    llm = LLM(cfg)
    if llm.available:
        test_connection(llm)
        offer_to_save_provider(cfg)
    else:
        ui.ok("Saved. Running without AI.")
    return cfg


# ---------------- saved providers ----------------
def _suggest_name(cfg: dict) -> str:
    """A friendly default name such as 'groq', 'anthropic' or 'ollama-llama3.1'."""
    prov = cfg.get("provider", "")
    if prov == "openai":
        host = (urlparse(cfg.get("base_url") or "https://api.openai.com/v1").hostname or "openai").split(".")
        words = [w for w in host if w not in ("api", "www", "com", "ai", "io", "xyz", "org")]
        return words[0] if words else "openai"
    if prov in ("ollama", "llamacpp"):
        model = cfg.get("model") or Path(cfg.get("llamacpp_model", "")).stem
        return f"{prov}-{model}"[:40] if model and model != "local" else prov
    return prov or "my-ai"


def offer_to_save_provider(cfg: dict) -> None:
    """Ask once, right after setup works: 'save this under a name so you can switch back to it later?'"""
    if not ui.confirm("Save this as a provider so you can switch to it later with /use?", True):
        return
    while True:
        name = ui.ask("Name for this provider", _suggest_name(cfg)).strip()
        if not providers.valid_name(name):
            ui.warn("Use letters, numbers, spaces, dots, dashes or underscores (up to 40 characters).")
            continue
        if providers.exists(name) and not ui.confirm(f"'{name}' already exists. Replace it?", False):
            continue
        break
    try:
        providers.save(name, cfg)
        providers.set_active(name)
    except providers.ProviderError as e:
        ui.err(str(e))
        return
    note = f" (key fingerprint {vault.short_fingerprint(cfg['api_key'])})" if cfg.get("api_key") else ""
    ui.ok(f"Saved provider '{name}'{note}. Switch back any time with /use {name}")


def providers_cmd(args: list, st=None) -> None:
    """providers [list | add | use <name> | remove <name> | rename <old> <new>]  (also /providers and /use in the chat)."""
    action = (args[0] if args else "list").lower()
    rest = args[1:]
    if action == "list":
        table = providers.rows()
        if not table:
            ui.info("No saved providers yet. Create one with:  python GitPilot.py providers add")
            return
        ui.table("Saved providers", ["#", "Name", "Type", "Model", "Where", "Key fingerprint", ""], table)
        ui.dim("Switch with:  /use <name or number>   (in the chat)   or   python GitPilot.py providers use <name>")
    elif action == "add":
        cfg = setup_wizard(st.cfg if st else config.load())
        if st:
            st.cfg = cfg
            st.llm = LLM(cfg)
            st.swap(st.chat)
    elif action in ("use", "connect"):
        use_provider(" ".join(rest), st)
    elif action in ("remove", "delete", "rm"):
        name = providers.find(" ".join(rest))
        if not name:
            ui.warn("Usage: providers remove <name or number>  (see: providers list)")
        elif ui.confirm(f"Remove saved provider '{name}'? Its stored key is deleted too.", False):
            providers.remove(name)
            ui.ok(f"Removed '{name}'.")
    elif action == "rename":
        if len(rest) != 2:
            ui.warn("Usage: providers rename <old name> <new name>")
            return
        old = providers.find(rest[0])
        try:
            if not old:
                raise providers.ProviderError(f"No saved provider called '{rest[0]}'.")
            providers.rename(old, rest[1])
            ui.ok(f"Renamed '{old}' to '{rest[1]}'.")
        except providers.ProviderError as e:
            ui.err(str(e))
    else:
        ui.warn("Usage: providers [list | add | use <name> | remove <name> | rename <old> <new>]")


def use_provider(text: str, st=None) -> None:
    """Pick a saved provider and connect: load its settings and key, start the local server if it needs one, test it."""
    if not providers.names():
        ui.info("No saved providers yet. Create one with /providers add  (or run /setup and answer yes to saving).")
        return
    name = providers.find(text)
    if not name:
        if text.strip():
            ui.warn(f"No saved provider matches '{text}'.")
        providers_cmd(["list"])
        return
    base = st.cfg if st else config.load()
    try:
        cfg = providers.activate(name, base)
    except providers.ProviderError as e:
        ui.err(str(e))
        return
    llm = LLM(cfg)
    if st:
        st.cfg, st.llm = cfg, llm
        st.swap(st.chat)
    ui.ok(f"Switched to '{name}'  ({llm.label})")
    if cfg.get("provider") == "llamacpp" and llm.available:
        try:
            with ui.thinking("Loading local model…"):
                llamacpp.ensure_running(cfg)
        except llamacpp.LlamaError as e:
            ui.err(str(e))
            return
    if llm.available:
        test_connection(llm)


def folders_cmd() -> None:
    ui.kv("Your folders (next to GitPilot.py)", [
        ("llama-cpp/", f"{config.LLAMA_DIR}  - put llama.cpp here (optional, only for local GGUF models)"),
        ("model/", f"{config.MODEL_DIR}  - put models here (model/llama3.B/main.gguf)"),
        ("memory/", f"{config.MEMORY_DIR}  - the AI saves its memory here"),
        ("personality.md", f"{config.PERSONALITY_FILE}  - write the AI's personality here"),
        ("config + chats", f"{config.HOME}  - encrypted API keys, saved providers, chats, stats"),
    ])


def personality_cmd(arg: str = "") -> None:
    """/personality  -> show | set [text] -> write it from the app | clear -> remove it | edit -> open personality.md"""
    word, _, rest = arg.strip().partition(" ")
    word, rest = word.lower(), rest.strip()
    if word == "edit":
        _open_path(config.PERSONALITY_FILE)
        ui.info(f"Opened {config.PERSONALITY_FILE} - save it and it applies on your next message.")
        return
    if word == "clear":
        config.PERSONALITY_FILE.write_text(config.PERSONALITY_TEMPLATE, "utf-8")
        ui.ok("Personality removed.")
        return
    if word == "set":
        text = rest or ui.ask("Describe the personality in your own words").strip()
        if not text:
            ui.warn("Nothing typed - the personality was not changed.")
            return
        config.ensure_dirs()
        config.PERSONALITY_FILE.write_text(config.PERSONALITY_TEMPLATE + text + "\n", "utf-8")
        ui.ok("Personality saved. It applies on your next message.")
        return
    text = config.personality_text()
    if text:
        ui.kv("Personality", [("Active", text[:600] + ("…" if len(text) > 600 else ""))])
    else:
        ui.info("No personality set yet.")
    ui.dim("/personality set <text>   /personality clear   /personality edit")


def doctor(cfg: dict) -> None:
    rows = []
    ok_git = shell.have("git")
    rows.append(("Python", f"{platform.python_version()}", "ok" if sys.version_info >= (3, 9) else "need 3.9+"))
    rows.append(("git", shell.run(["git", "--version"]).out.strip() if ok_git else "missing", "ok" if ok_git else "install: https://git-scm.com"))
    ok_gh = gh.installed()
    rows.append(("GitHub CLI", (shell.run(["gh", "--version"]).out.splitlines() or ["installed"])[0] if ok_gh else "missing",
                 "ok" if ok_gh else "Windows: winget install GitHub.cli · macOS: brew install gh · Linux: https://cli.github.com"))
    if ok_gh:
        logged = gh.auth_ok()
        rows.append(("GitHub login", gh.whoami() if logged else "not logged in", "ok" if logged else "run: python GitPilot.py login"))
    if ok_git:
        name = shell.run(["git", "config", "--global", "user.name"]).out.strip()
        rows.append(("git identity", name or "not set globally", "ok" if name else "GitPilot will use your GitHub noreply address"))
    llm = LLM(cfg)
    rows.append(("AI", llm.label, "ok" if llm.available else "optional: run python GitPilot.py setup"))
    if cfg.get("provider") in ("anthropic", "openai"):
        has_key = bool(config.api_key(cfg))
        local_url = cfg.get("provider") == "openai" and _is_local_url(cfg.get("base_url") or "https://api.openai.com/v1")
        rows.append(("API key", "found" if has_key else "none", "ok" if has_key or local_url else
                     "missing - run /setup (without a key every message fails)"))
    if cfg.get("provider") in ("anthropic", "openai"):
        with ui.thinking("Checking the API…"):
            for what, res in probe(cfg):
                rows.append((f"API {what}", res, ""))
    if cfg.get("provider") == "llamacpp":
        if llamacpp.managed(cfg):
            sv = llamacpp.find_server(cfg)
            rows.append(("llama-server", sv or "missing", "ok" if sv else "set its path with: python GitPilot.py setup"))
            mf = Path(cfg["llamacpp_model"]).expanduser().is_file()
            rows.append(("GGUF model", llamacpp.model_label(cfg["llamacpp_model"]), "ok" if mf else "file not found - put it in model/<name>/main.gguf and run setup"))
        else:
            st_ = llamacpp.healthy(llamacpp.base_url(cfg))
            rows.append(("llama.cpp server", llamacpp.base_url(cfg), "ok" if st_ == 200 else "not reachable - start llama-server"))
    saved = providers.names()
    bad = [n for n in saved if providers.key_status(n) == "damaged"]
    rows.append(("Saved providers", f"{len(saved)} saved" + (f", active: {providers.active_name()}" if providers.active_name() else ""),
                 "ok" if not bad else f"key problem in: {', '.join(bad)} - add them again"))
    rows.append(("Personality", "set" if config.personality_text() else "not set", "ok" if config.personality_text() else "optional: write one in personality.md"))
    rows.append(("Memory", f"{len(memory.list_memories())} files in {config.MEMORY_DIR}", "ok"))
    rows.append(("Chats", f"{len(chats.list_chats())} saved in {config.CHATS_DIR}", "ok"))
    ui.table("GitPilot doctor", ["Check", "Result", "Status"], rows)


def ask_repo_settings(cfg: dict, plain: bool = False, current: dict = None) -> dict:
    """Everything about a NEW repo, asked one by one (no AI needed): description, visibility, tags (GitHub topics),
    license, .gitignore, README. plain=True (used by /repo) shows the questions without hint text next to them.
    current = the existing repo's info: the visibility question then starts at its current value."""
    h = not plain
    cur_vis = ("private" if current.get("private") else "public") if current else ""
    ui.section("Repository")
    desc = ui.ask("Description" + (" (Enter to skip)" if h else ""), hint=h).strip()
    vis = ui.choose("Visibility", ["private", "public"], cur_vis or cfg.get("default_visibility", "private"), hint=h)
    topics = ui.ask("Topics, separated by commas" + (" (Enter to skip)" if h else ""), hint=h).strip()
    lic = ui.choose("License", ["none", "mit", "apache-2.0", "gpl-3.0", "bsd-3-clause", "mpl-2.0", "unlicense"], "none", hint=h)
    gi = ui.confirm("Create a .gitignore?", False, hint=h)
    rd = ui.confirm("Create a README?", False, hint=h)
    return {"description": desc, "visibility": vis, "topics": pub.clean_topics(topics), "license": lic,
            "gitignore": gi, "readme": rd, "set_visibility": bool(cur_vis) and vis != cur_vis}


def commit_placeholders_help() -> None:
    ui.dim("Placeholders: " + "  ".join(a for a, _b, _c in commit_mod.PLACEHOLDERS))


def ask_commit_format(cfg: dict, llm, save: bool = True, plain: bool = False) -> tuple:
    """Ask how commits should be written. Returns (template, format, style).
    Without an AI the user is asked for a commit TYPE/format and may build their own message from placeholders."""
    have_ai = bool(llm is not None and getattr(llm, "available", False))
    ui.section("Commit messages")
    saved_t, saved_f = cfg.get("commit_template", ""), cfg.get("commit_format", "")
    rows = [("1", "Plain built-in messages"),
            ("2", "My own format"),
            ("3", "Pick a style")]
    if have_ai:
        rows.append(("4", "AI writes them"))
    rows.append(("5", "Manual: I type the message of every file"))
    for k, t in rows:
        ui.console.print(f" [blue]{k}[/]  {escape(t)}")
    if saved_t:
        ui.dim(f"Saved format: {saved_t}" + (f"   (format = {saved_f})" if saved_f else "") )
    default = "2" if saved_t else ("4" if have_ai else "1")
    pick = ui.choose("Choose", [r[0] for r in rows], default, hint=not plain)
    template, fmt, style = "", "", ""
    if pick == "2":
        commit_placeholders_help()
        template = ui.ask("Your commit message", saved_t).strip()
        bad = commit_mod.unknown_tokens(template)
        if bad:
            ui.warn(f"Unknown placeholder(s): {', '.join(bad)} - they will be left as typed.")
        if "format" in {x.lower() for x in commit_mod.template_tokens(template)}:
            fmt = ui.ask("Commit type for %format%", saved_f).strip()
        if save and ui.confirm("Remember this format for next time?", True, hint=not plain):
            cfg["commit_template"], cfg["commit_format"] = template, fmt
            config.save(cfg)
    elif pick == "3":
        style = ui.choose("Style", ["gitmoji", "simple", "lowercase"], "simple", hint=not plain)
    elif pick == "4":
        style = ui.ask("Describe the style")
    elif pick == "5":
        style = commit_mod.MANUAL
    if pick in ("1", "3", "4", "5") and saved_t and save and ui.confirm("Forget the saved custom format?", False, hint=not plain):
        cfg["commit_template"], cfg["commit_format"] = "", ""
        config.save(cfg)
    return template, fmt, style


def commitformat_cmd(cfg: dict, llm) -> None:
    t, f, _ = ask_commit_format(cfg, llm, save=True)
    if not t:
        ui.info("No custom format active - the built-in style / AI is used.")


def _preview_commits(opts, llm) -> None:
    try:
        d = pub.preview(opts, llm)
    except (pub.PublishError, gh.GhError, gitops.GitError) as e:
        ui.err(str(e))
        return
    ui.table(f"Commits that would be made ({d['files']} files)", ["Group", "Files", "Message"],
             [(c["group"], c["files"], c["subject"]) for c in d["commits"]])


def upload_wizard(cfg: dict, llm, st=None) -> None:
    """/repo -> upload: a folder OR a single file to GitHub, asking how the commit should read."""
    if not ensure_gh():
        return
    raw = ui.ask("Folder or file to upload", str(Path.cwd())).strip().strip('"')
    p = Path(raw).expanduser()
    if not p.exists():
        ui.err(f"Not found: {raw}")
        return
    only = None
    if p.is_file():
        only, folder = [p.name], p.parent
        ui.info(f"Uploading the single file {p.name} (the rest of {folder} is not touched).")
    else:
        folder = p
    mine = [r["nameWithOwner"] for r in gh.list_repos(None, 100)] if ui.confirm("Add to one of your existing repos?", False, hint=False) else []
    use_existing = False
    if mine:
        ui.menu(mine)
        n = ui.ask("Number or name of the repo")
        full = mine[int(n) - 1] if n.isdigit() and 0 < int(n) <= len(mine) else gh.resolve(n)
        owner, name = full.split("/", 1)
        use_existing = True
    else:
        owner, name = "", ui.ask("New repo name", (p.stem if p.is_file() else folder.name))
    cur = None
    if use_existing:
        try:
            cur = gh.repo_info(f"{owner}/{name}")
        except Exception:
            cur = None
    rs = ask_repo_settings(cfg, plain=True, current=cur)
    template, fmt, style = ask_commit_format(cfg, llm, plain=True)
    manual = style == commit_mod.MANUAL
    mode = "files" if (manual or (template and commit_mod.uses_per_file(template))) else ui.choose(
        "Commits", ["files", "folders", "single"], "files", hint=False)
    tag = ui.ask("Release tag", hint=False).strip()
    opts = pub.PublishOptions(path=str(folder), name=name, description=rs.get("description", ""), visibility=rs.get("visibility", "private"),
                              owner=owner, license=rs.get("license", "none"), gitignore=rs.get("gitignore", False),
                              readme=rs.get("readme", False), topics=rs.get("topics"),
                              style=style, mode=mode, use_existing=use_existing, template=template, fmt=fmt,
                              read_content=bool(cfg.get("commit_read_content", True)), only=only, tag=tag,
                              set_visibility=rs.get("set_visibility", False))
    if not manual and ui.confirm("Preview the commits first?", True, hint=False):
        _preview_commits(opts, llm)
    run_publish(opts, llm, assume_yes=False)


def _pick_repo(prompt: str = "Repo (name or owner/name)") -> str:
    rows = gh.list_repos(None, 100)
    names = [r["nameWithOwner"] for r in rows]
    ui.menu(names[:30])
    n = ui.ask(prompt).strip()
    if n.isdigit() and 0 < int(n) <= len(names):
        return names[int(n) - 1]
    return gh.resolve(n) if n else ""


def repo_menu(cfg: dict, llm, st=None) -> None:
    """/repo - everything you can do with a repo, step by step. Works without any AI."""
    ui.section("Repo menu")
    actions = [("1", "Upload a folder or file"),
               ("2", "Set my commit format"),
               ("3", "Add a release tag"),
               ("4", "Show commits of a repo"),
               ("5", "Show tags and releases"),
               ("6", "Delete a file from a repo"),
               ("7", "Delete a repo"),
               ("8", "List my repos"),
               ("0", "Back")]
    for k, t in actions:
        ui.console.print(f" [blue]{k}[/]  {escape(t)}")
    pick = ui.choose("What do you want to do", [a[0] for a in actions], "0")
    if pick == "0":
        return
    if pick == "1":
        return upload_wizard(cfg, llm, st)
    if pick == "2":
        return commitformat_cmd(cfg, llm)
    if not ensure_gh():
        return
    try:
        if pick == "8":
            return repos_cmd()
        full = _pick_repo()
        if not full:
            return
        if pick == "3":
            tag = ui.ask("Tag name").strip()
            title = ui.ask("Release title", tag)
            notes = ui.ask("Notes")
            if ui.confirm(f"Create tag/release {tag} on {full}?", True):
                ui.ok(gh.release_create(full, tag, title, notes))
        elif pick == "4":
            rows = gh.commits(full, 30)
            ui.table(f"Last commits of {full}", ["SHA", "Message", "By", "Date"], [(r["sha"], r["message"], r["by"], r["date"]) for r in rows])
        elif pick == "5":
            ui.table(f"Tags of {full}", ["Tag", "SHA"], [(t["tag"], t["sha"]) for t in gh.tags_list(full)] or [("(none)", "")])
            ui.table(f"Releases of {full}", ["Tag", "Title", "Published"],
                     [(r["tagName"], r.get("name", ""), str(r.get("publishedAt", ""))[:10]) for r in gh.releases(full)] or [("(none)", "", "")])
        elif pick == "6":
            path = ui.ask("File path inside the repo").strip()
            if path and ui.confirm(f"DELETE {path} from {full}?", False):
                ui.ok(gh.delete_file_remote(full, path, f"Remove {Path(path).name}"))
        elif pick == "7":
            from . import tools as tools_mod
            if ui.confirm(f"PERMANENTLY DELETE {full}? This cannot be undone.", False):
                out = tools_mod.delete_repo(repo=full)
                (ui.ok if out.startswith("Deleted") else ui.warn)(out)
    except (gh.GhError, gitops.GitError, ValueError) as e:
        ui.err(str(e))


def publish_wizard(cfg: dict, llm, path: str = "") -> None:
    if not ensure_gh():
        return
    ui.section("Publish to GitHub")
    path = path or ui.ask("Folder path", str(Path.cwd()))
    p = Path(path).expanduser()
    name = ui.ask("Repo name", p.name)
    rs = ask_repo_settings(cfg)
    template, fmt, style = ask_commit_format(cfg, llm)
    mode = "files" if (style == commit_mod.MANUAL or (template and commit_mod.uses_per_file(template))) else ui.choose("Commits", ["files", "folders", "single"], "files")
    opts = pub.PublishOptions(path=path, name=name, description=rs["description"], visibility=rs["visibility"], license=rs["license"],
                              gitignore=rs["gitignore"], readme=rs["readme"], topics=rs["topics"],
                              style=style, mode=mode, template=template, fmt=fmt,
                              read_content=bool(cfg.get("commit_read_content", True)))
    run_publish(opts, llm, assume_yes=False)


def run_publish(opts, llm, assume_yes=False) -> None:
    try:
        r = pub.publish(opts, llm, assume_yes=assume_yes)
    except (pub.PublishError, gh.GhError, gitops.GitError) as e:
        ui.err(str(e))
        return
    if r.get("status") == "published":
        ui.table("Commits", ["SHA", "Files", "Message"], [(c["sha"], c["files"], c["subject"]) for c in r["commits"]])
        if r.get("tag"):
            ui.ok(f"Tagged {r['tag']}")
    else:
        ui.info("Cancelled.")


def repos_cmd(owner: str = "") -> None:
    if not ensure_gh():
        return
    with ui.thinking("Fetching repos…"):
        rows = gh.list_repos(owner or None, 100)
    ui.table(f"{len(rows)} repos", ["Repo", "Vis", "★", "Forks", "Lang", "Updated"],
             [(r["nameWithOwner"], "private" if r["isPrivate"] else "public", r["stargazerCount"], r["forkCount"],
               (r.get("primaryLanguage") or {}).get("name", ""), r["updatedAt"][:10]) for r in rows])


def stats_cmd(repo: str = "") -> None:
    if not ensure_gh():
        return
    cols = ["Repo", "★", "Forks", "Views 14d", "Views total*", "Clones 14d", "Traffic"]
    if repo:
        with ui.thinking("Fetching…"):
            rows = [stats.refresh(gh.resolve(repo))]
    else:
        with ui.thinking("Collecting stats for all repos…"):
            d = stats.totals()
        rows, t = d["repos"], d["totals"]
    ui.table("Repo stats", cols, [(r["repo"], r["stars"], r["forks"], r["views_14d"], r["views_total"], r["clones_14d"],
                                   r["traffic"]) for r in rows])
    if not repo:
        ui.kv("Totals", [("Repos", t["repos"]), ("Stars", t["stars"]), ("Forks", t["forks"]),
                         ("Views (14 days)", t["views_14d"]), ("Views (tracked total)", t["views_total"]),
                         ("Clones (14 days)", t["clones_14d"])])
    ui.dim("* total grows as GitPilot saves each refresh (GitHub keeps 14 days)")


def issues_cmd(repo: str) -> None:
    if not ensure_gh():
        return
    rows = gh.issues(gh.resolve(repo), "open", 30)
    ui.table(f"Open issues in {repo}", ["#", "Title", "By", "Labels"],
             [(i["number"], i["title"], (i.get("author") or {}).get("login", ""), ", ".join(x["name"] for x in i.get("labels", []))) for i in rows])


# ---------------- chat ----------------
class State:
    def __init__(self, cfg):
        self.cfg, self.llm = cfg, LLM(cfg)
        self.chat = chats.new()
        self.agent = Agent(cfg, self.llm, self.chat)

    def swap(self, chat):
        self.chat = chat
        self.agent = Agent(self.cfg, self.llm, chat)


def handle_slash(line: str, st: State) -> bool:
    cmd, _, arg = line.strip().partition(" ")
    arg = arg.strip()
    if cmd in ("/exit", "/quit"):
        return False
    if cmd == "/help":
        ui.table("Commands", ["Command", ""], HELP)
    elif cmd == "/new":
        st.swap(chats.new())
        ui.ok("New chat.")
    elif cmd == "/clear":
        ui.console.clear()
        ui.banner(__version__, st.llm.label)
    elif cmd == "/personality":
        personality_cmd(arg)
    elif cmd == "/chats" and arg.lower().startswith(("delete", "del", "rm")):
        _, _, ref = arg.partition(" ")
        ref = ref.strip()
        if not ref:
            ui.warn("Usage: /chats delete <number or id>   or   /chats delete all")
        elif ref.lower() == "all":
            if ui.confirm(f"Delete ALL {len(chats.list_chats())} saved chats? This cannot be undone.", False, hint=False):
                n = chats.delete_all()
                st.swap(chats.new())
                ui.ok(f"Deleted {n} chat(s). Started a new chat.")
        else:
            rows = chats.list_chats()
            hit = rows[int(ref) - 1] if ref.isdigit() and 0 < int(ref) <= len(rows) else next((r for r in rows if r[0].startswith(ref)), None)
            if not hit:
                ui.warn("No such chat. See /chats for the numbers.")
            elif ui.confirm(f"Delete chat \"{hit[1][:50]}\"?", False, hint=False):
                chats.delete(hit[0])
                if hit[0] == st.chat.id:
                    st.swap(chats.new())
                    ui.ok("Deleted. Started a new chat.")
                else:
                    ui.ok("Deleted.")
    elif cmd == "/chats":
        rows = chats.list_chats()[:20]
        ui.table("Saved chats (newest first)", ["#", "Title", "Messages", "ID"], [(i + 1, r[1], r[2], r[0]) for i, r in enumerate(rows)])
        ui.dim("Delete: /chats delete <number>   or   /chats delete all")
    elif cmd == "/load":
        c = chats.load(arg) if arg else None
        if c:
            st.swap(c)
            ui.ok(f"Loaded: {c.title}")
            for m in c.messages[-6:]:
                if m["kind"] == "text":
                    ui.dim(("User: " if m["role"] == "user" else "Pilot: ") + m["content"][:200].replace("\n", " "))
        else:
            ui.warn("Usage: /load <number or id> (see /chats)")
    elif cmd == "/publish":
        publish_wizard(st.cfg, st.llm, arg)
    elif cmd == "/repo":
        repo_menu(st.cfg, st.llm, st)
    elif cmd == "/commitformat":
        commitformat_cmd(st.cfg, st.llm)
    elif cmd == "/repos":
        repos_cmd(arg)
    elif cmd == "/stats":
        stats_cmd(arg)
    elif cmd == "/issues":
        issues_cmd(arg) if arg else ui.warn("Usage: /issues <repo>")
    elif cmd == "/doctor":
        doctor(st.cfg)
    elif cmd == "/login":
        ensure_gh()
    elif cmd == "/setup":
        st.cfg = setup_wizard(st.cfg)
        st.llm = LLM(st.cfg)
        st.swap(st.chat)
    elif cmd == "/providers":
        providers_cmd(arg.split(), st)
    elif cmd == "/use":
        use_provider(arg, st)
    elif cmd == "/test":
        test_connection(st.llm)
    elif cmd in ("/model", "/models"):
        model_cmd(st, arg)
    else:
        ui.warn("Unknown command. Type /help")
    return True


def chat_loop(cfg: dict, resume: str = "") -> None:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.history import FileHistory

    st = State(cfg)
    ui.banner(__version__, st.llm.label)
    if resume:
        c = chats.load(resume)
        if c:
            st.swap(c)
            ui.ok(f"Resumed: {c.title}")
    if not st.llm.available:
        ui.warn("No AI configured. Run /setup.")
    if st.llm.available and st.cfg.get("provider") == "llamacpp":
        try:
            with ui.thinking("Loading local model…"):
                llamacpp.ensure_running(st.cfg)
            ui.ok("Local model ready.")
        except llamacpp.LlamaError as e:
            ui.err(str(e))

    session = None
    if sys.stdin.isatty():
        try:
            # no popup menu and no bottom bar: Tab still completes a /command
            session = PromptSession(history=FileHistory(str(config.HISTORY_FILE)), completer=WordCompleter(SLASH, WORD=True),
                                    complete_while_typing=False)
        except Exception:      # e.g. NoConsoleScreenBufferError in mintty / some IDE terminals
            session = None
    prompt = FormattedText([(f"{ui.BLUE} bold", " User "), (ui.GREY, "» ")])
    while True:
        try:
            try:
                ui.console.print()
                line = session.prompt(prompt) if session else input(" User » ")
            except (KeyboardInterrupt, EOFError):
                raise
            except Exception:  # the rich prompt broke mid-session: switch to the plain one
                session = None
                continue
        except KeyboardInterrupt:
            continue
        except EOFError:
            break
        line = line.strip()
        if not line:
            continue
        if line.startswith("/"):
            try:
                if not handle_slash(line, st):
                    break
            except KeyboardInterrupt:
                ui.warn("Cancelled.")
            except Exception as e:
                ui.err(f"{type(e).__name__}: {e}")
            continue
        if not st.llm.available:
            try:
                if not st.agent.quick(line):
                    ui.warn("No AI configured, so only simple requests work (\"my repos\", \"my stats\", \"issues in me/app\"). "
                            "Run /setup to add an AI.")
            except KeyboardInterrupt:
                ui.warn("Cancelled.")
            continue
        try:
            st.agent.turn(line)
        except KeyboardInterrupt:
            ui.warn("Cancelled.")
    ui.dim("Bye")


# ---------------- entry point ----------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="GitPilot.py", description=f"{APP_NAME}: AI copilot for GitHub, in your terminal.")
    p.add_argument("--version", action="version", version=f"{APP_NAME} {__version__}")
    sub = p.add_subparsers(dest="cmd")
    c = sub.add_parser("chat", help="open the chat (default)")
    c.add_argument("--resume", metavar="N|ID", default="")
    a = sub.add_parser("ask", help="one-shot question/task for the AI")
    a.add_argument("text", nargs="+")
    pb = sub.add_parser("publish", help="publish a folder as a GitHub repo")
    pb.add_argument("path", nargs="?", default="")
    pb.add_argument("--name"); pb.add_argument("--desc", default="")
    g = pb.add_mutually_exclusive_group()
    g.add_argument("--public", action="store_true"); g.add_argument("--private", action="store_true")
    pb.add_argument("--license", default=None, help="mit, apache-2.0, gpl-3.0, ... or none")
    pb.add_argument("--gitignore", action="store_true", help="also create a .gitignore (off by default)")
    pb.add_argument("--readme", action="store_true", help="also create a README (off by default)")
    pb.add_argument("--no-gitignore", action="store_true", help=argparse.SUPPRESS); pb.add_argument("--no-readme", action="store_true", help=argparse.SUPPRESS)
    pb.add_argument("--style", default="", help="gitmoji | lowercase | conventional | any text")
    pb.add_argument("--mode", choices=["files", "folders", "single"], default="files", help="files = one commit per file (default)")
    pb.add_argument("--owner", default=""); pb.add_argument("--use-existing", action="store_true")
    pb.add_argument("--no-ai", action="store_true"); pb.add_argument("-y", "--yes", action="store_true")
    pb.add_argument("--dry-run", action="store_true", help="only preview the commits")
    pb.add_argument("--template", default="", help="your commit message with %%placeholders%%")
    pb.add_argument("--format", default="", help="what %%format%% becomes (Draft, Fix ...)")
    pb.add_argument("--tag", default="", help="release tag for the last commit")
    pb.add_argument("--topics", default="", help="repo tags, comma separated")
    pb.add_argument("--manual", action="store_true", help="show every file name and type its commit message yourself")
    sub.add_parser("repo", help="menu: upload, commit format, tag, delete ...")
    sub.add_parser("commitformat", help="set your own commit message format")
    r = sub.add_parser("repos"); r.add_argument("owner", nargs="?", default="")
    s = sub.add_parser("stats"); s.add_argument("repo", nargs="?", default="")
    i = sub.add_parser("issues"); i.add_argument("repo")
    sub.add_parser("setup", help="choose the AI provider/model")
    pv = sub.add_parser("providers", help="saved AI providers: list, add, use, remove, rename")
    pv.add_argument("action", nargs="?", default="list")
    pv.add_argument("name", nargs="*")
    sub.add_parser("test", help="test the AI connection")
    sub.add_parser("login", help="log in to GitHub through gh (no token)")
    sub.add_parser("doctor", help="check git, gh, login, AI")
    sub.add_parser("home", help="print the data folder")
    sub.add_parser("memory", help="list the AI's memory files")
    pe = sub.add_parser("personality", help="show the AI personality (personality.md)")
    pe.add_argument("action", nargs="?", default="show", choices=["show", "edit"])
    sub.add_parser("folders", help="where memory, models and llama-cpp live")
    sub.add_parser("chats", help="list saved chats")
    return p


def main(argv=None) -> None:
    _utf8()
    args = build_parser().parse_args(argv)
    cfg = config.load()
    memory.rebuild_index()
    cmd = args.cmd or "chat"
    try:
        if cmd == "chat":
            chat_loop(cfg, getattr(args, "resume", ""))
        elif cmd == "ask":
            llm = LLM(cfg)
            if not llm.available:
                ui.err("No AI configured. Run `python GitPilot.py setup`.")
                sys.exit(1)
            Agent(cfg, llm, chats.new()).turn(" ".join(args.text))
        elif cmd == "publish":
            llm = LLM(cfg)
            if not args.name and not args.path:
                return publish_wizard(cfg, llm)
            if not args.dry_run and not ensure_gh():      # a preview needs no GitHub login
                sys.exit(1)
            path = args.path or str(Path.cwd())
            opts = pub.PublishOptions(
                path=path, name=args.name or Path(path).expanduser().resolve().name, description=args.desc,
                visibility="public" if args.public else "private" if args.private else cfg.get("default_visibility", "private"),
                license=args.license if args.license is not None else "none",
                gitignore=args.gitignore and not args.no_gitignore, readme=args.readme and not args.no_readme, style=commit_mod.MANUAL if args.manual else args.style, mode=args.mode,
                owner=args.owner, use_existing=args.use_existing, use_ai=not args.no_ai,
                template=args.template or cfg.get("commit_template", ""), fmt=args.format or cfg.get("commit_format", ""),
                tag=args.tag, topics=args.topics, read_content=bool(cfg.get("commit_read_content", True)))
            if args.dry_run:
                d = pub.preview(opts, llm)
                ui.table(f"Preview: {d['files']} files", ["Group", "Files", "Message"], [(c["group"], c["files"], c["subject"]) for c in d["commits"]])
                for s_ in d["excluded_sensitive"]:
                    ui.warn(f"Would skip secret-looking file: {s_}")
            else:
                run_publish(opts, llm, assume_yes=args.yes or cfg.get("auto_confirm", False))
        elif cmd == "repo":
            repo_menu(cfg, LLM(cfg))
        elif cmd == "commitformat":
            commitformat_cmd(cfg, LLM(cfg))
        elif cmd == "repos":
            repos_cmd(args.owner)
        elif cmd == "stats":
            stats_cmd(args.repo)
        elif cmd == "issues":
            issues_cmd(args.repo)
        elif cmd == "setup":
            setup_wizard(cfg)
        elif cmd == "providers":
            providers_cmd([args.action] + args.name)
        elif cmd == "test":
            if not test_connection(LLM(cfg)):
                sys.exit(1)
        elif cmd == "login":
            ensure_gh()
        elif cmd == "doctor":
            doctor(cfg)
        elif cmd == "home":
            print(config.HOME)
        elif cmd == "memory":
            ui.table("AI memory", ["File", "About"], memory.list_memories() or [("(none yet)", "")])
        elif cmd == "personality":
            personality_cmd("edit" if args.action == "edit" else "")
        elif cmd == "folders":
            folders_cmd()
        elif cmd == "chats":
            ui.table("Saved chats", ["ID", "Title", "Messages"], [(r[0], r[1], r[2]) for r in chats.list_chats()[:30]])
    except (KeyboardInterrupt, EOFError):
        ui.warn("Cancelled.")
        sys.exit(130)


def _crash(exc: BaseException) -> None:
    import traceback

    log = config.HOME / "crash.log"
    try:
        config.HOME.mkdir(parents=True, exist_ok=True)
        log.write_text(f"GitPilot {__version__} · Python {platform.python_version()} · {platform.platform()}\n\n"
                       + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)), "utf-8")
    except OSError:
        pass
    try:
        ui.err(f"GitPilot hit an unexpected error: {type(exc).__name__}: {exc}")
        ui.dim(f"Details saved to {log}. Run `python GitPilot.py doctor` to check your setup.")
    except Exception:
        print(f"GitPilot error: {type(exc).__name__}: {exc}  (see {log})")


def run() -> None:
    try:
        main()
    except SystemExit:
        raise
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as e:
        _crash(e)
        sys.exit(1)


if __name__ == "__main__":
    run()
