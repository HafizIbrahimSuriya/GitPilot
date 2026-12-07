"""The agent loop. Tools are called through fenced ```tool blocks, so it works with ANY model
(Claude, GPT, Ollama, local GGUF via llama.cpp ...), with or without native tool calling."""
from __future__ import annotations

import json
import os
import platform
import re
import time

from . import chats, config, memory, router, tools, ui
from .llm import LLMError, RateLimitError

# the closing ``` is optional at the very end: small models often forget it, or the reply was cut right after the JSON
TOOL_RE = re.compile(r"```(?:tool|json)?[ \t]*\n?(\{.*?\})[ \t]*\n?(?:```|\Z)", re.S)
MAX_RESULT = 3500        # shorter tool results = fewer tokens to send back every step = faster replies


def parse_calls(text: str) -> list:
    calls = []
    for m in TOOL_RE.finditer(text):
        try:
            d = json.loads(m.group(1))
        except Exception:
            if "```tool" in m.group(0):
                calls.append({"tool": "__invalid__", "args": {}})
            continue
        if isinstance(d, dict) and "tool" in d:
            calls.append({"tool": str(d["tool"]), "args": d.get("args") or d.get("arguments") or {}})
    return calls


def strip_calls(text: str) -> str:
    return TOOL_RE.sub(lambda m: "" if ('"tool"' in m.group(1) or "```tool" in m.group(0)) else m.group(0), text).strip()


class Agent:
    def __init__(self, cfg: dict, llm, chat: chats.Chat):
        self.cfg, self.llm, self.chat = cfg, llm, chat
        tools.CTX.cfg, tools.CTX.llm = cfg, llm

    def system_prompt(self) -> str:
        local = self.cfg.get("provider") in config.LOCAL_PROVIDERS
        # small local models read the prompt slowly (a few tokens/second on CPU): give them names + short args only
        tool_lines = "\n".join((f"- {t.name}({tools.short_params(t.params)})" if local else
                                f"- {t.name}({t.params}) - {t.desc.split('. ')[0].rstrip('.')}.")
                               for t in tools.visible(local))
        persona = config.personality_text()
        persona_block = ([ "", "## Your personality (set by the user in personality.md - stay in this character in every reply)",
                           persona, "(This changes your tone and style only. The tool-calling format and safety rules below still apply.)"]
                         if persona else [])
        if local:      # small local models: short prompt = much faster
            return "\n".join([
                "You are GitPilot, a terminal assistant. You CAN access the user's GitHub account and local folders through the tools "
                "below (the gh CLI is already logged in). Never say you cannot access GitHub - call a tool instead. Be concise.",
                *persona_block,
                f"Today: {time.strftime('%Y-%m-%d')}. OS: {platform.system()}.",
                "To call a tool reply with ONLY this block and nothing else:\n```tool\n"
                '{"tool": "list_repos", "args": {"limit": 30}}\n```\n'
                "The result comes back as [tool_result]. Then answer the user in plain words (no tool block).",
                'Examples: "my repos" -> list_repos | "my stats" -> total_stats | "issues of me/app" -> list_issues {"repo": "me/app"} '
                '| "am I logged in" -> check_setup | "publish C:\\code\\app as app" -> publish_folder {"path": "C:\\code\\app", "name": "app"}',
                "Tools:", tool_lines,
                f"ONLY these tool names exist: {tools.names_line(True)}. Never call any other name; if nothing fits, say so in plain words.",
                "For publish_folder give `name` as one plain word-or-dashes name and leave `owner` out unless the user named one.",
                "The app asks the user to confirm publishing and risky actions. Keep answers to 1-3 short sentences.",
            ])
        return "\n".join([
            "You are GitPilot, an AI agent in the user's terminal that manages their GitHub with the GitHub CLI (gh, "
            "already logged in - no tokens needed) and git.",
            *persona_block,
            f"Today: {time.strftime('%Y-%m-%d')}. OS: {platform.system()}. Working dir: {os.getcwd()}.",
            "",
            "## Calling tools",
            "To use a tool, reply with a fenced block and nothing after it:",
            "```tool",
            '{"tool": "tool_name", "args": {"key": "value"}}',
            "```",
            "You then receive the output in a message starting with [tool_result]. Call tools one at a time, continue until "
            "the task is done, then answer in plain Markdown with NO tool block. Never invent tool output.",
            "",
            tool_lines,
            "",
            f"ONLY these {len(tools.visible(False))} tools exist (exact names): {tools.names_line(False)}.",
            "Never call a tool that is not in this list (no git_push, create_repo, commit, run_shell, edit_file ...). "
            "If the user asks for something no tool can do, say so in plain words.",
            tools.CHEAT_SHEET,
            tools.NO_TOOL_FOR,
            "",
            "## Rules",
            "- To publish a folder you need `path` and `name`. If the user did not give description, visibility, license, "
            ".gitignore/README on-off or commit style, ask ONE short question offering the defaults "
            "(private, no license, no .gitignore, no README, no topics, plain commit messages) - or just use defaults if they said to ignore/skip/default. Description and topics (the repo's tags) belong in that question too. "
            "Never add a license, .gitignore or README unless the user asked for it, and never use feat:/docs:/chore: prefixes.",
            "- publish_folder: `name` is just the repo name (letters, digits, - _ . ; no spaces, no owner/ prefix). Leave `owner` EMPTY "
            "unless the user named an owner or organization - never invent one (no 'me', 'user', 'username'). If publish_folder fails, "
            "tell the user the exact error; do not retry with a made-up owner or name.",
            "- Commit messages: unless the user gave a template, leave commit_template empty. Then GitPilot writes specific messages "
            "(a short subject plus a description of what each file does). If the user wants their own format use commit_template with "
            "placeholders %filename% (example.txt), %name% (example), %Name% (Example), %ext%, %folder%, %format% (set with commit_format), "
            "%status% (Add/Update/Remove) and %countcommit% (commit number). A template with %filename% makes one commit per file.",
            "- Tags: to tag a repo use create_release (repo, tag like v1.0.0) - it creates the tag and a release. publish_folder can also "
            "tag at publish time with tag='v1.0.0'.",
            "- Deleting a repo: when the user clearly asks to delete one, call delete_repo with the exact repo name. The app asks them to "
            "confirm and to type the name; never ask for a token and never say you cannot delete. Delete ONE file with delete_repo_file.",
            "- Messages are generated from file NAMES (and a short peek at text files). The app asks the user to confirm publishing and any "
            "destructive action (delete, archive, rename, visibility change). Never try to bypass this.",
            "- Never read, print, or store secrets (tokens, .env files, private keys).",
            "- 'Total views': GitHub only keeps 14 days of traffic, so GitPilot accumulates daily numbers locally; explain this briefly.",
            "- Be concise: answer in 1-4 short sentences unless the user asks for detail. No long intros, no recaps of tool output. "
            "Use short lists and tables when they help.",
            "",
            "## Your memory (.md files you own, saved in the memory folder)",
            memory.context_text(),
            "Save durable facts worth remembering (default license/visibility/commit style, repo names and notes, decisions, "
            "what the user asks you to remember) with memory_write; read a file with memory_read when relevant. "
            "Keep memories short and never store secrets.",
        ])

    def quick(self, text: str) -> bool:
        """Run an obvious plain-language request (my repos, my stats, issues in X, publish <folder> ...) directly, without the AI.
        Returns True when it was handled. Works with tiny local models and with no AI configured."""
        r = router.route(text)
        if not r:
            return False
        self.chat.add("user", text)
        ui.tool_call(r["tool"], r["args"])
        try:
            with ui.thinking("Working…"):
                out, ok = router.execute(r)
        except KeyboardInterrupt:
            raise
        except Exception as e:      # a shortcut must never crash the chat
            out, ok = f"{type(e).__name__}: {e}", False
        (ui.assistant if ok else ui.err)(out)
        self.chat.add("assistant", out)
        return True

    def _keep(self) -> int:
        return 14 if self.cfg.get("provider") in config.LOCAL_PROVIDERS else 24      # short history = faster replies

    def _drop_unanswered(self, count: int) -> None:
        """The AI call failed: take the question back out of the chat so a retry does not send it twice."""
        last = self.chat.messages[-1] if self.chat.messages else {}
        if len(self.chat.messages) == count and last.get("role") == "user" and last.get("kind") == "text":
            self.chat.messages.pop()
            self.chat.save()

    def turn(self, user_text: str) -> None:
        if self.quick(user_text):
            return
        self.chat.add("user", user_text)
        max_steps = int(self.cfg.get("max_agent_steps", 12))
        max_limit_waits = int(self.cfg.get("rate_limit_agent_retries", 3))
        steps = limit_waits = 0
        while steps < max_steps:
            asked = len(self.chat.messages)
            try:
                with ui.thinking():   # rebuilt each step so new memories show up immediately
                    reply = self.llm.chat(self.chat.llm_messages(keep=self._keep()), system=self.system_prompt(),
                                          tools=tools.openai_schemas(self.cfg.get("provider") in config.LOCAL_PROVIDERS),
                                          auto_continue=True,
                                          on_continue=lambda n: ui.dim(f"(reply was cut off - continuing automatically, part {n + 1}...)"))
            except RateLimitError as e:
                # The API key hit its limit. Everything done so far (chat + tool results) is already saved in self.chat, so wait
                # and ask the AI again at the SAME step: it carries on exactly where it was.
                if not e.hopeless and limit_waits < max_limit_waits:
                    limit_waits += 1
                    pause = min(max(e.wait, 30.0), 180.0)
                    ui.warn(f"Rate limit still active - waiting {int(pause)}s, then carrying on from where I was "
                            f"({limit_waits}/{max_limit_waits})...")
                    time.sleep(pause)
                    continue
                ui.err(str(e))
                self._drop_unanswered(asked)
                if len(self.chat.messages) > 1 and not e.hopeless:
                    ui.warn("Your chat is saved. Say 'continue' and I will carry on from where I stopped.")
                return
            except LLMError as e:
                ui.err(str(e))
                self._drop_unanswered(asked)
                return
            except Exception as e:      # never let a strange reply kill the chat
                ui.err(f"Unexpected error talking to the AI: {type(e).__name__}: {e}")
                self._drop_unanswered(asked)
                return
            steps += 1
            limit_waits = 0
            if getattr(self.llm, "cut_off", False):
                ui.warn("The reply is still cut off after several automatic continues. Say 'continue', or raise "
                        '"max_tokens" in ~/.gitpilot/config.json.')
            self.chat.add("assistant", reply or "(no reply)")
            calls = parse_calls(reply)
            text = strip_calls(reply) if calls else reply
            if text.strip():
                ui.assistant(text)
            elif not calls:
                ui.warn("The AI sent an empty reply. Try again or rephrase; a very small local model may need a bigger one.")
            if not calls:
                return
            results = []
            for c in calls[:4]:
                results.append(self.run_tool(c["tool"], c["args"]))
            self.chat.add("user", "\n\n".join(results), kind="tool_result")
        ui.warn("Stopped after the maximum number of steps. Say 'continue' to keep going.")

    def run_tool(self, name: str, args: dict) -> str:
        if name == "__invalid__":
            return "[tool_result name=error]\nInvalid JSON in the tool block. Send exactly one valid JSON object."
        if not isinstance(args, dict):
            args = {}
        real, args = tools.resolve(name, args)          # a made-up name that clearly means a real tool is corrected
        if real is None:
            return (f"[tool_result name={name}]\nERROR: '{name}' is not a tool and does not exist. Do NOT call it again. "
                    f"The only tools are: {tools.names_line(False)}. " + tools.NO_TOOL_FOR)
        if real != name:
            ui.dim(f"(no tool called '{name}' - using {real})")
        name, t = real, tools.TOOLS[real]
        ui.tool_call(name, args)
        if t.danger:
            msg = t.danger(args)
            if msg and not ui.confirm(f"{msg}. Allow?", default=False):
                ui.tool_result("declined by user")
                return f"[tool_result name={name}]\nThe user DECLINED this action. Do not retry it."
        try:
            out = str(t.fn(**args))
        except TypeError as e:
            out = f"ERROR: bad arguments ({e}). Expected: {t.params}"
        except Exception as e:  # tool failures go back to the model, not the crash handler
            out = f"ERROR: {type(e).__name__}: {e}"
        ui.tool_result(out)
        if len(out) > MAX_RESULT:
            out = out[:MAX_RESULT] + "\n...[truncated]"
        return f"[tool_result name={name}]\n{out}"
