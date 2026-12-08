<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-light.svg">
  <img alt="GitPilot - AI copilot for GitHub, in your terminal" src="assets/banner-dark.svg" width="100%">
</picture>

<br>

[![Version](https://img.shields.io/badge/version-1.0.0-000000?style=for-the-badge)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/Python-3.9%2B-000000?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![GitHub CLI](https://img.shields.io/badge/uses-GitHub%20CLI-000000?style=for-the-badge&logo=github&logoColor=white)](https://cli.github.com)
[![License: MIT](https://img.shields.io/badge/license-MIT-000000?style=for-the-badge)](LICENSE)
[![No token](https://img.shields.io/badge/GitHub%20token-not%20needed-000000?style=for-the-badge)](#install-and-run)

**Point it at a folder. It creates the repo, writes the commit messages, commits and pushes.**
No token, no exe, no installer - just a Python script.

Made by **[HafizIbrahimSuriya](https://github.com/HafizIbrahimSuriya)**

</div>

---

## Why GitPilot

| | |
|---|---|
| **One sentence to publish** | `publish C:\code\app as my-app, private, MIT, lowercase commits` |
| **No token** | Talks to GitHub through the official `gh` CLI. You log in once in the browser. |
| **Cloud or local AI** | Anthropic, any OpenAI-compatible API (OpenAI, Groq, OpenRouter...), Ollama or your own llama.cpp model. |
| **Saved providers** | Set an AI up once, give it a name, switch later with `/use name`. |
| **Keys stay private** | API keys are encrypted on disk and verified with a SHA-256 hash. |
| **Safe by default** | Secret-looking files are never committed, and it asks before anything destructive. |

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-install-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-install-light.svg">
  <img alt="Quick start" src="assets/banner-install-dark.svg" width="100%">
</picture>

## Install and run

```bash
python setup.py               # downloads the libraries (rich, prompt_toolkit, requests), tests GitPilot, checks git + gh
python setup.py --repair      # only if something is broken: force a fresh download of the libraries
python GitPilot.py login      # log in to GitHub (opens your browser, no token)
python GitPilot.py setup      # pick your AI: cloud API key, Ollama, or local llama.cpp
python GitPilot.py test       # check that the AI answers
python GitPilot.py            # open the chat
```

You need [Python 3.9+](https://python.org), [git](https://git-scm.com) and the [GitHub CLI](https://cli.github.com).
If you skip `setup.py`, `python GitPilot.py` downloads the libraries by itself on first run. If your system Python is locked
(Debian/Ubuntu/Homebrew) it uses a private environment in `~/.gitpilot/venv` automatically.

`python GitPilot.py doctor` checks everything. Without an AI configured GitPilot still publishes using built-in commit styles.

## Use

```bash
python GitPilot.py                       # chat: "publish C:\code\app as my-app, private, MIT, lowercase commits"
python GitPilot.py publish               # guided wizard
python GitPilot.py publish ./app --name my-app --desc "My app" --public --license apache-2.0 \
        --no-gitignore --no-readme --style gitmoji --mode folders
python GitPilot.py publish ./app --dry-run        # preview the commits only
python GitPilot.py repos | stats [repo] | issues <repo> | memory | chats | home
```

**Publish options** - public/private, license (mit, apache-2.0, gpl-3.0, agpl-3.0, lgpl-3.0, bsd-2-clause, bsd-3-clause,
mpl-2.0, unlicense, isc, cc0-1.0, bsl-1.0, none), `.gitignore` on/off, README on/off, commit style, commit mode
(`folders` = one commit per top-level folder, `single`, `files`).

**Commit styles** - empty = plain messages like `Add example.txt` (no `feat:` / `docs:`); `gitmoji`, `lowercase`, `conventional`; or describe your own in plain words
("short, lowercase, start with a verb" - needs an AI). Messages are written from **file names and change status only**;
file contents are never sent to the AI.

**Safety** - secret-looking files (`.env`, `*.pem`, `id_rsa*`...) and files over 95 MB are never committed, and
`node_modules`/`venv`/caches are always excluded. Existing `.gitignore`/`LICENSE`/README are never overwritten.
It asks before publishing, and always before delete, archive, rename or visibility changes.

**Stats** - GitHub only keeps 14 days of traffic, so each refresh is saved locally and "views total" keeps growing.

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-providers-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-providers-light.svg">
  <img alt="Saved providers" src="assets/banner-providers-dark.svg" width="100%">
</picture>

## Saved providers

Set an AI up **once**, give it a name, and GitPilot remembers it. After that you only pick the name - GitPilot loads the URL,
model and key, starts the local server if the provider needs one, and tests the connection for you.

```text
User » /setup
  ... choose the provider, paste the key, pick the model ...
  ■ Connected.
  » Save this as a provider so you can switch to it later with /use? [y/n] (y): y
  » Name for this provider (groq): groq
  ■ Saved provider 'groq' (key fingerprint dac15746d9bd). Switch back any time with /use groq

User » /providers
  #  Name         Type               Model            Where   Key fingerprint
  1  groq         OpenAI-compatible  openai/gpt-oss   cloud   dac15746d9bd     active
  2  home-ollama  Ollama             llama3.1         local   -

User » /use home-ollama
  ■ Switched to 'home-ollama'  (ollama:llama3.1)
  ■ Connected.
```

| In the chat | Same thing from the shell | What it does |
|---|---|---|
| `/providers` | `python GitPilot.py providers` | list what you saved |
| `/providers add` | `python GitPilot.py providers add` | create one (same questions as `/setup`, then you name it) |
| `/use <name or number>` | `python GitPilot.py providers use <name>` | switch to it and connect (cloud **or** local) |
| `/providers rename <old> <new>` | `python GitPilot.py providers rename <old> <new>` | rename |
| `/providers remove <name>` | `python GitPilot.py providers remove <name>` | delete it and its stored key |

The provider you picked last is the one GitPilot opens with next time.

**Cloud model:** `setup` -> **1** (Anthropic) or **2** (any OpenAI-compatible service: OpenAI, Groq, OpenRouter ...). Paste your
API key, or set `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GROQ_API_KEY` / `OPENROUTER_API_KEY` (a key from the environment is only
ever sent to its own service). Example for Groq: URL `https://api.groq.com/openai/v1`, model `openai/gpt-oss-120b`, key from
<https://console.groq.com/keys>.

**Local model, easiest - Ollama:** install [Ollama](https://ollama.com), run `ollama pull llama3.1`, then `setup` -> **3**.
GitPilot lists your installed models and lets you pick one.

**Local model - llama.cpp (optional):** the `llama-cpp/` folder ships **empty**. Download a
[llama.cpp release](https://github.com/ggml-org/llama.cpp/releases), unzip it into `llama-cpp/`, put your `.gguf` in
`model/<name>/main.gguf`, then `setup` -> **4**. GitPilot finds both by itself, **starts the server for you**, waits until the
model is loaded and stops it on exit. Context size and GPU layers are asked in setup. Already run your own server? Pick mode 2
and give its URL. Server log: `~/.gitpilot/llama-server.log`.

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-security-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-security-light.svg">
  <img alt="Keys stay private" src="assets/banner-security-dark.svg" width="100%">
</picture>

## How your API key is stored

Your key is **never written as plain text**. Two different tools do two different jobs:

| | Job | Why |
|---|---|---|
| **Encrypt** | Stores the key so GitPilot can get it back and connect for you. | A hash cannot be reversed, so on its own it could never reconnect. |
| **Hash (SHA-256)** | Stores a fingerprint of the key. | Shows you *which* key is saved (`dac15746d9bd`) and detects a damaged or edited entry before it is used. |

```text
~/.gitpilot/
  vault.key         <- random secret made on first use (owner-only permissions)
  config.json       <- the active AI:   "api_key_enc": "gp1:...",  "api_key_hash": "..."
  providers.json    <- every saved provider, each with its own encrypted key + hash
```

The encryption uses only the Python standard library (HMAC-SHA256 keystream with a random nonce per key, plus an HMAC tag so
tampering is detected). Keys saved by older versions in plain text still work and are encrypted the next time you save.

**What this protects:** someone who opens `config.json` or `providers.json` (a backup, a screen share, an accidental `git add`)
sees no readable key. **What it does not protect:** someone who can read your whole `~/.gitpilot` folder *and* `vault.key`
(for example, anyone logged in as you) - the same limit every local password store has without a master password. Keep
`~/.gitpilot` out of any repo; GitPilot itself keeps it outside the folders it publishes.

<br>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/banner-commands-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="assets/banner-commands-light.svg">
  <img alt="Commands" src="assets/banner-commands-dark.svg" width="100%">
</picture>

## Chat commands

| Command | What it does |
|---|---|
| `/publish [folder]` | folder to GitHub repo, with commits |
| `/repos` `/stats [repo]` `/issues <repo>` | your repos, stars/forks/views/clones, open issues |
| `/providers` `/use <name>` | list your saved providers / switch and connect |
| `/setup` | choose provider, API key and model |
| `/model [name or number]` | pick another model from your API's list |
| `/test` | test the AI connection |
| `/chats` `/load <n>` `/new` | saved chats / resume one / start fresh |
| `/chats delete <n or all>` | delete one saved chat, or all of them |
| `/personality [set <text> / clear / edit]` | show or change the AI's personality from the app |
| `/login` `/doctor` | GitHub login / check everything |
| `/clear` `/exit` | clear the screen / quit |

**Plain requests just work** - even with a tiny local model or no AI at all: `my repos`, `my stats`, `stats for owner/repo`,
`issues in owner/repo`, `tell me about owner/repo`, `am I logged in`, `publish C:\code\app as app, public, MIT`. Everything else
goes to the AI, which can use all of GitPilot's tools.

## Your folders

Folders you fill sit **next to** `GitPilot.py`:

```text
GitPilot/
  GitPilot.py
  llama-cpp/       <- (optional, ships empty) unzip llama.cpp here
  model/           <- put models here:        model/llama3.B/main.gguf
  memory/          <- the AI saves its memory here (.md files you can read/edit/delete)
  personality.md   <- write the personality you want the AI to have
```

`python GitPilot.py folders` prints their paths. Your keys, saved providers, chats and stats live separately in `~/.gitpilot`
(so they never end up in a repo you publish).

**Personality:** open `personality.md` (or `python GitPilot.py personality edit`), write in plain words how the AI should talk, save. It applies on
the next message.

**Memory:** just say "remember that I like lowercase commits". The AI writes a `.md` file in `memory/` and reads them back in
every chat.

## Something not working?

`python GitPilot.py test` (or `/test`) sends one small message and tells you exactly what failed and what to change.
GitPilot automatically retries a rejected request in simpler formats, merges messages so local chat templates accept them, trims
the history to your model's context size and hides `<think>` blocks.

If GitPilot ever fails it prints a short message and saves the details to `~/.gitpilot/crash.log`. Most problems are fixed by
`python setup.py --repair`. `python GitPilot.py doctor` checks everything, including your saved providers.

## Project layout

```text
GitPilot.py          <- run this
gitpilot/
  cli.py             chat, commands, setup wizard, /providers and /use
  providers.py       saved providers (name -> connection settings + encrypted key)
  vault.py           encrypt / decrypt / hash API keys
  config.py          paths and settings
  llm.py  llamacpp.py  agent.py  tools.py  router.py  memory.py  chats.py
  publish.py  commit.py  gh.py  gitops.py  templates.py  stats.py  ui.py  bootstrap.py
assets/              logo and banners (black & white, GitHub dark + light)
CHANGELOG.md         release notes
tests/               python -m unittest discover -s tests -v
```

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use a fake AI server and a temporary folder, so they need no internet, API key or model, and never touch your real
`~/.gitpilot`.

---

<div align="center">

<img src="assets/logo.png" alt="GitPilot logo" width="72">

**GitPilot** - made with care by **[HafizIbrahimSuriya](https://github.com/HafizIbrahimSuriya)**

[MIT License](LICENSE)

</div>
