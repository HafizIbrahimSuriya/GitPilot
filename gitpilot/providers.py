"""Saved AI providers ("profiles").

You set a provider up once (cloud API or local model), give it a name, and GitPilot remembers it. Later you just pick
the name and GitPilot connects - no more typing keys or URLs.

    python GitPilot.py providers                # list what you saved
    python GitPilot.py providers add            # create one (same questions as setup, then you name it)
    python GitPilot.py providers use work-groq  # switch to it and connect
    python GitPilot.py providers remove work-groq

Profiles live in ~/.gitpilot/providers.json. The API key of each one is stored encrypted, next to its SHA-256
fingerprint (see vault.py). The file looks like this:

    {
      "active": "work-groq",
      "providers": {
        "work-groq": {"provider": "openai", "model": "...", "base_url": "...", "api_key_enc": "gp1:...", "key_hash": "..."},
        "home-ollama": {"provider": "ollama", "model": "llama3.1", "base_url": "http://localhost:11434/v1"}
      }
    }
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from . import config, llamacpp, vault

# The settings that describe HOW to connect. Everything else in config.json (license, visibility...) is not part of a provider.
CONNECTION_FIELDS = (
    "provider", "model", "base_url",
    "llamacpp_model", "llamacpp_bin", "llamacpp_ctx", "llamacpp_gpu_layers", "llamacpp_port", "llamacpp_args",
)

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,39}$")


class ProviderError(Exception):
    pass


def _file() -> Path:
    return config.HOME / "providers.json"


def _read() -> dict:
    try:
        data = json.loads(_file().read_text("utf-8"))
        if isinstance(data.get("providers"), dict):
            return data
    except (OSError, ValueError, AttributeError):
        pass
    return {"active": "", "providers": {}}


def _write(data: dict) -> None:
    config.ensure_dirs()
    _file().write_text(json.dumps(data, indent=2), "utf-8")
    try:
        os.chmod(_file(), 0o600)
    except OSError:
        pass


def valid_name(name: str) -> bool:
    return bool(NAME_RE.match(name or ""))


def names() -> list:
    return sorted(_read()["providers"], key=str.lower)


def active_name() -> str:
    data = _read()
    return data["active"] if data["active"] in data["providers"] else ""


def exists(name: str) -> bool:
    return name in _read()["providers"]


def find(text: str) -> str:
    """Turn what the user typed into a saved name: a list number ("2"), the exact name, or any case/prefix of it."""
    text = (text or "").strip()
    all_names = names()
    if text.isdigit() and 1 <= int(text) <= len(all_names):
        return all_names[int(text) - 1]
    for n in all_names:
        if n.lower() == text.lower():
            return n
    starts = [n for n in all_names if n.lower().startswith(text.lower())] if text else []
    return starts[0] if len(starts) == 1 else ""


def save(name: str, cfg: dict) -> None:
    """Save the connection settings of `cfg` under `name` (overwrites a profile with the same name)."""
    if not valid_name(name):
        raise ProviderError("Use 1-40 letters, numbers, spaces, dots, dashes or underscores (it must start with a letter or number).")
    if cfg.get("provider") in (None, "", "none"):
        raise ProviderError("There is no AI to save - choose a provider first.")
    entry = {k: cfg[k] for k in CONNECTION_FIELDS if k in cfg and cfg[k] not in ("", None)}
    key = cfg.get("api_key", "")
    if key:
        entry["api_key_enc"] = vault.encrypt(key)
        entry["key_hash"] = vault.fingerprint(key)
    data = _read()
    data["providers"][name] = entry
    _write(data)


def remove(name: str) -> None:
    data = _read()
    if name not in data["providers"]:
        raise ProviderError(f"No saved provider called '{name}'.")
    del data["providers"][name]
    if data["active"] == name:
        data["active"] = ""
    _write(data)


def rename(old: str, new: str) -> None:
    if not valid_name(new):
        raise ProviderError("That name is not allowed (letters, numbers, spaces, . - _ ; up to 40 characters).")
    data = _read()
    if old not in data["providers"]:
        raise ProviderError(f"No saved provider called '{old}'.")
    if new in data["providers"] and new != old:
        raise ProviderError(f"'{new}' already exists.")
    data["providers"][new] = data["providers"].pop(old)
    if data["active"] == old:
        data["active"] = new
    _write(data)


def _entry(name: str) -> dict:
    data = _read()
    if name not in data["providers"]:
        raise ProviderError(f"No saved provider called '{name}'.")
    return data["providers"][name]


def key_status(name: str) -> str:
    """'none' | 'ok' | 'damaged' - 'ok' means the key decrypts AND its SHA-256 matches the saved fingerprint."""
    e = _entry(name)
    if not e.get("api_key_enc"):
        return "none"
    try:
        return "ok" if vault.matches(vault.decrypt(e["api_key_enc"]), e.get("key_hash", "")) else "damaged"
    except vault.VaultError:
        return "damaged"


def build_cfg(name: str, base: dict) -> dict:
    """The full config to use for provider `name`: `base` (your other settings) + the provider's connection settings + its key."""
    e = _entry(name)
    cfg = dict(base)
    for k in CONNECTION_FIELDS:                # start clean so nothing leaks over from the previous provider
        cfg[k] = config.DEFAULTS.get(k, "")
    cfg.update({k: v for k, v in e.items() if k in CONNECTION_FIELDS})
    cfg["api_key"] = ""
    if e.get("api_key_enc"):
        try:
            key = vault.decrypt(e["api_key_enc"])
        except vault.VaultError as err:
            raise ProviderError(f"The key of '{name}' could not be opened: {err}. Add the provider again.") from err
        if e.get("key_hash") and not vault.matches(key, e["key_hash"]):
            raise ProviderError(f"The key of '{name}' does not match its saved hash. Add the provider again.")
        cfg["api_key"] = key
    return cfg


def set_active(name: str) -> None:
    data = _read()
    if name not in data["providers"]:
        raise ProviderError(f"No saved provider called '{name}'.")
    data["active"] = name
    _write(data)


def activate(name: str, base: dict) -> dict:
    """Make `name` the provider in use: remember it as active, write it to config.json, and return the new config."""
    cfg = build_cfg(name, base)
    set_active(name)
    config.save(cfg)
    return cfg


def rows() -> list:
    """One display row per saved provider: (number, name, kind, model, where, key fingerprint, active mark)."""
    data = _read()
    out = []
    for i, name in enumerate(names(), 1):
        e = data["providers"][name]
        kind = {"anthropic": "Anthropic", "openai": "OpenAI-compatible", "ollama": "Ollama", "llamacpp": "llama.cpp"}.get(
            e.get("provider", ""), e.get("provider", "?"))
        model = e.get("model") or (Path(e["llamacpp_model"]).name if e.get("llamacpp_model") else "")
        url = e.get("base_url", "")
        is_local = e.get("provider") in config.LOCAL_PROVIDERS or bool(url and llamacpp.is_local(url))
        where = "local" if is_local else "cloud"
        key = vault.short_fingerprint(e["key_hash"], True) if e.get("key_hash") else "-"
        out.append((i, name, kind, model, where, key, "active" if data["active"] == name else ""))
    return out
