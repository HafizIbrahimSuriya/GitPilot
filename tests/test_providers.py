"""Tests for the API-key vault and the saved providers.   Run:  python -m unittest discover -s tests -v

Only the standard library is needed, and nothing touches your real ~/.gitpilot (a temp folder is used).
"""
import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

TMP = tempfile.mkdtemp(prefix="gitpilot-prov-test-")
os.environ.setdefault("GITPILOT_HOME", TMP)

from gitpilot import config, providers, vault   # noqa: E402

KEY = "gsk_test_1234567890abcdef"


class VaultTests(unittest.TestCase):
    def test_round_trip(self):
        token = vault.encrypt(KEY)
        self.assertTrue(token.startswith(vault.PREFIX))
        self.assertNotIn(KEY, token)
        self.assertEqual(vault.decrypt(token), KEY)

    def test_same_key_gives_different_tokens(self):
        self.assertNotEqual(vault.encrypt(KEY), vault.encrypt(KEY))      # fresh random nonce every time

    def test_empty_and_plain_values(self):
        self.assertEqual(vault.encrypt(""), "")
        self.assertEqual(vault.decrypt(""), "")
        self.assertEqual(vault.decrypt("old-plain-key"), "old-plain-key")   # keys saved by older versions still work

    def test_unicode_key(self):
        self.assertEqual(vault.decrypt(vault.encrypt("kéy-ü-✓")), "kéy-ü-✓")

    def test_tampering_is_detected(self):
        token = vault.encrypt(KEY)
        flipped = token[:-3] + ("A" if token[-3] != "A" else "B") + token[-2:]
        with self.assertRaises(vault.VaultError):
            vault.decrypt(flipped)
        with self.assertRaises(vault.VaultError):
            vault.decrypt(vault.PREFIX + "not-base64!!")
        with self.assertRaises(vault.VaultError):
            vault.decrypt(vault.PREFIX + "QUJD")                          # too short

    def test_hash(self):
        h = vault.fingerprint(KEY)
        self.assertEqual(len(h), 64)
        self.assertTrue(vault.matches(KEY, h))
        self.assertFalse(vault.matches(KEY + "x", h))
        self.assertFalse(vault.matches(KEY, ""))
        self.assertEqual(vault.short_fingerprint(KEY), h[:12])

    @unittest.skipIf(os.name == "nt", "file modes are not meaningful on Windows")
    def test_secret_file_is_owner_only(self):
        vault.encrypt("x")
        self.assertEqual(oct(os.stat(vault._key_file()).st_mode & 0o777), "0o600")


class ConfigTests(unittest.TestCase):
    def test_key_is_not_written_in_plain_text(self):
        config.save(dict(config.DEFAULTS, provider="openai", model="m", api_key=KEY))
        raw = config.CONFIG_FILE.read_text("utf-8")
        self.assertNotIn(KEY, raw)
        on_disk = json.loads(raw)
        self.assertNotIn("api_key", on_disk)
        self.assertEqual(on_disk["api_key_hash"], vault.fingerprint(KEY))
        self.assertEqual(config.load()["api_key"], KEY)

    def test_old_plain_config_still_loads_and_gets_encrypted_on_save(self):
        config.CONFIG_FILE.write_text(json.dumps({"provider": "openai", "model": "m", "api_key": "legacy-key"}), "utf-8")
        cfg = config.load()
        self.assertEqual(cfg["api_key"], "legacy-key")
        config.save(cfg)
        self.assertNotIn("legacy-key", config.CONFIG_FILE.read_text("utf-8"))

    def test_unreadable_key_does_not_crash(self):
        config.CONFIG_FILE.write_text(json.dumps({"provider": "openai", "api_key_enc": vault.PREFIX + "QUJD"}), "utf-8")
        self.assertEqual(config.load()["api_key"], "")


class ProviderTests(unittest.TestCase):
    def setUp(self):
        for n in providers.names():
            providers.remove(n)

    def cloud(self, **kw):
        return dict(config.DEFAULTS, provider="openai", model="gpt-oss", base_url="https://api.groq.com/openai/v1",
                    api_key=KEY, **kw)

    def local(self):
        return dict(config.DEFAULTS, provider="ollama", model="llama3.1", base_url="http://localhost:11434/v1")

    def test_save_list_and_find(self):
        providers.save("groq", self.cloud())
        providers.save("Home Ollama", self.local())
        self.assertEqual(providers.names(), ["groq", "Home Ollama"])
        self.assertEqual(providers.find("1"), "groq")
        self.assertEqual(providers.find("home ollama"), "Home Ollama")
        self.assertEqual(providers.find("gr"), "groq")
        self.assertEqual(providers.find("nope"), "")
        kinds = {r[1]: r[4] for r in providers.rows()}
        self.assertEqual(kinds, {"groq": "cloud", "Home Ollama": "local"})

    def test_key_is_encrypted_in_providers_file(self):
        providers.save("groq", self.cloud())
        raw = providers._file().read_text("utf-8")
        self.assertNotIn(KEY, raw)
        self.assertIn(vault.fingerprint(KEY), raw)
        self.assertEqual(providers.key_status("groq"), "ok")

    def test_activate_connects_with_the_saved_key(self):
        providers.save("groq", self.cloud())
        providers.save("ollama", self.local())
        base = dict(config.DEFAULTS, license_marker="kept", default_license="apache-2.0")
        cfg = providers.activate("groq", base)
        self.assertEqual((cfg["provider"], cfg["model"], cfg["api_key"]), ("openai", "gpt-oss", KEY))
        self.assertEqual(cfg["default_license"], "apache-2.0")          # your other settings are untouched
        self.assertEqual(providers.active_name(), "groq")
        self.assertEqual(config.load()["api_key"], KEY)                 # and it is what the next start uses

    def test_switching_does_not_leak_the_previous_provider(self):
        providers.save("groq", self.cloud())
        providers.save("ollama", self.local())
        cfg = providers.activate("groq", dict(config.DEFAULTS))
        cfg = providers.activate("ollama", cfg)
        self.assertEqual((cfg["provider"], cfg["api_key"], cfg["base_url"]), ("ollama", "", "http://localhost:11434/v1"))

    def test_damaged_or_edited_entries_are_refused(self):
        providers.save("groq", self.cloud())
        data = json.loads(providers._file().read_text("utf-8"))
        data["providers"]["groq"]["key_hash"] = vault.fingerprint("a different key")
        providers._file().write_text(json.dumps(data), "utf-8")
        self.assertEqual(providers.key_status("groq"), "damaged")
        with self.assertRaises(providers.ProviderError):
            providers.activate("groq", dict(config.DEFAULTS))

    def test_names_are_validated_and_none_is_not_saved(self):
        for bad in ("", " x", "a/b", "x" * 41):
            with self.assertRaises(providers.ProviderError):
                providers.save(bad, self.local())
        with self.assertRaises(providers.ProviderError):
            providers.save("nothing", dict(config.DEFAULTS))

    def test_remove_and_rename(self):
        providers.save("a", self.local())
        providers.save("b", self.cloud())
        providers.set_active("a")
        providers.rename("a", "main")
        self.assertEqual(providers.active_name(), "main")
        with self.assertRaises(providers.ProviderError):
            providers.rename("main", "b")
        providers.remove("main")
        self.assertEqual(providers.active_name(), "")
        with self.assertRaises(providers.ProviderError):
            providers.remove("main")

    def test_corrupt_file_is_treated_as_empty(self):
        providers._file().write_text("{ not json", "utf-8")
        self.assertEqual(providers.names(), [])


if __name__ == "__main__":
    unittest.main()
