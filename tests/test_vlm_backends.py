"""Tests for the agy backend's sign-in handling (a fake `agy` script stands in for the CLI).

  docker compose -f docker/compose.yaml run --rm api python -m unittest tests.test_vlm_backends -v
"""
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from vlm.backends import AdviceError, AgyBackend

DENY = ["command(*)", "write_file(*)", "read_url(*)", "execute_url(*)", "mcp(*)"]


class AgyAuthTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.settings = self.tmp / "settings.json"
        self.signed_in = self.tmp / "signed-in"
        fake = self.tmp / "agy"
        # `agy login --status` exits 0 only when the marker file exists
        fake.write_text(f'#!/bin/sh\n[ "$1 $2" = "login --status" ] && [ -e "{self.signed_in}" ]\n')
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        patches = [mock.patch.object(AgyBackend, "SETTINGS", self.settings),
                   mock.patch.object(AgyBackend, "WORKSPACES", self.tmp / "ws"),
                   mock.patch.dict(os.environ, {"AGY_BIN": str(fake)})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("GEMINI_API_KEY", None)

    def test_api_key_needs_no_login(self):
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}):
            b = AgyBackend()
        self.assertEqual(b.auth, "api_key")
        self.assertIsNone(b.error)
        self.assertEqual(json.loads(self.settings.read_text())["modelProvider"], "gemini")

    def test_google_account_login_is_detected_without_restart(self):
        b = AgyBackend()
        self.assertEqual(b.auth, "google_account")
        self.assertIn("agy login --no-browser", b.error)
        self.assertFalse(b.ready)
        self.signed_in.touch()
        b._login = None  # skip the short cache
        self.assertIsNone(b.error)
        self.assertTrue(b.ready)

    def test_settings_merge_keeps_other_keys_and_drops_stale_provider(self):
        self.settings.write_text(json.dumps({"modelProvider": "gemini", "theme": "dark", "toolPermission": "auto"}))
        AgyBackend()
        s = json.loads(self.settings.read_text())
        self.assertNotIn("modelProvider", s)
        self.assertEqual(s["theme"], "dark")
        self.assertEqual(s["toolPermission"], "default")
        self.assertEqual(s["permissions"]["deny"], DENY)


# A fake `agy -p` that behaves like the real one where it matters: it reads the photo in the working
# directory, saves a copy of it plus a transcript under $HOME/.gemini, refreshes the sign-in token,
# and prints the JSON envelope.
FAKE_AGY = r"""#!/bin/sh
if [ "$1 $2" = "login --status" ]; then exit 0; fi
G="$HOME/.gemini/antigravity-cli"
[ -f room.jpg ] || { echo '{"status":"ERROR","error":"no photo"}'; exit 0; }
[ -f "$G/antigravity-oauth-token-unified" ] || { echo '{"status":"ERROR","error":"no token"}'; exit 0; }
mkdir -p "$G/brain/c1/media" "$G/conversations"
cp room.jpg "$G/brain/c1/media/step_2_media_0.jpg"
echo "prompt" > "$G/brain/c1/transcript.jsonl"; echo db > "$G/conversations/c1.db"
sleep 1; echo refreshed > "$G/antigravity-oauth-token-unified"
echo '{"status":"SUCCESS","response":"{\"summary\": \"ok\"}","conversation_id":"c1"}'
"""


class AgyHistoryTests(unittest.TestCase):
    """No photo or prompt may outlive a request in agy's own folders."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.real = self.tmp / "real" / ".gemini" / "antigravity-cli"
        self.real.mkdir(parents=True)
        (self.real / "antigravity-oauth-token-unified").write_text("token")
        self.ws = self.tmp / "agy-ws"
        fake = self.tmp / "agy"
        fake.write_text(FAKE_AGY)
        fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
        patches = [mock.patch.object(AgyBackend, "SETTINGS", self.real / "settings.json"),
                   mock.patch.object(AgyBackend, "WORKSPACES", self.ws),
                   mock.patch.dict(os.environ, {"AGY_BIN": str(fake), "GEMINI_API_KEY": ""})]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def test_startup_purges_old_history_but_keeps_sign_in(self):
        (self.real / "brain" / "old" / "media").mkdir(parents=True)
        (self.real / "brain" / "old" / "media" / "photo.jpg").write_bytes(b"jpg")
        (self.real / "conversation_summaries.db").write_text("x")
        (self.ws / "req-stale").mkdir(parents=True)
        AgyBackend()
        self.assertFalse((self.real / "brain").exists())
        self.assertFalse((self.real / "conversation_summaries.db").exists())
        self.assertEqual(list(self.ws.iterdir()), [])
        self.assertEqual((self.real / "antigravity-oauth-token-unified").read_text(), "token")
        self.assertTrue((self.real / "settings.json").exists())

    def test_quota_message_is_plain_and_reaches_the_parent(self):
        fake = self.tmp / "agy"
        fake.write_text('#!/bin/sh\necho \'AGY_ERROR: {"short_error":"RESOURCE_EXHAUSTED (code 429): Individual quota reached. Please upgrade your subscription"}\' >&2; exit 3\n')
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}), self.assertRaises(AdviceError) as cm:
            AgyBackend().generate(None, "system", "user")
        self.assertIn("額度", str(cm.exception))
        self.assertNotIn("subscription", str(cm.exception))
        self.assertEqual(cm.exception.status, 503)  # Cloudflare hides 502 and 504 bodies

    def test_text_question_puts_no_photo_in_the_workspace(self):
        with self.assertRaisesRegex(AdviceError, "no photo"):  # what the fake says when room.jpg is missing
            AgyBackend().generate(None, "system", "user")

    def test_request_leaves_no_photo_or_transcript(self):
        b = AgyBackend()
        out = b.generate(Image.new("RGB", (8, 8), "red"), "system", "user")
        self.assertEqual(json.loads(out), {"summary": "ok"})
        leftovers = [p for p in self.tmp.rglob("*") if p.is_file() and p.suffix in (".jpg", ".jsonl", ".db")]
        self.assertEqual(leftovers, [])
        self.assertEqual(list(self.ws.iterdir()), [])
        # the token agy refreshed during the request is kept for the next one
        self.assertEqual((self.real / "antigravity-oauth-token-unified").read_text().strip(), "refreshed")


if __name__ == "__main__":
    unittest.main()
