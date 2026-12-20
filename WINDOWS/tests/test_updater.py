"""Tests for the Windows updater's release validation and staged replacement."""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import bloxfish.updater as updater
from bloxfish.updater import UpdateError, UpdateInfo


class FakeResponse:
    def __init__(self, data: bytes, url: str, headers=None):
        self.data = data
        self.url = url
        self.headers = headers or {}
        self.offset = 0

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self, size: int = -1) -> bytes:
        if size < 0:
            size = len(self.data) - self.offset
        chunk = self.data[self.offset:self.offset + size]
        self.offset += len(chunk)
        return chunk

    def geturl(self) -> str:
        return self.url


def release(version: str, *, prerelease=False, draft=False, include_checksum=True):
    tag = "v" + version
    assets = [{
        "name": "FishingMacro.exe",
        "browser_download_url": (
            f"https://github.com/{updater.REPOSITORY}/releases/download/{tag}/FishingMacro.exe"
        ),
    }]
    if include_checksum:
        assets.append({
            "name": "FishingMacro.exe.sha256",
            "browser_download_url": (
                f"https://github.com/{updater.REPOSITORY}/releases/download/"
                f"{tag}/FishingMacro.exe.sha256"
            ),
        })
    return {
        "tag_name": tag,
        "draft": draft,
        "prerelease": prerelease,
        "assets": assets,
        "html_url": f"https://github.com/{updater.REPOSITORY}/releases/tag/{tag}",
    }


class ReleaseCheckTests(unittest.TestCase):
    def test_version_parser_requires_four_numeric_components(self):
        self.assertEqual(updater._version_key("1.8.3.7"), (1, 8, 3, 7))
        self.assertEqual(updater._version_key("v1.8.3.7"), (1, 8, 3, 7))
        self.assertIsNone(updater._version_key("fishingmacro-deadbeef"))
        self.assertIsNone(updater._version_key("1.8.3"))

    def test_selects_newest_stable_version_and_ignores_unversioned_prereleases(self):
        payload = [
            release("1.8.3.7"),
            release("1.8.3.9", prerelease=True),
            release("1.8.3.8", draft=True),
            {
                "tag_name": "fishingmacro-aec726fb",
                "draft": False,
                "prerelease": True,
                "assets": [],
            },
        ]
        response = FakeResponse(
            json.dumps(payload).encode("utf-8"), updater.RELEASES_API)
        with patch("urllib.request.urlopen", return_value=response) as opened:
            result = updater.check_for_update("1.8.3.6")
        self.assertEqual(result.version, "1.8.3.7")
        self.assertEqual(result.tag_name, "v1.8.3.7")
        self.assertEqual(opened.call_args.args[0].full_url, updater.RELEASES_API)

    def test_returns_none_when_no_new_stable_release_exists(self):
        payload = [release("1.8.3.6"), release("1.8.3.7", prerelease=True)]
        response = FakeResponse(json.dumps(payload).encode(), updater.RELEASES_API)
        with patch("urllib.request.urlopen", return_value=response):
            self.assertIsNone(updater.check_for_update("1.8.3.6"))

    def test_release_without_checksum_asset_is_not_offered(self):
        payload = [release("1.8.3.7", include_checksum=False)]
        response = FakeResponse(json.dumps(payload).encode(), updater.RELEASES_API)
        with patch("urllib.request.urlopen", return_value=response):
            self.assertIsNone(updater.check_for_update("1.8.3.6"))

    def test_rejects_unexpected_asset_hosts_and_paths(self):
        with self.assertRaises(UpdateError):
            updater._official_asset_url(
                "https://example.com/FishingMacro.exe",
                "FishingMacro.exe",
                "v1.8.3.7",
            )
        with self.assertRaises(UpdateError):
            updater._official_asset_url(
                f"https://github.com/{updater.REPOSITORY}/releases/download/"
                "v1.8.3.7/other.exe",
                "FishingMacro.exe",
                "v1.8.3.7",
            )
        with self.assertRaises(UpdateError):
            updater._official_asset_url(
                f"https://github.com:444/{updater.REPOSITORY}/releases/download/"
                "v1.8.3.7/FishingMacro.exe",
                "FishingMacro.exe",
                "v1.8.3.7",
            )


class VerifiedDownloadTests(unittest.TestCase):
    def test_download_verifies_checksum_before_staging(self):
        payload = b"safe executable payload"
        digest = hashlib.sha256(payload).hexdigest()
        update = UpdateInfo(
            version="1.8.3.7",
            tag_name="v1.8.3.7",
            executable_url=(
                f"https://github.com/{updater.REPOSITORY}/releases/download/"
                "v1.8.3.7/FishingMacro.exe"
            ),
            checksum_url=(
                f"https://github.com/{updater.REPOSITORY}/releases/download/"
                "v1.8.3.7/FishingMacro.exe.sha256"
            ),
            release_url=f"https://github.com/{updater.REPOSITORY}/releases/tag/v1.8.3.7",
        )
        responses = [
            FakeResponse(
                f"{digest}  FishingMacro.exe\n".encode(),
                update.checksum_url,
            ),
            FakeResponse(payload, update.executable_url),
        ]
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(updater, "MIN_EXECUTABLE_BYTES", 1), \
             patch("urllib.request.urlopen", side_effect=responses):
            staged, checked_digest = updater.download_update(
                update, download_dir=temp)
            self.assertEqual(staged.read_bytes(), payload)
            self.assertEqual(checked_digest, digest)
            self.assertFalse(staged.with_name(staged.name + ".part").exists())

    def test_mismatched_checksum_never_leaves_a_staged_executable(self):
        payload = b"safe executable payload"
        wrong = hashlib.sha256(b"not the executable").hexdigest()
        update = UpdateInfo(
            version="1.8.3.7",
            tag_name="v1.8.3.7",
            executable_url=(
                f"https://github.com/{updater.REPOSITORY}/releases/download/"
                "v1.8.3.7/FishingMacro.exe"
            ),
            checksum_url=(
                f"https://github.com/{updater.REPOSITORY}/releases/download/"
                "v1.8.3.7/FishingMacro.exe.sha256"
            ),
            release_url=f"https://github.com/{updater.REPOSITORY}/releases/tag/v1.8.3.7",
        )
        responses = [
            FakeResponse(f"{wrong}  FishingMacro.exe\n".encode(), update.checksum_url),
            FakeResponse(payload, update.executable_url),
        ]
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(updater, "MIN_EXECUTABLE_BYTES", 1), \
             patch("urllib.request.urlopen", side_effect=responses):
            with self.assertRaisesRegex(UpdateError, "SHA-256"):
                updater.download_update(update, download_dir=temp)
            staged = Path(temp) / update.tag_name / "FishingMacro.exe"
            self.assertFalse(staged.exists())

    def test_rejects_redirects_to_non_github_hosts(self):
        response = FakeResponse(b"not trusted", "https://evil.example/file")
        with patch("urllib.request.urlopen", return_value=response):
            with self.assertRaisesRegex(UpdateError, "outside GitHub"):
                updater._read_url_bytes(
                    "https://github.com/download", 100, timeout=1.0)
        self.assertFalse(updater._redirect_is_github("http://github.com/file"))


class HelperTests(unittest.TestCase):
    def test_helper_writes_separate_powershell_process_and_waits_for_parent(self):
        with tempfile.TemporaryDirectory(prefix="Fishing Macro O'Brien ") as temp:
            folder = Path(temp)
            target = folder / "FishingMacro.exe"
            staged = folder / "staged.exe"
            target.write_bytes(b"old executable")
            replacement = b"verified new executable"
            staged.write_bytes(replacement)
            digest = hashlib.sha256(replacement).hexdigest()
            with patch.object(updater.sys, "platform", "win32"), \
                 patch("shutil.which", return_value="powershell.exe"), \
                 patch("subprocess.Popen") as popen:
                result = updater.apply_staged_update(
                    str(staged), str(target), "1234", digest)
            self.assertEqual(result, 0)
            script_path = folder / "apply-update.ps1"
            self.assertTrue(script_path.is_file())
            script = script_path.read_text(encoding="utf-8-sig")
            self.assertIn("WaitForExit(60000)", script)
            self.assertIn("$originalProcessId", script)
            self.assertIn("$parentClosed = $false", script)
            self.assertIn("if ($parentClosed -and", script)
            self.assertIn("Get-FileHash", script)
            self.assertIn("WaitForExit(12000)", script)
            self.assertIn(".previous", script)
            self.assertIn("$backupCreated = $false", script)
            self.assertIn("An earlier update recovery copy already exists", script)
            self.assertIn("previous version was restored", script)
            self.assertIn("O''Brien", script)
            command = popen.call_args.args[0]
            self.assertEqual(command[0], "powershell.exe")
            self.assertIn("-ExecutionPolicy", command)
            self.assertIn("-File", command)
            self.assertNotEqual(command[0], str(target))

            # Validate the generated PowerShell with the Windows PowerShell AST
            # parser in the Windows CI runner, not merely with string checks.
            if sys.platform == "win32":
                powershell = shutil.which("powershell.exe") or shutil.which("powershell")
                if powershell:
                    validator = folder / "validate-script.ps1"
                    validator.write_text(
                        "$tokens = $null\n$parseErrors = $null\n"
                        "[System.Management.Automation.Language.Parser]::ParseFile("
                        "$args[0], [ref]$tokens, [ref]$parseErrors) | Out-Null\n"
                        "if ($parseErrors.Count -gt 0) { "
                        "$parseErrors | ForEach-Object { Write-Error $_.Message }; exit 1 }\n",
                        encoding="utf-8-sig")
                    parsed = subprocess.run(
                        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass",
                         "-File", str(validator), str(script_path)],
                        capture_output=True, text=True, timeout=20, check=False)
                    self.assertEqual(parsed.returncode, 0, parsed.stdout + parsed.stderr)

    def test_helper_rejects_checksum_mismatch_before_spawning(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            target = folder / "FishingMacro.exe"
            staged = folder / "staged.exe"
            target.write_bytes(b"old executable")
            staged.write_bytes(b"tampered new executable")
            with patch.object(updater.sys, "platform", "win32"), \
                 patch("shutil.which", return_value="powershell.exe"), \
                 patch("subprocess.Popen") as popen:
                with self.assertRaisesRegex(UpdateError, "SHA-256"):
                    updater.apply_staged_update(
                        str(staged), str(target), "1234", "0" * 64)
            popen.assert_not_called()

    def test_launch_requires_frozen_windows_executable(self):
        with patch.object(updater, "is_frozen_windows_app", return_value=False):
            with self.assertRaisesRegex(UpdateError, "standalone"):
                updater.launch_update_helper("missing.exe", "0" * 64)


if __name__ == "__main__":
    unittest.main()
