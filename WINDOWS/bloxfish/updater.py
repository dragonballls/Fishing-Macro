"""Verified release checks and rollback-capable self-updating for the Windows EXE.

The updater only accepts versioned releases from this repository. It verifies a
SHA-256 sidecar before staging the executable and delegates replacement to
separate Windows PowerShell so the running EXE is never overwritten while in use.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from .config import VERSION

REPOSITORY = "dragonballls/Fishing-Macro"
RELEASES_API = f"https://api.github.com/repos/{REPOSITORY}/releases?per_page=50"
USER_AGENT = "FishingMacro-Updater/1"
MAX_RELEASES_BYTES = 4 * 1024 * 1024
MAX_CHECKSUM_BYTES = 16 * 1024
MAX_EXECUTABLE_BYTES = 256 * 1024 * 1024
MIN_EXECUTABLE_BYTES = 10 * 1024 * 1024
_VERSION_PATTERN = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)\.(\d+)$")
_SHA_PATTERN = re.compile(r"\b([0-9a-fA-F]{64})\b")
_ALLOWED_REDIRECT_HOSTS = {
    "github.com",
    "githubusercontent.com",
    "release-assets.githubusercontent.com",
    "objects.githubusercontent.com",
}


class UpdateError(RuntimeError):
    """Safe, user-displayable update error."""


@dataclass(frozen=True)
class UpdateInfo:
    version: str
    tag_name: str
    executable_url: str
    checksum_url: str
    release_url: str


def _version_key(value: str) -> tuple[int, int, int, int] | None:
    if not isinstance(value, str):
        return None
    match = _VERSION_PATTERN.fullmatch(value.strip())
    if not match:
        return None
    try:
        return tuple(int(part) for part in match.groups())
    except ValueError:
        return None


def _official_asset_url(url: object, filename: str, tag_name: str) -> str:
    if not isinstance(url, str):
        raise UpdateError("The release is missing a required download link.")
    parsed = urlsplit(url)
    try:
        port = parsed.port
    except ValueError as exc:
        raise UpdateError("The release contains an invalid download URL.") from exc
    expected_path = f"/{REPOSITORY}/releases/download/{tag_name}/{filename}"
    if (parsed.scheme != "https" or parsed.hostname != "github.com"
            or port not in (None, 443) or parsed.path != expected_path
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        raise UpdateError("The release contains an unexpected download URL.")
    return url


def check_for_update(
    current_version: str = VERSION,
    *,
    timeout: float = 7.0,
) -> UpdateInfo | None:
    """Return the newest valid stable release newer than the installed build."""
    current_key = _version_key(current_version)
    if current_key is None:
        raise UpdateError("The installed app has an invalid version number.")

    request = urllib.request.Request(
        RELEASES_API,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": USER_AGENT,
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:
            final_url = response.geturl()
            if final_url != RELEASES_API:
                raise UpdateError("GitHub returned an unexpected update-check address.")
            raw = response.read(MAX_RELEASES_BYTES + 1)
        if len(raw) > MAX_RELEASES_BYTES:
            raise UpdateError("GitHub's release list was larger than expected.")
        releases = json.loads(raw.decode("utf-8"))
    except UpdateError:
        raise
    except urllib.error.HTTPError as exc:
        if exc.code == 403 or exc.code == 429:
            raise UpdateError("GitHub temporarily limited update checks. Retry later.") from exc
        raise UpdateError(f"GitHub update check failed with HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError,
            UnicodeDecodeError) as exc:
        raise UpdateError("Could not reach GitHub to check for updates.") from exc

    if not isinstance(releases, list):
        raise UpdateError("GitHub returned an unexpected release list.")

    candidates: list[tuple[tuple[int, int, int, int], UpdateInfo]] = []
    for release in releases:
        if not isinstance(release, dict) or release.get("draft") or release.get("prerelease"):
            continue
        tag = release.get("tag_name")
        key = _version_key(tag)
        if key is None or key <= current_key:
            continue
        assets = release.get("assets")
        if not isinstance(assets, list):
            continue
        by_name = {
            item.get("name"): item
            for item in assets
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        }
        executable = by_name.get("FishingMacro.exe")
        checksum = by_name.get("FishingMacro.exe.sha256")
        if not executable or not checksum:
            continue
        try:
            executable_url = _official_asset_url(
                executable.get("browser_download_url"), "FishingMacro.exe", tag)
            checksum_url = _official_asset_url(
                checksum.get("browser_download_url"), "FishingMacro.exe.sha256", tag)
        except UpdateError:
            continue
        release_url = release.get("html_url")
        if not isinstance(release_url, str) or not release_url.startswith(
            f"https://github.com/{REPOSITORY}/releases/tag/"
        ):
            release_url = f"https://github.com/{REPOSITORY}/releases/tag/{tag}"
        candidates.append((
            key,
            UpdateInfo(
                version=".".join(str(part) for part in key),
                tag_name=tag,
                executable_url=executable_url,
                checksum_url=checksum_url,
                release_url=release_url,
            ),
        ))

    if not candidates:
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _redirect_is_github(url: str) -> bool:
    parsed = urlsplit(url)
    try:
        port = parsed.port
    except ValueError:
        return False
    host = (parsed.hostname or "").casefold()
    allowed = host in _ALLOWED_REDIRECT_HOSTS or host.endswith(".githubusercontent.com")
    return (parsed.scheme == "https" and port in (None, 443) and allowed
            and not parsed.username and not parsed.password)


def _read_url_bytes(url: str, limit: int, timeout: float) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/octet-stream", "User-Agent": USER_AGENT},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:
            if not _redirect_is_github(response.geturl()):
                raise UpdateError("The download redirected outside GitHub's file hosts.")
            data = response.read(limit + 1)
    except UpdateError:
        raise
    except urllib.error.HTTPError as exc:
        raise UpdateError(f"GitHub asset download failed with HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise UpdateError("The update download could not be completed.") from exc
    if len(data) > limit:
        raise UpdateError("A GitHub update asset exceeded its safe size limit.")
    return data


def _download_executable(url: str, destination: Path, timeout: float) -> int:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/octet-stream", "User-Agent": USER_AGENT},
        method="GET",
    )
    size = 0
    try:
        with urllib.request.urlopen(request, timeout=max(1.0, float(timeout))) as response:
            if not _redirect_is_github(response.geturl()):
                raise UpdateError("The executable download redirected outside GitHub's file hosts.")
            content_length = response.headers.get("Content-Length")
            if content_length:
                try:
                    announced = int(content_length)
                except ValueError:
                    announced = 0
                if announced > MAX_EXECUTABLE_BYTES:
                    raise UpdateError("The update executable is larger than the allowed limit.")
            with destination.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_EXECUTABLE_BYTES:
                        raise UpdateError("The update executable is larger than the allowed limit.")
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
    except UpdateError:
        destination.unlink(missing_ok=True)
        raise
    except urllib.error.HTTPError as exc:
        destination.unlink(missing_ok=True)
        raise UpdateError(f"GitHub executable download failed with HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        destination.unlink(missing_ok=True)
        raise UpdateError("The update executable could not be downloaded.") from exc
    if size < MIN_EXECUTABLE_BYTES:
        destination.unlink(missing_ok=True)
        raise UpdateError("The downloaded executable was too small to be a valid release.")
    return size


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_update(
    update: UpdateInfo,
    *,
    download_dir: str | Path | None = None,
    timeout: float = 35.0,
) -> tuple[Path, str]:
    """Download the official EXE, verify its release checksum, and stage it."""
    if (not isinstance(update, UpdateInfo)
            or _version_key(update.version) is None
            or _version_key(update.tag_name) != _version_key(update.version)):
        raise UpdateError("The selected update information is invalid.")
    _official_asset_url(update.executable_url, "FishingMacro.exe", update.tag_name)
    _official_asset_url(update.checksum_url, "FishingMacro.exe.sha256", update.tag_name)
    checksum_data = _read_url_bytes(
        update.checksum_url, MAX_CHECKSUM_BYTES, min(timeout, 15.0))
    try:
        checksum_text = checksum_data.decode("ascii", errors="strict")
    except UnicodeDecodeError as exc:
        raise UpdateError("The release checksum file is not valid text.") from exc
    matches = _SHA_PATTERN.findall(checksum_text)
    if len(matches) != 1:
        raise UpdateError("The release checksum file did not contain exactly one SHA-256 value.")
    expected_digest = matches[0].lower()

    if download_dir is None:
        root = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
        download_dir = root / "FishingMacro" / "updates"
    folder = Path(download_dir).expanduser().resolve() / update.tag_name
    folder.mkdir(parents=True, exist_ok=True)
    staged = folder / "FishingMacro.exe"
    partial = folder / "FishingMacro.exe.part"
    partial.unlink(missing_ok=True)
    try:
        _download_executable(update.executable_url, partial, timeout)
        actual_digest = _sha256_file(partial)
        if actual_digest != expected_digest:
            raise UpdateError(
                "The downloaded executable failed SHA-256 verification; it was not installed."
            )
        os.replace(partial, staged)
    except Exception:
        partial.unlink(missing_ok=True)
        staged.unlink(missing_ok=True)
        raise
    return staged, expected_digest


def is_frozen_windows_app() -> bool:
    return sys.platform == "win32" and bool(getattr(sys, "frozen", False))


def launch_update_helper(staged_executable: str | Path, expected_sha256: str) -> None:
    """Start a second copy of this EXE to replace and restart the running build."""
    if not is_frozen_windows_app():
        raise UpdateError("Automatic installation is available in the standalone Windows EXE.")
    staged = Path(staged_executable).expanduser().resolve()
    target = Path(sys.executable).resolve()
    if not staged.is_file() or staged.suffix.casefold() != ".exe" or target.suffix.casefold() != ".exe":
        raise UpdateError("The staged update or installed application path is invalid.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256 or ""):
        raise UpdateError("The update checksum is invalid.")
    if _sha256_file(staged) != expected_sha256.casefold():
        raise UpdateError("The staged executable failed its final SHA-256 verification.")
    args = [
        str(target), "--apply-update", str(staged), str(target),
        str(os.getpid()), expected_sha256.casefold(),
    ]
    try:
        subprocess.Popen(
            args,
            cwd=str(target.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        raise UpdateError(f"Could not start the update helper: {exc}") from exc


def _powershell_quote(value: str | Path) -> str:
    """Quote a filesystem path as a PowerShell single-quoted literal."""
    return "'" + str(value).replace("'", "''") + "'"


def _build_powershell_update_script(
    staged: Path,
    target: Path,
    parent_pid: int,
    expected_sha256: str,
) -> str:
    """Create a separate-process installer; PowerShell itself never locks the EXE."""
    staged_ps = _powershell_quote(staged)
    target_ps = _powershell_quote(target)
    return f"""$ErrorActionPreference = 'Stop'
$staged = {staged_ps}
$target = {target_ps}
$originalProcessId = {parent_pid}
$expected = '{expected_sha256.casefold()}'
$folder = Split-Path -Parent $target
$backup = $target + '.previous'
$temp = $target + '.update.tmp'
$failed = $target + '.failed'
$backupCreated = $false
$parentClosed = $false
try {{
    $parent = Get-Process -Id $originalProcessId -ErrorAction SilentlyContinue
    if ($null -ne $parent -and -not $parent.WaitForExit(60000)) {{
        throw 'The previous Fishing Macro process did not close in time.'
    }}
    $parentClosed = $true
    if (-not (Test-Path -LiteralPath $staged -PathType Leaf)) {{
        throw 'The verified staged update is missing.'
    }}
    $actual = (Get-FileHash -LiteralPath $staged -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {{
        throw 'The staged update failed SHA-256 verification.'
    }}
    Copy-Item -LiteralPath $staged -Destination $temp -Force
    $copied = (Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($copied -ne $expected) {{
        throw 'The copied update failed SHA-256 verification.'
    }}
    if (Test-Path -LiteralPath $backup) {{
        throw 'An earlier update recovery copy already exists; no files were replaced.'
    }}
    Move-Item -LiteralPath $target -Destination $backup -Force
    $backupCreated = $true
    try {{
        Move-Item -LiteralPath $temp -Destination $target -Force
    }} catch {{
        Move-Item -LiteralPath $backup -Destination $target -Force
        $backupCreated = $false
        throw
    }}
    $newProcess = Start-Process -FilePath $target -WorkingDirectory $folder -PassThru
    if ($newProcess.WaitForExit(12000)) {{
        Move-Item -LiteralPath $target -Destination $failed -Force
        Move-Item -LiteralPath $backup -Destination $target -Force
        $backupCreated = $false
        Remove-Item -LiteralPath $failed -Force -ErrorAction SilentlyContinue
        throw 'The updated app exited during startup. The previous version was restored.'
    }}
    Remove-Item -LiteralPath $backup -Force
    $backupCreated = $false
    Remove-Item -LiteralPath $staged -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $temp -Force -ErrorAction SilentlyContinue
}} catch {{
    $message = $_.Exception.Message
    if ($backupCreated -and (Test-Path -LiteralPath $backup)) {{
        try {{
            if (Test-Path -LiteralPath $target) {{
                Move-Item -LiteralPath $target -Destination $failed -Force
                Remove-Item -LiteralPath $failed -Force -ErrorAction SilentlyContinue
            }}
            Move-Item -LiteralPath $backup -Destination $target -Force
            $backupCreated = $false
        }} catch {{
            $message += ' The automatic restore also failed; previous executable is at ' + $backup
        }}
    }}
    Remove-Item -LiteralPath $temp -Force -ErrorAction SilentlyContinue
    try {{
        Add-Type -AssemblyName System.Windows.Forms
        $newLine = [Environment]::NewLine
        $dialogText = 'Fishing Macro could not finish the update.' + $newLine + $newLine +
            $message + $newLine + $newLine +
            'The previous version was kept or restored when possible.'
        [System.Windows.Forms.MessageBox]::Show(
            $dialogText,
            'Fishing Macro updater',
            [System.Windows.Forms.MessageBoxButtons]::OK,
            [System.Windows.Forms.MessageBoxIcon]::Error) | Out-Null
    }} catch {{}}
    if ($parentClosed -and (Test-Path -LiteralPath $target -PathType Leaf)) {{
        try {{ Start-Process -FilePath $target -WorkingDirectory $folder | Out-Null }} catch {{}}
    }}
    exit 1
}}
"""


def apply_staged_update(
    staged_path: str,
    target_path: str,
    parent_pid_text: str,
    expected_sha256: str,
) -> int:
    """Launch a separate PowerShell process to replace and restart the Windows EXE."""
    staged = Path(staged_path).expanduser().resolve()
    target = Path(target_path).expanduser().resolve()
    if sys.platform != "win32":
        raise UpdateError("The automatic updater requires Windows.")
    if not staged.is_file() or staged.suffix.casefold() != ".exe":
        raise UpdateError("The staged update executable is missing or invalid.")
    if target.suffix.casefold() != ".exe" or not target.is_file():
        raise UpdateError("The installed application path is missing or invalid.")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256 or ""):
        raise UpdateError("The update checksum is invalid.")
    try:
        parent_pid = int(parent_pid_text)
    except (TypeError, ValueError) as exc:
        raise UpdateError("The original app process ID is invalid.") from exc
    if parent_pid <= 0:
        raise UpdateError("The original app process ID is invalid.")
    if _sha256_file(staged) != expected_sha256.casefold():
        raise UpdateError("The staged executable failed its final SHA-256 verification.")

    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if not powershell:
        raise UpdateError("Windows PowerShell was not found; the current app was not changed.")

    script_path = staged.with_name("apply-update.ps1")
    script = _build_powershell_update_script(
        staged, target, parent_pid, expected_sha256)
    try:
        script_path.write_text(script, encoding="utf-8-sig")
        subprocess.Popen(
            [
                powershell,
                "-NoProfile",
                "-ExecutionPolicy", "Bypass",
                "-WindowStyle", "Hidden",
                "-File", str(script_path),
            ],
            cwd=str(target.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            close_fds=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, ValueError) as exc:
        raise UpdateError(f"Could not start the separate update helper: {exc}") from exc
    return 0
