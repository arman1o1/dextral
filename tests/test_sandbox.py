"""Tests for WorkspaceSandbox path-jailing, file/shell tools, and SSRF protection."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from dextral.sandbox import WorkspaceSandbox


def test_sandbox_blocks_path_traversal_and_symlink_escape(tmp_path: Path) -> None:
    workspace = tmp_path / "ws"
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")
    workspace.mkdir()

    sb = WorkspaceSandbox(workspace)

    with pytest.raises(ValueError, match="escapes workspace root"):
        sb.resolve_path("../secret.txt")

    with pytest.raises(ValueError, match="escapes workspace root"):
        sb.resolve_path(str(outside))

    # Symlink pointing outside the workspace must also be rejected.
    link = workspace / "evil_link.txt"
    try:
        link.symlink_to(outside)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
    else:
        res = sb.file_read("evil_link.txt")
        assert not res.ok
        assert "escapes workspace root" in res.output

    if sys.platform == "win32":
        with pytest.raises(ValueError, match="drive-relative"):
            sb.resolve_path("C:secret.txt")


def test_sandbox_file_write_read_patch_and_list(tmp_path: Path) -> None:
    sb = WorkspaceSandbox(tmp_path)
    assert sb.file_write("notes/a.txt", "alpha\nbeta\ngamma\n").ok

    read_res = sb.file_read("notes/a.txt", start_line=2, end_line=3)
    assert read_res.ok
    assert "2: beta" in read_res.output
    assert "3: gamma" in read_res.output
    assert "1: alpha" not in read_res.output

    patch_res = sb.file_patch("notes/a.txt", "beta", "BETA")
    assert patch_res.ok
    assert "BETA" in sb.file_read("notes/a.txt").output

    # Ambiguous patch must fail cleanly.
    assert sb.file_write("dup.txt", "x\nx\n").ok
    dup_patch = sb.file_patch("dup.txt", "x", "y")
    assert not dup_patch.ok
    assert "matched 2 times" in dup_patch.output

    list_res = sb.file_list(".")
    assert list_res.ok
    assert "notes/a.txt" in list_res.output


def test_sandbox_shell_approval_modes_and_timeout(tmp_path: Path) -> None:
    dry = WorkspaceSandbox(tmp_path, approval_mode="dry-run")
    r_dry = dry.shell_exec("echo hello")
    assert r_dry.ok
    assert "[dry-run]" in r_dry.output

    ask_deny = WorkspaceSandbox(tmp_path, approval_mode="ask", approval_callback=lambda _: False)
    r_deny = ask_deny.shell_exec("echo hello")
    assert not r_deny.ok
    assert "denied" in r_deny.output

    auto = WorkspaceSandbox(tmp_path, approval_mode="auto", shell_timeout=5.0)
    r_ok = auto.shell_exec(f'"{sys.executable}" -c "print(42)"')
    assert r_ok.ok
    assert "42" in r_ok.output


def test_sandbox_web_fetch_blocks_private_hosts(tmp_path: Path) -> None:
    sb = WorkspaceSandbox(tmp_path)
    bad_scheme = sb.web_fetch("file:///etc/passwd")
    assert not bad_scheme.ok
    assert "only http/https" in bad_scheme.output

    loopback = sb.web_fetch("http://127.0.0.1:8080/secret")
    assert not loopback.ok
    assert "blocked private or loopback" in loopback.output

    mapped = sb.web_fetch("http://[::ffff:127.0.0.1]:8080/secret")
    assert not mapped.ok
    assert "blocked private or loopback" in mapped.output

    unspecified = sb.web_fetch("http://0.0.0.0:8080/secret")
    assert not unspecified.ok
    assert "blocked private or loopback" in unspecified.output
