#!/usr/bin/env python3
"""pyAgent — A Python CLI coding agent with Textual TUI, configurable LLM backends, and ACP support.

Usage:
    python pi_agent.py              # Start TUI (default)
    python pi_agent.py --run "msg"  # Run a single message non-interactively
    python pi_agent.py --serve      # Start ACP HTTP server
"""
from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import re
import socket
import sqlite3
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncGenerator, Optional, Union

import httpx
from rich.markdown import Markdown as RichMarkdown
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Footer, Header, Input, Static, Label, OptionList
from textual.widgets.option_list import Option


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Constants
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

APP_DIR = Path(os.environ.get("PYAGENT_DIR", str(Path.home() / ".pyagent")))
DB_PATH = APP_DIR / "pyagent.db"
LOG_PATH = APP_DIR / "log.txt"

APP_DIR.mkdir(parents=True, exist_ok=True)
log = logging.getLogger("pyagent")
log.setLevel(logging.DEBUG)
_log_handler = logging.FileHandler(str(LOG_PATH), encoding="utf-8")
_log_handler.setFormatter(logging.Formatter(
    "%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S",
))
log.addHandler(_log_handler)

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".tox", ".mypy_cache"}
FILE_READ_MAX_BYTES = 128 * 1024   # 128 KB — full-file read guard
FILE_READ_HARD_LIMIT = 10 * 1024 * 1024  # 10 MB — reject even with offset/limit
CONTEXT_FILES = (".pyagent.md", "AGENTS.md", "context.md")
CONTEXT_MAX_BYTES = 8 * 1024  # 8 KB cap for auto-injected context
AGENT_SCAN_PORTS = range(8000, 8100)

PROC_DIR = APP_DIR / "proc"
PROC_DIR.mkdir(parents=True, exist_ok=True)
_BG_PROCS: dict[int, tuple[subprocess.Popen, Path]] = {}


def _cleanup_bg_procs():
    """Terminate all tracked background processes and remove log files."""
    for pid, (proc, log_path) in list(_BG_PROCS.items()):
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            log_path.unlink(missing_ok=True)
        except Exception:
            pass
    _BG_PROCS.clear()


import atexit
atexit.register(_cleanup_bg_procs)

SYSTEM_PROMPT = """\
You are pyAgent, an expert coding assistant running in the user's terminal.
Current working directory: {cwd}

You have tools for reading, writing, and editing files, searching code, \
running shell commands, and communicating with other ACP agents on the local network.

Tool notes:
- file_read returns line-numbered output (e.g. "   1 | ..."). The numbers are metadata — \
they are NOT part of the file. Never include them in file_edit old_string values.
- file_edit requires old_string to appear exactly once in the file. Include enough surrounding \
lines to make your match unique.
- Paths can be relative (to the working directory above) or absolute.
- call_agent lets you delegate tasks to other ACP agents. Only use it with URLs \
obtained from the /agents command or prior discovery — NEVER guess agent URLs.

Guidelines:
- Always read a file before editing it so you understand the current state.
- Use list_dir and glob_search to explore project structure first.
- Use grep to find specific code patterns across files.
- Explain your reasoning and the changes you make.
- Use bash to run tests, builds, git operations, and other commands.
- For long-running commands (servers, watchers, dev servers), use bash with background=true. \
This returns a PID. Then use bash_status to check output or kill the process.
- When creating new files use file_write; when modifying existing files use file_edit.
{context}"""


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Database
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class Database:
    def __init__(self, path: Path = DB_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._setup()

    def _setup(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS models (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                provider TEXT NOT NULL,
                base_url TEXT NOT NULL,
                api_key TEXT DEFAULT '',
                model_id TEXT NOT NULL,
                is_default INTEGER DEFAULT 0,
                max_tokens INTEGER DEFAULT 4096,
                temperature REAL DEFAULT 0.7,
                supports_tools INTEGER DEFAULT 1,
                context_length INTEGER DEFAULT 8192,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT DEFAULT 'New Session',
                model_id TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                role TEXT NOT NULL,
                content TEXT,
                tool_calls TEXT,
                tool_call_id TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
        """)
        try:
            self.conn.execute("ALTER TABLE models ADD COLUMN context_length INTEGER DEFAULT 8192")
            self.conn.commit()
        except sqlite3.OperationalError:
            pass
        if not self.conn.execute("SELECT 1 FROM models LIMIT 1").fetchone():
            self.add_model(
                "ollama-llama3.1", "Llama 3.1 (Ollama)", "ollama",
                "http://localhost:11434", "", "llama3.1", is_default=True,
            )
        self.conn.commit()

    # ── Models ─────────────────────────────────────────────────────────────

    def add_model(
        self, id: str, name: str, provider: str, base_url: str,
        api_key: str, model_id: str, *, is_default: bool = False,
        max_tokens: int = 4096, temperature: float = 0.7,
        supports_tools: bool = True, context_length: int = 8192,
    ):
        if is_default:
            self.conn.execute("UPDATE models SET is_default = 0")
        self.conn.execute(
            "INSERT OR REPLACE INTO models "
            "(id, name, provider, base_url, api_key, model_id,"
            " is_default, max_tokens, temperature, supports_tools,"
            " context_length, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (id, name, provider, base_url, api_key, model_id,
             int(is_default), max_tokens, temperature, int(supports_tools),
             context_length, datetime.now().isoformat()),
        )
        self.conn.commit()

    def get_default_model(self) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT * FROM models WHERE is_default = 1",
        ).fetchone()
        if not row:
            row = self.conn.execute("SELECT * FROM models LIMIT 1").fetchone()
        return dict(row) if row else None

    def get_model(self, id: str) -> Optional[dict]:
        row = self.conn.execute("SELECT * FROM models WHERE id = ?", (id,)).fetchone()
        return dict(row) if row else None

    def list_models(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM models").fetchall()]

    def set_default_model(self, id: str):
        self.conn.execute("UPDATE models SET is_default = 0")
        self.conn.execute("UPDATE models SET is_default = 1 WHERE id = ?", (id,))
        self.conn.commit()

    def delete_model(self, id: str) -> bool:
        if self.conn.execute("SELECT 1 FROM models WHERE id = ?", (id,)).fetchone():
            self.conn.execute("DELETE FROM models WHERE id = ?", (id,))
            self.conn.commit()
            return True
        return False

    def set_model_key(self, id: str, api_key: str) -> bool:
        if self.conn.execute("SELECT 1 FROM models WHERE id = ?", (id,)).fetchone():
            self.conn.execute("UPDATE models SET api_key = ? WHERE id = ?", (api_key, id))
            self.conn.commit()
            return True
        return False

    def set_model_url(self, id: str, base_url: str) -> bool:
        if self.conn.execute("SELECT 1 FROM models WHERE id = ?", (id,)).fetchone():
            self.conn.execute("UPDATE models SET base_url = ? WHERE id = ?", (base_url, id))
            self.conn.commit()
            return True
        return False

    # ── Settings ───────────────────────────────────────────────────────────

    def get_setting(self, key: str, default: str = "") -> str:
        row = self.conn.execute(
            "SELECT value FROM settings WHERE key = ?", (key,),
        ).fetchone()
        return row["value"] if row else default

    def set_setting(self, key: str, value: str):
        self.conn.execute("INSERT OR REPLACE INTO settings VALUES (?, ?)", (key, value))
        self.conn.commit()

    # ── Sessions ───────────────────────────────────────────────────────────

    def create_session(self, model_id: str | None = None) -> str:
        sid = uuid.uuid4().hex[:8]
        self.conn.execute(
            "INSERT INTO sessions (id, model_id) VALUES (?, ?)", (sid, model_id),
        )
        self.conn.commit()
        return sid

    def get_session(self, sid: str) -> Optional[dict]:
        row = self.conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
        return dict(row) if row else None

    def list_sessions(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC",
        ).fetchall()]

    def update_session_title(self, sid: str, title: str):
        self.conn.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE id = ?",
            (title, datetime.now().isoformat(), sid),
        )
        self.conn.commit()

    # ── Messages ───────────────────────────────────────────────────────────

    def add_message(
        self, session_id: str, role: str, content: str | None = None,
        tool_calls: str | None = None, tool_call_id: str | None = None,
    ):
        self.conn.execute(
            "INSERT INTO messages (session_id,role,content,tool_calls,tool_call_id) "
            "VALUES (?,?,?,?,?)",
            (session_id, role, content, tool_calls, tool_call_id),
        )
        self.conn.commit()

    def get_messages(self, session_id: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Tools
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

TOOL_DEFS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "file_read",
            "description": "Read the contents of a file. Returns line-numbered output. Use offset/limit for large files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to read"},
                    "offset": {"type": "integer", "description": "Start reading from this line number (1-based, default: 1)"},
                    "limit": {"type": "integer", "description": "Max lines to return (default: all, capped at ~3000)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_write",
            "description": "Write content to a file, creating directories as needed. Overwrites if exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to write to"},
                    "content": {"type": "string", "description": "Content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_edit",
            "description": (
                "Edit a file by replacing an exact string match with new content. "
                "old_string must appear exactly once. Do NOT include line numbers from file_read."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "File path to edit"},
                    "old_string": {"type": "string", "description": "Exact text to find (must be unique in the file, no line numbers)"},
                    "new_string": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob_search",
            "description": "Find files matching a glob pattern recursively. Skips .git, node_modules, __pycache__.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern, e.g. '**/*.py'"},
                    "directory": {"type": "string", "description": "Base directory (default: current dir)"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search for a regex pattern in files. Skips .git, node_modules, __pycache__, binary files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for"},
                    "directory": {"type": "string", "description": "Directory to search in (default: current dir)"},
                    "file_pattern": {"type": "string", "description": "Glob to filter files, e.g. '*.py' (default: all files)"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command and return stdout/stderr. For long-running commands (servers, watchers, builds), set background=true to run in the background and get a PID back.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default: 30, ignored when background=true)"},
                    "background": {"type": "boolean", "description": "Run in background and return PID (default: false)"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash_status",
            "description": "Check on a background process launched with bash(background=true). Actions: 'status' (is it running?), 'output' (read recent output), 'kill' (terminate it).",
            "parameters": {
                "type": "object",
                "properties": {
                    "pid": {"type": "integer", "description": "Process ID returned by bash with background=true"},
                    "action": {"type": "string", "enum": ["status", "output", "kill"], "description": "What to do (default: status)"},
                },
                "required": ["pid"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List files and directories at the given path with sizes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default: current dir)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "call_agent",
            "description": "Send a task to another ACP agent running locally and return its response.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Agent base URL, e.g. 'http://localhost:8080'"},
                    "message": {"type": "string", "description": "Task description to send to the agent"},
                },
                "required": ["url", "message"],
            },
        },
    },
]


def _should_skip(path: Path) -> bool:
    """Check if a path is inside a directory we should skip."""
    parts = set(path.parts)
    return bool(parts & SKIP_DIRS)


def _is_binary(path: Path) -> bool:
    """Quick heuristic: read first 1 KB and check for null bytes."""
    try:
        chunk = path.read_bytes()[:1024]
        return b"\x00" in chunk
    except Exception:
        return True


def execute_tool(name: str, args: dict[str, Any]) -> str:
    """Execute a tool synchronously and return the result string."""
    log.info("TOOL_EXEC  %s  args=%s", name, json.dumps(args, default=str)[:500])
    try:
        if name == "file_read":
            p = Path(args["path"]).expanduser()
            if not p.exists():
                return f"Error: file not found: {p}"
            if p.is_dir():
                return f"Error: {p} is a directory, use list_dir instead"
            size = p.stat().st_size
            offset_raw = args.get("offset")
            limit_raw = args.get("limit")
            has_range = offset_raw is not None or limit_raw is not None
            if size > FILE_READ_HARD_LIMIT:
                return (
                    f"Error: file is {size:,} bytes, too large even for ranged read. "
                    "Use bash with head/tail/sed to extract portions."
                )
            if not has_range and size > FILE_READ_MAX_BYTES:
                return (
                    f"Error: file is {size:,} bytes (full-read limit {FILE_READ_MAX_BYTES:,}). "
                    "Use offset/limit params to read a portion, or bash with head/tail."
                )
            content = p.read_text(errors="replace")
            lines = content.split("\n")
            offset = max(int(offset_raw), 1) if offset_raw is not None else 1
            limit = int(limit_raw) if limit_raw is not None else len(lines)
            selected = lines[offset - 1 : offset - 1 + limit]
            numbered = "\n".join(
                f"{offset + i:4d} | {ln}" for i, ln in enumerate(selected)
            )
            if has_range:
                numbered += f"\n\n(showing lines {offset}–{offset + len(selected) - 1} of {len(lines)})"
            return numbered

        elif name == "file_write":
            p = Path(args["path"]).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(args["content"])
            return f"Wrote {len(args['content'])} bytes to {p}"

        elif name == "file_edit":
            p = Path(args["path"]).expanduser()
            if not p.exists():
                return f"Error: file not found: {p}"
            content = p.read_text()
            old, new = args["old_string"], args["new_string"]
            if not old:
                return "Error: old_string must not be empty"
            count = content.count(old)
            if count == 0:
                return f"Error: old_string not found in {p}"
            if count > 1:
                return (
                    f"Error: old_string found {count} times in {p}. "
                    "Include more surrounding context to make it unique."
                )
            p.write_text(content.replace(old, new, 1))
            return f"Edited {p} (replaced 1 occurrence)"

        elif name == "glob_search":
            base = Path(args.get("directory", ".")).expanduser()
            matches = [
                m for m in sorted(base.glob(args["pattern"]))
                if not _should_skip(m)
            ][:100]
            if not matches:
                return "No files matched the pattern."
            return "\n".join(str(m) for m in matches)

        elif name == "grep":
            base = Path(args.get("directory", ".")).expanduser()
            try:
                regex = re.compile(args["pattern"], re.IGNORECASE)
            except re.error as e:
                return f"Error: invalid regex: {e}"
            fpat = args.get("file_pattern", "*")
            results: list[str] = []
            for fpath in sorted(base.rglob(fpat)):
                if not fpath.is_file() or _should_skip(fpath) or _is_binary(fpath):
                    continue
                try:
                    for i, line in enumerate(fpath.read_text(errors="replace").splitlines(), 1):
                        if regex.search(line):
                            results.append(f"{fpath}:{i}: {line.rstrip()}")
                            if len(results) >= 100:
                                results.append("... (truncated at 100 results)")
                                return "\n".join(results)
                except Exception:
                    continue
            return "\n".join(results) if results else "No matches found."

        elif name == "bash":
            bg = bool(args.get("background", False))
            if bg:
                log_file = PROC_DIR / f"bg_{uuid.uuid4().hex[:8]}.log"
                fh = open(log_file, "w")
                proc = subprocess.Popen(
                    args["command"], shell=True,
                    stdout=fh, stderr=subprocess.STDOUT,
                    cwd=os.getcwd(),
                    start_new_session=True,
                )
                _BG_PROCS[proc.pid] = (proc, log_file)
                log.info("BG_START  pid=%d  cmd=%s  log=%s", proc.pid, args["command"], log_file)
                return (
                    f"Background process started.\n"
                    f"  PID : {proc.pid}\n"
                    f"  Log : {log_file}\n\n"
                    f"Use bash_status(pid={proc.pid}, action='output') to read output.\n"
                    f"Use bash_status(pid={proc.pid}, action='kill') to stop it."
                )

            timeout = int(args.get("timeout", 30))
            result = subprocess.run(
                args["command"], shell=True, capture_output=True, text=True,
                timeout=timeout, cwd=os.getcwd(),
            )
            out = ""
            if result.stdout:
                out += result.stdout
            if result.stderr:
                out += ("\n" if out else "") + result.stderr
            if result.returncode != 0:
                out += f"\n[exit code: {result.returncode}]"
            if not out:
                return f"(completed with exit code {result.returncode})"
            max_out = 64 * 1024
            if len(out) > max_out:
                out = out[:max_out] + f"\n… (truncated at {max_out:,} chars)"
            return out

        elif name == "bash_status":
            pid = int(args["pid"])
            action = args.get("action", "status")
            entry = _BG_PROCS.get(pid)
            if not entry:
                return f"Error: no tracked background process with PID {pid}."
            proc, log_file = entry

            if action == "status":
                rc = proc.poll()
                if rc is None:
                    return f"PID {pid}: running"
                return f"PID {pid}: exited with code {rc}"

            elif action == "output":
                rc = proc.poll()
                status = "running" if rc is None else f"exited (code {rc})"
                try:
                    text = log_file.read_text(errors="replace")
                except FileNotFoundError:
                    return f"PID {pid} ({status}): no output file found."
                max_out = 64 * 1024
                if len(text) > max_out:
                    text = "… (earlier output trimmed) …\n" + text[-max_out:]
                return f"PID {pid} ({status}):\n{text}" if text else f"PID {pid} ({status}): (no output yet)"

            elif action == "kill":
                rc = proc.poll()
                if rc is not None:
                    _BG_PROCS.pop(pid, None)
                    try:
                        log_file.unlink(missing_ok=True)
                    except Exception:
                        pass
                    return f"PID {pid}: already exited (code {rc})."
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
                _BG_PROCS.pop(pid, None)
                try:
                    log_file.unlink(missing_ok=True)
                except Exception:
                    pass
                log.info("BG_KILL  pid=%d", pid)
                return f"PID {pid}: terminated."

            else:
                return f"Error: unknown action '{action}'. Use 'status', 'output', or 'kill'."

        elif name == "list_dir":
            p = Path(args.get("path", ".")).expanduser()
            if not p.exists():
                return f"Error: directory not found: {p}"
            if not p.is_dir():
                return f"Error: {p} is not a directory"
            try:
                entries = sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name.lower()))
            except PermissionError:
                return f"Error: permission denied: {p}"
            lines: list[str] = []
            for e in entries[:200]:
                try:
                    if e.is_dir():
                        lines.append(f"  {e.name}/")
                    else:
                        sz = e.stat().st_size
                        h = f"{sz:,}B" if sz < 1_048_576 else f"{sz / 1_048_576:.1f}MB"
                        lines.append(f"  {e.name}  ({h})")
                except OSError:
                    lines.append(f"  {e.name}")
            return "\n".join(lines) if lines else "(empty directory)"

        elif name == "call_agent":
            url = args["url"].rstrip("/")
            message = args["message"]
            rpc_payload = {
                "jsonrpc": "2.0", "id": 1, "method": "tasks/send",
                "params": {"message": {"parts": [{"type": "text", "text": message}]}},
            }
            try:
                with httpx.Client(timeout=60.0) as client:
                    resp = client.post(f"{url}/", json=rpc_payload)
                    data = resp.json()
            except (httpx.ConnectError, ConnectionRefusedError):
                return (
                    f"Error: no agent reachable at {url}. "
                    "Use /agents to discover available agents before calling them."
                )
            except httpx.TimeoutException:
                return f"Error: request to {url} timed out after 60s."
            if "result" in data:
                res = data["result"]
                state = res.get("status", {}).get("state", "unknown")
                if state == "completed" and "artifacts" in res:
                    texts = [
                        p.get("text", "")
                        for a in res["artifacts"]
                        for p in a.get("parts", [])
                        if p.get("type") == "text"
                    ]
                    return "\n".join(texts) or "(empty response)"
                if state == "failed":
                    return f"Agent failed: {res.get('status', {}).get('message', 'unknown error')}"
                return f"Agent state: {state}"
            if "error" in data:
                return f"Agent error: {data['error'].get('message', str(data['error']))}"
            return json.dumps(data)

        msg = f"Error: unknown tool '{name}'"
        log.warning("TOOL_ERROR %s: %s", name, msg)
        return msg
    except subprocess.TimeoutExpired:
        msg = f"Error: command timed out after {args.get('timeout', 30)}s"
        log.warning("TOOL_ERROR %s: %s", name, msg)
        return msg
    except Exception as exc:
        msg = f"Error executing {name}: {exc}"
        log.error("TOOL_ERROR %s: %s", name, msg, exc_info=True)
        return msg


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Context & Discovery Helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def load_context_files() -> str:
    """Auto-detect project context files in CWD and return their contents."""
    parts: list[str] = []
    for name in CONTEXT_FILES:
        p = Path(name)
        if p.is_file():
            try:
                content = p.read_text(errors="replace")[:CONTEXT_MAX_BYTES]
                parts.append(f"\n--- Project context from {name} ---\n{content}")
            except Exception:
                continue
    return "\n".join(parts)


def _get_lan_hosts() -> list[str]:
    """Detect the local subnet and return all host IPs on it."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        network = ipaddress.IPv4Network(f"{local_ip}/24", strict=False)
        return [str(h) for h in network.hosts()]
    except Exception:
        return []


async def discover_agents(
    ports: range = AGENT_SCAN_PORTS,
    lan: bool = False,
) -> list[dict]:
    """Scan for ACP agent cards.

    Localhost is always scanned.  With lan=True the local /24 subnet is
    scanned using a two-phase approach: a fast raw-TCP connect to find
    open ports, then HTTP probes only on reachable host:port pairs.
    """
    local_ip = None
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        pass

    hosts = ["127.0.0.1"]
    if lan:
        lan_hosts = _get_lan_hosts()
        skip = {"127.0.0.1"}
        if local_ip:
            skip.add(local_ip)
        hosts.extend(h for h in lan_hosts if h not in skip)

    sem = asyncio.Semaphore(500)

    async def _tcp_open(host: str, port: int) -> Optional[tuple[str, int]]:
        """Fast raw-socket check — no HTTP overhead."""
        async with sem:
            try:
                _, w = await asyncio.wait_for(
                    asyncio.open_connection(host, port), timeout=0.25
                )
                w.close()
                await w.wait_closed()
                return (host, port)
            except Exception:
                return None

    async def _http_probe(
        client: httpx.AsyncClient, host: str, port: int,
    ) -> Optional[dict]:
        async with sem:
            try:
                r = await client.get(f"http://{host}:{port}/.well-known/agent.json")
                if r.status_code == 200:
                    card = r.json()
                    card["_port"] = port
                    card["_host"] = host
                    card["_url"] = f"http://{host}:{port}"
                    return card
            except Exception:
                return None

    tcp_tasks = [_tcp_open(h, p) for h in hosts for p in ports]
    open_endpoints = [ep for ep in await asyncio.gather(*tcp_tasks) if ep]

    async with httpx.AsyncClient(timeout=httpx.Timeout(1.5)) as client:
        http_tasks = [_http_probe(client, h, p) for h, p in open_endpoints]
        results = await asyncio.gather(*http_tasks)
    return [r for r in results if r is not None]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Model Client
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class StreamChunk:
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    finish_reason: str | None = None


class ModelClient:
    def __init__(self, config: dict):
        self.base_url = config["base_url"].rstrip("/")
        self.model_id = config["model_id"]
        self.api_key = config.get("api_key", "") or ""
        self.max_tokens = config.get("max_tokens", 4096)
        self.temperature = config.get("temperature", 0.7)
        self.supports_tools = bool(config.get("supports_tools", 1))
        raw_ctx = config.get("context_length", 8192)
        try:
            self.context_length = int(raw_ctx)
        except (TypeError, ValueError):
            self.context_length = 8192

    def _headers(self) -> dict[str, str]:
        h: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    async def stream_chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
    ) -> AsyncGenerator[StreamChunk, None]:
        url = f"{self.base_url}/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
        }
        if tools and self.supports_tools:
            payload["tools"] = tools

        log.debug("MODEL_REQ  model=%s  msgs=%d  ~%d/%d tokens  tools=%s",
                  self.model_id, len(messages),
                  _estimate_tokens(messages), self.context_length, bool(tools))

        tc_acc: dict[int, dict] = {}

        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=10.0),
        ) as client:
            async with client.stream(
                "POST", url, json=payload, headers=self._headers(),
            ) as resp:
                if resp.status_code != 200:
                    body = await resp.aread()
                    raise ConnectionError(
                        f"API {resp.status_code}: {body.decode(errors='replace')[:300]}"
                    )

                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    choices = data.get("choices")
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    finish = choices[0].get("finish_reason")

                    chunk = StreamChunk(finish_reason=finish)

                    if delta.get("content"):
                        chunk.content = delta["content"]

                    for tc in delta.get("tool_calls", []):
                        idx = tc.get("index", 0)
                        if idx not in tc_acc:
                            tc_acc[idx] = {
                                "id": tc.get("id", f"call_{idx}"),
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        if tc.get("id"):
                            tc_acc[idx]["id"] = tc["id"]
                        fn = tc.get("function", {})
                        if fn.get("name"):
                            tc_acc[idx]["function"]["name"] = fn["name"]
                        if "arguments" in fn:
                            tc_acc[idx]["function"]["arguments"] += fn["arguments"]

                    if finish and tc_acc:
                        chunk.tool_calls = [tc_acc[i] for i in sorted(tc_acc)]

                    yield chunk


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Agent Events
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

@dataclass
class TokenEvent:
    token: str

@dataclass
class ToolCallEvent:
    name: str
    args: dict
    call_id: str

@dataclass
class ToolResultEvent:
    name: str
    args: dict
    result: str
    call_id: str

@dataclass
class DoneEvent:
    content: str

@dataclass
class ErrorEvent:
    error: str

AgentEvent = Union[TokenEvent, ToolCallEvent, ToolResultEvent, DoneEvent, ErrorEvent]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Agent
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

MAX_TOOL_ITERATIONS = 15


def _estimate_tokens(messages: list[dict]) -> int:
    """Rough token count: JSON byte length / 4."""
    return sum(len(json.dumps(m, default=str)) for m in messages) // 4

_TOOL_NAMES = {td["function"]["name"] for td in TOOL_DEFS}


def _make_tc(name: str, params: dict) -> dict:
    return {
        "id": f"extracted_{uuid.uuid4().hex[:8]}",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(params)},
    }


def _extract_json_tool_calls(text: str) -> list[dict]:
    """Extract tool calls from JSON like: {"name":"file_read","parameters":{"path":"x"}}"""
    results: list[dict] = []
    for m in re.finditer(r'"name"\s*:\s*"(\w+)"', text):
        name = m.group(1)
        if name not in _TOOL_NAMES:
            continue
        params_match = re.search(r'"parameters"\s*:\s*', text[m.start():])
        if not params_match:
            continue
        json_start = m.start() + params_match.end()
        if json_start >= len(text) or text[json_start] != '{':
            continue
        depth, i = 0, json_start
        while i < len(text):
            if text[i] == '{':
                depth += 1
            elif text[i] == '}':
                depth -= 1
                if depth == 0:
                    break
            elif text[i] == '"':
                i += 1
                while i < len(text) and text[i] != '"':
                    if text[i] == '\\':
                        i += 1
                    i += 1
            i += 1
        if depth != 0:
            continue
        try:
            params = json.loads(text[json_start : i + 1])
        except json.JSONDecodeError:
            continue
        results.append(_make_tc(name, params))
    return results


def _extract_tool_calls_from_text(text: str) -> list[dict]:
    """Detect tool-call JSON that some models emit as plain text instead of
    using the structured tool_calls API."""
    results = _extract_json_tool_calls(text)
    if results:
        names = [tc["function"]["name"] for tc in results]
        log.info("EXTRACTED  %d tool call(s): %s", len(results), names)
        log.debug("EXTRACTED  from text: %s", text[:300])
    return results


class Agent:
    def __init__(self, db: Database, model_config: dict):
        self.db = db
        self.client = ModelClient(model_config)
        self.model_config = model_config
        self.session_id: str = ""
        self.messages: list[dict] = []
        self._init_session()

    def _system_prompt(self) -> str:
        ctx = load_context_files()
        return SYSTEM_PROMPT.format(cwd=os.getcwd(), context=ctx)

    def _init_session(self):
        self.session_id = self.db.create_session(self.model_config["id"])
        self.messages = [{"role": "system", "content": self._system_prompt()}]

    def new_session(self):
        self._init_session()

    def load_session(self, session_id: str):
        self.session_id = session_id
        self.messages = [{"role": "system", "content": self._system_prompt()}]
        for m in self.db.get_messages(session_id):
            msg: dict[str, Any] = {"role": m["role"]}
            if m["content"] is not None:
                msg["content"] = m["content"]
            if m["tool_calls"]:
                msg["tool_calls"] = json.loads(m["tool_calls"])
            if m["tool_call_id"]:
                msg["tool_call_id"] = m["tool_call_id"]
            self.messages.append(msg)

    async def run(self, user_message: str) -> AsyncGenerator[AgentEvent, None]:
        self.messages.append({"role": "user", "content": user_message})
        self.db.add_message(self.session_id, "user", user_message)
        log.info("USER       session=%s  msg=%s", self.session_id, user_message[:200])

        tools = TOOL_DEFS if self.client.supports_tools else None
        final_content = ""

        for iteration in range(MAX_TOOL_ITERATIONS):
            content = ""
            tool_calls: list[dict] = []

            budget = self.client.context_length - self.client.max_tokens
            while len(self.messages) > 2 and _estimate_tokens(self.messages) > budget:
                dropped = self.messages.pop(1)
                log.info("CTX_TRIM   dropped %s msg (~%d tokens over budget %d)",
                         dropped["role"], _estimate_tokens([dropped]), budget)

            est = _estimate_tokens(self.messages)
            log.debug("ITERATION  %d  msgs=%d  ~%d/%d tokens",
                      iteration, len(self.messages), est, self.client.context_length)

            try:
                async for chunk in self.client.stream_chat(self.messages, tools):
                    if chunk.content:
                        content += chunk.content
                        yield TokenEvent(chunk.content)
                    if chunk.tool_calls:
                        tool_calls = chunk.tool_calls
            except Exception as exc:
                log.error("MODEL_ERR  %s", exc, exc_info=True)
                fb_result = FallbackAgent().handle(user_message)
                yield ErrorEvent(
                    f"Model unavailable ({exc}). Falling back.\n\n{fb_result}"
                )
                self.messages.append({"role": "assistant", "content": fb_result})
                self.db.add_message(self.session_id, "assistant", fb_result)
                yield DoneEvent(fb_result)
                return

            final_content = content

            if tool_calls:
                names = [tc["function"]["name"] for tc in tool_calls]
                log.info("API_TOOLS  %d structured tool call(s): %s", len(tool_calls), names)
            elif content:
                tool_calls = _extract_tool_calls_from_text(content)

            if not tool_calls:
                if not content:
                    content = "(No response from model)"
                log.info("ASSISTANT  content=%s", content[:300])
                self.messages.append({"role": "assistant", "content": content})
                self.db.add_message(self.session_id, "assistant", content)
                if sum(1 for m in self.messages if m["role"] == "user") == 1:
                    self.db.update_session_title(
                        self.session_id, user_message[:50].strip(),
                    )
                yield DoneEvent(content)
                return

            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "tool_calls": tool_calls,
            }
            if content:
                asst_msg["content"] = content
            self.messages.append(asst_msg)
            self.db.add_message(
                self.session_id, "assistant", content or None,
                json.dumps(tool_calls),
            )

            for tc in tool_calls:
                fn_name = tc["function"]["name"]
                try:
                    fn_args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError:
                    fn_args = {}

                yield ToolCallEvent(fn_name, fn_args, tc["id"])
                result = await asyncio.to_thread(execute_tool, fn_name, fn_args)
                log.info("TOOL_RESULT %s  len=%d  preview=%s", fn_name, len(result), result[:200])
                yield ToolResultEvent(fn_name, fn_args, result, tc["id"])

                self.messages.append({
                    "role": "tool",
                    "content": result,
                    "tool_call_id": tc["id"],
                })
                self.db.add_message(
                    self.session_id, "tool", result, tool_call_id=tc["id"],
                )

        log.warning("MAX_ITER   reached %d iterations", MAX_TOOL_ITERATIONS)
        yield TokenEvent("\n\n(Reached max tool iterations)")
        yield DoneEvent(final_content or "(max iterations)")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Fallback Agent
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class FallbackAgent:
    """Rule-based fallback when the LLM endpoint is unreachable."""

    _PATTERNS: list[tuple[str, str]] = [
        (r"(?:read|show|cat|display|open)\s+(.+)", "file_read"),
        (r"(?:write|create|save)\s+(\S+)\s+([\s\S]+)", "file_write"),
        (r"(?:edit|replace|change)\s+in\s+(\S+)\s+(.+?)\s+(?:to|with|->)\s+([\s\S]*)", "file_edit"),
        (r"(?:find|search|glob)\s+(.+)", "glob_search"),
        (r"(?:grep|search\s+for)\s+(\S+)(?:\s+in\s+(.+))?", "grep"),
        (r"(?:run|exec|shell|execute|\$)\s+(.+)", "bash"),
        (r"(?:list|ls|dir)(?:\s+(.+))?", "list_dir"),
    ]

    def handle(self, message: str) -> str:
        for pattern, tool_name in self._PATTERNS:
            m = re.match(pattern, message.strip(), re.IGNORECASE | re.DOTALL)
            if m:
                return self._dispatch(tool_name, m.groups())
        return self._help()

    def _dispatch(self, tool: str, groups: tuple) -> str:
        if tool == "file_read":
            return execute_tool("file_read", {"path": groups[0].strip()})
        if tool == "file_write":
            return execute_tool("file_write", {
                "path": groups[0].strip(), "content": groups[1].strip(),
            })
        if tool == "file_edit":
            return execute_tool("file_edit", {
                "path": groups[0].strip(),
                "old_string": groups[1].strip(),
                "new_string": groups[2].strip(),
            })
        if tool == "glob_search":
            return execute_tool("glob_search", {"pattern": groups[0].strip()})
        if tool == "grep":
            a: dict[str, str] = {"pattern": groups[0].strip()}
            if len(groups) > 1 and groups[1]:
                a["directory"] = groups[1].strip()
            return execute_tool("grep", a)
        if tool == "bash":
            return execute_tool("bash", {"command": groups[0].strip()})
        if tool == "list_dir":
            return execute_tool("list_dir", {
                "path": (groups[0] or ".").strip(),
            })
        return "Unrecognised command."

    @staticmethod
    def _help() -> str:
        return (
            "Fallback mode (LLM unavailable)\n\n"
            "Commands:\n"
            "  read <file>                     Read a file\n"
            "  write <file> <content>          Write to a file\n"
            "  edit in <file> <old> to <new>   Edit a file\n"
            "  find <glob>                     Search for files\n"
            "  grep <pattern> [in <dir>]       Search file contents\n"
            "  run <command>                   Run a shell command\n"
            "  list [directory]                List directory\n\n"
            "Example: read src/main.py"
        )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Model Picker Modal
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ModelPickerScreen(ModalScreen[str]):
    """Arrow-key model selector shown after /model scan."""

    DEFAULT_CSS = """
    ModelPickerScreen {
        align: center middle;
    }
    ModelPickerScreen > VerticalScroll {
        width: 80;
        max-height: 24;
        background: $surface;
        border: thick $primary;
        padding: 1 2;
    }
    ModelPickerScreen #picker-title {
        text-align: center;
        text-style: bold;
        margin-bottom: 1;
    }
    ModelPickerScreen OptionList {
        height: auto;
        max-height: 18;
    }
    ModelPickerScreen #picker-hint {
        text-align: center;
        color: $text-muted;
        margin-top: 1;
    }
    """

    def __init__(self, entries: list[dict]):
        super().__init__()
        self._entries = entries

    def compose(self) -> ComposeResult:
        from textual.containers import VerticalScroll as VS
        with VS():
            yield Label("Model Scanner — Select a model", id="picker-title")
            options: list[Option] = []
            for e in self._entries:
                status = "● ACTIVE" if e["active"] else "  avail"
                label = f" {status}  {e['name']:30s}  {e['params']:>8s}  {e['size']}"
                options.append(Option(label, id=e["db_id"]))
            yield OptionList(*options, id="model-picker")
            yield Label("↑↓ navigate · Enter select · Esc cancel", id="picker-hint")

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def key_escape(self) -> None:
        self.dismiss("")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Textual TUI
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class PyAgentApp(App):
    """pyAgent — Terminal Coding Assistant"""

    TITLE = "pyAgent"

    CSS = """
    Screen {
        background: $surface;
    }
    #chat-scroll {
        height: 1fr;
        padding: 1 2;
    }
    .user-msg {
        margin: 1 0 0 6;
        padding: 1 2;
        background: $primary-background;
        border-left: thick $primary;
    }
    .assistant-msg {
        margin: 1 6 0 0;
        padding: 1 2;
    }
    .tool-call-msg {
        margin: 0 4;
        padding: 0 2;
        color: $text-muted;
    }
    .tool-result-msg {
        margin: 0 4 1 4;
        padding: 1 2;
        background: $panel;
        border: dashed $accent;
        max-height: 16;
        overflow-y: auto;
    }
    .status-msg {
        margin: 0 2;
        padding: 0 2;
        color: $text-muted;
    }
    #model-bar {
        height: 1;
        background: $primary-darken-2;
        color: $text;
        padding: 0 2;
    }
    #prompt-input {
        margin: 0 1;
    }
    """

    BINDINGS = [
        Binding("ctrl+c", "quit", "Quit", show=True),
        Binding("ctrl+n", "new_session", "New", show=True),
        Binding("ctrl+l", "clear_chat", "Clear", show=True),
        Binding("ctrl+x", "stop_agent", "■ Stop", show=True),
        Binding("escape", "focus_input", show=False),
    ]

    is_busy = False
    _stop_flag: bool = False

    def __init__(self, db: Database, init_prompt: str | None = None):
        super().__init__()
        self.db = db
        self.model_config = db.get_default_model()
        if not self.model_config:
            db.add_model(
                "ollama-llama3.1", "Llama 3.1 (Ollama)", "ollama",
                "http://localhost:11434", "", "llama3.1", is_default=True,
            )
            self.model_config = db.get_default_model()
        self.agent = Agent(db, self.model_config)
        self._current_widget: Static | None = None
        self._acc_text = ""
        self._init_prompt = init_prompt

    def compose(self) -> ComposeResult:
        yield Header()
        yield VerticalScroll(id="chat-scroll")
        yield Label(self._bar_text(), id="model-bar")
        yield Input(placeholder="Type a message … (/help for commands)", id="prompt-input")
        yield Footer()

    def _bar_text(self) -> str:
        name = self.model_config["name"] if self.model_config else "no model"
        cwd = os.getcwd()
        est = _estimate_tokens(self.agent.messages)
        ctx = self.agent.client.context_length
        def _fmt(n: int) -> str:
            return f"{n / 1000:.1f}k" if n >= 1000 else str(n)
        pct = est * 100 // ctx if ctx else 0
        status = " ⠿ thinking…" if self.is_busy else ""
        return f" {name}  ·  {cwd}  ·  session {self.agent.session_id}  ·  ~{_fmt(est)}/{_fmt(ctx)} tokens ({pct}%){status}  ·  /help"

    def on_mount(self):
        self.query_one("#prompt-input", Input).focus()
        ctx_files = [n for n in CONTEXT_FILES if Path(n).is_file()]
        if ctx_files:
            self._status(f"Loaded project context: {', '.join(ctx_files)}")
        self._status("Welcome to pyAgent. Type a message or /help for commands.")
        if self._init_prompt:
            self._add_user(self._init_prompt)
            self._run_agent(self._init_prompt)

    # ── Chat helpers ───────────────────────────────────────────────────────

    def _scroll_down(self):
        self.query_one("#chat-scroll", VerticalScroll).scroll_end(animate=False)

    def _status(self, text: str):
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        scroll.mount(Static(Text(text, style="dim italic"), classes="status-msg"))
        self._scroll_down()

    def _add_user(self, text: str):
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        scroll.mount(Static(Text(f"▶ You\n{text}"), classes="user-msg"))
        self._scroll_down()

    def _start_assistant(self):
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        self._acc_text = ""
        w = Static("◀ pyAgent\n▋", classes="assistant-msg")
        scroll.mount(w)
        self._current_widget = w
        self._scroll_down()

    def _stream_token(self, token: str):
        self._acc_text += token
        if self._current_widget:
            self._current_widget.update(f"◀ pyAgent\n{self._acc_text}▋")
            self._scroll_down()

    def _end_assistant(self):
        if not self._current_widget:
            return
        try:
            if self._acc_text.strip():
                from rich.console import Group
                rendered = Group(Text("◀ pyAgent", style="bold"), RichMarkdown(self._acc_text))
            else:
                rendered = Text("◀ pyAgent\n(empty)")
            self._current_widget.update(rendered)
        except Exception:
            self._current_widget.update(f"◀ pyAgent\n{self._acc_text}")
        self._current_widget = None
        self._scroll_down()

    def _show_tool_call(self, name: str, args: dict):
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        args_brief = ", ".join(f"{k}={repr(v)[:50]}" for k, v in args.items())
        scroll.mount(Static(
            Text(f"  ↳ {name}({args_brief})", style="bold"),
            classes="tool-call-msg",
        ))
        self._scroll_down()

    def _show_tool_result(self, result: str):
        scroll = self.query_one("#chat-scroll", VerticalScroll)
        preview = result[:600]
        if len(result) > 600:
            preview += f"\n… ({len(result)} chars total)"
        scroll.mount(Static(preview, classes="tool-result-msg"))
        self._scroll_down()

    def _update_model_bar(self):
        self.query_one("#model-bar", Label).update(self._bar_text())

    # ── Input handling ─────────────────────────────────────────────────────

    @on(Input.Submitted, "#prompt-input")
    async def _on_submit(self, event: Input.Submitted):
        text = event.value.strip()
        if not text:
            return
        event.input.clear()

        if text.startswith("/"):
            self._handle_slash(text)
            return

        if self.is_busy:
            self._status("Please wait — still processing …")
            return

        self._add_user(text)
        self._run_agent(text)

    def _handle_slash(self, raw: str):
        parts = raw.split(maxsplit=2)
        cmd = parts[0].lower()

        if cmd == "/help":
            self._status(
                "Commands:\n"
                "  /help                Show this help\n"
                "  /models              List configured models with details\n"
                "  /model <id>          Switch active model\n"
                "  /model scan          Auto-detect models from Ollama (shows active status)\n"
                "  /model scan <url>    Auto-detect models from custom endpoint\n"
                "  /model add           Show common model presets to add\n"
                "  /model add <preset>  Add a preset model (e.g. ollama/llama3.1)\n"
                "  /model add custom <id> <name> <provider> <url> <model_id>\n"
                "  /model key <id> <key>  Set API key for a model\n"
                "  /model url <id> <url>  Change a model's endpoint URL\n"
                "  /model remove <id>   Remove a model\n"
                "  /agents              Discover ACP agents on localhost\n"
                "  /agents lan          Discover ACP agents across the LAN\n"
                "  /sessions            List sessions\n"
                "  /session <id>        Resume a previous session\n"
                "  /new                 New session\n"
                "  /clear               Clear chat display\n"
                "  /settings            Show current config\n"
                "  /exit                Quit"
            )

        elif cmd == "/models":
            models = self.db.list_models()
            lines = ["Models:"]
            for m in models:
                tag = " * (active)" if m["is_default"] else ""
                ctx = m.get("context_length", 8192)
                lines.append(
                    f"  {m['id']}{tag}\n"
                    f"    name: {m['name']}  model: {m['model_id']}\n"
                    f"    url: {m['base_url']}  ctx: {ctx}  max_tokens: {m['max_tokens']}"
                )
            lines.append("\nUse /model <id> to switch, /model add for presets, /model remove <id> to delete")
            self._status("\n".join(lines))

        elif cmd == "/model":
            if len(parts) < 2:
                self._status("Usage: /model <id>  |  /model add  |  /model remove <id>")
                return
            sub = parts[1].lower()

            if sub == "add":
                if len(parts) == 2:
                    self._status(
                        "Model presets — use /model add <preset>:\n\n"
                        "  ollama/llama3.1         Llama 3.1 8B via Ollama (localhost:11434, ctx 131072)\n"
                        "  ollama/llama3.2         Llama 3.2 3B via Ollama (localhost:11434, ctx 131072)\n"
                        "  ollama/qwen2.5-coder    Qwen 2.5 Coder via Ollama (localhost:11434, ctx 32768)\n"
                        "  ollama/deepseek-r1      DeepSeek R1 via Ollama (localhost:11434, ctx 131072)\n"
                        "  ollama/gemma3           Gemma 3 via Ollama (localhost:11434, ctx 131072)\n"
                        "  ollama/codellama        CodeLlama via Ollama (localhost:11434, ctx 16384)\n"
                        "  llamacpp                llama.cpp server (localhost:8080, ctx 8192)\n"
                        "  openai/gpt-4o           GPT-4o via OpenAI API (set key in DB)\n"
                        "  openai/gpt-4o-mini      GPT-4o Mini via OpenAI API\n\n"
                        "Or: /model add custom <id> <name> <provider> <url> <model_id> [context_length]"
                    )
                    return
                preset = parts[2].strip() if len(parts) == 3 else parts[2].split()[0]
                presets: dict[str, dict] = {
                    "ollama/llama3.1": dict(id="ollama-llama3.1", name="Llama 3.1 (Ollama)", provider="ollama",
                        base_url="http://localhost:11434", model_id="llama3.1", context_length=131072),
                    "ollama/llama3.2": dict(id="ollama-llama3.2", name="Llama 3.2 (Ollama)", provider="ollama",
                        base_url="http://localhost:11434", model_id="llama3.2", context_length=131072),
                    "ollama/qwen2.5-coder": dict(id="ollama-qwen2.5-coder", name="Qwen 2.5 Coder (Ollama)", provider="ollama",
                        base_url="http://localhost:11434", model_id="qwen2.5-coder", context_length=32768),
                    "ollama/deepseek-r1": dict(id="ollama-deepseek-r1", name="DeepSeek R1 (Ollama)", provider="ollama",
                        base_url="http://localhost:11434", model_id="deepseek-r1", context_length=131072),
                    "ollama/gemma3": dict(id="ollama-gemma3", name="Gemma 3 (Ollama)", provider="ollama",
                        base_url="http://localhost:11434", model_id="gemma3", context_length=131072),
                    "ollama/codellama": dict(id="ollama-codellama", name="CodeLlama (Ollama)", provider="ollama",
                        base_url="http://localhost:11434", model_id="codellama", context_length=16384),
                    "llamacpp": dict(id="llamacpp", name="llama.cpp", provider="llama-cpp",
                        base_url="http://localhost:8080", model_id="default", context_length=8192),
                    "openai/gpt-4o": dict(id="openai-gpt-4o", name="GPT-4o (OpenAI)", provider="openai",
                        base_url="https://api.openai.com", model_id="gpt-4o", context_length=128000),
                    "openai/gpt-4o-mini": dict(id="openai-gpt-4o-mini", name="GPT-4o Mini (OpenAI)", provider="openai",
                        base_url="https://api.openai.com", model_id="gpt-4o-mini", context_length=128000),
                }
                if preset.lower() == "custom":
                    toks = parts[2].split()[1:] if len(parts) == 3 else []
                    if len(toks) >= 5:
                        ctx = int(toks[5]) if len(toks) > 5 else 8192
                        self.db.add_model(toks[0], toks[1], toks[2], toks[3], "", toks[4], context_length=ctx)
                        self._status(f"Added model {toks[0]} (ctx={ctx})")
                    else:
                        self._status("Need: /model add custom <id> <name> <provider> <url> <model_id> [context_length]")
                elif preset.lower() in presets:
                    p = presets[preset.lower()]
                    self.db.add_model(p["id"], p["name"], p["provider"], p["base_url"], "", p["model_id"],
                                      context_length=p["context_length"])
                    self._status(f"Added {p['name']} as '{p['id']}' (ctx={p['context_length']})")
                else:
                    self._status(f"Unknown preset '{preset}'. Use /model add to see available presets.")
                return

            if sub == "scan":
                scan_url = parts[2].strip().rstrip("/") if len(parts) > 2 else "http://localhost:11434"
                self._status(f"Scanning {scan_url} for models …")
                self._scan_models(scan_url)
                return

            if sub == "key":
                if len(parts) < 3:
                    self._status("Usage: /model key <id> <api_key>")
                    return
                toks = parts[2].split(maxsplit=1)
                if len(toks) < 2:
                    self._status("Usage: /model key <id> <api_key>")
                    return
                if self.db.set_model_key(toks[0], toks[1]):
                    self._status(f"API key set for '{toks[0]}'")
                    if toks[0] == self.model_config.get("id"):
                        self.model_config = self.db.get_model(toks[0])
                        self.agent = Agent(self.db, self.model_config)
                else:
                    self._status(f"Model '{toks[0]}' not found.")
                return

            if sub == "url":
                if len(parts) < 3:
                    self._status("Usage: /model url <id> <new_url>")
                    return
                toks = parts[2].split(maxsplit=1)
                if len(toks) < 2:
                    self._status("Usage: /model url <id> <new_url>")
                    return
                new_url = toks[1].strip().rstrip("/")
                if self.db.set_model_url(toks[0], new_url):
                    self._status(f"URL for '{toks[0]}' updated to {new_url}")
                    if toks[0] == self.model_config.get("id"):
                        self.model_config = self.db.get_model(toks[0])
                        self.agent = Agent(self.db, self.model_config)
                else:
                    self._status(f"Model '{toks[0]}' not found.")
                return

            if sub == "remove":
                if len(parts) < 3:
                    self._status("Usage: /model remove <id>")
                    return
                mid = parts[2].strip()
                if mid == self.model_config.get("id"):
                    self._status("Cannot remove the active model. Switch first with /model <id>.")
                    return
                if self.db.delete_model(mid):
                    self._status(f"Removed model '{mid}'")
                else:
                    self._status(f"Model '{mid}' not found.")
                return

            m = self.db.get_model(sub)
            if m:
                self.db.set_default_model(sub)
                self.model_config = m
                self.agent = Agent(self.db, m)
                self._update_model_bar()
                self._status(f"Switched to {m['name']} (ctx={m.get('context_length', 8192)})")
            else:
                self._status(f"Model '{sub}' not found. Use /models to list.")

        elif cmd == "/agents":
            scan_lan = len(parts) > 1 and parts[1].lower() == "lan"
            scope = "LAN + localhost" if scan_lan else "localhost"
            self._status(f"Scanning {scope} ports 8000–8099 for ACP agents …")
            self._scan_agents(scan_lan)
            return

        elif cmd == "/session":
            if len(parts) < 2:
                self._status("Usage: /session <id>  (use /sessions to list)")
                return
            sid = parts[1]
            s = self.db.get_session(sid)
            if s:
                self.agent.load_session(sid)
                self.query_one("#chat-scroll", VerticalScroll).remove_children()
                self._update_model_bar()
                msgs = self.db.get_messages(sid)
                for m in msgs:
                    if m["role"] == "user":
                        self._add_user(m["content"] or "")
                    elif m["role"] == "assistant" and m["content"]:
                        self._start_assistant()
                        self._acc_text = m["content"]
                        self._end_assistant()
                    elif m["role"] == "tool" and m["content"]:
                        self._show_tool_result(m["content"])
                self._status(f"Resumed session {sid}: {s['title']}")
            else:
                self._status(f"Session '{sid}' not found. Use /sessions to list.")

        elif cmd == "/sessions":
            sessions = self.db.list_sessions()
            lines = ["Sessions:"]
            for s in sessions[:20]:
                cur = " ←" if s["id"] == self.agent.session_id else ""
                lines.append(f"  {s['id']}: {s['title']}{cur}")
            self._status("\n".join(lines))

        elif cmd == "/new":
            self.agent.new_session()
            self.query_one("#chat-scroll", VerticalScroll).remove_children()
            self._update_model_bar()
            self._status("New session started.")

        elif cmd == "/clear":
            self.query_one("#chat-scroll", VerticalScroll).remove_children()
            self._status("Display cleared. Session history preserved in database.")

        elif cmd == "/settings":
            est = _estimate_tokens(self.agent.messages)
            ctx = self.agent.client.context_length
            self._status(
                f"Database : {self.db.path}\n"
                f"Model    : {self.model_config.get('name', '?')} ({self.model_config.get('model_id', '?')})\n"
                f"Endpoint : {self.model_config.get('base_url', '?')}\n"
                f"Context  : ~{est}/{ctx} tokens ({est*100//ctx}% used)\n"
                f"CWD      : {os.getcwd()}\n"
                f"Session  : {self.agent.session_id}"
            )

        elif cmd in ("/exit", "/quit"):
            self.exit()

        else:
            self._status(f"Unknown command: {cmd}. Try /help")

    # ── Agent worker ───────────────────────────────────────────────────────

    @work(thread=False)
    async def _run_agent(self, message: str):
        self.is_busy = True
        self._stop_flag = False
        self._update_model_bar()
        try:
            async for event in self.agent.run(message):
                if self._stop_flag:
                    if self._current_widget:
                        self._stream_token("\n\n*[Stopped by user]*")
                        self._end_assistant()
                    break

                if isinstance(event, TokenEvent):
                    if not self._current_widget:
                        self._start_assistant()
                    self._stream_token(event.token)

                elif isinstance(event, ToolCallEvent):
                    if self._current_widget:
                        self._end_assistant()
                    self._show_tool_call(event.name, event.args)

                elif isinstance(event, ToolResultEvent):
                    self._show_tool_result(event.result)

                elif isinstance(event, DoneEvent):
                    if self._current_widget:
                        self._end_assistant()

                elif isinstance(event, ErrorEvent):
                    if not self._current_widget:
                        self._start_assistant()
                    self._stream_token(f"\n\n{event.error}")
                    self._end_assistant()
        except Exception as exc:
            if not self._current_widget:
                self._start_assistant()
            self._stream_token(f"\n\nUnexpected error: {exc}")
            self._end_assistant()
        finally:
            self.is_busy = False
            self._stop_flag = False
            self._update_model_bar()
            self.query_one("#prompt-input", Input).focus()

    @work(thread=False)
    async def _scan_agents(self, lan: bool = False):
        agents = await discover_agents(lan=lan)
        if agents:
            lines = [f"Found {len(agents)} ACP agent(s):"]
            for a in agents:
                name = a.get("name", "unknown")
                desc = a.get("description", "")[:60]
                url = a.get("_url", "?")
                lines.append(f"  {name} @ {url}")
                if desc:
                    lines.append(f"    {desc}")
                skills = a.get("skills", [])
                for sk in skills:
                    lines.append(f"    skill: {sk.get('name', '?')}")
            self._status("\n".join(lines))
        else:
            scope = "LAN or localhost" if lan else "localhost"
            self._status(f"No ACP agents found on {scope}:8000–8099.")

    @work(thread=False)
    async def _scan_models(self, base_url: str):
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
                r = await client.get(f"{base_url}/api/tags")
                if r.status_code != 200:
                    self._status(f"No models endpoint at {base_url} (HTTP {r.status_code})")
                    return
                data = r.json()
                running: dict[str, dict] = {}
                try:
                    ps = await client.get(f"{base_url}/api/ps")
                    if ps.status_code == 200:
                        for rm in ps.json().get("models", []):
                            running[rm.get("name", "")] = rm
                except Exception:
                    pass
        except Exception as exc:
            self._status(f"Cannot reach {base_url}: {exc}")
            return

        models = data.get("models", [])
        if not models:
            self._status(f"No models found at {base_url}")
            return

        # Map model_id column (full Ollama tag, e.g. "llama3.1:latest") -> DB row id
        existing = {m["model_id"]: m["id"] for m in self.db.list_models()}
        added = 0
        entries: list[dict] = []
        for m in models:
            name = m.get("name", "unknown")
            params = m.get("details", {}).get("parameter_size", "?")
            quant = m.get("details", {}).get("quantization_level", "?")
            size_gb = m.get("size", 0) / 1e9

            is_running = name in running
            run_info = running.get(name, {})
            ctx = run_info.get("context_length", 8192)

            # Exact tag match only. Do not match on short name alone — multiple
            # tags (llama3.1:latest vs llama3.1:8b) would share one db_id and
            # crash Textual's OptionList with duplicate IDs.
            if name in existing:
                db_id = existing[name]
            else:
                # One DB id per full tag — never reuse ollama-{short} or
                # Textual OptionList raises "duplicated IDs".
                safe = re.sub(r"[^\w.\-]+", "-", name.replace(":", "-"))
                db_id = f"ollama-{safe}"[:120]
                self.db.add_model(
                    db_id, f"{name} (Ollama)", "ollama",
                    base_url, "", name, context_length=ctx,
                )
                existing[name] = db_id
                added += 1

            entries.append({
                "db_id": db_id, "name": name, "params": params,
                "quant": quant, "size": f"{quant} {size_gb:.1f}GB",
                "active": is_running,
            })

        # Defensive: skip duplicate db_id rows if DB already had odd data
        seen_ids: set[str] = set()
        unique_entries: list[dict] = []
        for ent in entries:
            rid = ent["db_id"]
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            unique_entries.append(ent)
        entries = unique_entries

        if added:
            self._status(f"Added {added} new model(s).")

        self.app.push_screen(
            ModelPickerScreen(entries),
            callback=self._on_model_picked,
        )

    def _on_model_picked(self, db_id: str) -> None:
        if not db_id:
            self._status("Model selection cancelled.")
            return
        m = self.db.get_model(db_id)
        if m:
            self.db.set_default_model(db_id)
            self.model_config = m
            self.agent = Agent(self.db, m)
            self._update_model_bar()
            self._status(f"Switched to {m['name']} (ctx={m.get('context_length', 8192)})")
        else:
            self._status(f"Model '{db_id}' not found.")

    # ── Key actions ────────────────────────────────────────────────────────

    def action_new_session(self):
        self._handle_slash("/new")

    def action_clear_chat(self):
        self._handle_slash("/clear")

    def action_stop_agent(self):
        if self.is_busy:
            self._stop_flag = True
            self._status("Stopping agent…")
        else:
            self._status("Nothing running.")

    def action_focus_input(self):
        self.query_one("#prompt-input", Input).focus()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# ACP Server
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class ACPServer:
    """Minimal Agent Communication Protocol HTTP server (JSON-RPC 2.0)."""

    def __init__(self, db: Database, host: str = "0.0.0.0", port: int = 8080):
        self.db = db
        self.host = host
        self.port = port
        self.tasks: dict[str, dict] = {}

    def _public_host(self) -> str:
        if self.host not in ("0.0.0.0", "::"):
            return self.host
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except Exception:
            return "127.0.0.1"

    def _agent_card(self) -> dict:
        return {
            "name": "pyAgent",
            "description": (
                "A Python CLI coding agent with file editing, "
                "code search, and shell execution."
            ),
            "url": f"http://{self._public_host()}:{self.port}",
            "version": "1.0.0",
            "capabilities": {"streaming": False, "pushNotifications": False},
            "skills": [
                {
                    "id": "coding-assistant",
                    "name": "Coding Assistant",
                    "description": "Read, write, edit files; search code; run shell commands.",
                },
            ],
        }

    # ── HTTP plumbing (asyncio streams) ────────────────────────────────────

    MAX_HEADERS = 64
    MAX_BODY = 1_048_576  # 1 MB

    async def _handle_conn(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ):
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not req_line:
                return
            parts = req_line.decode(errors="replace").strip().split(" ", 2)
            if len(parts) < 2:
                return
            method, path = parts[0], parts[1]

            headers: dict[str, str] = {}
            for _ in range(self.MAX_HEADERS):
                hl = await asyncio.wait_for(reader.readline(), timeout=5.0)
                h = hl.decode(errors="replace").strip()
                if not h:
                    break
                if ": " in h:
                    k, v = h.split(": ", 1)
                    headers[k.lower()] = v

            body = b""
            cl = int(headers.get("content-length", 0))
            if cl > self.MAX_BODY:
                self._respond(writer, 413, '{"error":"request too large"}')
                return
            if cl > 0:
                body = await asyncio.wait_for(reader.readexactly(cl), timeout=30.0)

            log.info("ACP_REQ    %s %s  body=%d bytes", method, path, len(body))
            if method == "GET" and path == "/.well-known/agent.json":
                self._respond(writer, 200, json.dumps(self._agent_card(), indent=2))
            elif method == "POST" and path == "/":
                await self._handle_rpc(body, writer)
            else:
                self._respond(writer, 404, '{"error":"not found"}')
        except Exception as exc:
            self._respond(writer, 500, json.dumps({"error": str(exc)}))
        finally:
            await writer.drain()
            writer.close()

    def _respond(self, writer: asyncio.StreamWriter, status: int, body: str):
        reason = {200: "OK", 400: "Bad Request", 404: "Not Found", 500: "Error"}.get(
            status, "Unknown",
        )
        raw = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body.encode())}\r\n"
            f"Access-Control-Allow-Origin: *\r\n"
            f"\r\n{body}"
        )
        writer.write(raw.encode())

    # ── JSON-RPC dispatch ──────────────────────────────────────────────────

    async def _handle_rpc(self, body: bytes, writer: asyncio.StreamWriter):
        try:
            req = json.loads(body)
        except json.JSONDecodeError:
            self._respond(writer, 400, json.dumps({
                "jsonrpc": "2.0",
                "error": {"code": -32700, "message": "Parse error"},
            }))
            return

        method = req.get("method", "")
        params = req.get("params", {})
        rid = req.get("id")

        if method == "tasks/send":
            result = await self._task_send(params)
        elif method == "tasks/get":
            result = self._task_get(params)
        elif method == "tasks/cancel":
            result = self._task_cancel(params)
        else:
            result = {"error": {"code": -32601, "message": f"Unknown method: {method}"}}

        resp: dict[str, Any] = {"jsonrpc": "2.0", "id": rid}
        if "error" in result:
            resp["error"] = result["error"]
        else:
            resp["result"] = result
        self._respond(writer, 200, json.dumps(resp))

    async def _task_send(self, params: dict) -> dict:
        task_id = uuid.uuid4().hex[:8]
        text_parts: list[str] = []
        for part in params.get("message", {}).get("parts", []):
            if part.get("type") == "text":
                text_parts.append(part.get("text", ""))
        message_text = "\n".join(text_parts)
        if not message_text:
            return {"error": {"code": -32602, "message": "No text in message"}}

        self.tasks[task_id] = {"id": task_id, "status": {"state": "working"}}

        cfg = self.db.get_default_model()
        agent = Agent(self.db, cfg)
        content = ""
        try:
            async for ev in agent.run(message_text):
                if isinstance(ev, TokenEvent):
                    content += ev.token
                elif isinstance(ev, DoneEvent):
                    content = ev.content
        except Exception as exc:
            self.tasks[task_id] = {
                "id": task_id,
                "status": {"state": "failed", "message": str(exc)},
            }
            return self.tasks[task_id]

        self.tasks[task_id] = {
            "id": task_id,
            "status": {"state": "completed"},
            "artifacts": [{"parts": [{"type": "text", "text": content}]}],
        }
        return self.tasks[task_id]

    def _task_get(self, params: dict) -> dict:
        tid = params.get("id", "")
        if tid in self.tasks:
            return self.tasks[tid]
        return {"error": {"code": -32602, "message": f"Task not found: {tid}"}}

    def _task_cancel(self, params: dict) -> dict:
        tid = params.get("id", "")
        if tid in self.tasks:
            self.tasks[tid]["status"]["state"] = "canceled"
            return self.tasks[tid]
        return {"error": {"code": -32602, "message": f"Task not found: {tid}"}}

    # ── Lifecycle ──────────────────────────────────────────────────────────

    async def start(self):
        server = await asyncio.start_server(
            self._handle_conn, self.host, self.port,
        )
        print(f"pyAgent ACP server on http://{self.host}:{self.port}")
        print(f"Agent card: http://{self.host}:{self.port}/.well-known/agent.json")
        async with server:
            await server.serve_forever()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# CLI Entry Point
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="pyAgent — Python CLI Coding Agent",
    )
    parser.add_argument(
        "--serve", action="store_true", help="Start the ACP HTTP server",
    )
    parser.add_argument("--port", type=int, default=8080, help="ACP server port")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="ACP server host")
    parser.add_argument("--run", type=str, help="Run a single prompt non-interactively")
    parser.add_argument(
        "--init", type=str,
        help="Inject a startup prompt that runs automatically (e.g. --init 'read context.md')",
    )
    parser.add_argument("--db", type=str, help="Override database path")
    args = parser.parse_args()

    db_path = Path(args.db) if args.db else DB_PATH
    db = Database(db_path)

    mode = "serve" if args.serve else "run" if args.run else "tui"
    log.info("STARTUP    mode=%s  cwd=%s  db=%s  log=%s", mode, os.getcwd(), db_path, LOG_PATH)

    if args.serve:
        acp = ACPServer(db, host=args.host, port=args.port)
        asyncio.run(acp.start())

    elif args.run:
        async def _run_once():
            cfg = db.get_default_model()
            if not cfg:
                print("No model configured. Run `python pi_agent.py` to set one up.",
                      file=sys.stderr)
                sys.exit(1)
            agent = Agent(db, cfg)
            async for event in agent.run(args.run):
                if isinstance(event, TokenEvent):
                    print(event.token, end="", flush=True)
                elif isinstance(event, ToolCallEvent):
                    args_s = ", ".join(f"{k}={repr(v)[:40]}" for k, v in event.args.items())
                    print(f"\n[{event.name}({args_s})]", flush=True)
                elif isinstance(event, ToolResultEvent):
                    preview = event.result[:300]
                    print(f"  → {preview}", flush=True)
                elif isinstance(event, ErrorEvent):
                    print(f"\n⚠ {event.error}", file=sys.stderr, flush=True)
            print()

        asyncio.run(_run_once())

    else:
        app = PyAgentApp(db, init_prompt=args.init)
        app.run()


if __name__ == "__main__":
    main()
