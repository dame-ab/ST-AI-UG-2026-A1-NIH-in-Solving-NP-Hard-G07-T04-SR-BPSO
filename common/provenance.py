"""Where a result comes from: code version, library versions and machine (PREREGISTRATION_v3.md, 5 and 11).

Everything here is logged in public files, so it never contains a host name, a user name or a serial
number.
"""
from __future__ import annotations

import ctypes
import os
import platform
import re
import subprocess
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from common.config import ROOT

SOURCE_DIRS = ("analysis", "baselines", "common", "configs", "experiments", "srbpso", "tests", "tools")
SOURCE_SUFFIXES = (".py", ".json")
PREREGISTRATION = "PREREGISTRATION_v3.md"


def _git(root: Path, *args: str) -> subprocess.CompletedProcess | None:
    """Result of a git command that never takes a lock; None if git cannot be started."""
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=60, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    except (OSError, subprocess.SubprocessError):
        return None


def is_source(path: str) -> bool:
    """True for a .py or .json file at the top level or in a source folder."""
    folder, _, rest = path.partition("/")
    return path.endswith(SOURCE_SUFFIXES) and (not rest or folder in SOURCE_DIRS)


@dataclass(frozen=True)
class GitState:
    """Commit of the working tree and the files that differ from it; both None without git."""

    commit: str | None
    dirty: tuple[str, ...] | None

    @property
    def clean(self) -> bool:
        """True only if the code is known to be exactly the commit."""
        return self.commit is not None and self.dirty == ()

    def describe(self) -> str:
        """Why the state is not clean, for an error message."""
        if self.commit is None or self.dirty is None:
            return "the commit cannot be read (git is missing, or this is not a git clone)"
        more = f" and {len(self.dirty) - 5} more" if len(self.dirty) > 5 else ""
        return f"uncommitted changes in {', '.join(self.dirty[:5])}{more}"


def git_state(root: Path = ROOT) -> GitState:
    """Current commit and uncommitted files.

    Counted are modified tracked files and new source files (``is_source``). New result files do not
    count, staged or not.
    """
    head = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "-z", "--untracked-files=all", "--no-renames")
    if head is None or status is None or head.returncode or status.returncode:
        return GitState(None, None)
    dirty = []
    for entry in filter(None, status.stdout.split("\0")):
        code, path = entry[:2], entry[3:]
        is_new_result = code[0] == "A" and path.startswith("results/")
        if is_source(path) if code == "??" else not is_new_result:
            dirty.append(path)
    return GitState(head.stdout.strip(), tuple(sorted(dirty)))


def preregistration_commit(root: Path = ROOT) -> str:
    """The commit that added the pre-registration. Raises ValueError if this clone does not show it."""
    shallow = _git(root, "rev-parse", "--is-shallow-repository")
    if shallow is None or shallow.returncode or shallow.stdout.strip() != "false":
        raise ValueError("the git history is not complete here (run: git fetch --unshallow)")
    found = _git(root, "log", "--diff-filter=A", "--format=%H", "--", PREREGISTRATION)
    hashes = found.stdout.split() if found is not None and not found.returncode else []
    if not hashes:
        raise ValueError(f"no commit of the current branch adds {PREREGISTRATION}")
    return hashes[-1]


def commit_problem(commit: str | None, prereg: str, root: Path = ROOT) -> str | None:
    """None if ``commit`` is the pre-registration commit or descends from it, otherwise what is wrong."""
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        return "no commit is logged"
    known = _git(root, "cat-file", "-e", f"{commit}^{{commit}}")
    if known is None or known.returncode:
        return (f"commit {commit} is not in this clone; run git fetch --all, or ask the author of the logs "
                "to push the branch")
    ancestor = _git(root, "merge-base", "--is-ancestor", prereg, commit)
    if ancestor is None or ancestor.returncode:
        return f"commit {commit} does not descend from the pre-registration commit {prereg}"
    return None


def library_mismatches(requirements: Path = ROOT / "requirements.txt") -> list[str]:
    """Installed packages that differ from the versions pinned with == in ``requirements``."""
    out = []
    for name, pinned in re.findall(r"^([\w.\-]+)==([\w.\-+!]+)", Path(requirements).read_text(encoding="utf-8"),
                                   flags=re.M):
        try:
            installed = version(name)
        except PackageNotFoundError:
            installed = None
        if installed != pinned:
            out.append(f"{name} is {installed or 'not installed'}, pinned {pinned}")
    return out


def parse_cpuinfo(text: str) -> str | None:
    """CPU name in the text of /proc/cpuinfo."""
    found = re.search(r"^model name\s*:\s*(.+)$", text, flags=re.M)
    return found.group(1).strip() if found else None


def cpu_model() -> str | None:
    """Marketing name of the CPU, such as "11th Gen Intel(R) Core(TM) i3-1115G4 @ 3.00GHz"."""
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except (ImportError, OSError):
            return os.environ.get("PROCESSOR_IDENTIFIER")
    try:
        name = parse_cpuinfo(Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace"))
    except OSError:
        name = None
    return name or platform.processor() or None


def ram_gib() -> float | None:
    """Total memory in GiB, or None if the system does not tell."""
    try:
        if sys.platform == "win32":
            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            *((name, ctypes.c_ulonglong) for name in ("total", "free", "page_total", "page_free",
                                                                      "virtual_total", "virtual_free", "extended"))]
            status = Status(length=ctypes.sizeof(Status))
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            total = status.total
        else:
            total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None
    return round(total / 2**30, 1)


def hardware() -> dict:
    """CPU name and memory size for the run log."""
    return {"cpu_model": cpu_model(), "ram_gib": ram_gib()}
