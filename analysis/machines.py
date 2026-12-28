"""Which laptop made a run. Run times are compared only between runs of one laptop.

The laptop of a log is, in this order:

1. ``environment.machine_label`` of the log, if the runner recorded one (aliases of the mapping apply);
2. the label of the entry of an explicit mapping file whose CPU count and OS family match, unless the
   log names another CPU than the entry;
3. "<CPU count> CPUs, <OS family>", preceded by the CPU name if the log has one.

OS and kernel versions are ignored, so a system update does not split the runs of one laptop. Two
laptops with the same CPU count and OS family are told apart only by a recorded label. A labelled and
an unlabelled run are never assumed to be the same laptop; a mapping can state that they are. The same
holds for v3 logs, which name the CPU (``environment.cpu_model``), and v2 logs, which do not.

Mapping file: {"machines": [{"label": "i5-1135G7", "cpu_count": 8, "os": "Linux",
                             "cpu_model": "i5-1135G7", "aliases": []}, ...]}
``cpu_model`` is optional; it is a part of the CPU name.
"""
from __future__ import annotations

import json
from pathlib import Path


def os_family(platform: str | None) -> str:
    """OS family of a ``platform.platform()`` string: Linux, Windows, macOS or unknown."""
    name = (platform or "").split("-")[0].lower()
    return {"linux": "Linux", "windows": "Windows", "macos": "macOS", "darwin": "macOS"}.get(name, "unknown")


class MachineMap:
    """Explicit mapping from (CPU count, OS family) and recorded labels to one name per laptop."""

    def __init__(self, entries=()):
        entries = list(entries)
        self._by_hardware: dict[tuple, str] = {}
        self._alias: dict[str, str] = {}
        self._cpu = {e["label"]: e.get("cpu_model", "") for e in entries}
        for e in entries:
            key = (e["cpu_count"], e["os"])
            if key in self._by_hardware:
                raise ValueError(f"machine mapping: {self._by_hardware[key]!r} and {e['label']!r} are both {key}")
            self._by_hardware[key] = e["label"]
            for alias in e.get("aliases", []):
                if self._alias.setdefault(alias, e["label"]) != e["label"]:
                    raise ValueError(f"machine mapping: alias {alias!r} is used twice")

    @classmethod
    def read(cls, path: str | Path | None) -> MachineMap:
        """Mapping of a JSON file; an empty mapping for ``None``."""
        return cls() if path is None else cls(json.loads(Path(path).read_text(encoding="utf-8"))["machines"])

    def identify(self, log: dict) -> str:
        """Name of the laptop that made ``log``."""
        env = log.get("environment", {})
        label = env.get("machine_label")
        if label:
            return self._alias.get(label, label)
        key = (env.get("cpu_count"), os_family(env.get("platform")))
        cpu = env.get("cpu_model")
        mapped = self._by_hardware.get(key)
        if mapped and (not cpu or self._cpu[mapped] in cpu):
            return mapped
        return f"{cpu}, {key[0]} CPUs, {key[1]}" if cpu else f"{key[0]} CPUs, {key[1]}"
