# Commit ids recorded in the run logs

Each run log stores the commit it was produced with (`environment.git_commit`). On 2026-12-07 the
repository history was rewritten to edit commit *messages* only; every file tree is identical
(verified), so the old ids below map one-to-one to the current commits with the same code.

| Old id in logs | Current commit | Content |
|---|---|---|
| 9622244 | de1793e | Step 1: data loaders, CV, Lasso, runner, stats and plots |
| 242d8dc | 2bdfd0f | Step 2: SR-BPSO engine, ablations V1-V5, baselines B3-B5 |
| af4e711 | 9a3cbf1 | Runner: priority scheduling (no change to any result) |
| 917448b | 42cefd4 | Team instructions (no code change) |
| 1dbf21f | 083d433 | Team assignment table (no code change) |
| 2ed1fbc | bf35969 | colon and GLIOMA logs (no code change) |

The algorithm and evaluation code is identical from 242d8dc / 2bdfd0f onwards; later commits change
only scheduling order, documentation and logs. Every run is fixed by its seed (outer/inner splits:
seed q; optimiser: seed 100 q + f), so results do not depend on which of these commits ran them.
