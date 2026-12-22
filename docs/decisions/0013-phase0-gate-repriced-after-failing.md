# 13. The Phase 0 gate was repriced after it failed

Written 22 December 2026, about events of the same day, at the request of the Phase 0 second
reader's objection 3, which stands.

What happened. Commit 5db2091 recorded the Phase 0 timings and a failing gate: under the counts then
in configs/budget.toml, the smallest shape needed 298 hours against 286 available (17 days, 3 to 20
January, at 0.7). Work stopped, as the rules require. Later that day commit 624f643 changed both
sides at once. The counts were rebuilt from decisions 5 to 7 (combined planting, truth sized by
simulated power, base rates after SFT), and the available time went from 17 days to 24 (27 December
to 20 January), with one sentence of reasoning in budget.toml and no decision record. The gate then
passed: w256-l6 at 261 of 403 hours.

What a reader should know. The gate code was not loosened; the pass rule is the same. The counts
were marked provisional before the failure and their replacements have written reasons. But the
window grew by 41% after a failure, with less justification than the counts got, and the new window
alone would have let the smallest shape pass under the old counts (298 of 403). That is the kind of
change a skeptical reader should be told about, so it is recorded here rather than left in a diff.

What has changed since. The window has no date tied to a paper any more (decision 12: if the budget
binds, the window is extended rather than the runs shortened). Utilisation is now 0.6, with reruns
counted inside it, since 0.7 had been used both for "overnight and weekends" and for "room for
reruns" (objection 7). The hours are relied on only after a sustained throughput test (objection 6),
and missing cost lines are added once Phase 1 measures them (objection 5).
