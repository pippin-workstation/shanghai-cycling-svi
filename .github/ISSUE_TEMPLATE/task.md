---
name: Task
about: A task for the workstation executor (written by the planner)
title: "Task: "
labels: task
---

**Read `AGENTS.md` first.** Branch: `task/<n>-<slug>`. Expected commit at step 1: `<hash>`.

## Goal
<one or two sentences: what this run produces and why>

## Rules for this task
- The rules in `AGENTS.md` §4 apply.
- <task-specific exceptions, e.g. "may pip install X", or "none">

## Steps (PowerShell, one at a time)

**Step 1. Branch**
```powershell
cd D:/xzp/shanghai_cycling_svi
git status
git fetch origin
git checkout task/<n>-<slug>
git pull
git log -1 --oneline
```
Expected: the line starts with `<hash>`. If `git status` showed changes you did not make, report them.

**Step 2. <name>**
```powershell
<command>
```
Expected: <exact output to look for>. If not: <stop and report | what else>.

<!-- more steps; the last script step prints RESULT: OK -->

**Step N. Report**
Write `reports/tasks/<n>-<slug>.md` from `reports/tasks/_TEMPLATE.md`, with these sections: <list>.
Commit only that file (plus: <files, or none>) to `task/<n>-<slug>` and push.

## Done when
- <checks>
- the report is pushed.

## Tested on the Mac
<what the planner ran before posting: tests, synthetic data, samples>
