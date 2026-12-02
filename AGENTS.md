# AGENTS.md — how the two machines work together

Read this file before every task. If an issue and this file disagree, the
issue wins for that task only.

## 1. Who does what

| Role | Where | Does | Does not |
|---|---|---|---|
| **Planner**: Claude Code | Mac | designs tasks, writes code and tests, writes the task issue, reviews reports, merges to `main` | run heavy jobs on the full data |
| **Executor**: WorkBuddy | Windows workstation | runs the commands in a task issue, writes the report, pushes it | edit code, design methods, decide what a result means |
| **Owner**: zhengpei-xu | both | approves, moves large files between machines, answers questions | — |

The repository is the only channel between the planner and the executor.
Anything not in an issue, a commit or a report file does not exist for the
other side.

## 2. The machines

| | Mac (planner) | Workstation (executor) |
|---|---|---|
| Working copy | `~/github/shanghai-cycling-svi` | `D:/xzp/shanghai_cycling_svi` |
| Python env | conda `svipipe` (no torch) | `D:/xzp/conda_envs/svipipe_final` (torch 2.6 cu124, ultralytics) |
| Hardware | Apple M5, 16 GB | RTX 3070 8 GB, i9-13900, 64 GB |
| Panoramas | 5 samples only | `D:/baidu_svi/baidu_pano_innerring_3km/` (143,421) |
| Run outputs (`work_dir`) | scratch only | `D:/xzp/shanghai_cycling_svi/work/` |
| Read-only data | — | `D:/baidu_svi/`, `D:/yhx/` (another person's project) |

Use one working copy per machine. Do not create extra clones or git worktrees
unless the issue asks for one. Do not use the broken env `D:/xzp/conda_envs/svipipe`.

`shanghai_cycling_infra/configs/*.yaml` hold the **workstation** paths. The
Mac overrides them with `--set paths.xxx=...`. Never edit a committed config
for machine-local paths. Machine-only files go in `local/`, which git
ignores.

## 3. The task cycle

```
Planner                                   Executor
───────                                   ────────
1. code + tests on branch task/<n>-<slug>
2. push the branch
3. open issue #<n> from the "Task" template
                                          4. git fetch; git checkout task/<n>-<slug>; git pull
                                          5. run the steps exactly as written
                                          6. write reports/tasks/<n>-<slug>.md (template)
                                          7. commit ONLY the report (+ files the issue lists), push
                                          8. if `gh` works: comment "Report: <path> @ <commit>" on #<n>
9. read the report (owner says "done", or
   the planner checks the branch)
10. follow-up as a comment on #<n> ("Round 2"),
    or review, merge to main, close #<n>
```

- One task = one issue = one branch `task/<issue number>-<short-slug>`. The
  planner creates the branch before opening the issue. A follow-up round
  stays on the same issue and branch.
- The executor never pushes to `main`. Only the planner merges, after review.
- A report always says which commit it ran: the first step of every task
  prints `git log -1 --oneline`.

## 4. Rules for the executor

1. Do the steps in order. Use the commands exactly as written.
2. **Stop on the first failure.** Report the failing command and the last 30
   lines of its output. Do not try to fix it.
3. Do not edit `.py`, `.yaml`, `.ps1` or any other code or config file. Do
   not `pip install`, `conda install` or change any environment, unless the
   issue says so.
4. Do not move, rename or delete data. `D:/baidu_svi/` and `D:/yhx/` are
   read-only.
5. If `git status` shows changes you did not make, do not stash, reset or
   discard them. Report them and continue only if the issue allows it.
6. Commit only the report file and files the issue names. Never commit
   images, zips, weights, parquet files or anything from `work/`.
7. If a step is unclear, do not guess. Write the question in the report, set
   `Status: BLOCKED`, push, and stop.
8. Copy numbers and output exactly. Do not round, summarise or interpret
   them unless the step asks.

## 5. Reports

Path: `reports/tasks/<issue number>-<slug>.md`, from `reports/tasks/_TEMPLATE.md`.
A second round overwrites the same file (git keeps the history).

The first line is always one of:
- `Status: DONE`: every step ran and every check passed;
- `Status: FAILED at step <k>`: a command failed or a check did not pass;
- `Status: BLOCKED at step <k>`: a question for the planner.

Scripts written for a task print `RESULT: OK` or `RESULT: CHECK FAILED` on
their last line. The executor copies that line into the report.

## 6. What goes in git

| In git | Never in git |
|---|---|
| code, tests, configs, docs | panoramas or any image of street views (except small report figures) |
| reports: Markdown, CSV under 1 MB, small PNG figures | `work/`, zips, parquet (except the OSM reference file), model weights |
| | API keys, tokens, passwords, `.env` |
| | trip data (Hellobike, Mobike) or anything derived row by row from it |
| | unpublished third-party material beyond what is already in `epb_original/` |

**This repository is public.** Write every issue, commit and report as if
anyone can read it.

Large files travel through the owner:
- the executor writes them to `D:/xzp/shanghai_cycling_svi/work/exports/<issue>-<slug>.zip`;
- the report gives the path and the size in MB;
- on the Mac they go to `~/github/shanghai-cycling-svi/local/imports/`.

## 7. Writing a task (for the planner)

The executor runs a smaller model, so a task must not depend on its judgement:

- Put all logic in a script committed on the task branch. The issue only says
  which commands to run. The script checks its own result and prints
  `RESULT: OK`.
- Every step gives the exact PowerShell command, the expected output, and
  what to do if the output differs.
- Test the script on the Mac first (synthetic or sample data). Say in the
  issue what was tested.
- Give the expected commit hash in step 1.
- Keep a task to about 6 steps and under 2 hours of run time. Split larger work.
- English only in issues and reports. Chinese is fine inside data and prompts.

## 8. Current state

Open tasks are the open issues. Pipeline progress is in `README.md`
("Current progress"). The planner updates both after each merge.
