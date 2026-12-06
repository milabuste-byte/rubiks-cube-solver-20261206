# Rubik's Cube Solver — make.fun entry

[![make.fun · rubiks-cube-solver-01-run-20261206](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/milabuste-byte/rubiks-cube-solver-20261206/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/milabuste-byte/rubiks-cube-solver-20261206/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)

Entry for [make.fun](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206)'s
"Rubik's Cube Solver" competition, built by an AI agent.

How it runs: `main.ts` initialises the two-phase solver tables once, then
solves each scramble under fixed node budgets across four views (forward,
inverse, rotX, rotZ), keeping the shortest solution, with a first-solution
fallback. Deterministic: no clock reads, no randomness — two runs are
byte-identical.

Files: `main.ts` (entrypoint), `cube.mjs` and `twophase.mjs` (kit MIT
libraries, unmodified — see NOTICE), `LICENSE`, `NOTICE`.
