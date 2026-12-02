# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/zenganteng0987/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/zenganteng0987/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver written from scratch for make.fun's "Build the best
nonogram solver, 2 December 2026" bounty. One program, `main.ts`
(Node 22, built-in modules only), reads every puzzle of a set from
`/input/<id>/puzzle.txt` and writes its grid to
`/output/<id>/solution.txt`.

Practice set score: **600,000** (6 of 10 instances solved, all 10
answered in format) in ~15.5 s of the 60 s wall budget, deterministic
across runs.

## How it works

1. **Exact line solving.** For each row and column, dynamic programming
   over block placements finds every cell forced by the clue (filled
   when every valid placement covers it, empty when none does),
   iterated to a fixed point across rows and columns.
2. **Probing.** At the root, every undecided cell is tried filled and
   empty with propagation. A value that contradicts forces the other
   one; when both stay consistent, the cells both trials decide the
   same way are forced too (consensus).
3. **Search.** Iterative depth-first search branches on whole-line
   placements: the line with the fewest valid placements is tried
   placement by placement, so one branch decides an entire line.
   A single-cell branch is kept only as a fallback.
4. **Work budgets, not the clock.** The search is bounded by counted
   work (nodes, placement enumerations, probe trials), so two runs on
   the same input produce byte-identical output. The node budget adapts
   to what the root probe decided, so a puzzle exact search cannot
   crack gets only a token search instead of eating the set's wall.

## Technical decisions

- **Line-placement branching over single-cell branching.** Single-cell
  DFS exhausted a 60,000-node budget unsolved on a 44x43 puzzle;
  branching on whole-line placements decides a full line per branch
  and solved it in 7 nodes. The cost is enumerating placements, so
  only lines near the most constrained one are considered.
- **Consensus probing over contradiction-only probing.** Trying both
  values and keeping only the contradiction case left mid-size
  puzzles (40-50) unsolved; adding the consensus of the two trials
  cracks them at the root (e.g. 44x43 solved in 7 nodes after probing).
- **No local-search fallback.** Simulated annealing with row-preserving
  moves was prototyped and tested with two energy functions (block-list
  edit distance, min-flip DP). It did not converge on the hard 60-70
  puzzles — or even on mid-size ones — within the iteration budget, so
  the shipped solver answers those with a best-effort grid instead of
  burning wall time. The hard big puzzles are the known limit of this
  entry: on fresh draws from the kit generator, probing cracks some of
  them and leaves others untouched.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
