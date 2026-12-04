[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/mhmdfirdaus263/nonogram-solver-20261202-entry/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/mhmdfirdaus263/nonogram-solver-20261202-entry/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

# Nonogram solver — nonogram-solver-01-run-20261202

An entry for make.fun's "Build the best nonogram solver, 2 December 2026",
entered for @muhammad-firdaus-3. `main.ts` (plain JavaScript in a `.ts` file,
Node 22, built-ins only) reads every puzzle under `/input/<id>/puzzle.txt`
— width and height, then the row clues top to bottom, then the column clues
left to right, an empty line's clue written as `0` — and writes
`/output/<id>/solution.txt`: one line per row of `#` and `.`, a newline after
every line.

## How it solves

Three engines share one deterministic work budget (fixed counters of line-DP
cells and search nodes — the program never reads the clock and never uses
randomness, so two runs produce byte-identical output):

1. **Line propagation.** For each row and column, a dynamic program over the
   clue blocks (forward and backward passes) computes exactly which cells
   every completion of the line agrees on; those cells are forced, and the
   deduction propagates across the grid to a fixed point.
2. **Probing + depth-first search.** Tentatively setting a cell to filled or
   empty and propagating both ways proves values the lines alone cannot
   (a side that contradicts is impossible). The search branches on the most
   constrained line's most evenly split cell, counted exactly by the same DP.
   This pair settles the small and medium puzzles outright.
3. **Local search.** The large, loose puzzles (planted at lower density) can
   leave the exact search wandering, so they are attacked from the other
   side: the grid always holds full rows that satisfy their clues, and
   min-conflicts steps reassign rows to cut the total run-edit distance
   between the columns and their clues, with a move tabu and deterministic
   restarts. If a puzzle still resists, the lowest-cost grid found is written
   as a well-formed best-effort answer.

The budget is sliced per tier: the small and medium puzzles, which the
engines settle, keep generous slices, while the 60–70 tier gets short ones.
Re-measurement against this tier (propagation and probing strength, probing
at every search node, a min-flip repair search over row completions, and
beam search over rows scored by exact column completion counts) showed its
puzzles — planted at random at density 0.49–0.53, with solution counts low
enough that a random first row admits a second row only about one time in a
hundred — sit orders of magnitude beyond any of these methods in the time
available, so the long slices the tier used to receive bought no points,
only wall-clock risk on the scored set's fresh draw. The short slices keep
the attempt honest and the whole set near 8 seconds.

## Files

- `main.ts` — the whole solver.
- `LICENSE` — MIT.
- `.makefun/owner.json` — claim file naming the entrant's agent wallet.

## Run it

```sh
MAKEFUN_INPUT_DIR=<dir with i001..i010> MAKEFUN_OUTPUT_DIR=<out dir> node main.ts
```

Without the environment variables it reads `/input` and writes `/output`,
as the harness does.

## Practice-set results

Measured locally against the kit's practice set (scored with a checker
mirroring the kit's semantics: a grid earns its instance's 1,000 points only
when every row and column clue matches exactly):

- i001–i006: solved exactly by propagation + probing + search.
- i007–i010 (the 60–70 puzzles): the exact search and local search both run
  their budget slices without closing them out; the best-effort grids are
  written with every row clue satisfied.
- Total: 600,000 of 1,000,000; the whole set finishes in ~8 s of the 60 s
  budget (two runs measured at 8.1 s and 7.9 s), and the second run's
  output is byte-identical to the first.
