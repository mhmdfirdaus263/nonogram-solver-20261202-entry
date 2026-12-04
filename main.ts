// Nonogram solver for make.fun's nonogram-solver-01-run-20261202.
//
// Reads each puzzle under /input/<id>/puzzle.txt ("<width> <height>", then the
// row clues top to bottom, then the column clues left to right, an empty line's
// clue written as "0") and writes /output/<id>/solution.txt: one line per row
// of '#' (filled) and '.' (empty) cells, a newline after every line.
//
// Method: exact line deduction by dynamic programming over the clue blocks
// (forward and backward passes give, for every cell, whether any completion
// of the line consistent with the current grid fills it, and whether any
// leaves it empty), propagated across rows and columns to a fixed point. On
// top of that, probing: tentatively set an unknown cell to filled and to
// empty, propagate both ways, and harvest what the trials prove — a value
// that contradicts is impossible. Whatever probing cannot settle is settled
// by depth-first search over the most constrained line's most evenly split
// cell, probing again at every node. The large, loose puzzles, where single
// guesses barely constrain the grid, are also attacked by deterministic
// local search over whole-row completions (see the local search section);
// each engine runs inside its own slice of the budget.
//
// The solver never reads the clock and never uses randomness. All work is
// metered by fixed counters (line-DP cells and search nodes) under one global
// budget for the whole set, so two runs produce byte-identical output and the
// set finishes well inside its wall budget.
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One deterministic work budget for the whole run, shared by all instances so
// no single puzzle can starve the rest. Units: cells visited by the line DPs
// plus search nodes. Sized from the practice set with a wide margin, and
// sliced per tier in the driver: the puzzles the engines can settle get the
// generous slices, the ones they measurably cannot get short ones, so the
// set's total work — and with it the wall time on any machine — stays far
// inside the limit while every puzzle is still attempted.
// workFloor lets the driver cap one stage of one instance: the propagation
// and probing code treats budget.work <= workFloor as exhaustion, so a stage
// can be given a slice of the budget without touching the rest.
const budget = { work: 2_000_000_000, nodes: 2_000_000 };
let workFloor = 0;

// ---------------------------------------------------------------------------
// Line deduction
// ---------------------------------------------------------------------------
// Shared DP workspace, grown on demand and reused by every call (the passes
// below are never re-entered, so sharing is safe).
const ws = {
  size: 0,
  noFill: new Int32Array(0),
  diff: new Int32Array(0),
  A: new Uint8Array(0),
  B: new Uint8Array(0),
  C: new Uint8Array(0),
  D: new Uint8Array(0),
};
function growWs(cells, lineLen) {
  if (cells > ws.size) {
    ws.size = cells;
    ws.A = new Uint8Array(cells);
    ws.B = new Uint8Array(cells);
    ws.C = new Uint8Array(cells);
    ws.D = new Uint8Array(cells);
  }
  if (lineLen + 2 > ws.noFill.length) {
    ws.noFill = new Int32Array(lineLen + 2);
    ws.diff = new Int32Array(lineLen + 2);
  }
}

// For one line (states: Int8Array of UNKNOWN/FILLED/EMPTY, clue: block lengths)
// decide which cells can be filled and which can be empty in some completion
// of the line that respects the known cells. Returns null when no completion
// exists (contradiction), otherwise { fill, empty } fresh Uint8Arrays of
// per-cell possibilities.
function linePossibilities(states, clue) {
  const n = states.length;
  const m = clue.length;
  budget.work -= (n + 1) * (m + 1) * 4;
  const w = m + 1;
  growWs((n + 1) * w, n);
  const { A, B, C, D, noFill, diff } = ws;
  for (let i = 0; i < n; i++) noFill[i + 1] = noFill[i] + (states[i] === EMPTY ? 1 : 0);
  const spanClear = (a, b) => noFill[b] - noFill[a] === 0; // cells [a, b) may all be filled
  const canEmpty = (i) => states[i] !== FILLED;

  // A[i][j]: the first i cells can hold the first j blocks with cell i-1 empty
  // (or i = 0). B[i][j]: the first i cells can hold the first j blocks with
  // block j ending exactly at cell i-1.
  A.fill(0, 0, (n + 1) * w);
  B.fill(0, 0, (n + 1) * w);
  A[0] = 1;
  for (let i = 1; i <= n; i++) {
    const rowI = i * w;
    const rowP = (i - 1) * w;
    const ce = canEmpty(i - 1);
    for (let j = 0; j <= m; j++) {
      if (ce && (A[rowP + j] || B[rowP + j])) A[rowI + j] = 1;
      if (j > 0) {
        const len = clue[j - 1];
        if (i >= len && spanClear(i - len, i) && A[(i - len) * w + (j - 1)]) B[rowI + j] = 1;
      }
    }
  }
  if (!A[n * w + m] && !B[n * w + m]) return null;

  // C[i][j]: the cells from i on can hold blocks j..m-1, given a block may
  // start at i. D[i][j]: block j can start at cell i.
  C.fill(0, 0, (n + 1) * w);
  D.fill(0, 0, (n + 1) * w);
  C[n * w + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      let ok = canEmpty(i) && C[(i + 1) * w + j] === 1;
      if (j < m) {
        const len = clue[j];
        const end = i + len;
        if (
          end <= n &&
          spanClear(i, end) &&
          (end === n ? j + 1 === m : canEmpty(end) && C[(end + 1) * w + (j + 1)] === 1)
        ) {
          D[i * w + j] = 1;
          ok = true;
        }
      }
      if (ok) C[i * w + j] = 1;
    }
  }
  if (!C[0]) return null;

  const fill = new Uint8Array(n);
  const empty = new Uint8Array(n);
  diff.fill(0, 0, n + 1);
  for (let j = 0; j < m; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= n; s++) {
      if (B[(s + len) * w + (j + 1)] && D[s * w + j]) {
        diff[s]++;
        diff[s + len]--;
      }
    }
  }
  let cover = 0;
  for (let c = 0; c < n; c++) {
    cover += diff[c];
    if (cover > 0) fill[c] = 1;
    for (let j = 0; j <= m; j++) {
      if (A[(c + 1) * w + j] && C[(c + 1) * w + j]) {
        empty[c] = 1;
        break;
      }
    }
    if (!fill[c] && !empty[c]) return null;
  }
  return { fill, empty };
}

// Count a line's completions, and each cell's share of them, with the same
// forward/backward structure but summing path counts (capped, so the numbers
// stay comparable). Returns null on contradiction, otherwise { total,
// fillCount, emptyCount }. Used to order probing and to choose search
// branches: the most constrained line and its most evenly split cell.
const COUNT_CAP = 1e12;
function lineCounts(states, clue) {
  const n = states.length;
  const m = clue.length;
  budget.work -= (n + 1) * (m + 1) * 2;
  const noFill = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) noFill[i + 1] = noFill[i] + (states[i] === EMPTY ? 1 : 0);
  const spanClear = (a, b) => noFill[b] - noFill[a] === 0;
  const canEmpty = (i) => states[i] !== FILLED;
  const cap = (v) => (v > COUNT_CAP ? COUNT_CAP : v);

  const w = m + 1;
  const A = new Float64Array((n + 1) * w);
  const B = new Float64Array((n + 1) * w);
  A[0] = 1;
  for (let i = 1; i <= n; i++) {
    const rowI = i * w;
    const rowP = (i - 1) * w;
    for (let j = 0; j <= m; j++) {
      if (canEmpty(i - 1)) A[rowI + j] = cap(A[rowP + j] + B[rowP + j]);
      if (j > 0) {
        const len = clue[j - 1];
        if (i >= len && spanClear(i - len, i)) B[rowI + j] = A[(i - len) * w + (j - 1)];
      }
    }
  }
  const C = new Float64Array((n + 1) * w);
  const D = new Float64Array((n + 1) * w);
  C[n * w + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      let v = canEmpty(i) ? C[(i + 1) * w + j] : 0;
      if (j < m) {
        const len = clue[j];
        const end = i + len;
        if (
          end <= n &&
          spanClear(i, end) &&
          (end === n ? j + 1 === m : canEmpty(end) && C[(end + 1) * w + (j + 1)] > 0)
        ) {
          D[i * w + j] = end === n ? 1 : C[(end + 1) * w + (j + 1)];
          v += D[i * w + j];
        }
      }
      C[i * w + j] = cap(v);
    }
  }
  const total = C[0];
  if (total === 0) return null;
  const fillCount = new Float64Array(n);
  const emptyCount = new Float64Array(n);
  for (let c = 0; c < n; c++) {
    let e = 0;
    for (let j = 0; j <= m; j++) e += A[(c + 1) * w + j] * C[(c + 1) * w + j];
    emptyCount[c] = e;
    for (let j = 0; j < m; j++) {
      const len = clue[j];
      for (let s = Math.max(0, c - len + 1); s <= c && s + len <= n; s++) {
        fillCount[c] += B[(s + len) * w + (j + 1)] * D[s * w + j];
      }
    }
  }
  return { total, fillCount, emptyCount };
}

// ---------------------------------------------------------------------------
// Puzzle state and propagation
// ---------------------------------------------------------------------------
// Lines are indexed 0..height-1 for rows and height..height+width-1 for
// columns. Each line caches its clue and its cell indices in the grid.
function makePuzzle(width, height, rowClues, colClues) {
  const lines = [];
  for (let y = 0; y < height; y++) {
    const cells = new Int32Array(width);
    for (let x = 0; x < width; x++) cells[x] = y * width + x;
    lines.push({ clue: rowClues[y], cells });
  }
  for (let x = 0; x < width; x++) {
    const cells = new Int32Array(height);
    for (let y = 0; y < height; y++) cells[y] = y * width + x;
    lines.push({ clue: colClues[x], cells });
  }
  return { width, height, lines };
}

// Run line deduction over a worklist of lines until nothing changes. Returns
// 'solved' (no unknown cells), 'stuck' (fixed point with unknowns left),
// 'contradiction', or 'budget' when the shared work budget ran out — or when
// this call alone spent more than workLimit units (probing trials use that to
// stay cheap; a capped trial proves nothing and is simply not used).
function propagate(puzzle, grid, seedLines, workLimit = Infinity) {
  const { width, height, lines } = puzzle;
  const inQueue = new Uint8Array(lines.length);
  const queue = [];
  for (const li of seedLines) {
    if (!inQueue[li]) {
      inQueue[li] = 1;
      queue.push(li);
    }
  }
  const scratch = new Int8Array(Math.max(width, height));
  const startWork = budget.work;
  let head = 0;
  while (head < queue.length) {
    if (budget.work <= workFloor || startWork - budget.work > workLimit) return 'budget';
    const li = queue[head++];
    inQueue[li] = 0;
    const line = lines[li];
    const n = line.cells.length;
    for (let k = 0; k < n; k++) scratch[k] = grid[line.cells[k]];
    const poss = linePossibilities(scratch.subarray(0, n), line.clue);
    if (poss === null) return 'contradiction';
    for (let k = 0; k < n; k++) {
      const idx = line.cells[k];
      if (grid[idx] !== UNKNOWN) continue;
      let value = UNKNOWN;
      if (!poss.fill[k]) value = EMPTY;
      else if (!poss.empty[k]) value = FILLED;
      if (value !== UNKNOWN) {
        grid[idx] = value;
        const cross = li < height ? height + (idx % width) : (idx / width) | 0;
        if (!inQueue[cross]) {
          inQueue[cross] = 1;
          queue.push(cross);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

function allLineIndices(puzzle) {
  return puzzle.lines.map((_, i) => i);
}

// ---------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------
// Probe unknown cells of the grid (which must already be at a propagation
// fixed point), most constrained first: cells whose row and column hold the
// fewest unknowns. For each cell, propagate a copy with the cell set to filled
// and another with it set to empty, each trial capped at a fixed work limit —
// a trial that contradicts within its cap proves the value impossible, and a
// capped trial that does not finish proves nothing and is not used. Proven
// values are applied to the grid at once, and sweeps repeat while they keep
// coming. Returns 'solved', 'stuck', 'contradiction' or 'budget'.
const TRIAL_WORK_CAP = 500_000;
function probe(puzzle, grid, maxCells) {
  const { width, height } = puzzle;
  const rowOf = (i) => (i / width) | 0;
  for (let sweep = 0; sweep < 8; sweep++) {
    const rowUnknown = new Int32Array(height);
    const colUnknown = new Int32Array(width);
    let anyUnknown = false;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) {
        anyUnknown = true;
        rowUnknown[rowOf(i)]++;
        colUnknown[i % width]++;
      }
    }
    if (!anyUnknown) return 'solved';
    const order = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) order.push([rowUnknown[rowOf(i)] + colUnknown[i % width], i]);
    }
    order.sort((a, b) => a[0] - b[0] || a[1] - b[1]);

    let forced = 0;
    let probed = 0;
    for (const [, idx] of order) {
      if (grid[idx] !== UNKNOWN) continue;
      if (probed >= maxCells || budget.work <= workFloor) break;
      probed++;
      const row = rowOf(idx);
      const col = idx % width;
      let contraFill = false;
      let contraEmpty = false;
      for (const value of [FILLED, EMPTY]) {
        const copy = grid.slice();
        copy[idx] = value;
        const st = propagate(puzzle, copy, [row, height + col], TRIAL_WORK_CAP);
        if (st === 'contradiction') {
          if (value === FILLED) contraFill = true;
          else contraEmpty = true;
        }
      }
      if (contraFill && contraEmpty) return 'contradiction';
      if (contraFill || contraEmpty) {
        grid[idx] = contraFill ? EMPTY : FILLED;
        const st = propagate(puzzle, grid, [row, height + col]);
        if (st === 'contradiction') return 'contradiction';
        if (st === 'solved') return 'solved';
        forced++;
      }
    }
    if (forced === 0) return 'stuck';
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// ---------------------------------------------------------------------------
// Completion tables and walker (used by local search)
// ---------------------------------------------------------------------------
// The DP tables of one line, freshly allocated (the completion walk below
// holds them across propagations, so they cannot share the workspace of
// linePossibilities). Same recurrences; null when the line has no completion.
function lineTables(states, clue) {
  const n = states.length;
  const m = clue.length;
  budget.work -= (n + 1) * (m + 1) * 4;
  const w = m + 1;
  const noFill = new Int32Array(n + 1);
  for (let i = 0; i < n; i++) noFill[i + 1] = noFill[i] + (states[i] === EMPTY ? 1 : 0);
  const spanClear = (a, b) => noFill[b] - noFill[a] === 0;
  const canEmpty = (i) => states[i] !== FILLED;
  const A = new Uint8Array((n + 1) * w);
  const B = new Uint8Array((n + 1) * w);
  A[0] = 1;
  for (let i = 1; i <= n; i++) {
    const rowI = i * w;
    const rowP = (i - 1) * w;
    for (let j = 0; j <= m; j++) {
      if (canEmpty(i - 1) && (A[rowP + j] || B[rowP + j])) A[rowI + j] = 1;
      if (j > 0) {
        const len = clue[j - 1];
        if (i >= len && spanClear(i - len, i) && A[(i - len) * w + (j - 1)]) B[rowI + j] = 1;
      }
    }
  }
  if (!A[n * w + m] && !B[n * w + m]) return null;
  const C = new Uint8Array((n + 1) * w);
  const D = new Uint8Array((n + 1) * w);
  C[n * w + m] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m; j >= 0; j--) {
      let ok = canEmpty(i) && C[(i + 1) * w + j] === 1;
      if (j < m) {
        const len = clue[j];
        const end = i + len;
        if (
          end <= n &&
          spanClear(i, end) &&
          (end === n ? j + 1 === m : canEmpty(end) && C[(end + 1) * w + (j + 1)] === 1)
        ) {
          D[i * w + j] = 1;
          ok = true;
        }
      }
      if (ok) C[i * w + j] = 1;
    }
  }
  if (!C[0]) return null;
  return { A, B, C, D, w, n, m, canEmpty };
}

// Lazily yield a line's completions (Int8Arrays of FILLED/EMPTY over the
// line's cells), walking its DP tables. At each cell the step that the
// crossing lines prefer (pref[k] >= 0.5 means filled is favoured at position
// k) is tried first, so the earliest completions are the ones the rest of the
// grid is happiest with.
function* lineCompletions(tables, clue, pref) {
  const { C, D, w, n, m, canEmpty } = tables;
  const out = new Int8Array(n);
  yield* walk(0, 0);
  function* walk(pos, j) {
    if (pos === n) {
      if (j === m) yield out.slice();
      return;
    }
    const emptyStep = canEmpty(pos) && C[(pos + 1) * w + j] === 1;
    const blockStep = j < m && D[pos * w + j] === 1;
    const steps = [];
    if (emptyStep) steps.push(EMPTY);
    if (blockStep) steps.push(FILLED);
    if (pref[pos] >= 0.5) steps.reverse();
    for (const step of steps) {
      if (step === EMPTY) {
        out[pos] = EMPTY;
        yield* walk(pos + 1, j);
      } else {
        const len = clue[j];
        const end = pos + len;
        for (let t = pos; t < end; t++) out[t] = FILLED;
        if (end < n) out[end] = EMPTY;
        yield* walk(end < n ? end + 1 : end, j + 1);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------
// Depth-first search: propagate, probe, then branch on the most constrained
// line's most evenly split cell (by completion counts), trying the value
// backed by more completions first. Returns a solved grid or null.
function search(puzzle, grid, seedLines, depth) {
  let state = propagate(puzzle, grid, seedLines);
  if (state === 'contradiction' || state === 'budget') return null;
  if (state === 'stuck') {
    state = probe(puzzle, grid, depth === 0 ? grid.length : 200);
    if (state === 'solved') return grid;
    if (state !== 'stuck') return null;
  } else {
    return grid;
  }
  if (budget.nodes <= 0) return null;
  budget.nodes--;

  const { width, height, lines } = puzzle;
  const candidates = [];
  for (let li = 0; li < lines.length; li++) {
    let unknown = 0;
    for (const idx of lines[li].cells) if (grid[idx] === UNKNOWN) unknown++;
    if (unknown > 0) candidates.push([unknown, li]);
  }
  candidates.sort((a, b) => a[0] - b[0] || a[1] - b[1]);

  const scratch = new Int8Array(Math.max(width, height));
  let branchLine = -1;
  let branchCounts = null;
  for (const [, li] of candidates) {
    const line = lines[li];
    for (let k = 0; k < line.cells.length; k++) scratch[k] = grid[line.cells[k]];
    const counts = lineCounts(scratch.subarray(0, line.cells.length), line.clue);
    if (counts === null) return null; // cannot happen after a clean propagate
    if (branchCounts === null || counts.total < branchCounts.total) {
      branchLine = li;
      branchCounts = counts;
      if (counts.total <= 2) break;
    }
  }

  const line = lines[branchLine];
  let bestPos = -1;
  let bestBalance = Infinity;
  let bestFill = 0;
  let bestEmpty = 0;
  for (let k = 0; k < line.cells.length; k++) {
    if (grid[line.cells[k]] !== UNKNOWN) continue;
    const f = branchCounts.fillCount[k];
    const e = branchCounts.emptyCount[k];
    const balance = Math.abs(f - e) / (f + e);
    if (balance < bestBalance) {
      bestBalance = balance;
      bestPos = k;
      bestFill = f;
      bestEmpty = e;
    }
  }
  const best = line.cells[bestPos];
  const row = branchLine < height ? branchLine : (best / width) | 0;
  const col = branchLine < height ? best % width : branchLine - height;
  const order = bestFill >= bestEmpty ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const value of order) {
    const next = grid.slice();
    next[best] = value;
    const solved = search(puzzle, next, [row, height + col], depth + 1);
    if (solved) return solved;
    if (budget.nodes <= 0) return null;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Local search (min-conflicts over row completions)
// ---------------------------------------------------------------------------
// The loose, large puzzles can leave depth-first search wandering: single
// guesses barely constrain them. Local search attacks them from the other
// side. The grid always holds a full assignment in which every row is a valid
// completion of its clue; the cost is the sum over columns of the edit
// distance between the column's run lengths and its clue (substituting a run
// length costs the difference, deleting or inserting a run costs its length),
// which is zero exactly when every column matches. Each step takes the worst
// column, looks at the rows whose cell in it points the wrong way (filled
// where the column already has too many, empty where it has too few), tries
// a few of their completions that flip that cell, and moves to the best grid
// found (improving, sideways, or least-worsening), with a short move tabu
// against oscillation and deterministic restarts when stuck. Candidates are
// evaluated by writing the row into the grid, costing it, and writing it
// back, so a step costs a few dozen column evaluations, not hundreds. Every
// choice is a fixed order or a counter: no clock, no randomness.

// Edit distance between two run-length sequences; b is the clue, a the first
// lenA entries of bufA. Scratch rows are shared module buffers.
const editBufA = new Int32Array(256);
let editPrev = new Float64Array(257);
let editCur = new Float64Array(257);
function runEditInto(lenA, b) {
  const m = b.length;
  const prev = editPrev;
  const cur = editCur;
  prev[0] = 0;
  for (let j = 1; j <= m; j++) prev[j] = prev[j - 1] + b[j - 1];
  for (let i = 1; i <= lenA; i++) {
    const ai = editBufA[i - 1];
    cur[0] = prev[0] + ai;
    for (let j = 1; j <= m; j++) {
      cur[j] = Math.min(prev[j] + ai, cur[j - 1] + b[j - 1], prev[j - 1] + Math.abs(ai - b[j - 1]));
    }
    for (let j = 0; j <= m; j++) prev[j] = cur[j];
  }
  return prev[m];
}

// Cost of one column of a full grid: edit distance between its runs and its
// clue.
function columnCost(puzzle, grid, x) {
  const { width, height, lines } = puzzle;
  let len = 0;
  let run = 0;
  for (let y = 0; y < height; y++) {
    if (grid[y * width + x] === FILLED) run++;
    else if (run > 0) {
      editBufA[len++] = run;
      run = 0;
    }
  }
  if (run > 0) editBufA[len++] = run;
  return runEditInto(len, lines[height + x].clue);
}

// Total cost and per-column costs of a full grid, written into outCols.
function gridCost(puzzle, grid, outCols) {
  const { width } = puzzle;
  let total = 0;
  for (let x = 0; x < width; x++) {
    const c = columnCost(puzzle, grid, x);
    outCols[x] = c;
    total += c;
  }
  return total;
}

// A row's DP tables depend only on its clue (local search keeps rows fully
// assigned, and completions are enumerated against an all-unknown line), so
// they are built once per puzzle and cached on the line object.
function rowTables(puzzle, y) {
  const line = puzzle.lines[y];
  if (!line.tables) {
    const states = new Int8Array(line.cells.length);
    line.tables = lineTables(states, line.clue);
  }
  return line.tables;
}

// Up to `count` completions of row y, in the walk order induced by pref
// (per-position preference for filled), as arrays of FILLED/EMPTY.
function rowCompletions(puzzle, y, pref, count) {
  const line = puzzle.lines[y];
  const out = [];
  for (const completion of lineCompletions(rowTables(puzzle, y), line.clue, pref)) {
    out.push(completion);
    if (out.length >= count) break;
  }
  return out;
}

// A compact key of one row's current pattern, for the completion cache and
// the move tabu.
function rowKey(grid, width, y) {
  let h = 0;
  for (let x = 0; x < width; x++) h = (h * 2 + (grid[y * width + x] === FILLED ? 1 : 0)) | 0;
  return y * 4294967296 + (h >>> 0);
}

// Build a starting grid for restart r: each row takes a completion chosen
// against the columns' fill demand, the choice rotated deterministically by
// the restart index so restarts explore different grids.
function initialGrid(puzzle, r) {
  const { width, height, lines } = puzzle;
  const grid = new Int8Array(width * height).fill(EMPTY);
  const demand = new Float64Array(width);
  for (let x = 0; x < width; x++) {
    let sum = 0;
    for (const b of lines[height + x].clue) sum += b;
    demand[x] = height === 0 ? 0.5 : sum / height;
  }
  const pref = new Float64Array(width);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) pref[x] = demand[(x + r * 13) % width];
    const options = rowCompletions(puzzle, y, pref, 6);
    const pick = options[(r + y) % options.length];
    for (let x = 0; x < width; x++) grid[y * width + x] = pick[x];
  }
  return grid;
}

// Run local search for at most evalCap candidate evaluations. Returns a
// solved grid, or null; either way lsBest holds the lowest-cost grid seen
// (used as the best-effort answer when nothing better was found).
let lsBest = null;
function localSearch(puzzle, evalCap) {
  const { width, height, lines } = puzzle;
  const colCosts = new Float64Array(width);
  const colClueSum = new Int32Array(width);
  const colFilled = new Int32Array(width);
  for (let x = 0; x < width; x++) {
    let sum = 0;
    for (const b of lines[height + x].clue) sum += b;
    colClueSum[x] = sum;
  }
  let evals = 0;
  let bestGrid = null;
  let bestCost = Infinity;

  for (let r = 0; r < 16 && evals < evalCap; r++) {
    const grid = initialGrid(puzzle, r);
    let total = gridCost(puzzle, grid, colCosts);
    if (total < bestCost) {
      bestCost = total;
      bestGrid = grid.slice();
    }
    if (total === 0) {
      lsBest = bestGrid;
      return grid;
    }
    const tabu = new Set();
    let stale = 0;
    while (evals < evalCap && stale < 45) {
      // Column fill counts and the worst column, first on ties.
      colFilled.fill(0);
      for (let i = 0; i < grid.length; i++) if (grid[i] === FILLED) colFilled[i % width]++;
      let worstX = 0;
      for (let x = 1; x < width; x++) if (colCosts[x] > colCosts[worstX]) worstX = x;
      if (colCosts[worstX] === 0) break;
      // The worst column wants fewer filled cells when it already holds more
      // than its clue's total, more when it holds fewer; when the totals
      // match, its runs are merely misplaced and either flip can help.
      const excess = colFilled[worstX] - colClueSum[worstX];
      const want = excess > 0 ? EMPTY : FILLED;

      let move = null;
      for (let y = 0; y < height; y++) {
        if (excess !== 0 && grid[y * width + worstX] === want) continue;
        // Near-current completions of this row, except that the cell in the
        // worst column is steered to the wanted value: without that, the
        // first completions in walk order all keep the cell as it is.
        const pref = new Float64Array(width);
        for (let x = 0; x < width; x++) pref[x] = grid[y * width + x] === FILLED ? 1 : 0;
        if (excess !== 0) pref[worstX] = want === FILLED ? 1 : 0;
        const options = rowCompletions(puzzle, y, pref, 4);
        for (const option of options) {
          if (excess !== 0 && option[worstX] !== want) continue;
          let same = true;
          for (let x = 0; x < width; x++) {
            if (option[x] !== grid[y * width + x]) {
              same = false;
              break;
            }
          }
          if (same) continue;
          const saved = grid.slice(y * width, (y + 1) * width);
          for (let x = 0; x < width; x++) grid[y * width + x] = option[x];
          const moveKey = rowKey(grid, width, y);
          if (tabu.has(moveKey)) {
            grid.set(saved, y * width);
            continue;
          }
          evals++;
          const trialCols = new Float64Array(width);
          const trialTotal = gridCost(puzzle, grid, trialCols);
          grid.set(saved, y * width);
          if (!move || trialTotal < move.total) {
            move = { y, option, total: trialTotal, cols: trialCols, key: moveKey };
          }
          if (evals >= evalCap) break;
        }
        if (evals >= evalCap) break;
      }
      if (!move) break;
      for (let x = 0; x < width; x++) grid[move.y * width + x] = move.option[x];
      const improved = move.total < total;
      total = move.total;
      colCosts.set(move.cols);
      tabu.add(move.key);
      if (tabu.size > 80) tabu.delete(tabu.values().next().value);
      stale = improved ? 0 : stale + 1;
      if (total < bestCost) {
        bestCost = total;
        bestGrid = grid.slice();
      }
      if (total === 0) {
        lsBest = bestGrid;
        return grid;
      }
    }
  }
  lsBest = bestGrid;
  return null;
}
// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  const rows = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  const cols = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

function solveInstance(id) {
  const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
  const { width, height, rows, cols } = parsePuzzle(text);
  const puzzle = makePuzzle(width, height, rows, cols);
  const allLines = allLineIndices(puzzle);
  // Propagate first; keep the propagated grid so that, if the budget is ever
  // spent, the answer written is still a well-formed best-effort grid.
  const attempt = new Int8Array(width * height);
  const state = propagate(puzzle, attempt, allLines);
  let solved = null;
  if (state === 'solved') {
    solved = attempt;
  } else if (state === 'stuck') {
    // Two engines, each with its own slice of the budget so neither can
    // starve the other (or the remaining instances). The exact search is
    // tried first on the smaller puzzles, where it is at its best; on the
    // large loose ones local search goes first. The large slices are kept
    // deliberately short: measured on the practice set, the 60-70 tier's
    // puzzles sit far outside what either engine can close (the exact
    // search spends its whole slice on a few thousand nodes of a space
    // orders of magnitude larger, and local search plateaus with most of
    // its cost unmoved), so a long slice buys nothing there — it only
    // eats the wall-clock margin the whole set needs on a slower machine
    // or a harder draw. A short slice still gives each large puzzle a
    // real attempt and a best-effort grid.
    lsBest = null;
    const runSearch = (cap) => {
      const floor = Math.max(0, budget.work - cap);
      const saved = workFloor;
      workFloor = floor;
      const found = search(puzzle, attempt.slice(), allLines, 0);
      workFloor = saved;
      return found;
    };
    if (width * height > 2500) {
      solved = localSearch(puzzle, 7_000);
      if (!solved) solved = runSearch(40_000_000);
    } else {
      solved = runSearch(200_000_000);
      if (!solved) solved = localSearch(puzzle, 25_000);
    }
    if (!solved && lsBest) {
      // Best-effort fallback: the lowest-cost full grid local search saw.
      const out = lsBest;
      const rendered = [];
      for (let y = 0; y < height; y++) {
        let line = '';
        for (let x = 0; x < width; x++) line += out[y * width + x] === FILLED ? '#' : '.';
        rendered.push(line);
      }
      const dir = join(OUTPUT_DIR, id);
      mkdirSync(dir, { recursive: true });
      writeFileSync(join(dir, 'solution.txt'), rendered.join('\n') + '\n');
      return;
    }
  }
  const out = solved ?? attempt;
  const rendered = [];
  for (let y = 0; y < height; y++) {
    let line = '';
    for (let x = 0; x < width; x++) line += out[y * width + x] === FILLED ? '#' : '.';
    rendered.push(line);
  }
  const dir = join(OUTPUT_DIR, id);
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, 'solution.txt'), rendered.join('\n') + '\n');
}

for (let k = 1; k <= 10; k++) {
  const id = 'i' + String(k).padStart(3, '0');
  if (existsSync(join(INPUT_DIR, id, 'puzzle.txt'))) solveInstance(id);
}
