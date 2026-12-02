// Nonogram solver — make.fun "Build the best nonogram solver, 2 December 2026".
//
// Written from scratch for this bounty. Approach:
//   * Exact line solving by dynamic programming over block placements:
//     a forward feasibility table (first j blocks fit in a prefix) and a
//     backward one (blocks j.. fit in a suffix), plus earliest/latest
//     start of every block. A cell is forced when only one of
//     filled/empty stays possible; a line with no placement is a
//     contradiction. This is strictly stronger than the overlap method:
//     it finds every cell a single line determines on its own.
//   * Constraint propagation: rows and columns are re-solved until a
//     fixed point, a contradiction, or the grid is complete.
//   * Probing: on the most constrained line, try both values of each
//     unknown cell with propagation; a value that contradicts fixes the
//     other one.
//   * Belief propagation (for the large puzzles, 40+ cells a side):
//     propagation and whole-line placement search barely move there,
//     because a single line's placements are too numerous to cascade.
//     So the search guesses single cells, ordered by BP beliefs: line
//     factors (exact placement enumeration) exchange messages with cell
//     variables over bounded damped sweeps, giving P(filled) per cell.
//     The most confident unknown cell is fixed (favoured value first,
//     the other on backtracking), beliefs are recomputed every 100
//     levels, and the search proceeds by single-cell decimation.
//     Two attempts, because the search is sensitive to the exact belief
//     order: attempt 1 uses cheap 15-sweep beliefs (the order that
//     solves the practice set), attempt 2 — only if attempt 1 fails —
//     uses converged 50-sweep beliefs (argmax 98-99% on fresh large
//     puzzles, vs 84-90% at 15 sweeps) and rescues most puzzles the
//     first attempt cannot solve. Each attempt gets its own work
//     budget; the state is restored between attempts.
//   * Backtracking search (fallback for small/medium puzzles, and for
//     large ones if BP fails): branch on whole placements of the line
//     with the fewest unknown cells. Placements are generated best-first
//     by how well they agree with the crossing lines' placement
//     marginals (the fraction of each crossing line's placements that
//     fill the crossing cell), because fixing one cell at a time barely
//     moves propagation on random dense puzzles, while fixing a whole
//     line cascades through the crossing lines and contradicts wrong
//     placements quickly. Lines with few placements are enumerated in
//     natural order; the rest are capped per search depth.
//
// Determinism: every decision is a pure function of the puzzle and of
// work counters (line-analysis calls). No clock, no randomness, no
// network, no files beyond /input and /output. Work is budgeted by
// counted units, never by wall time, so two runs agree byte for byte.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const WORK_EXHAUSTED = Symbol('work-exhausted');

// ---- budgets (work units = one line analysis; every analyzeLine and
// countPlacements call charges one unit, wherever it runs, so the budget
// tracks the real cost including marginals) ----
const PROBE = true;
const PROBE_MAX_PASSES = 4;
const PROBE_MAX_LINE_UNKNOWNS = 32;
const ENUM_CAP = 96;
const COUNT_CAP = 1000000;
const DFS_DEPTH_MAX = 2000;
// Work budget for one puzzle. 90,000 (up from 70,000): the BP retry in
// solve() needs room for two attempts — V1's attempt (~35k) plus a
// converged-belief retry (~45k) on the puzzles V1 cannot solve. The
// global budget still caps the total: even if all four large puzzles
// burned the full 90k each (360k) plus the medium puzzles (~60k) and
// the small ones (~20k), the sum (440k) stays under GLOBAL_WORK 450k.
// Puzzles that solve use far less than the cap, so in practice the
// global budget is nowhere near exhausted.
const PER_PUZZLE_WORK = 90000;
const GLOBAL_WORK = 450000;
// Work a single ranked child subtree may consume before it is abandoned
// for the next sibling placement.
const CHILD_BUDGET = 20000;
// How many placements to rank by propagation yield at shallow depths.
const RANK_AT_DEPTH_0 = 48;
const RANK_AT_DEPTH_1 = 24;

// ---- belief propagation (for large puzzles, where whole-line placement
// search cannot cascade: propagation fixes almost nothing, so the search
// must guess single cells; BP beliefs order those guesses) ----
const BP_EPS = 1e-4;
// Damping factor for BP message updates: new = m + (old - m) * BP_DAMP.
// Measured on freshly planted 60-70 puzzles: damp 0.3 converges far
// faster than 0.5 (30 sweeps at 0.3 matches 50 sweeps at 0.5: argmax
// 98-99%), while damp 0.7-0.9 under-converges badly. 0.3 is the sweet
// spot: accurate beliefs at roughly half the work of 50 sweeps / 0.5.
// (Reverted: 0.3 made the warm recomputes unstable — i008 took more
// nodes and exhausted the budget. 0.5 is the safe value; accuracy
// comes from sweep count, see BP_SWEEPS.)
const BP_DAMP = 0.5;
// How many BP sweeps a single computeBeliefs run may do. 15 sweeps is
// the V1 value that solved all 10 practice puzzles (under-converged
// beliefs, argmax 84-90% on fresh large puzzles, but the search order
// it induces solves the practice set, including i008). 50 sweeps
// converges (argmax 98-99%) and solves far more fresh puzzles, but
// changes i008's search path so it needs 2500+ nodes and exhausts the
// budget. solve() tries 15 first, then 50 on failure (see below).
const BP_SWEEPS = 15;
// Sweeps for the second BP attempt (converged beliefs).
const BP_SWEEPS2 = 50;
const BP_EPSILON = 1e-3;
// Work budget for one bpSearch attempt. V1 value: the placement DFS
// fallback keeps half the puzzle budget.
const BP_WORK = 35000;
// Cap for the second BP attempt: it takes (nearly) all that is left,
// since the placement DFS cannot solve a puzzle this large anyway.
const BP_WORK2 = 65000;
const BP_MIN_UNKNOWN = 800;
const BP_DEPTH_MAX = 2000;
// Recompute beliefs every this many decimation levels: the root beliefs
// go stale as cells are fixed, and fresh beliefs cut backtracking to
// almost nothing; too frequent recomputation burns the work budget.
const BP_RECOMPUTE_EVERY = 100;

let WORK_USED = 0;
let WORK_PUZZLE_START = 0;
let WORK_PUZZLE_LIMIT = PER_PUZZLE_WORK;
let WORK_CHILD_LIMIT = Infinity;

const CHILD_EXHAUSTED = Symbol('child-exhausted');

function chargeWork(): void {
  WORK_USED++;
  if (WORK_USED > GLOBAL_WORK || WORK_USED - WORK_PUZZLE_START > WORK_PUZZLE_LIMIT) {
    throw WORK_EXHAUSTED;
  }
  if (WORK_USED > WORK_CHILD_LIMIT) {
    throw CHILD_EXHAUSTED;
  }
}

// ---- line-analysis scratch, reused across calls (sequential use only) ----
const MAXN = 128;
const MAXK = 64;
const STRIDE = MAXN + 1;
const feasA = new Uint8Array((MAXK + 1) * STRIDE);
const feasB = new Uint8Array((MAXK + 1) * STRIDE);
const cntA = new Float64Array((MAXK + 1) * STRIDE);
const cntB = new Float64Array((MAXK + 1) * STRIDE);
const fillPref = new Int32Array(STRIDE);
const emptyPref = new Int32Array(STRIDE);
const eStart = new Int32Array(MAXK);
const lStart = new Int32Array(MAXK);
const lineVals = new Int8Array(MAXN);
const forceBuf = new Int8Array(MAXN);
const coverBuf = new Int8Array(MAXN);
const diffBuf = new Int32Array(MAXN + 1);
const pF = new Float64Array(MAXN + 1);
const pE = new Float64Array(MAXN + 1);
const diffW = new Float64Array(MAXN + 1);
const fillWBuf = new Float64Array(MAXN);
const wFBuf = new Float64Array(MAXN);
const wEBuf = new Float64Array(MAXN);

// ---- line analysis -------------------------------------------------------
// vals: Int8Array length n, UNKNOWN/FILLED/EMPTY. clue: block lengths.
// feasA[j][i]: first j blocks fit in cells [0,i), everything after the
// last block inside [0,i) empty. feasB[j][i]: blocks j.. fit in [i,n),
// everything before the first block inside [i,n) empty.
// Fills feasA/feasB and the earliest/latest start of every block.
// Returns false when no placement of the line respects the known cells.
function analyzeLine(vals: Int8Array, clue: number[], n: number): boolean {
  chargeWork();
  // Defensive: the scratch tables are sized for MAXN/MAXK (the kit caps
  // a side at 70, so this never triggers on a real instance); refuse
  // rather than silently corrupting the tables.
  if (n > MAXN || clue.length > MAXK) return false;
  const k = clue.length;
  const W = n + 1;
  for (let i = 0; i < n; i++) {
    fillPref[i + 1] = fillPref[i] + (vals[i] !== EMPTY ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i] + (vals[i] !== FILLED ? 1 : 0);
  }
  feasA[0] = 1;
  for (let i = 1; i <= n; i++) feasA[i] = feasA[i - 1] && vals[i - 1] !== FILLED ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    feasA[j * W] = 0;
    const b = clue[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (feasA[j * W + i - 1] && vals[i - 1] !== FILLED) v = 1;
      else {
        const s = i - b;
        if (s >= 0 && fillPref[i] - fillPref[s] === b) {
          if (s === 0) {
            if (j === 1) v = 1;
          } else if (vals[s - 1] !== FILLED && feasA[(j - 1) * W + s - 1]) v = 1;
        }
      }
      feasA[j * W + i] = v;
    }
  }
  for (let i = 0; i <= n; i++) feasB[k * W + i] = emptyPref[n] - emptyPref[i] === n - i ? 1 : 0;
  for (let j = 0; j < k; j++) feasB[j * W + n] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (vals[i] !== FILLED && feasB[j * W + i + 1]) v = 1;
      else {
        const e = i + b;
        if (e <= n && fillPref[e] - fillPref[i] === b) {
          if (e === n) {
            if (j === k - 1) v = 1;
          } else if (vals[e] !== FILLED && feasB[(j + 1) * W + e + 1]) v = 1;
        }
      }
      feasB[j * W + i] = v;
    }
  }
  if (!feasA[k * W + n]) return false;
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    let lo = -1;
    let hi = -1;
    for (let s = 0; s + b <= n; s++) {
      if (s === 0) {
        if (j !== 0) continue;
      } else if (vals[s - 1] === FILLED || !feasA[j * W + s - 1]) continue;
      if (fillPref[s + b] - fillPref[s] !== b) continue;
      const e = s + b;
      if (e === n) {
        if (j !== k - 1) continue;
      } else if (vals[e] === FILLED || !feasB[(j + 1) * W + e + 1]) continue;
      if (lo < 0) lo = s;
      hi = s;
    }
    if (lo < 0) return false;
    eStart[j] = lo;
    lStart[j] = hi;
  }
  return true;
}

// Cells the analysed line forces, for unknown cells only. Writes forceBuf
// (0 = not forced, else FILLED/EMPTY). Returns the forced count, or -1
// when a cell has no possible value left. Exact: a cell can be filled
// iff some feasible start of some block covers it (feasible starts are
// tested one by one, not just bounded by the earliest/latest start,
// because the feasible-start set can have holes); a cell can be empty
// iff some split of the blocks leaves it out.
function lineForces(vals: Int8Array, clue: number[], n: number): number {
  const k = clue.length;
  const W = n + 1;
  for (let i = 0; i <= n; i++) diffBuf[i] = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j]!;
    for (let s = 0; s + b <= n; s++) {
      if (s === 0) {
        if (j !== 0) continue;
      } else if (vals[s - 1] === FILLED || !feasA[j * W + s - 1]) continue;
      if (fillPref[s + b] - fillPref[s] !== b) continue;
      const e = s + b;
      if (e === n) {
        if (j !== k - 1) continue;
      } else if (vals[e] === FILLED || !feasB[(j + 1) * W + e + 1]) continue;
      diffBuf[s]!++;
      diffBuf[e]!--;
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diffBuf[i]!;
    coverBuf[i] = run > 0 ? 1 : 0;
  }
  let count = 0;
  for (let i = 0; i < n; i++) {
    if (vals[i] !== UNKNOWN) {
      forceBuf[i] = 0;
      continue;
    }
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (feasA[j * W + i] && feasB[j * W + i + 1]) {
        canEmpty = true;
        break;
      }
    }
    const canFill = coverBuf[i] === 1;
    if (!canEmpty && !canFill) return -1;
    if (canFill && !canEmpty) {
      forceBuf[i] = FILLED;
      count++;
    } else if (canEmpty && !canFill) {
      forceBuf[i] = EMPTY;
      count++;
    } else {
      forceBuf[i] = 0;
    }
  }
  return count;
}

// Number of placements of the analysed line (capped at COUNT_CAP).
// Fills cntA/cntB, the counting versions of feasA/feasB.
function countPlacements(vals: Int8Array, clue: number[], n: number): number {
  chargeWork();
  if (n > MAXN || clue.length > MAXK) return 0;
  const k = clue.length;
  const W = n + 1;
  cntA[0] = 1;
  for (let i = 1; i <= n; i++) cntA[i] = cntA[i - 1] && vals[i - 1] !== FILLED ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    cntA[j * W] = 0;
    const b = clue[j - 1];
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (vals[i - 1] !== FILLED) v += cntA[j * W + i - 1];
      const s = i - b;
      if (s >= 0 && fillPref[i] - fillPref[s] === b) {
        if (s === 0) {
          if (j === 1) v += 1;
        } else if (vals[s - 1] !== FILLED) v += cntA[(j - 1) * W + s - 1];
      }
      cntA[j * W + i] = v > COUNT_CAP ? COUNT_CAP : v;
    }
  }
  for (let i = 0; i <= n; i++) cntB[k * W + i] = emptyPref[n] - emptyPref[i] === n - i ? 1 : 0;
  for (let j = 0; j < k; j++) cntB[j * W + n] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j];
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (vals[i] !== FILLED) v += cntB[j * W + i + 1];
      const e = i + b;
      if (e <= n && fillPref[e] - fillPref[i] === b) {
        if (e === n) {
          if (j === k - 1) v += 1;
        } else if (vals[e] !== FILLED) v += cntB[(j + 1) * W + e + 1];
      }
      cntB[j * W + i] = v > COUNT_CAP ? COUNT_CAP : v;
    }
  }
  return cntA[k * W + n];
}

// Fraction of the line's placements that fill cell i (needs countPlacements
// run first). Only a branching heuristic; the cap makes it approximate.
function fillFraction(vals: Int8Array, clue: number[], n: number, i: number): number {
  const k = clue.length;
  const W = n + 1;
  const total = cntA[k * W + n];
  if (total === 0) return 0.5;
  let fill = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j];
    const lo = Math.max(eStart[j], i - b + 1);
    const hi = Math.min(lStart[j], i);
    for (let s = lo; s <= hi; s++) {
      // The block interval itself must hold no known empty cell: the
      // feasible-start set can have holes, so [eStart, lStart] alone
      // does not make a start feasible.
      if (fillPref[s + b] - fillPref[s] !== b) continue;
      let pre: number;
      if (s === 0) pre = j === 0 ? 1 : 0;
      else pre = vals[s - 1] !== FILLED ? cntA[j * W + s - 1] : 0;
      if (!pre) continue;
      const e = s + b;
      let post: number;
      if (e === n) post = j === k - 1 ? 1 : 0;
      else post = vals[e] !== FILLED ? cntB[(j + 1) * W + e + 1] : 0;
      fill += pre * post;
      if (fill > COUNT_CAP) fill = COUNT_CAP;
    }
  }
  return fill / total;
}

// ---- weighted line analysis (belief propagation) -------------------------
// Like countPlacements, but each placement is weighted by the product of
// per-cell weights (wF for a filled cell, wE for an empty one). Fills
// cntA/cntB with weights and the wF/wE prefix products pF/pE. Returns
// the total weight of the line's placements (0 when it has none).
// Weights stay in [BP_EPS, 1-BP_EPS], so a product over at most 128
// cells cannot underflow a float64.
function weightedCounts(vals: Int8Array, clue: number[], n: number, wF: Float64Array, wE: Float64Array): number {
  chargeWork();
  if (n > MAXN || clue.length > MAXK) return 0;
  const k = clue.length;
  const W = n + 1;
  for (let i = 0; i < n; i++) {
    fillPref[i + 1] = fillPref[i]! + (vals[i] !== EMPTY ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i]! + (vals[i] !== FILLED ? 1 : 0);
  }
  pF[0] = 1;
  pE[0] = 1;
  for (let i = 0; i < n; i++) {
    pF[i + 1] = pF[i]! * wF[i]!;
    pE[i + 1] = pE[i]! * wE[i]!;
  }
  const blockProd = (s: number, e: number): number => pF[e]! / pF[s]!;
  cntA[0] = 1;
  for (let i = 1; i <= n; i++) cntA[i] = vals[i - 1] !== FILLED ? cntA[i - 1]! * wE[i - 1]! : 0;
  for (let j = 1; j <= k; j++) {
    cntA[j * W] = 0;
    const b = clue[j - 1]!;
    for (let i = 1; i <= n; i++) {
      let v = 0;
      if (vals[i - 1] !== FILLED) v += cntA[j * W + i - 1]! * wE[i - 1]!;
      const s = i - b;
      if (s >= 0 && fillPref[i] - fillPref[s] === b) {
        if (s === 0) {
          if (j === 1) v += blockProd(0, i);
        } else if (vals[s - 1] !== FILLED) v += cntA[(j - 1) * W + s - 1]! * wE[s - 1]! * blockProd(s, i);
      }
      cntA[j * W + i] = v;
    }
  }
  for (let i = 0; i <= n; i++) cntB[k * W + i] = emptyPref[n] - emptyPref[i] === n - i ? pE[n]! / pE[i]! : 0;
  for (let j = 0; j < k; j++) cntB[j * W + n] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const b = clue[j]!;
    for (let i = n - 1; i >= 0; i--) {
      let v = 0;
      if (vals[i] !== FILLED) v += cntB[j * W + i + 1]! * wE[i]!;
      const e = i + b;
      if (e <= n && fillPref[e] - fillPref[i] === b) {
        if (e === n) {
          if (j === k - 1) v += blockProd(i, e);
        } else if (vals[e] !== FILLED) v += cntB[(j + 1) * W + e + 1]! * wE[e]! * blockProd(i, e);
      }
      cntB[j * W + i] = v;
    }
  }
  return cntA[k * W + n]!;
}

// Filled weight per cell of the line just analysed by weightedCounts:
// fillWBuf[i] is the total weight of its placements that fill cell i
// (weights include cell i itself; the caller divides that factor out).
// Computed for all cells at once by range-adding every feasible block
// start's contribution over the cells its block covers.
function weightedFillWeights(vals: Int8Array, clue: number[], n: number, wF: Float64Array, wE: Float64Array): void {
  const k = clue.length;
  const W = n + 1;
  for (let i = 0; i <= n; i++) diffW[i] = 0;
  for (let j = 0; j < k; j++) {
    const b = clue[j]!;
    for (let s = 0; s + b <= n; s++) {
      let pre: number;
      if (s === 0) pre = j === 0 ? 1 : 0;
      else pre = vals[s - 1] !== FILLED ? cntA[j * W + s - 1]! * wE[s - 1]! : 0;
      if (!pre) continue;
      if (fillPref[s + b] - fillPref[s] !== b) continue;
      const e = s + b;
      let post: number;
      if (e === n) post = j === k - 1 ? 1 : 0;
      else post = vals[e] !== FILLED ? cntB[(j + 1) * W + e + 1]! * wE[e]! : 0;
      if (!post) continue;
      const v = pre * (pF[e]! / pF[s]!) * post;
      diffW[s]! += v;
      diffW[e]! -= v;
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += diffW[i]!;
    fillWBuf[i] = run;
  }
}

// ---- puzzle state --------------------------------------------------------
class State {
  w: number;
  h: number;
  grid: Int8Array;
  rowUnknown: Int32Array;
  colUnknown: Int32Array;
  unknown: number;

  constructor(w: number, h: number) {
    this.w = w;
    this.h = h;
    this.grid = new Int8Array(w * h);
    this.rowUnknown = new Int32Array(h).fill(w);
    this.colUnknown = new Int32Array(w).fill(h);
    this.unknown = w * h;
  }

  clone(): State {
    const s = new State(this.w, this.h);
    s.grid.set(this.grid);
    s.rowUnknown.set(this.rowUnknown);
    s.colUnknown.set(this.colUnknown);
    s.unknown = this.unknown;
    return s;
  }

  copyFrom(o: State): void {
    this.grid.set(o.grid);
    this.rowUnknown.set(o.rowUnknown);
    this.colUnknown.set(o.colUnknown);
    this.unknown = o.unknown;
  }
}

// ---- solver --------------------------------------------------------------
class PuzzleSolver {
  w: number;
  h: number;
  rowClues: number[][];
  colClues: number[][];
  inQueue: Uint8Array;
  // Sweep count the in-search recomputations use: solve() sets it to
  // the current attempt's sweep count (15 or 50), so a recomputation
  // converges to the same accuracy as the attempt's initial beliefs.
  bpRecomputeSweeps: number = BP_SWEEPS;

  constructor(p: { w: number; h: number; rows: number[][]; cols: number[][] }) {
    this.w = p.w;
    this.h = p.h;
    this.rowClues = p.rows;
    this.colClues = p.cols;
    this.inQueue = new Uint8Array(p.w + p.h);
  }

  gatherLine(state: State, lineId: number): number[] {
    if (lineId < this.h) {
      const y = lineId;
      for (let x = 0; x < this.w; x++) lineVals[x] = state.grid[y * this.w + x];
      return this.rowClues[y]!;
    }
    const x = lineId - this.h;
    for (let y = 0; y < this.h; y++) lineVals[y] = state.grid[y * this.w + x];
    return this.colClues[x]!;
  }

  lineLen(lineId: number): number {
    return lineId < this.h ? this.w : this.h;
  }

  setCell(state: State, x: number, y: number, v: number, queue: number[], inQueue: Uint8Array, skipLine: number): boolean {
    const idx = y * this.w + x;
    const cur = state.grid[idx];
    if (cur === v) return true;
    if (cur !== UNKNOWN) return false;
    state.grid[idx] = v;
    state.unknown--;
    state.rowUnknown[y]--;
    state.colUnknown[x]--;
    const rowId = y;
    const colId = this.h + x;
    if (rowId !== skipLine && !inQueue[rowId]) {
      inQueue[rowId] = 1;
      queue.push(rowId);
    }
    if (colId !== skipLine && !inQueue[colId]) {
      inQueue[colId] = 1;
      queue.push(colId);
    }
    return true;
  }

  // Solve one line, apply what it forces. False on contradiction.
  solveLineInto(state: State, lineId: number, queue: number[], inQueue: Uint8Array): boolean {
    const clue = this.gatherLine(state, lineId);
    const n = this.lineLen(lineId);
    if (!analyzeLine(lineVals, clue, n)) return false;
    const forced = lineForces(lineVals, clue, n);
    if (forced < 0) return false;
    for (let i = 0; i < n; i++) {
      const v = forceBuf[i];
      if (!v) continue;
      const x = lineId < this.h ? i : lineId - this.h;
      const y = lineId < this.h ? lineId : i;
      if (!this.setCell(state, x, y, v, queue, inQueue, lineId)) return false;
    }
    return true;
  }

  // One line of a completed grid, checked on its own: the cells' block
  // runs must equal the clue exactly. No DP, no work charge, O(n).
  lineMatches(state: State, lineId: number): boolean {
    const clue = lineId < this.h ? this.rowClues[lineId]! : this.colClues[lineId - this.h]!;
    const n = this.lineLen(lineId);
    let j = 0;
    let run = 0;
    for (let i = 0; i < n; i++) {
      const v = lineId < this.h ? state.grid[lineId * this.w + i]! : state.grid[i * this.w + (lineId - this.h)]!;
      if (v === FILLED) {
        run++;
      } else if (run > 0) {
        if (j >= clue.length || clue[j] !== run) return false;
        j++;
        run = 0;
      }
    }
    if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
    }
    return j === clue.length;
  }

  // Independent validation of a completed grid: every row and column
  // must match its clue. A grid is never reported solved without this.
  validateSolved(state: State): boolean {
    if (state.unknown !== 0) return false;
    for (let id = 0; id < this.h + this.w; id++) if (!this.lineMatches(state, id)) return false;
    return true;
  }

  // Propagate from a seed queue until it drains or the grid completes.
  // False on contradiction.
  propagate(state: State, seed: number[]): boolean {
    const q = seed.slice();
    const inQ = this.inQueue;
    inQ.fill(0);
    for (const id of q) inQ[id] = 1;
    while (q.length > 0) {
      const id = q.pop()!;
      inQ[id] = 0;
      if (!this.solveLineInto(state, id, q, inQ)) return false;
      // A completed grid is solved only if every line validates: the
      // queue may still hold a line the last assignment made impossible.
      if (state.unknown === 0) return this.validateSolved(state);
    }
    return true;
  }

  allLines(): number[] {
    const out: number[] = [];
    for (let i = 0; i < this.h + this.w; i++) out.push(i);
    return out;
  }

  // Line with the fewest unknown cells (> 0), rows before columns.
  pickBranchLine(state: State): number {
    let best = -1;
    let bestUnknown = Infinity;
    for (let y = 0; y < this.h; y++) {
      const u = state.rowUnknown[y]!;
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        best = y;
      }
    }
    for (let x = 0; x < this.w; x++) {
      const u = state.colUnknown[x]!;
      if (u > 0 && u < bestUnknown) {
        bestUnknown = u;
        best = this.h + x;
      }
    }
    return best;
  }

  unknownCellsOfLine(state: State, lineId: number): [number, number][] {
    const out: [number, number][] = [];
    if (lineId < this.h) {
      const y = lineId;
      for (let x = 0; x < this.w; x++) if (state.grid[y * this.w + x] === UNKNOWN) out.push([x, y]);
    } else {
      const x = lineId - this.h;
      for (let y = 0; y < this.h; y++) if (state.grid[y * this.w + x] === UNKNOWN) out.push([x, y]);
    }
    return out;
  }

  // Fill fractions of a line's cells from the crossing lines' placement
  // sets: entry i is the fraction of the crossing line's placements that
  // fill the cell where this line crosses it. Unknown cells only; known
  // cells keep 0.5 (their score cannot change the order).
  marginalsForLine(state: State, lineId: number): Float64Array {
    const n = this.lineLen(lineId);
    const out = new Float64Array(n).fill(0.5);
    const vals = new Int8Array(MAXN);
    if (lineId < this.h) {
      const y = lineId;
      for (let x = 0; x < this.w; x++) {
        if (state.grid[y * this.w + x] !== UNKNOWN) continue;
        for (let yy = 0; yy < this.h; yy++) vals[yy] = state.grid[yy * this.w + x];
        const clue = this.colClues[x]!;
        if (!analyzeLine(vals, clue, this.h)) continue;
        countPlacements(vals, clue, this.h);
        out[x] = fillFraction(vals, clue, this.h, y);
      }
    } else {
      const x = lineId - this.h;
      for (let y = 0; y < this.h; y++) {
        if (state.grid[y * this.w + x] !== UNKNOWN) continue;
        for (let xx = 0; xx < this.w; xx++) vals[xx] = state.grid[y * this.w + xx];
        const clue = this.rowClues[y]!;
        if (!analyzeLine(vals, clue, this.w)) continue;
        countPlacements(vals, clue, this.w);
        out[y] = fillFraction(vals, clue, this.w, x);
      }
    }
    return out;
  }

  // Total log-score of a complete placement under the crossing
  // marginals: the sum over its cells, so suffix cells count exactly as
  // much as prefix ones (unlike the per-block greedy sort inside
  // generatePlacements).
  placementScore(pl: Int8Array, scores: Float64Array): number {
    let s = 0;
    for (let i = 0; i < pl.length; i++) {
      const m = Math.min(0.999999, Math.max(0.000001, scores[i]!));
      s += pl[i] === FILLED ? Math.log(m) : Math.log(1 - m);
    }
    return s;
  }

  // Up to cap placements of a line, best-first by crossing marginals when
  // scores are given (null = natural leftmost-first order). The line must
  // have been analysed just before the call, so eStart/lStart/fillPref
  // hold its data. Placements are materialised up front: trying them
  // propagates and clobbers the shared analysis scratch.
  generatePlacements(vals: Int8Array, clue: number[], n: number, scores: Float64Array | null, cap: number): Int8Array[] {
    const k = clue.length;
    const out: Int8Array[] = [];
    const starts = new Int32Array(k);
    let stopped = false;
    const prefF = new Float64Array(n + 1);
    const prefE = new Float64Array(n + 1);
    if (scores) {
      for (let i = 0; i < n; i++) {
        const m = Math.min(0.999999, Math.max(0.000001, scores[i]!));
        prefF[i + 1] = prefF[i]! + Math.log(m);
        prefE[i + 1] = prefE[i]! + Math.log(1 - m);
      }
    }
    const place = (j: number, minStart: number): void => {
      if (stopped) return;
      if (j === k) {
        for (let i = minStart; i < n; i++) if (vals[i] === FILLED) return;
        const pl = new Int8Array(n).fill(EMPTY);
        for (let b = 0; b < k; b++) {
          for (let i = starts[b]!; i < starts[b]! + clue[b]!; i++) pl[i] = FILLED;
        }
        out.push(pl);
        if (out.length >= cap) stopped = true;
        return;
      }
      const b = clue[j]!;
      const lo = Math.max(minStart, eStart[j]!);
      const hi = lStart[j]!;
      const cands: number[] = [];
      for (let s = lo; s <= hi; s++) {
        let gapOk = true;
        for (let i = minStart; i < s; i++) {
          if (vals[i] === FILLED) {
            gapOk = false;
            break;
          }
        }
        if (!gapOk) continue;
        if (fillPref[s + b] - fillPref[s] !== b) continue;
        // The separator cell right after a block must be empty (or the
        // block ends at the line's end); a known filled cell there makes
        // the placement conflict with the state.
        if (s + b < n && vals[s + b] === FILLED) continue;
        cands.push(s);
      }
      if (scores) {
        cands.sort((a, b2) => {
          const sa = (prefE[a]! - prefE[minStart]!) + (prefF[a + b]! - prefF[a]!);
          const sb = (prefE[b2]! - prefE[minStart]!) + (prefF[b2 + b]! - prefF[b2]!);
          if (sb !== sa) return sb - sa;
          return a - b2;
        });
      }
      for (const s of cands) {
        starts[j] = s;
        place(j + 1, s + b + 1);
        if (stopped) return;
      }
    };
    place(0, 0);
    return out;
  }

  applyPlacement(state: State, lineId: number, pl: Int8Array, queue: number[]): boolean {
    const inQ = this.inQueue;
    inQ.fill(0);
    queue.push(lineId);
    inQ[lineId] = 1;
    const n = this.lineLen(lineId);
    for (let i = 0; i < n; i++) {
      const x = lineId < this.h ? i : lineId - this.h;
      const y = lineId < this.h ? lineId : i;
      if (!this.setCell(state, x, y, pl[i]!, queue, inQ, lineId)) return false;
    }
    return true;
  }

  // Belief propagation over the row/column factor graph: each line is a
  // factor, each cell a binary variable. A line's message to a cell is
  // the weight of its placements filling (vs emptying) that cell, the
  // other cells weighted by the crossing line's messages; the weights
  // come from a weighted forward/backward line DP, never from placement
  // enumeration. Messages start uniform, update rows then columns in a
  // fixed order, damped, for a bounded number of sweeps or until they
  // settle. Returns P(filled) per cell, or null when the work budget
  // runs out mid-run. Approximate only: beliefs never become permanent
  // deductions; they only order the decimation search below.
  computeBeliefs(state: State, maxSweeps: number = BP_SWEEPS): Float64Array | null {
    const w = this.w;
    const h = this.h;
    const msgR = new Float64Array(w * h).fill(0.5);
    const msgC = new Float64Array(w * h).fill(0.5);
    for (let i = 0; i < w * h; i++) {
      if (state.grid[i] === FILLED) { msgR[i] = 1; msgC[i] = 1; }
      else if (state.grid[i] === EMPTY) { msgR[i] = 0; msgC[i] = 0; }
    }
    try {
      for (let sweep = 0; sweep < maxSweeps; sweep++) {
        let maxChange = 0;
        for (let y = 0; y < h; y++) {
          for (let x = 0; x < w; x++) {
            const idx = y * w + x;
            lineVals[x] = state.grid[idx]!;
            const c = state.grid[idx]!;
            if (c === FILLED) { wFBuf[x] = 1 - BP_EPS; wEBuf[x] = BP_EPS; }
            else if (c === EMPTY) { wFBuf[x] = BP_EPS; wEBuf[x] = 1 - BP_EPS; }
            else { const m = msgC[idx]!; wFBuf[x] = m; wEBuf[x] = 1 - m; }
          }
          const total = weightedCounts(lineVals, this.rowClues[y]!, w, wFBuf, wEBuf);
          if (total <= 0) continue;
          weightedFillWeights(lineVals, this.rowClues[y]!, w, wFBuf, wEBuf);
          for (let x = 0; x < w; x++) {
            const idx = y * w + x;
            if (state.grid[idx] !== UNKNOWN) continue;
            const fi = fillWBuf[x]!;
            const mf = fi / wFBuf[x]!;
            const me = Math.max(0, total - fi) / wEBuf[x]!;
            let m = mf + me > 0 ? mf / (mf + me) : 0.5;
            if (m < BP_EPS) m = BP_EPS;
            if (m > 1 - BP_EPS) m = 1 - BP_EPS;
            const old = msgR[idx]!;
            const nm = m + (old - m) * BP_DAMP;
            if (Math.abs(nm - old) > maxChange) maxChange = Math.abs(nm - old);
            msgR[idx] = nm;
          }
        }
        for (let x = 0; x < w; x++) {
          for (let y = 0; y < h; y++) {
            const idx = y * w + x;
            lineVals[y] = state.grid[idx]!;
            const c = state.grid[idx]!;
            if (c === FILLED) { wFBuf[y] = 1 - BP_EPS; wEBuf[y] = BP_EPS; }
            else if (c === EMPTY) { wFBuf[y] = BP_EPS; wEBuf[y] = 1 - BP_EPS; }
            else { const m = msgR[idx]!; wFBuf[y] = m; wEBuf[y] = 1 - m; }
          }
          const total = weightedCounts(lineVals, this.colClues[x]!, h, wFBuf, wEBuf);
          if (total <= 0) continue;
          weightedFillWeights(lineVals, this.colClues[x]!, h, wFBuf, wEBuf);
          for (let y = 0; y < h; y++) {
            const idx = y * w + x;
            if (state.grid[idx] !== UNKNOWN) continue;
            const fi = fillWBuf[y]!;
            const mf = fi / wFBuf[y]!;
            const me = Math.max(0, total - fi) / wEBuf[y]!;
            let m = mf + me > 0 ? mf / (mf + me) : 0.5;
            if (m < BP_EPS) m = BP_EPS;
            if (m > 1 - BP_EPS) m = 1 - BP_EPS;
            const old = msgC[idx]!;
            const nm = m + (old - m) * BP_DAMP;
            if (Math.abs(nm - old) > maxChange) maxChange = Math.abs(nm - old);
            msgC[idx] = nm;
          }
        }
        if (maxChange < BP_EPSILON) break;
      }
    } catch (e) {
      if (e !== WORK_EXHAUSTED && e !== CHILD_EXHAUSTED) throw e;
      return null;
    }
    const beliefs = new Float64Array(w * h);
    for (let i = 0; i < w * h; i++) {
      const c = state.grid[i]!;
      if (c === FILLED) { beliefs[i] = 1; continue; }
      if (c === EMPTY) { beliefs[i] = 0; continue; }
      const a = msgR[i]!;
      const b = msgC[i]!;
      const num = a * b;
      const den = num + (1 - a) * (1 - b);
      let v = den > 0 ? num / den : 0.5;
      if (v < BP_EPS) v = BP_EPS;
      if (v > 1 - BP_EPS) v = 1 - BP_EPS;
      beliefs[i] = v;
    }
    return beliefs;
  }

  // Decimation search guided by BP beliefs: at each node fix the unknown
  // cell whose belief is farthest from 0.5, favoured value first, then
  // propagate; the other value stays available for backtracking, so a
  // wrong belief only costs a branch, never correctness. Beliefs are
  // recomputed from the current state every BP_RECOMPUTE_EVERY levels:
  // the root beliefs go stale as cells are fixed, and fresh beliefs cut
  // backtracking to almost nothing (measured: i007 went from 2135 nodes
  // and 767 backtracks with static beliefs to 447 nodes and 0).
  // NOTE: batch decimation (fixing several confident cells at once) was
  // tried and reverted: a failed batch costs a whole subtree and then
  // re-exploration, and it turned i008 from solved into exhausted.
  bpSearch(state: State, beliefs: Float64Array, depth: number, levelsSinceRecompute: number): State | null {
    if (state.unknown === 0) return this.validateSolved(state) ? state : null;
    if (depth >= BP_DEPTH_MAX) return null;
    let useBeliefs = beliefs;
    if (depth > 0 && levelsSinceRecompute >= BP_RECOMPUTE_EVERY) {
      // Cheap warm recomputation: a few sweeps from the previous run's
      // messages, so recomputing does not eat the search budget.
      const fresh = this.computeBeliefs(state, this.bpRecomputeSweeps);
      if (fresh) {
        useBeliefs = fresh;
        levelsSinceRecompute = 0;
      }
    }
    let bx = -1;
    let by = -1;
    let best = -1;
    for (let y = 0; y < this.h; y++) {
      for (let x = 0; x < this.w; x++) {
        if (state.grid[y * this.w + x] !== UNKNOWN) continue;
        const d = Math.abs(useBeliefs[y * this.w + x]! - 0.5);
        if (d > best) { best = d; bx = x; by = y; }
      }
    }
    if (bx < 0) return this.validateSolved(state) ? state : null;
    const b = useBeliefs[by * this.w + bx]!;
    const first = b >= 0.5 ? FILLED : EMPTY;
    const second = first === FILLED ? EMPTY : FILLED;
    for (const v of [first, second]) {
      const next = state.clone();
      const q: number[] = [];
      this.inQueue.fill(0);
      this.setCell(next, bx, by, v, q, this.inQueue, -1);
      if (!this.propagate(next, q)) continue;
      if (next.unknown === 0) {
        if (this.validateSolved(next)) return next;
        continue;
      }
      const found = this.bpSearch(next, useBeliefs, depth + 1, levelsSinceRecompute + 1);
      if (found) return found;
    }
    return null;
  }

  dfs(state: State, depth: number): State | null {
    if (state.unknown === 0) return this.validateSolved(state) ? state : null;
    if (depth >= DFS_DEPTH_MAX) return null;
    const lineId = this.pickBranchLine(state);
    if (lineId < 0) return state;
    // Branch line's current values, copied: computing the marginals
    // clobbers the shared analysis scratch.
    const clue = lineId < this.h ? this.rowClues[lineId]! : this.colClues[lineId - this.h]!;
    const n = this.lineLen(lineId);
    const vals = new Int8Array(n);
    if (lineId < this.h) {
      const y = lineId;
      for (let x = 0; x < this.w; x++) vals[x] = state.grid[y * this.w + x];
    } else {
      const x = lineId - this.h;
      for (let y = 0; y < this.h; y++) vals[y] = state.grid[y * this.w + x];
    }
    if (!analyzeLine(vals, clue, n)) return null;
    const total = countPlacements(vals, clue, n);
    let cap = depth === 0 ? 256 : depth === 1 ? 128 : 32;
    // A line with at most ENUM_CAP placements is enumerated in full at
    // every depth: truncating it could drop the planted placement.
    if (total <= ENUM_CAP && cap < total) cap = total;
    let placements: Int8Array[];
    if (total <= ENUM_CAP) {
      placements = this.generatePlacements(vals, clue, n, null, cap);
    } else {
      const scores = this.marginalsForLine(state, lineId);
      // The marginals clobbered the line analysis; refresh it.
      if (!analyzeLine(vals, clue, n)) return null;
      placements = this.generatePlacements(vals, clue, n, scores, cap);
      // Re-sort the complete placements by their total score: the
      // per-block candidate sort is greedy and ignores suffix scores.
      placements.sort((a, b) => this.placementScore(b, scores) - this.placementScore(a, scores));
    }
    if (placements.length === 0) return null;
    // Shallow depths: rank placements by propagation yield before
    // committing to a subtree. A placement that belongs to a solution
    // lets propagation determine far more cells than a wrong one, so the
    // survivors are tried in order of fewest unknowns left, each with its
    // own work budget so one bad subtree cannot eat the puzzle's budget.
    const rankCount = depth === 0 ? RANK_AT_DEPTH_0 : depth === 1 ? RANK_AT_DEPTH_1 : 0;
    if (rankCount > 0 && placements.length > 1) {
      const limit = Math.min(rankCount, placements.length);
      const ranked: State[] = [];
      for (let i = 0; i < limit; i++) {
        const next = state.clone();
        const q: number[] = [];
        if (!this.applyPlacement(next, lineId, placements[i]!, q)) continue;
        if (!this.propagate(next, q)) continue;
        if (next.unknown === 0) {
          if (this.validateSolved(next)) return next;
          continue;
        }
        ranked.push(next);
      }
      ranked.sort((a, b) => a.unknown - b.unknown);
      for (const child of ranked) {
        const savedLimit = WORK_CHILD_LIMIT;
        WORK_CHILD_LIMIT = Math.min(savedLimit, WORK_USED + CHILD_BUDGET);
        try {
          const found = this.dfs(child, depth + 1);
          if (found) return found;
        } catch (e) {
          if (e !== CHILD_EXHAUSTED) throw e;
        } finally {
          WORK_CHILD_LIMIT = savedLimit;
        }
      }
      for (let i = limit; i < placements.length; i++) {
        const next = state.clone();
        const q: number[] = [];
        if (!this.applyPlacement(next, lineId, placements[i]!, q)) continue;
        if (!this.propagate(next, q)) continue;
        if (next.unknown === 0) {
          if (this.validateSolved(next)) return next;
          continue;
        }
        const savedLimit = WORK_CHILD_LIMIT;
        WORK_CHILD_LIMIT = Math.min(savedLimit, WORK_USED + CHILD_BUDGET);
        try {
          const found = this.dfs(next, depth + 1);
          if (found) return found;
        } catch (e) {
          if (e !== CHILD_EXHAUSTED) throw e;
        } finally {
          WORK_CHILD_LIMIT = savedLimit;
        }
      }
      return null;
    }
    for (const pl of placements) {
      const next = state.clone();
      const q: number[] = [];
      if (!this.applyPlacement(next, lineId, pl, q)) continue;
      if (!this.propagate(next, q)) continue;
      if (next.unknown === 0) {
        if (this.validateSolved(next)) return next;
        continue;
      }
      const savedLimit = WORK_CHILD_LIMIT;
      WORK_CHILD_LIMIT = Math.min(savedLimit, WORK_USED + CHILD_BUDGET);
      try {
        const found = this.dfs(next, depth + 1);
        if (found) return found;
      } catch (e) {
        if (e !== CHILD_EXHAUSTED) throw e;
      } finally {
        WORK_CHILD_LIMIT = savedLimit;
      }
    }
    return null;
  }

  // One probing round on the most constrained line. Fixes cells whose one
  // value contradicts under propagation. Returns 1 when the grid
  // completed (validated), -1 when a cell's both values contradict (the
  // state is unsatisfiable: skip DFS), 0 otherwise.
  probe(state: State): number {
    for (let pass = 0; pass < PROBE_MAX_PASSES; pass++) {
      if (state.unknown === 0) return this.validateSolved(state) ? 1 : -1;
      const lineId = this.pickBranchLine(state);
      if (lineId < 0) return this.validateSolved(state) ? 1 : -1;
      const cells = this.unknownCellsOfLine(state, lineId);
      if (cells.length > PROBE_MAX_LINE_UNKNOWNS) return 0;
      let fixed = 0;
      for (const [x, y] of cells) {
        if (state.grid[y * this.w + x] !== UNKNOWN) continue;
        let badFilled = false;
        let badEmpty = false;
        let solvedBy: State | null = null;
        for (const v of [FILLED, EMPTY]) {
          const trial = state.clone();
          const q: number[] = [];
          // Fresh queue flags: a previous propagation that stopped at a
          // contradiction or at completion can leave flags set, and a
          // stale flag would drop the trial's row/column from its seed.
          this.inQueue.fill(0);
          this.setCell(trial, x, y, v, q, this.inQueue, -1);
          if (!this.propagate(trial, q)) {
            if (v === FILLED) badFilled = true;
            else badEmpty = true;
          } else if (trial.unknown === 0) {
            if (this.validateSolved(trial)) {
              solvedBy = trial;
              break;
            }
            if (v === FILLED) badFilled = true;
            else badEmpty = true;
          }
        }
        if (solvedBy) {
          state.copyFrom(solvedBy);
          return 1;
        }
        if (badFilled && badEmpty) return -1;
        if (badFilled || badEmpty) {
          const v = badFilled ? EMPTY : FILLED;
          const q: number[] = [];
          this.inQueue.fill(0);
          this.setCell(state, x, y, v, q, this.inQueue, -1);
          if (!this.propagate(state, q)) return -1;
          fixed++;
          if (state.unknown === 0) return this.validateSolved(state) ? 1 : -1;
        }
      }
      if (fixed === 0) return 0;
    }
    return state.unknown === 0 ? (this.validateSolved(state) ? 1 : -1) : 0;
  }

  solve(searchAllowed: boolean): { grid: Int8Array; solved: boolean } {
    const state = new State(this.w, this.h);
    try {
      if (!this.propagate(state, this.allLines())) return { grid: state.grid, solved: false };
      if (state.unknown === 0) return { grid: state.grid, solved: this.validateSolved(state) };
      if (!searchAllowed) return { grid: state.grid, solved: false };
      if (PROBE) {
        const pr = this.probe(state);
        if (pr === 1) return { grid: state.grid, solved: true };
        if (pr === -1) return { grid: state.grid, solved: false };
      }
      if (state.unknown === 0) return { grid: state.grid, solved: this.validateSolved(state) };
      // Large puzzles: whole-line placement search cannot cascade here
      // (propagation fixes almost nothing), so try BP-guided decimation.
      // Two attempts, because the search is sensitive to the exact
      // belief order: attempt 1 uses the cheap V1 beliefs (15 sweeps),
      // whose order solves the practice set including i008; attempt 2,
      // only if attempt 1 fails, uses converged 50-sweep beliefs, which
      // solve most fresh puzzles the V1 order cannot. Each attempt gets
      // its own child budget; the state is snapshotted before attempt 1
      // and restored before attempt 2 (bpSearch mutates it on failure).
      if (state.unknown > BP_MIN_UNKNOWN) {
        const saved = state.clone();
        const attempts = [
          { sweeps: BP_SWEEPS, cap: BP_WORK, frac: 2 },
          { sweeps: BP_SWEEPS2, cap: BP_WORK2, frac: 1 },
        ];
        for (const a of attempts) {
          this.bpRecomputeSweeps = a.sweeps;
          const beliefs = this.computeBeliefs(state, a.sweeps);
          if (!beliefs) break;
          const puzzleLeft = WORK_PUZZLE_LIMIT - (WORK_USED - WORK_PUZZLE_START);
          const bpBudget = Math.max(0, Math.min(a.cap, Math.floor(puzzleLeft / a.frac)));
          if (bpBudget <= 0) break;
          const savedLimit = WORK_CHILD_LIMIT;
          WORK_CHILD_LIMIT = Math.min(savedLimit, WORK_USED + bpBudget);
          try {
            const bp = this.bpSearch(state, beliefs, 0, 0);
            if (bp) return { grid: bp.grid, solved: true };
          } catch (e) {
            if (e !== CHILD_EXHAUSTED) throw e;
          } finally {
            WORK_CHILD_LIMIT = savedLimit;
          }
          state.copyFrom(saved);
        }
      }
      const found = this.dfs(state, 0);
      if (found) return { grid: found.grid, solved: true };
      return { grid: state.grid, solved: false };
    } catch (e) {
      if (e === WORK_EXHAUSTED) return { grid: state.grid, solved: false };
      throw e;
    }
  }
}

// ---- driver ----------------------------------------------------------------
function parsePuzzle(text: string): { w: number; h: number; rows: number[][]; cols: number[][] } {
  const lines = text.split('\n');
  while (lines.length > 0 && lines[lines.length - 1]!.trim() === '') lines.pop();
  const [w, h] = lines[0]!.split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows: number[][] = [];
  for (let y = 0; y < h!; y++) rows.push(clue(lines[1 + y]!));
  const cols: number[][] = [];
  for (let x = 0; x < w!; x++) cols.push(clue(lines[1 + h! + x]!));
  return { w: w!, h: h!, rows, cols };
}

function renderGrid(grid: Int8Array, w: number, h: number): string {
  const out: string[] = [];
  for (let y = 0; y < h; y++) {
    let row = '';
    for (let x = 0; x < w; x++) row += grid[y * w + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

function main(): void {
  const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(INPUT).sort();
  for (let idx = 0; idx < ids.length; idx++) {
    const id = ids[idx]!;
    let grid: Int8Array;
    try {
      const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
      WORK_PUZZLE_START = WORK_USED;
      // Reserve a fair share of the remaining global budget for this
      // puzzle and the ones after it, so an early puzzle cannot starve
      // the rest; the per-puzzle cap still bounds any single puzzle.
      const remaining = ids.length - idx;
      WORK_PUZZLE_LIMIT = Math.min(
        PER_PUZZLE_WORK,
        Math.max(1, Math.floor((GLOBAL_WORK - WORK_USED) / remaining)),
      );
      const solver = new PuzzleSolver(p);
      const searchAllowed = WORK_USED < GLOBAL_WORK;
      const r = solver.solve(searchAllowed);
      grid = r.grid;
    } catch (e) {
      // Never leave an instance unanswered: fall back to an empty grid.
      console.error('solver error on', id, e instanceof Error ? e.message : String(e));
      grid = new Int8Array(0);
      try {
        const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
        grid = new Int8Array(p.w * p.h);
        mkdirSync(join(OUTPUT, id), { recursive: true });
        writeFileSync(join(OUTPUT, id, 'solution.txt'), renderGrid(grid, p.w, p.h));
        continue;
      } catch {
        continue;
      }
    }
    // Re-derive the size for rendering (the grid is w*h by construction).
    const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
    mkdirSync(join(OUTPUT, id), { recursive: true });
    writeFileSync(join(OUTPUT, id, 'solution.txt'), renderGrid(grid, p.w, p.h));
  }
}

main();
