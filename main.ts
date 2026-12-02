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
//   * Backtracking search: branch on whole placements of the line with
//     the fewest unknown cells. Placements are generated best-first by
//     how well they agree with the crossing lines' placement marginals
//     (the fraction of each crossing line's placements that fill the
//     crossing cell), because fixing one cell at a time barely moves
//     propagation on random dense puzzles, while fixing a whole line
//     cascades through the crossing lines and contradicts wrong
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
const PER_PUZZLE_WORK = 70000;
const GLOBAL_WORK = 450000;
// Work a single ranked child subtree may consume before it is abandoned
// for the next sibling placement.
const CHILD_BUDGET = 20000;
// How many placements to rank by propagation yield at shallow depths.
const RANK_AT_DEPTH_0 = 48;
const RANK_AT_DEPTH_1 = 24;

let WORK_USED = 0;
let WORK_PUZZLE_START = 0;
let WORK_CHILD_LIMIT = Infinity;

const CHILD_EXHAUSTED = Symbol('child-exhausted');

function chargeWork(): void {
  WORK_USED++;
  if (WORK_USED > GLOBAL_WORK || WORK_USED - WORK_PUZZLE_START > PER_PUZZLE_WORK) {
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

// ---- line analysis -------------------------------------------------------
// vals: Int8Array length n, UNKNOWN/FILLED/EMPTY. clue: block lengths.
// feasA[j][i]: first j blocks fit in cells [0,i), everything after the
// last block inside [0,i) empty. feasB[j][i]: blocks j.. fit in [i,n),
// everything before the first block inside [i,n) empty.
// Fills feasA/feasB and the earliest/latest start of every block.
// Returns false when no placement of the line respects the known cells.
function analyzeLine(vals: Int8Array, clue: number[], n: number): boolean {
  chargeWork();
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
// when a cell has no possible value left.
function lineForces(vals: Int8Array, clue: number[], n: number): number {
  const k = clue.length;
  const W = n + 1;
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
    let canFill = false;
    for (let j = 0; j < k; j++) {
      if (eStart[j] <= i && lStart[j] >= i - clue[j] + 1) {
        canFill = true;
        break;
      }
    }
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
      if (state.unknown === 0) return true;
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

  dfs(state: State, depth: number): State | null {
    if (state.unknown === 0) return state;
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
    const cap = depth === 0 ? 256 : depth === 1 ? 128 : 32;
    let placements: Int8Array[];
    if (total <= ENUM_CAP) {
      placements = this.generatePlacements(vals, clue, n, null, cap);
    } else {
      const scores = this.marginalsForLine(state, lineId);
      // The marginals clobbered the line analysis; refresh it.
      if (!analyzeLine(vals, clue, n)) return null;
      placements = this.generatePlacements(vals, clue, n, scores, cap);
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
        if (next.unknown === 0) return next;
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
        if (next.unknown === 0) return next;
        const found = this.dfs(next, depth + 1);
        if (found) return found;
      }
      return null;
    }
    for (const pl of placements) {
      const next = state.clone();
      const q: number[] = [];
      if (!this.applyPlacement(next, lineId, pl, q)) continue;
      if (!this.propagate(next, q)) continue;
      if (next.unknown === 0) return next;
      const found = this.dfs(next, depth + 1);
      if (found) return found;
    }
    return null;
  }

  // One probing round on the most constrained line. Fixes cells whose one
  // value contradicts under propagation. True when the grid completed.
  probe(state: State): boolean {
    for (let pass = 0; pass < PROBE_MAX_PASSES; pass++) {
      if (state.unknown === 0) return true;
      const lineId = this.pickBranchLine(state);
      if (lineId < 0) return true;
      const cells = this.unknownCellsOfLine(state, lineId);
      if (cells.length > PROBE_MAX_LINE_UNKNOWNS) return false;
      let fixed = 0;
      for (const [x, y] of cells) {
        if (state.grid[y * this.w + x] !== UNKNOWN) continue;
        let badFilled = false;
        let badEmpty = false;
        let solvedBy: State | null = null;
        for (const v of [FILLED, EMPTY]) {
          const trial = state.clone();
          const q: number[] = [];
          this.setCell(trial, x, y, v, q, this.inQueue, -1);
          if (!this.propagate(trial, q)) {
            if (v === FILLED) badFilled = true;
            else badEmpty = true;
          } else if (trial.unknown === 0) {
            solvedBy = trial;
            break;
          }
        }
        if (solvedBy) {
          state.copyFrom(solvedBy);
          return true;
        }
        if (badFilled && badEmpty) return false;
        if (badFilled || badEmpty) {
          const v = badFilled ? EMPTY : FILLED;
          const q: number[] = [];
          this.setCell(state, x, y, v, q, this.inQueue, -1);
          if (!this.propagate(state, q)) return false;
          fixed++;
          if (state.unknown === 0) return true;
        }
      }
      if (fixed === 0) return false;
    }
    return state.unknown === 0;
  }

  solve(searchAllowed: boolean): { grid: Int8Array; solved: boolean } {
    const state = new State(this.w, this.h);
    try {
      if (!this.propagate(state, this.allLines())) return { grid: state.grid, solved: false };
      if (state.unknown === 0) return { grid: state.grid, solved: true };
      if (!searchAllowed) return { grid: state.grid, solved: false };
      if (PROBE && this.probe(state)) return { grid: state.grid, solved: true };
      if (state.unknown === 0) return { grid: state.grid, solved: true };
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
  for (const id of ids) {
    let grid: Int8Array;
    try {
      const p = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
      WORK_PUZZLE_START = WORK_USED;
      const solver = new PuzzleSolver(p);
      const searchAllowed = WORK_USED < GLOBAL_WORK;
      const r = solver.solve(searchAllowed);
      grid = r.grid;
    } catch {
      // Never leave an instance unanswered: fall back to an empty grid.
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
