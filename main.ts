// Nonogram solver V2.1, written from scratch for this bounty.
// Same input/output contract as V1. What changed, and why:
//
// V1 surrendered on propagation-resistant puzzles: when its root probe
// decided less than 30% of the cells it cut the search budget to 300
// nodes, exhausted it almost immediately, and wrote an all-empty grid,
// which scores 0. Measured locally on random bitmaps (density
// 0.35-0.45, sizes 20-30) V1 produced an invalid grid on 23 of 27
// puzzles, each time via that give-up path, in under 5 seconds -- it
// was quitting by design, not timing out.
//
// V2 keeps V1's exact line DP (it was never the problem) and replaces
// the search around it:
//   * budgets are counted in line-solve work units, sized generously
//     and scaled by puzzle area, and no longer shrink when the puzzle
//     is hard -- hard puzzles get MORE search, not less;
//   * probing (try a cell both ways with propagation; a contradiction
//     forces the other value, and cells both trials agree on are
//     forced too) runs at every shallow search node, not just the
//     root, over the cells of the most-constrained lines;
//   * branching enumerates placements for EVERY undecided line and
//     picks the line with the fewest valid placements, so one branch
//     decides a whole line and propagation cascades; the single-cell
//     fallback picks the cell minimising rowPlacements*colPlacements;
//   * if the work budget ever does run out, the output is the most
//     decided grid the search reached, never an all-empty grid.
// No clock is read and every budget is a work counter, so two runs on
// the same input produce byte-identical output.
// Node 22, built-in modules only, no network.
//
// V2.1 adds ONE change on top of V2: a strict per-puzzle work cap.
// V2's area-scaled budget let a hopeless puzzle (random-noise 25x25 /
// 30x30) burn its full allowance -- 15-34 s of wall time -- before
// giving up, which risks a set-level grader wall clock. V2.1 caps the
// budget a second way, by longest line length, so the allowance
// SHRINKS as lines grow (longer lines make each work unit cost more
// CPU). The search itself is untouched, so every puzzle V2 solved
// within the new cap is solved identically; a puzzle that would have
// burned past the cap now stops early and still emits the most
// decided grid reached.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets, counted in line solves (one unit per
// line the propagator solves). The base cap scales with area so a
// 50x50 gets proportionally more search than a 15x15, with a floor so
// small puzzles still search properly. V2.1 then applies a second,
// strict bound: LINE_WORK_TIME_BOUND / longest-line. A line solve's
// CPU cost grows with line length, so dividing by the longest line
// keeps the worst-case wall time roughly flat across puzzle sizes
// instead of letting big puzzles burn tens of seconds.
const LINE_WORK_PER_CELL = 2200;
const LINE_WORK_FLOOR = 400000;
// Calibration, measured with the local proof harness (instrumented
// work counter, random bitmaps, densities 0.35-0.45): the hardest
// puzzle V2 provably solves, 20x20 seed 2 at density 0.40, consumes
// 591,014 work units in 7.5 s (~78k units/s). With TIME_BOUND =
// 16,000,000 the strict caps are 800,000 units at 20x20 (35% headroom
// over that hardest win; ~10 s if ever fully burned), 640,000 at
// 25x25 (~75k units/s, ~8.5 s) and 533,333 at 30x30 (~58k units/s,
// ~9 s) -- versus V2's 1,375,000 / 1,980,000 allowances there, which
// took 18 s / 34 s to burn. Sizes up to 15x15 keep V2's base cap
// untouched (495,000 units at 15x15), so no proven win is cut.
const LINE_WORK_TIME_BOUND = 16000000;
// Branching: a line with more valid placements than this is not
// branched on directly; its cells go through the cell fallback.
const BRANCH_CAP = 48;
// Probing runs at search depths up to this (the root is depth 0).
const PROBE_MAX_DEPTH = 4;
// Probe rounds per node and cells per round, by depth: the root may
// probe every undecided cell; deeper nodes probe only the cells of
// the most-constrained lines.
const PROBE_ROUNDS = 10;
const PROBE_CELLS_DEEP = 28;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Thrown to unwind the search when the work budget is exhausted.
const BUDGET_OUT = { budget: true };

/** Parse puzzle.txt: "<width> <height>", then row clues, then column clues. */
function parsePuzzle(text: string): { width: number; height: number; rows: number[][]; cols: number[][] } {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/**
 * Exact line solver over one row or column. cells holds the line
 * (UNKNOWN / FILLED / EMPTY), clue its block lengths.
 *
 * pref[b][i]: the first b blocks fit in cells [0..i).
 * suf[b][i]: blocks b..k-1 fit in cells [i..n).
 * A block starting at s is placeable when the blocks before it fit
 * with an empty separator (closed prefix), its cells hold no known
 * empty, and the blocks after it fit with an empty separator (closed
 * suffix). Scratch buffers are reused across calls so the search
 * allocates almost nothing per line.
 */
class LineSolver {
  private stride: number;
  private pref: Uint8Array;
  private suf: Uint8Array;
  private emptyPref: Int32Array;
  private filledPref: Int32Array;
  private coverDiff: Int32Array;
  private line: Int8Array;
  private pattern: Int8Array;

  /**
   * Scratch buffers are sized from the puzzle itself (longest line,
   * longest clue), never from a hardcoded bound: a line longer than
   * the buffers would otherwise corrupt the DP silently.
   */
  constructor(maxN: number, maxK: number) {
    const stride = maxN + 2;
    this.stride = stride;
    this.pref = new Uint8Array((maxK + 1) * stride);
    this.suf = new Uint8Array((maxK + 1) * stride);
    this.emptyPref = new Int32Array(maxN + 2);
    this.filledPref = new Int32Array(maxN + 2);
    this.coverDiff = new Int32Array(maxN + 2);
    this.line = new Int8Array(maxN + 2);
    this.pattern = new Int8Array(maxN + 2);
  }

  /** Fill pref/suf for the line. Returns false when no placement fits. */
  private computeDP(cells: Int8Array, n: number, clue: number[]): boolean {
    const k = clue.length;
    const stride = this.stride;
    const pref = this.pref;
    const suf = this.suf;
    const line = this.line;
    for (let i = 0; i < n; i++) line[i] = cells[i];

    this.emptyPref[0] = 0;
    this.filledPref[0] = 0;
    for (let i = 0; i < n; i++) {
      this.emptyPref[i + 1] = this.emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      this.filledPref[i + 1] = this.filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }

    // closed(b, i): first b blocks fit in [0..i) and cell i-1 is empty
    // (or i == 0). Built from pref: pref[b][i-1] with cell i-1 not filled.
    const closed = (b: number, i: number): boolean =>
      i === 0 ? b === 0 : pref[b * stride + (i - 1)] === 1 && line[i - 1] !== FILLED;
    const closedSuf = (b: number, i: number): boolean =>
      i === n ? b === k : suf[b * stride + (i + 1)] === 1 && line[i] !== FILLED;

    // pref[0][i]: no filled cell in [0..i).
    pref[0] = 1;
    for (let i = 1; i <= n; i++) pref[i] = pref[i - 1] === 1 && line[i - 1] !== FILLED ? 1 : 0;
    for (let b = 1; b <= k; b++) {
      const base = b * stride;
      pref[base] = 0;
      const len = clue[b - 1]!;
      for (let i = 1; i <= n; i++) {
        let v = line[i - 1] !== FILLED && pref[base + i - 1] === 1 ? 1 : 0;
        const s = i - len;
        if (v === 0 && s >= 0 && closed(b - 1, s) && this.emptyPref[i] - this.emptyPref[s] === 0) v = 1;
        pref[base + i] = v;
      }
    }
    if (pref[k * stride + n] === 0) return false;

    // suf[k][i]: no filled cell in [i..n).
    const kBase = k * stride;
    suf[kBase + n] = 1;
    for (let i = n - 1; i >= 0; i--) suf[kBase + i] = suf[kBase + i + 1] === 1 && line[i] !== FILLED ? 1 : 0;
    for (let b = k - 1; b >= 0; b--) {
      const base = b * stride;
      suf[base + n] = 0;
      const len = clue[b]!;
      for (let i = n - 1; i >= 0; i--) {
        let v = line[i] !== FILLED && suf[base + i + 1] === 1 ? 1 : 0;
        const e = i + len;
        if (v === 0 && e <= n && closedSuf(b + 1, e) && this.emptyPref[e] - this.emptyPref[i] === 0) v = 1;
        suf[base + i] = v;
      }
    }
    return true;
  }

  /**
   * Deduce every cell forced by the clue: filled when every valid
   * placement covers it, empty when no valid placement covers it.
   * Returns -1 on contradiction, 0 when nothing changed, 1 when at
   * least one cell was decided.
   */
  solve(cells: Int8Array, n: number, clue: number[]): number {
    const k = clue.length;
    const stride = this.stride;
    if (!this.computeDP(cells, n, clue)) return -1;
    const pref = this.pref;
    const suf = this.suf;
    const line = this.line;

    // Which cells can a block cover? Mark every placeable block's span
    // with a difference array, then read coverage per cell.
    const closed = (b: number, i: number): boolean =>
      i === 0 ? b === 0 : pref[b * stride + (i - 1)] === 1 && line[i - 1] !== FILLED;
    const closedSuf = (b: number, i: number): boolean =>
      i === n ? b === k : suf[b * stride + (i + 1)] === 1 && line[i] !== FILLED;
    const diff = this.coverDiff;
    for (let i = 0; i <= n; i++) diff[i] = 0;
    for (let b = 0; b < k; b++) {
      const len = clue[b]!;
      for (let s = 0; s + len <= n; s++) {
        if (
          closed(b, s) &&
          this.emptyPref[s + len] - this.emptyPref[s] === 0 &&
          closedSuf(b + 1, s + len)
        ) {
          diff[s] += 1;
          diff[s + len] -= 1;
        }
      }
    }
    let changed = 0;
    let cover = 0;
    for (let x = 0; x < n; x++) {
      cover += diff[x];
      const canFill = cover > 0;
      let canEmpty = false;
      for (let b = 0; b <= k; b++) {
        if (pref[b * stride + x] === 1 && suf[b * stride + x + 1] === 1) {
          canEmpty = true;
          break;
        }
      }
      if (!canFill && !canEmpty) return -1;
      if (cells[x] === UNKNOWN) {
        if (canFill && !canEmpty) {
          cells[x] = FILLED;
          changed = 1;
        } else if (canEmpty && !canFill) {
          cells[x] = EMPTY;
          changed = 1;
        }
      }
    }
    return changed;
  }

  /**
   * Enumerate the line's valid placements (full FILLED/EMPTY
   * patterns), stopping after cap + 1 so a caller can tell "too many"
   * from the count. Returns null only when the line is contradictory.
   */
  placements(cells: Int8Array, n: number, clue: number[], cap: number): Int8Array[] | null {
    const k = clue.length;
    const stride = this.stride;
    if (!this.computeDP(cells, n, clue)) return null;
    const suf = this.suf;
    const line = this.line;
    const emptyPref = this.emptyPref;
    const filledPref = this.filledPref;
    const pattern = this.pattern;
    const out: Int8Array[] = [];

    const rec = (b: number, minStart: number): void => {
      if (out.length > cap) return;
      if (b === k) {
        if (filledPref[n] - filledPref[minStart] > 0) return;
        for (let x = minStart; x < n; x++) pattern[x] = EMPTY;
        out.push(pattern.slice());
        return;
      }
      if (suf[b * stride + minStart] === 0) return;
      const len = clue[b]!;
      for (let s = minStart; s + len <= n; s++) {
        if (out.length > cap) return;
        if (filledPref[s] - filledPref[minStart] > 0) continue;
        if (emptyPref[s + len] - emptyPref[s] > 0) continue;
        const e = s + len;
        if (e < n && line[e] === FILLED) continue;
        if (e < n && suf[(b + 1) * stride + e + 1] === 0) continue;
        for (let x = minStart; x < s; x++) pattern[x] = EMPTY;
        for (let x = s; x < e; x++) pattern[x] = FILLED;
        if (e < n) pattern[e] = EMPTY;
        if (b + 1 === k) {
          if (e === n) {
            out.push(pattern.slice());
          } else if (filledPref[n] - filledPref[e + 1] === 0) {
            for (let x = e + 1; x < n; x++) pattern[x] = EMPTY;
            out.push(pattern.slice());
          }
        } else if (e < n) {
          rec(b + 1, e + 1);
        }
      }
    };
    rec(0, 0);
    return out;
  }
}

const CONTRADICTION = -1;
const SOLVED = 1;
const STUCK = 0;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

/** Solver for one puzzle: propagation queue, probing, recursive DFS. */
class PuzzleSolver {
  private width: number;
  private height: number;
  private rows: number[][];
  private cols: number[][];
  private lineSolver: LineSolver;
  private lineBuf: Int8Array;
  private work = 0;
  private workCap: number;
  private nodes = 0;
  private bestGrid: Int8Array | null = null;
  private bestUnknown: number;

  constructor(p: Puzzle) {
    this.width = p.width;
    this.height = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.lineSolver = new LineSolver(Math.max(p.width, p.height), maxK);
    this.lineBuf = new Int8Array(Math.max(p.width, p.height) + 2);
    const area = p.width * p.height;
    const baseCap = Math.max(LINE_WORK_FLOOR, area * LINE_WORK_PER_CELL);
    const strictCap = Math.floor(LINE_WORK_TIME_BOUND / Math.max(p.width, p.height));
    this.workCap = Math.min(baseCap, strictCap);
    this.bestUnknown = area + 1;
  }

  /** Solve one line, charging the work budget. Throws BUDGET_OUT. */
  private solveLine(cells: Int8Array, n: number, clue: number[]): number {
    this.work++;
    if (this.work > this.workCap) throw BUDGET_OUT;
    return this.lineSolver.solve(cells, n, clue);
  }

  /**
   * Propagate queued lines to a fixed point. `changed` holds the
   * cells that changed since the grid was last at a fixed point; only
   * their lines are re-solved. Null queues every line (first call on
   * a fresh grid). Returns SOLVED, STUCK, or CONTRADICTION.
   */
  private propagate(grid: Int8Array, changed: number[] | null): number {
    const w = this.width;
    const h = this.height;
    const rowQ: number[] = [];
    const colQ: number[] = [];
    const rowInQ = new Uint8Array(h);
    const colInQ = new Uint8Array(w);
    if (changed === null) {
      for (let y = 0; y < h; y++) {
        rowInQ[y] = 1;
        rowQ.push(y);
      }
      for (let x = 0; x < w; x++) {
        colInQ[x] = 1;
        colQ.push(x);
      }
    } else {
      for (const cell of changed) {
        const y = Math.floor(cell / w);
        const x = cell % w;
        if (rowInQ[y] === 0) {
          rowInQ[y] = 1;
          rowQ.push(y);
        }
        if (colInQ[x] === 0) {
          colInQ[x] = 1;
          colQ.push(x);
        }
      }
    }
    let unknown = 0;
    for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) unknown++;

    while (rowQ.length > 0 || colQ.length > 0) {
      while (rowQ.length > 0) {
        const y = rowQ.pop()!;
        rowInQ[y] = 0;
        const buf = this.lineBuf;
        for (let x = 0; x < w; x++) buf[x] = grid[y * w + x]!;
        const r = this.solveLine(buf, w, this.rows[y]!);
        if (r === -1) return CONTRADICTION;
        if (r === 1) {
          for (let x = 0; x < w; x++) {
            if (grid[y * w + x] !== buf[x]) {
              if (grid[y * w + x] === UNKNOWN) unknown--;
              grid[y * w + x] = buf[x]!;
              if (colInQ[x] === 0) {
                colInQ[x] = 1;
                colQ.push(x);
              }
            }
          }
        }
      }
      while (colQ.length > 0) {
        const x = colQ.pop()!;
        colInQ[x] = 0;
        const buf = this.lineBuf;
        for (let y = 0; y < h; y++) buf[y] = grid[y * w + x]!;
        const r = this.solveLine(buf, h, this.cols[x]!);
        if (r === -1) return CONTRADICTION;
        if (r === 1) {
          for (let y = 0; y < h; y++) {
            if (grid[y * w + x] !== buf[y]) {
              if (grid[y * w + x] === UNKNOWN) unknown--;
              grid[y * w + x] = buf[y]!;
              if (rowInQ[y] === 0) {
                rowInQ[y] = 1;
                rowQ.push(y);
              }
            }
          }
        }
      }
    }
    return unknown === 0 ? SOLVED : STUCK;
  }

  /** Count the unknown cells of a row or column. */
  private unknownInLine(grid: Int8Array, isRow: boolean, index: number): number {
    const w = this.width;
    const h = this.height;
    let c = 0;
    if (isRow) {
      for (let x = 0; x < w; x++) if (grid[index * w + x] === UNKNOWN) c++;
    } else {
      for (let y = 0; y < h; y++) if (grid[y * w + index] === UNKNOWN) c++;
    }
    return c;
  }

  /** Copy a row or column into the line buffer; returns its length. */
  private readLine(grid: Int8Array, isRow: boolean, index: number): number {
    const w = this.width;
    const h = this.height;
    const buf = this.lineBuf;
    if (isRow) {
      for (let x = 0; x < w; x++) buf[x] = grid[index * w + x]!;
      return w;
    }
    for (let y = 0; y < h; y++) buf[y] = grid[y * w + index]!;
    return h;
  }

  /**
   * Placement counts for every undecided line, capped at BRANCH_CAP
   * + 1. A count of -1 marks a contradictory line. Counts are the
   * shared currency of probing and branching: they say which lines
   * are closest to decided.
   */
  private lineCounts(grid: Int8Array): { rowCounts: number[]; colCounts: number[] } {
    const w = this.width;
    const h = this.height;
    const rowCounts: number[] = new Array(h).fill(0);
    const colCounts: number[] = new Array(w).fill(0);
    for (let y = 0; y < h; y++) {
      if (this.unknownInLine(grid, true, y) === 0) continue;
      const n = this.readLine(grid, true, y);
      const found = this.lineSolver.placements(this.lineBuf, n, this.rows[y]!, BRANCH_CAP);
      this.work += 2;
      if (this.work > this.workCap) throw BUDGET_OUT;
      rowCounts[y] = found === null ? -1 : found.length;
    }
    for (let x = 0; x < w; x++) {
      if (this.unknownInLine(grid, false, x) === 0) continue;
      const n = this.readLine(grid, false, x);
      const found = this.lineSolver.placements(this.lineBuf, n, this.cols[x]!, BRANCH_CAP);
      this.work += 2;
      if (this.work > this.workCap) throw BUDGET_OUT;
      colCounts[x] = found === null ? -1 : found.length;
    }
    return { rowCounts, colCounts };
  }

  /**
   * Probe undecided cells: try each filled and empty, each with
   * propagation on a copy. A value that contradicts forces the other
   * value (the surviving trial grid is adopted whole); when both
   * values stay consistent, the cells both trials decide the same
   * way are forced as well (their consensus). Candidates are the
   * unknown cells of the most-constrained lines first, capped at
   * maxCells per round; rounds repeat while any cell is forced.
   * Mutates grid. Returns SOLVED, STUCK, or CONTRADICTION.
   */
  private probe(grid: Int8Array, maxCells: number): number {
    const w = this.width;
    const h = this.height;
    const total = w * h;
    for (let round = 0; round < PROBE_ROUNDS; round++) {
      const { rowCounts, colCounts } = this.lineCounts(grid);
      for (let y = 0; y < h; y++) if (rowCounts[y] === -1) return CONTRADICTION;
      for (let x = 0; x < w; x++) if (colCounts[x] === -1) return CONTRADICTION;
      const lines: { isRow: boolean; index: number; count: number }[] = [];
      for (let y = 0; y < h; y++) if (rowCounts[y]! > 0) lines.push({ isRow: true, index: y, count: rowCounts[y]! });
      for (let x = 0; x < w; x++) if (colCounts[x]! > 0) lines.push({ isRow: false, index: x, count: colCounts[x]! });
      lines.sort((a, b) => a.count - b.count);
      const candidates: number[] = [];
      const seen = new Uint8Array(total);
      for (const ln of lines) {
        if (candidates.length >= maxCells) break;
        if (ln.isRow) {
          for (let x = 0; x < w; x++) {
            const cell = ln.index * w + x;
            if (grid[cell] === UNKNOWN && seen[cell] === 0) {
              seen[cell] = 1;
              candidates.push(cell);
            }
          }
        } else {
          for (let y = 0; y < h; y++) {
            const cell = y * w + ln.index;
            if (grid[cell] === UNKNOWN && seen[cell] === 0) {
              seen[cell] = 1;
              candidates.push(cell);
            }
          }
        }
      }
      let moved = false;
      for (const cell of candidates) {
        if (grid[cell] !== UNKNOWN) continue;
        const g2 = grid.slice();
        g2[cell] = FILLED;
        const r2 = this.propagate(g2, [cell]);
        if (r2 === SOLVED) {
          grid.set(g2);
          return SOLVED;
        }
        const g3 = grid.slice();
        g3[cell] = EMPTY;
        const r3 = this.propagate(g3, [cell]);
        if (r3 === SOLVED) {
          grid.set(g3);
          return SOLVED;
        }
        if (r2 === CONTRADICTION && r3 === CONTRADICTION) return CONTRADICTION;
        if (r2 === CONTRADICTION) {
          grid.set(g3);
          moved = true;
          continue;
        }
        if (r3 === CONTRADICTION) {
          grid.set(g2);
          moved = true;
          continue;
        }
        const changedCells: number[] = [];
        for (let i = 0; i < total; i++) {
          if (grid[i] === UNKNOWN && g2[i] !== UNKNOWN && g2[i] === g3[i]) {
            grid[i] = g2[i];
            changedCells.push(i);
          }
        }
        if (changedCells.length > 0) {
          moved = true;
          const r = this.propagate(grid, changedCells);
          if (r === CONTRADICTION) return CONTRADICTION;
          if (r === SOLVED) return SOLVED;
        }
      }
      if (!moved) return STUCK;
    }
    return STUCK;
  }

  /** Write one placement into its line of the grid; returns changed cells. */
  private applyPlacement(grid: Int8Array, isRow: boolean, index: number, placement: Int8Array): number[] {
    const w = this.width;
    const h = this.height;
    const changed: number[] = [];
    if (isRow) {
      for (let x = 0; x < w; x++) {
        const cell = index * w + x;
        if (grid[cell] !== placement[x]) {
          grid[cell] = placement[x]!;
          changed.push(cell);
        }
      }
    } else {
      for (let y = 0; y < h; y++) {
        const cell = y * w + index;
        if (grid[cell] !== placement[y]) {
          grid[cell] = placement[y]!;
          changed.push(cell);
        }
      }
    }
    return changed;
  }

  /** Remember the most-decided grid seen, for the budget fallback. */
  private noteBest(grid: Int8Array): void {
    const total = this.width * this.height;
    let u = 0;
    for (let i = 0; i < total; i++) if (grid[i] === UNKNOWN) u++;
    if (u < this.bestUnknown) {
      this.bestUnknown = u;
      this.bestGrid = grid.slice();
    }
  }

  /**
   * Depth-first search. `grid` is this node's working copy (already
   * owned by the caller); `changed` seeds the first propagation.
   * Returns a solved grid, or null when this subtree has no solution
   * (or the work budget ran out -- the caller cannot tell, and the
   * top level falls back to the best grid seen either way).
   */
  private search(grid: Int8Array, changed: number[] | null, depth: number): Int8Array | null {
    this.nodes++;
    let r = this.propagate(grid, changed);
    if (r === SOLVED) return grid;
    if (r === CONTRADICTION) return null;
    this.noteBest(grid);
    if (depth <= PROBE_MAX_DEPTH) {
      const maxCells = depth === 0 ? this.width * this.height : PROBE_CELLS_DEEP;
      const pr = this.probe(grid, maxCells);
      if (pr === SOLVED) return grid;
      if (pr === CONTRADICTION) return null;
      this.noteBest(grid);
    }
    // Branch on the line with the fewest valid placements (>= 2).
    const { rowCounts, colCounts } = this.lineCounts(grid);
    let branchIsRow = true;
    let branchIndex = -1;
    let branchCount = Infinity;
    for (let y = 0; y < this.height; y++) {
      const c = rowCounts[y]!;
      if (c === -1) return null;
      if (c >= 2 && c <= BRANCH_CAP && c < branchCount) {
        branchCount = c;
        branchIsRow = true;
        branchIndex = y;
      }
    }
    for (let x = 0; x < this.width; x++) {
      const c = colCounts[x]!;
      if (c === -1) return null;
      if (c >= 2 && c <= BRANCH_CAP && c < branchCount) {
        branchCount = c;
        branchIsRow = false;
        branchIndex = x;
      }
    }
    if (branchIndex >= 0) {
      const n = this.readLine(grid, branchIsRow, branchIndex);
      const clue = branchIsRow ? this.rows[branchIndex]! : this.cols[branchIndex]!;
      const options = this.lineSolver.placements(this.lineBuf, n, clue, BRANCH_CAP);
      if (options === null) return null;
      for (const option of options) {
        const child = grid.slice();
        const childChanged = this.applyPlacement(child, branchIsRow, branchIndex, option);
        const solved = this.search(child, childChanged, depth + 1);
        if (solved !== null) return solved;
      }
      return null;
    }
    // Fallback: the unknown cell whose row and column together are
    // closest to decided (smallest product of placement counts).
    let cell = -1;
    let bestScore = Infinity;
    for (let i = 0; i < this.width * this.height; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const y = Math.floor(i / this.width);
      const x = i % this.width;
      const score = Math.max(1, rowCounts[y]!) * Math.max(1, colCounts[x]!);
      if (score < bestScore) {
        bestScore = score;
        cell = i;
      }
    }
    if (cell < 0) return grid;
    for (const value of [FILLED, EMPTY]) {
      const child = grid.slice();
      child[cell] = value;
      const solved = this.search(child, [cell], depth + 1);
      if (solved !== null) return solved;
    }
    return null;
  }

  /**
   * Solve the puzzle. Returns a full grid; when the work budget runs
   * out mid-search, returns the most decided grid reached (never
   * null, never all-empty unless nothing was ever decided).
   */
  solve(): Int8Array {
    const grid = new Int8Array(this.width * this.height);
    try {
      const solved = this.search(grid, null, 0);
      if (solved !== null) return solved;
    } catch (e) {
      if (e !== BUDGET_OUT) throw e;
    }
    if (this.bestGrid !== null) return this.bestGrid;
    return grid;
  }
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    const solver = new PuzzleSolver(puzzle);
    const grid = solver.solve();
    const lines: string[] = [];
    for (let y = 0; y < puzzle.height; y++) {
      let row = '';
      for (let x = 0; x < puzzle.width; x++) {
        row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
      }
      lines.push(row);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
