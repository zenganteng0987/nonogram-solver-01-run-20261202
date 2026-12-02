// Nonogram solver, written from scratch for this bounty.
// Method: exact line solving by dynamic programming over block placements,
// iterated to a fixed point across rows and columns, probing (try each
// undecided cell with propagation; a value that contradicts forces the
// opposite), then iterative depth-first search that branches on
// whole-line placements: at a stuck node the line with the fewest valid
// placements is chosen and each of its placements is tried in turn, so
// one branch decides an entire line and propagation cascades. A
// single-cell branch is kept only as a fallback for lines with too many
// placements to enumerate. No clock is read and the search budget is
// counted in work units, so two runs on the same input produce
// byte-identical output.
// Node 22, built-in modules only, no network.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets per puzzle. Exhausting one falls back to
// the best-effort grid below instead of timing out.
const MAX_NODES_PER_PUZZLE = 20000;
const MAX_PLACEMENT_WORK_PER_PUZZLE = 150000;
const MAX_PROBE_WORK_PER_PUZZLE = 80000;
// Search budget by how much the root probe decided: a puzzle probing
// leaves mostly undecided is beyond exact search in the wall budget,
// so it gets only a token search and the run moves on instead of
// burning the whole set's wall on it.
const NODE_BUDGET_HIGH = 20000;
const NODE_BUDGET_MID = 5000;
const NODE_BUDGET_LOW = 300;
// A line with more placements than this is not branched on directly.
const PLACEMENT_CAP = 16;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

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
 * A block starting at s is placeable when the blocks before it fit with
 * an empty separator (closed prefix), its cells hold no known empty, and
 * the blocks after it fit with an empty separator (closed suffix).
 * Scratch buffers are reused across calls so the search allocates
 * almost nothing per line.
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
   * Enumerate the line's valid placements (full FILLED/EMPTY patterns),
   * stopping after cap + 1 so a caller can tell "too many" from the
   * count. Returns null only when the line is contradictory.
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

interface Frame {
  grid: Int8Array;
  kind: number; // 0 = single cell, 1 = whole line
  cell: number;
  stage: number; // cell frames: 0 = FILLED tried, 1 = EMPTY tried
  isRow: boolean;
  lineIndex: number;
  placements: Int8Array[];
  next: number; // line frames: placement currently applied
}

/** Solver for one puzzle: propagation queue plus iterative DFS. */
class PuzzleSolver {
  private width: number;
  private height: number;
  private rows: number[][];
  private cols: number[][];
  private lineSolver: LineSolver;
  private lineBuf: Int8Array;
  private nodes = 0;
  private placementWork = 0;
  private probeWork = 0;
  private nodeBudget = MAX_NODES_PER_PUZZLE;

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
  }

  /**
   * Propagate queued lines to a fixed point. `changed` holds the cells
   * that changed since the grid was last at a fixed point; only their
   * lines are re-solved. Null queues every line (first call on a fresh
   * grid). Returns SOLVED, STUCK, or CONTRADICTION.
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
        const r = this.lineSolver.solve(buf, w, this.rows[y]!);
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
        const r = this.lineSolver.solve(buf, h, this.cols[x]!);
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

  /** Copy a row or column into the line buffer. */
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
   * Probe every undecided cell: try it filled and empty, each with
   * propagation on a copy. A value that contradicts forces the other
   * value, and the whole trial grid of the surviving value is adopted.
   * When both values stay consistent, the cells both trials decide the
   * same way are forced as well (their consensus), and the grid is
   * propagated again. Repeats while any cell is forced. Returns SOLVED
   * with the solved grid, STUCK when no cell was forced, or
   * CONTRADICTION when the grid itself is contradictory. Probing is
   * bounded by a work budget; when it runs out the grid is left as is
   * and the search branches instead.
   */
  private probe(grid: Int8Array): { status: number; solvedGrid: Int8Array | null } {
    const w = this.width;
    const h = this.height;
    const total = w * h;
    for (;;) {
      let moved = false;
      for (let cell = 0; cell < total; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.probeWork > MAX_PROBE_WORK_PER_PUZZLE) return { status: STUCK, solvedGrid: null };
        const g2 = grid.slice();
        g2[cell] = FILLED;
        this.probeWork++;
        const r2 = this.propagate(g2, [cell]);
        if (r2 === SOLVED) return { status: SOLVED, solvedGrid: g2 };
        const g3 = grid.slice();
        g3[cell] = EMPTY;
        this.probeWork++;
        const r3 = this.propagate(g3, [cell]);
        if (r3 === SOLVED) return { status: SOLVED, solvedGrid: g3 };
        if (r2 === CONTRADICTION && r3 === CONTRADICTION) {
          return { status: CONTRADICTION, solvedGrid: null };
        }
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
          if (r === CONTRADICTION) return { status: CONTRADICTION, solvedGrid: null };
          if (r === SOLVED) return { status: SOLVED, solvedGrid: grid };
        }
      }
      if (!moved) return { status: STUCK, solvedGrid: null };
    }
  }

  /**
   * Branch choice: the line with the fewest valid placements (2..cap),
   * which decides the most per branch. Falls back to a single cell of
   * the most-constrained line when every line has too many placements.
   */
  private pickBranch(
    grid: Int8Array,
  ): { isLine: true; isRow: boolean; index: number; placements: Int8Array[] } | { isLine: false; cell: number } {
    const w = this.width;
    const h = this.height;
    let best: { isRow: boolean; index: number; placements: Int8Array[] } | null = null;
    let bestCount = Infinity;
    // Only lines close to the most-constrained one are worth enumerating:
    // a line with many unknowns almost always has many placements.
    let minUnknown = Infinity;
    for (let y = 0; y < h; y++) {
      const c = this.unknownInLine(grid, true, y);
      if (c > 0 && c < minUnknown) minUnknown = c;
    }
    for (let x = 0; x < w; x++) {
      const c = this.unknownInLine(grid, false, x);
      if (c > 0 && c < minUnknown) minUnknown = c;
    }
    const consider = (isRow: boolean, index: number): void => {
      const unknowns = this.unknownInLine(grid, isRow, index);
      if (unknowns === 0 || unknowns > minUnknown + 5) return;
      const n = this.readLine(grid, isRow, index);
      const clue = isRow ? this.rows[index]! : this.cols[index]!;
      const found = this.lineSolver.placements(this.lineBuf, n, clue, PLACEMENT_CAP);
      if (found === null) return;
      this.placementWork += found.length;
      if (found.length > 1 && found.length <= PLACEMENT_CAP && found.length < bestCount) {
        bestCount = found.length;
        best = { isRow, index, placements: found };
      }
    };
    for (let y = 0; y < h; y++) consider(true, y);
    for (let x = 0; x < w; x++) consider(false, x);
    if (best !== null) return { isLine: true, ...best };
    // Fallback: first unknown cell of the most-constrained line.
    let bestLine = -1;
    let bestIsRow = true;
    bestCount = Infinity;
    for (let y = 0; y < h; y++) {
      const c = this.unknownInLine(grid, true, y);
      if (c > 0 && c < bestCount) {
        bestCount = c;
        bestLine = y;
        bestIsRow = true;
        if (c === 1) break;
      }
    }
    for (let x = 0; x < w; x++) {
      const c = this.unknownInLine(grid, false, x);
      if (c > 0 && c < bestCount) {
        bestCount = c;
        bestLine = x;
        bestIsRow = false;
        if (c === 1) break;
      }
    }
    let cell = -1;
    if (bestIsRow) {
      for (let x = 0; x < w; x++) {
        if (grid[bestLine * w + x] === UNKNOWN) {
          cell = bestLine * w + x;
          break;
        }
      }
    } else {
      for (let y = 0; y < h; y++) {
        if (grid[y * w + bestLine] === UNKNOWN) {
          cell = y * w + bestLine;
          break;
        }
      }
    }
    return { isLine: false, cell };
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

  /** Solve the puzzle. Returns a full grid, or null when a work budget ran out. */
  solve(): Int8Array | null {
    const w = this.width;
    const h = this.height;
    let grid = new Int8Array(w * h);
    const frames: Frame[] = [];
    this.nodes = 0;
    this.placementWork = 0;
    this.probeWork = 0;
    this.nodeBudget = MAX_NODES_PER_PUZZLE;
    let changed: number[] | null = null;
    for (;;) {
      this.nodes++;
      if (this.nodes > this.nodeBudget || this.placementWork > MAX_PLACEMENT_WORK_PER_PUZZLE) {
        return null;
      }
      let r = this.propagate(grid, changed);
      changed = null;
      // Probe only at the root: deeper probing costs more than it prunes
      // on these puzzles, and the root probe is what cracks the
      // crackable ones. The probe's yield also sets this puzzle's
      // search budget (see NODE_BUDGET_* above).
      if (r === STUCK && frames.length === 0) {
        const pr = this.probe(grid);
        if (pr.status === SOLVED) return pr.solvedGrid;
        if (pr.status === CONTRADICTION) r = CONTRADICTION;
        // STUCK: probing applied every cell it could force; the grid is
        // at a fixed point again, so branch below.
        if (r !== CONTRADICTION) {
          let u = 0;
          for (let i = 0; i < w * h; i++) if (grid[i] === UNKNOWN) u++;
          const decided = 1 - u / (w * h);
          this.nodeBudget = decided >= 0.9 ? NODE_BUDGET_HIGH : decided >= 0.3 ? NODE_BUDGET_MID : NODE_BUDGET_LOW;
        }
      }
      if (r === SOLVED) return grid;
      if (r === CONTRADICTION) {
        // Backtrack to the nearest frame with an untried option.
        let frame: Frame | undefined;
        for (;;) {
          frame = frames.pop();
          if (frame === undefined) return null;
          if (frame.kind === 0 && frame.stage === 0) break;
          if (frame.kind === 1 && frame.next + 1 < frame.placements.length) break;
        }
        grid = frame.grid.slice();
        if (frame.kind === 0) {
          grid[frame.cell] = EMPTY;
          frame.stage = 1;
          frames.push(frame);
          changed = [frame.cell];
        } else {
          frame.next++;
          changed = this.applyPlacement(grid, frame.isRow, frame.lineIndex, frame.placements[frame.next]!);
          frames.push(frame);
        }
        continue;
      }
      const branch = this.pickBranch(grid);
      if (branch.isLine) {
        frames.push({
          grid: grid.slice(),
          kind: 1,
          cell: -1,
          stage: 0,
          isRow: branch.isRow,
          lineIndex: branch.index,
          placements: branch.placements,
          next: 0,
        });
        changed = this.applyPlacement(grid, branch.isRow, branch.index, branch.placements[0]!);
      } else {
        if (branch.cell < 0) return grid;
        frames.push({
          grid: grid.slice(),
          kind: 0,
          cell: branch.cell,
          stage: 0,
          isRow: false,
          lineIndex: -1,
          placements: [],
          next: 0,
        });
        grid[branch.cell] = FILLED;
        changed = [branch.cell];
      }
    }
  }
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    const solver = new PuzzleSolver(puzzle);
    const solved = solver.solve();
    const grid = solved ?? new Int8Array(puzzle.width * puzzle.height);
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
