// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
// Written from scratch: exact line solving by forward/backward DP,
// propagation to a fixpoint, probing, and fail-first depth-first search.
// Deterministic: the only cutoff is a count of line solves, never the clock.
// Reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt.
import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budgets, counted in line solves (never wall clock).
// Calibrated on the practice set: the six smaller puzzles need ~83k work
// total (~1.3 s); a 60-70 puzzle burns its whole budget unsolved, so the
// global budget caps the set near ~13 s on this machine (grader may be slower;
// the 60 s wall must never be approached).
const PER_PUZZLE_BUDGET = 200000;
const GLOBAL_BUDGET = 600000;
// Probing caps per probe() call: a work allowance (line solves), not a cell
// count — a probe must finish full passes over the unknown cells to work.
const PROBE_WORK_ALLOWANCE = 120000;
const PROBE_MAX_PASSES = 10;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const width = Number(parts[0]);
  const height = Number(parts[1]);
  const clue = (l: string): number[] => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  const cols: number[][] = [];
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  work = 0;
  budget: number;
  aborted = false;
  solution: Int8Array | null = null;
  // Branch hint from the last probe(): the unknown cell whose two trials
  // disagreed most (its value decides the most downstream cells), and the
  // value whose trial left fewer unknowns (try the more constrained side first).
  branchHint = -1;
  branchHintValue = FILLED;
  // Adaptive probing: probing is powerful when the root probe moves cells
  // (i005-class) and nearly useless when it does not (i007-class, where a
  // full probe costs ~40k work for ~1 cell). If the root probe barely moves
  // anything, deeper nodes skip probing and branch cheaply instead.
  probeEnabled = true;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  // Scratch for the line DP, sized once for the longest line / longest clue.
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fillMark: Int32Array;

  constructor(p: Puzzle, budget: number) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.budget = budget;
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    const maxLen = Math.max(p.width, p.height);
    let maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > maxK) maxK = c.length;
    this.fwd = new Uint8Array((maxK + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxK + 1) * (maxLen + 2));
    this.emptyBefore = new Int32Array(maxLen + 1);
    this.filledBefore = new Int32Array(maxLen + 1);
    this.fillMark = new Int32Array(maxLen + 1);
  }

  /**
   * One line solved exactly. `line` holds UNKNOWN/FILLED/EMPTY per cell,
   * `clue` the block lengths. Writes the cells every consistent placement
   * agrees on into `out` (UNKNOWN where placements disagree). Returns false
   * when no placement fits (contradiction).
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const eb = this.emptyBefore;
    const fb = this.filledBefore;
    eb[0] = 0;
    fb[0] = 0;
    for (let i = 0; i < L; i++) {
      eb[i + 1] = eb[i]! + (line[i] === EMPTY ? 1 : 0);
      fb[i + 1] = fb[i]! + (line[i] === FILLED ? 1 : 0);
    }
    // fwd[j][i]: the first j blocks fit in [0, i).
    const W1 = L + 1;
    const fwd = this.fwd;
    for (let i = 0; i <= L; i++) fwd[i] = fb[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) fwd[j * W1] = 0; // no block fits in an empty prefix
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && eb[i]! - eb[s]! === 0) {
            if (j === 1) ok = fwd[s] === 1;
            else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
          }
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    // bwd[j][i]: blocks j..k-1 fit in [i, L).
    const W2 = L + 2;
    const bwd = this.bwd;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = fb[L]! - fb[i]! === 0 ? 1 : 0;
    for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0; // remaining blocks fit in no suffix
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && eb[e]! - eb[i]! === 0) {
            if (j === k - 1) ok = bwd[k * W2 + e] === 1;
            else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }
    // Mark every cell some consistent placement fills.
    const fm = this.fillMark;
    for (let i = 0; i <= L; i++) fm[i] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (eb[s + len]! - eb[s]! !== 0) continue;
        const left = j === 0
          ? fwd[s] === 1
          : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fm[s]!++;
        fm[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fm[c]!;
      const canFill = run > 0;
      let canEmpty = false;
      if (line[c] !== FILLED) {
        for (let j = 0; j <= k; j++) {
          if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
            canEmpty = true;
            break;
          }
        }
      }
      if (!canFill && !canEmpty) return false;
      out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
    }
    return true;
  }

  /** Line solving to a fixpoint on `grid` (changed in place), from the dirty lines given. */
  propagate(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): Status {
    const { W, H } = this;
    for (;;) {
      let changed = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        let unk = 0;
        for (let x = 0; x < W; x++) {
          const v = grid[y * W + x]!;
          this.rowBuf[x] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > this.budget) {
          this.aborted = true;
          return 'budget';
        }
        if (!this.solveLine(this.rowBuf, this.rows[y]!, this.rowOut)) return 'contradiction';
        for (let x = 0; x < W; x++) {
          const nv = this.rowOut[x]!;
          if (nv !== UNKNOWN && nv !== this.rowBuf[x]) {
            grid[y * W + x] = nv;
            colDirty[x] = 1;
            changed = true;
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        let unk = 0;
        for (let y = 0; y < H; y++) {
          const v = grid[y * W + x]!;
          this.colBuf[y] = v;
          if (v === UNKNOWN) unk++;
        }
        if (unk === 0) continue;
        if (++this.work > this.budget) {
          this.aborted = true;
          return 'budget';
        }
        if (!this.solveLine(this.colBuf, this.cols[x]!, this.colOut)) return 'contradiction';
        for (let y = 0; y < H; y++) {
          const nv = this.colOut[y]!;
          if (nv !== UNKNOWN && nv !== this.colBuf[y]) {
            grid[y * W + x] = nv;
            rowDirty[y] = 1;
            changed = true;
          }
        }
      }
      if (!changed) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  /** Whether a fully decided grid satisfies every clue. */
  verify(grid: Int8Array): boolean {
    const { W, H } = this;
    for (let y = 0; y < H; y++) {
      const runs: number[] = [];
      let r = 0;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === FILLED) r++;
        else if (r > 0) {
          runs.push(r);
          r = 0;
        }
      }
      if (r > 0) runs.push(r);
      if (!sameClue(runs, this.rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      const runs: number[] = [];
      let r = 0;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === FILLED) r++;
        else if (r > 0) {
          runs.push(r);
          r = 0;
        }
      }
      if (r > 0) runs.push(r);
      if (!sameClue(runs, this.cols[x]!)) return false;
    }
    return true;
  }

  /** Line solving with one cell set, on a copy: the copy and its status. */
  trial(grid: Int8Array, cell: number, value: number): { status: Status; grid: Int8Array } {
    const g = grid.slice();
    g[cell] = value;
    const rd = new Uint8Array(this.H);
    const cd = new Uint8Array(this.W);
    rd[(cell / this.W) | 0] = 1;
    cd[cell % this.W] = 1;
    const status = this.propagate(g, rd, cd);
    return { status, grid: g };
  }

  /**
   * Probing on `grid` (changed in place): every unknown cell tried filled and
   * empty; a value that contradicts is ruled out, and the cells both trials
   * agree on are set. Repeats while a pass moves something. Bounded by a work
   * allowance for this call, never by a cell count: a probe must finish full
   * passes over the unknown cells to work. Also records the branch hint: the
   * cell whose two trials disagreed most (its value decides the most cells).
   */
  probe(grid: Int8Array): Status {
    const { W, H } = this;
    const workLimit = this.work + PROBE_WORK_ALLOWANCE;
    this.branchHint = -1;
    this.branchHintValue = FILLED;
    let bestDisagree = -1;
    for (let pass = 0; pass < PROBE_MAX_PASSES; pass++) {
      let changed = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (this.aborted || this.work > workLimit) return 'stuck';
        if (grid[cell] !== UNKNOWN) continue;
        const a = this.trial(grid, cell, FILLED);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        if (a.status === 'budget') return 'budget';
        const b = this.trial(grid, cell, EMPTY);
        if (b.status === 'solved') {
          grid.set(b.grid);
          return 'solved';
        }
        if (b.status === 'budget') return 'budget';
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
        if (a.status === 'contradiction') {
          grid.set(b.grid);
          changed = true;
        } else if (b.status === 'contradiction') {
          grid.set(a.grid);
          changed = true;
        } else {
          const rd = new Uint8Array(H);
          const cd = new Uint8Array(W);
          let any = false;
          let disagree = 0;
          let unkA = 0;
          let unkB = 0;
          for (let i = 0; i < grid.length; i++) {
            if (a.grid[i] !== b.grid[i]) disagree++;
            if (a.grid[i] === UNKNOWN) unkA++;
            if (b.grid[i] === UNKNOWN) unkB++;
            if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
              grid[i] = a.grid[i]!;
              rd[(i / W) | 0] = 1;
              cd[i % W] = 1;
              any = true;
            }
          }
          if (disagree > bestDisagree) {
            bestDisagree = disagree;
            this.branchHint = cell;
            this.branchHintValue = unkA <= unkB ? FILLED : EMPTY;
          }
          if (any) {
            const st = this.propagate(grid, rd, cd);
            if (st !== 'stuck') return st;
            changed = true;
          }
        }
      }
      if (!changed) return 'stuck';
    }
    return 'stuck';
  }

  /** The unknown cell to branch on: the first unknown cell of the line with the fewest unknown cells. */
  branchCell(grid: Int8Array): number {
    const { W, H } = this;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    return best;
  }

  /** Depth-first search: propagate, probe, then branch on one cell. */
  visit(grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array, depth = 0): boolean {
    if (this.aborted) return false;
    const st = this.propagate(grid, rowDirty, colDirty);
    if (st === 'solved') {
      this.solution = grid;
      return true;
    }
    if (st !== 'stuck') return false;
    let pst: Status = 'stuck';
    if (depth === 0 || this.probeEnabled) {
      const before = countUnknown(grid);
      pst = this.probe(grid);
      if (depth === 0 && pst === 'stuck') {
        // Root probe barely moved anything: probing is useless here, so
        // deeper nodes skip it and spend the budget on cheap branching.
        const after = countUnknown(grid);
        if (before - after < Math.max(10, before * 0.02)) this.probeEnabled = false;
      }
    } else {
      this.branchHint = -1;
    }
    if (pst === 'solved') {
      this.solution = grid;
      return true;
    }
    if (pst !== 'stuck') return false;
    const hinted = this.branchHint >= 0 && grid[this.branchHint] === UNKNOWN;
    const cell = hinted ? this.branchHint : this.branchCell(grid);
    if (cell < 0) return false;
    const firstValue = hinted ? this.branchHintValue : FILLED;
    const secondValue = firstValue === FILLED ? EMPTY : FILLED;
    for (const v of [firstValue, secondValue]) {
      const g = grid.slice();
      g[cell] = v;
      const rd = new Uint8Array(this.H);
      const cd = new Uint8Array(this.W);
      rd[(cell / this.W) | 0] = 1;
      cd[cell % this.W] = 1;
      if (this.visit(g, rd, cd, depth + 1)) return true;
      if (this.aborted) return false;
    }
    return false;
  }

  /** Solve the puzzle; returns the best-known grid (solved when possible). */
  solve(): Int8Array {
    const grid = new Int8Array(this.W * this.H);
    const rd = new Uint8Array(this.H).fill(1);
    const cd = new Uint8Array(this.W).fill(1);
    this.visit(grid, rd, cd, 0);
    return this.solution ?? grid;
  }
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort().filter((id) => {
    try {
      return statSync(join(INPUT_DIR, id)).isDirectory();
    } catch {
      return false;
    }
  });
  const puzzles: { id: string; puzzle: Puzzle }[] = [];
  for (const id of ids) {
    try {
      const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
      puzzles.push({ id, puzzle: parsePuzzle(text) });
    } catch {
      // Unreadable instance: its size is unknown, so nothing can be written.
    }
  }
  // Smallest first: cheap puzzles banked before the big ones spend the budget.
  puzzles.sort(
    (a, b) =>
      a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height ||
      (a.id < b.id ? -1 : 1),
  );
  let globalLeft = GLOBAL_BUDGET;
  for (const { id, puzzle } of puzzles) {
    let grid: Int8Array;
    try {
      const budget = Math.max(0, Math.min(PER_PUZZLE_BUDGET, globalLeft));
      const solver = new Solver(puzzle, budget);
      grid = solver.solve();
      globalLeft -= solver.work;
      if (globalLeft < 0) globalLeft = 0;
    } catch {
      grid = new Int8Array(puzzle.width * puzzle.height);
    }
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
  }
}

main();
