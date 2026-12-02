// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Approach (written from scratch in this session):
//   - Exact line solving: forward/backward reachability DP over block states
//     gives every forced cell of a line, plus a capped count of completions.
//   - Dirty-queue propagation to a fixed point; contradiction -> backtrack.
//   - DFS search. Branching, in order:
//       1. Line branch: the line (row/column) with the fewest completions (>1);
//          if that count is small, branch over each of its placements.
//       2. Cell branch: the unknown cell minimising log(rowCount)+log(colCount),
//          value order by the row's marginal fill probability.
//   - Budgets are deterministic node counts only. The program never reads the
//     wall clock, so two runs produce byte-identical output.
//   - Every puzzle always gets a correctly-sized solution.txt, even if the
//     search budget runs out (best-effort fallback grid).
//
// Node 22, erasable TypeScript only (no enums / namespaces / parameter
// properties). Only node:fs and node:path are used.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

const COUNT_CAP = 1e12;
const ENUM_CAP = 64;

// ---- deterministic node budgets (calibrated on the practice set) ----
// Probing is what solves the small/mid puzzles, so they get a generous
// probe budget; the 60-70 side puzzles do not yield to probing (verified:
// i007-i010 fail even at 100k-200k nodes), so theirs is small and their
// node budget is a bounded gamble. Total worst-case work stays ~15 s local.
function probeBudgetFor(maxSide: number): number {
  if (maxSide <= 30) return 4000;
  if (maxSide <= 50) return 8000;
  return 1500;
}
function nodeBudgetFor(maxSide: number): number {
  if (maxSide <= 30) return 20000;
  if (maxSide <= 50) return 30000;
  return 4000;
}
const GLOBAL_NODE_CAP = 100000;

// ---- probing (pbnsolve-style): try both values of a cell with
// propagation; a contradiction on one side fixes the other, and cells set
// in both branches are consensus. Bounded by a per-puzzle step budget. ----
const PROBE_MAX_DEPTH = 3;
const PROBE_CANDIDATES = 6;

// =====================================================================
// Line definitions: a line is a sequence of blocks; a state is (block j,
// run r) with r cells of block j placed so far (r == 0 means "between
// blocks"). States are numbered consecutively per block.
// =====================================================================

interface LineDef {
  n: number;
  blocks: number[];
  m: number;
  S: number;
  transF: Int32Array; // state -> state after placing a filled cell, or -1
  transE: Int32Array; // state -> state after placing an empty cell, or -1
  start: number;
  end: number;
  endAlt: number; // state where the last block finishes on the final cell, or -1
}

function makeLineDef(n: number, blocks: number[]): LineDef {
  const m = blocks.length;
  const offsets = new Int32Array(m + 1);
  let s = 0;
  for (let j = 0; j < m; j++) {
    offsets[j] = s;
    s += blocks[j] + 1;
  }
  offsets[m] = s;
  s += 1;
  const S = s;
  const transF = new Int32Array(S).fill(-1);
  const transE = new Int32Array(S).fill(-1);
  for (let j = 0; j < m; j++) {
    for (let r = 0; r <= blocks[j]; r++) {
      const st = offsets[j] + r;
      if (r < blocks[j]) transF[st] = offsets[j] + r + 1;
      if (r === 0) transE[st] = st;
      else if (r === blocks[j]) transE[st] = offsets[j + 1];
    }
  }
  const end = offsets[m];
  transE[end] = end;
  const endAlt = m > 0 ? offsets[m - 1] + blocks[m - 1] : -1;
  return { n, blocks, m, S, transF, transE, start: 0, end, endAlt };
}

// =====================================================================
// Exact line solver: forward + backward reachability, capped counts,
// per-cell marginal fill counts on request.
// =====================================================================

interface LineResult {
  feasible: boolean;
  forced: Int8Array; // per cell: 0 unknown, 1 filled, 2 empty
  count: number; // completions, capped at COUNT_CAP
  marginals: Float64Array | null; // per-cell fill probability, or null
}

class LineSolver {
  private F: Uint8Array;
  private Fc: Float64Array;
  private B: Uint8Array;
  private Bc: Float64Array;
  private maxS: number;

  constructor(maxN: number, maxS: number) {
    const size = (maxN + 1) * maxS;
    this.F = new Uint8Array(size);
    this.Fc = new Float64Array(size);
    this.B = new Uint8Array(size);
    this.Bc = new Float64Array(size);
    this.maxS = maxS;
  }

  solve(def: LineDef, known: Int8Array, wantMarginals: boolean): LineResult {
    const { n, S, transF, transE, start, end, endAlt } = def;
    const { F, Fc, B, Bc } = this;
    const span = (n + 1) * S;
    F.fill(0, 0, span);
    Fc.fill(0, 0, span);
    F[start] = 1;
    Fc[start] = 1;
    for (let i = 0; i < n; i++) {
      const k = known[i];
      const base = i * S;
      const nbase = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        if (!F[base + s]) continue;
        const c = Fc[base + s];
        if (k !== EMPTY) {
          const ns = transF[s];
          if (ns >= 0) {
            F[nbase + ns] = 1;
            const v = Fc[nbase + ns] + c;
            Fc[nbase + ns] = v > COUNT_CAP ? COUNT_CAP : v;
          }
        }
        if (k !== FILLED) {
          const ns = transE[s];
          if (ns >= 0) {
            F[nbase + ns] = 1;
            const v = Fc[nbase + ns] + c;
            Fc[nbase + ns] = v > COUNT_CAP ? COUNT_CAP : v;
          }
        }
      }
    }
    // A line may end with its last block finishing on the final cell.
    const endOk = F[n * S + end] || (endAlt >= 0 && F[n * S + endAlt]);
    let total = Fc[n * S + end];
    if (endAlt >= 0) {
      total += Fc[n * S + endAlt];
      if (total > COUNT_CAP) total = COUNT_CAP;
    }
    const forced = new Int8Array(n);
    if (!endOk) {
      return { feasible: false, forced, count: 0, marginals: null };
    }
    B.fill(0, 0, span);
    B[n * S + end] = 1;
    if (endAlt >= 0) B[n * S + endAlt] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const k = known[i];
      const base = i * S;
      const nbase = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        let ok = false;
        if (k !== EMPTY) {
          const ns = transF[s];
          if (ns >= 0 && B[nbase + ns]) ok = true;
        }
        if (!ok && k !== FILLED) {
          const ns = transE[s];
          if (ns >= 0 && B[nbase + ns]) ok = true;
        }
        B[base + s] = ok ? 1 : 0;
      }
    }
    let marginals: Float64Array | null = null;
    if (wantMarginals) {
      Bc.fill(0, 0, span);
      Bc[n * S + end] = 1;
      if (endAlt >= 0) Bc[n * S + endAlt] = 1;
      for (let i = n - 1; i >= 0; i--) {
        const k = known[i];
        const base = i * S;
        const nbase = (i + 1) * S;
        for (let s = 0; s < S; s++) {
          let v = 0;
          if (k !== EMPTY) {
            const ns = transF[s];
            if (ns >= 0) v += Bc[nbase + ns];
          }
          if (k !== FILLED) {
            const ns = transE[s];
            if (ns >= 0) v += Bc[nbase + ns];
          }
          Bc[base + s] = v > COUNT_CAP ? COUNT_CAP : v;
        }
      }
      marginals = new Float64Array(n);
      for (let i = 0; i < n; i++) {
        const base = i * S;
        const nbase = (i + 1) * S;
        let fill = 0;
        // A known cell only admits its own value's transition.
        if (known[i] !== EMPTY) {
          for (let s = 0; s < S; s++) {
            if (!F[base + s]) continue;
            const ns = transF[s];
            if (ns >= 0 && B[nbase + ns]) fill += Fc[base + s] * Bc[nbase + ns];
          }
        }
        marginals[i] = total > 0 ? fill / total : 0.5;
      }
    }
    for (let i = 0; i < n; i++) {
      const base = i * S;
      const nbase = (i + 1) * S;
      let canF = false;
      let canE = false;
      for (let s = 0; s < S; s++) {
        if (!F[base + s]) continue;
        // Gate each transition by the cell's known value: a path that puts
        // the opposite value here contradicts what is already known.
        if (known[i] !== EMPTY) {
          const nsF = transF[s];
          if (nsF >= 0 && B[nbase + nsF]) canF = true;
        }
        if (known[i] !== FILLED) {
          const nsE = transE[s];
          if (nsE >= 0 && B[nbase + nsE]) canE = true;
        }
        if (canF && canE) break;
      }
      if (canF && !canE) forced[i] = FILLED;
      else if (canE && !canF) forced[i] = EMPTY;
    }
    return { feasible: true, forced, count: total, marginals };
  }
}

// =====================================================================
// Placement enumeration for line branching.
// =====================================================================

// Enumerate placements of a line as BigInt masks (bit i = cell i filled),
// consistent with `known`. Stops after cap+1 placements.
function enumeratePlacements(def: LineDef, known: Int8Array, cap: number): bigint[] {
  const { n, blocks, m } = def;
  const out: bigint[] = [];
  // suffixMin[j] = minimum cells needed for blocks j..m-1 (blocks + gaps)
  const suffixMin = new Int32Array(m + 1);
  for (let j = m - 1; j >= 0; j--) {
    suffixMin[j] = suffixMin[j + 1] + blocks[j] + (j + 1 < m ? 1 : 0);
  }
  const rec = (j: number, pos: number, mask: bigint): void => {
    if (out.length > cap) return;
    if (j === m) {
      for (let i = pos; i < n; i++) if (known[i] === FILLED) return;
      out.push(mask);
      return;
    }
    const len = blocks[j];
    const lastStart = n - suffixMin[j];
    for (let start = pos; start <= lastStart; start++) {
      let ok = true;
      for (let i = pos; i < start; i++) {
        if (known[i] === FILLED) { ok = false; break; }
      }
      if (!ok) break; // moving start right only adds filled cells to the gap
      for (let i = start; i < start + len; i++) {
        if (known[i] === EMPTY) { ok = false; break; }
      }
      if (!ok) continue;
      let nmask = mask;
      for (let i = start; i < start + len; i++) nmask |= 1n << BigInt(i);
      rec(j + 1, start + len + 1, nmask);
      if (out.length > cap) return;
    }
  };
  rec(0, 0, 0n);
  return out;
}

// =====================================================================
// One puzzle: propagation + DFS.
// =====================================================================

type Branch =
  | { kind: 'line'; isRow: boolean; idx: number; placements: bigint[] }
  | { kind: 'cell'; idx: number; order: [number, number] };

class Puzzle {
  W: number;
  H: number;
  rowDefs: LineDef[];
  colDefs: LineDef[];
  solver: LineSolver;
  cache: Map<string, LineResult>;
  rowRes: (LineResult | null)[];
  colRes: (LineResult | null)[];
  dirtyR: Uint8Array;
  dirtyC: Uint8Array;
  queue: number[];
  knownBuf: Int8Array;
  nodes: number;
  budget: number;
  exhausted: boolean;
  probeLeft: number;
  probeFixed: number[];
  mark: Uint8Array;

  constructor(W: number, H: number, rowClues: number[][], colClues: number[][]) {
    this.W = W;
    this.H = H;
    this.rowDefs = rowClues.map((c) => makeLineDef(W, c));
    this.colDefs = colClues.map((c) => makeLineDef(H, c));
    let maxS = 1;
    for (const d of this.rowDefs) maxS = Math.max(maxS, d.S);
    for (const d of this.colDefs) maxS = Math.max(maxS, d.S);
    this.solver = new LineSolver(Math.max(W, H), maxS);
    this.cache = new Map();
    this.rowRes = new Array(H).fill(null);
    this.colRes = new Array(W).fill(null);
    this.dirtyR = new Uint8Array(H);
    this.dirtyC = new Uint8Array(W);
    this.queue = [];
    this.knownBuf = new Int8Array(Math.max(W, H));
    this.nodes = 0;
    this.budget = 0;
    this.exhausted = false;
    this.probeLeft = 0;
    this.probeFixed = [];
    this.mark = new Uint8Array(W * H);
  }

  private patternKey(prefix: string, known: Int8Array, n: number): string {
    let key = prefix;
    for (let i = 0; i < n; i++) key += '012'[known[i]];
    return key;
  }

  private solveLineCached(
    prefix: string,
    def: LineDef,
    known: Int8Array,
    wantMarginals: boolean,
  ): LineResult {
    const key = this.patternKey(prefix, known, def.n);
    const hit = this.cache.get(key);
    if (hit && (!wantMarginals || hit.marginals !== null)) return hit;
    const res = this.solver.solve(def, known, wantMarginals);
    if (this.cache.size > 300000) this.cache.clear();
    this.cache.set(key, res);
    return res;
  }

  private markDirty(r: number, c: number): void {
    if (!this.dirtyR[r]) {
      this.dirtyR[r] = 1;
      this.queue.push(r);
    }
    if (!this.dirtyC[c]) {
      this.dirtyC[c] = 1;
      this.queue.push(this.H + c);
    }
  }

  // Propagate to a fixed point. Mutates grid. Returns false on contradiction.
  // `seed` lists the cell indices whose values changed since the grid was
  // last at a fixed point ('all' = every line is dirty); only lines crossing
  // a changed cell are re-solved, which keeps DFS nodes cheap.
  propagate(grid: Int8Array, seed: 'all' | number[]): boolean {
    const { W, H } = this;
    this.queue.length = 0;
    this.dirtyR.fill(0);
    this.dirtyC.fill(0);
    if (seed === 'all') {
      for (let r = 0; r < H; r++) this.markDirty(r, 0);
      for (let c = 0; c < W; c++) this.markDirty(0, c);
    } else {
      for (const idx of seed) this.markDirty(Math.floor(idx / W), idx % W);
    }
    let head = 0;
    while (head < this.queue.length) {
      const id = this.queue[head++];
      if (id < H) {
        const r = id;
        this.dirtyR[r] = 0;
        for (let c = 0; c < W; c++) this.knownBuf[c] = grid[r * W + c];
        const res = this.solveLineCached('r' + r + ':', this.rowDefs[r], this.knownBuf, false);
        if (!res.feasible) return false;
        this.rowRes[r] = res;
        const forced = res.forced;
        for (let c = 0; c < W; c++) {
          const f = forced[c];
          if (f !== UNKNOWN && grid[r * W + c] === UNKNOWN) {
            grid[r * W + c] = f;
            this.markDirty(r, c);
          }
        }
      } else {
        const c = id - H;
        this.dirtyC[c] = 0;
        for (let r = 0; r < H; r++) this.knownBuf[r] = grid[r * W + c];
        const res = this.solveLineCached('c' + c + ':', this.colDefs[c], this.knownBuf, false);
        if (!res.feasible) return false;
        this.colRes[c] = res;
        const forced = res.forced;
        for (let r = 0; r < H; r++) {
          const f = forced[r];
          if (f !== UNKNOWN && grid[r * W + c] === UNKNOWN) {
            grid[r * W + c] = f;
            this.markDirty(r, c);
          }
        }
      }
    }
    return true;
  }

  private chooseBranch(grid: Int8Array): Branch | null {
    const { W, H } = this;
    let bestCount = Infinity;
    let bestIsRow = true;
    let bestIdx = -1;
    for (let r = 0; r < H; r++) {
      const res = this.rowRes[r];
      if (res && res.count > 1 && res.count < bestCount) {
        bestCount = res.count;
        bestIsRow = true;
        bestIdx = r;
      }
    }
    for (let c = 0; c < W; c++) {
      const res = this.colRes[c];
      if (res && res.count > 1 && res.count < bestCount) {
        bestCount = res.count;
        bestIsRow = false;
        bestIdx = c;
      }
    }
    if (bestIdx < 0) return null;
    if (bestCount <= ENUM_CAP) {
      const def = bestIsRow ? this.rowDefs[bestIdx] : this.colDefs[bestIdx];
      const n = def.n;
      if (bestIsRow) {
        for (let c = 0; c < W; c++) this.knownBuf[c] = grid[bestIdx * W + c];
      } else {
        for (let r = 0; r < H; r++) this.knownBuf[r] = grid[r * W + bestIdx];
      }
      const placements = enumeratePlacements(def, this.knownBuf, ENUM_CAP);
      if (placements.length >= 2 && placements.length <= ENUM_CAP) {
        return { kind: 'line', isRow: bestIsRow, idx: bestIdx, placements };
      }
      // Fall through to cell branching if enumeration disagrees with the count.
    }
    // Cell branch: unknown cell minimising log(rowCount) + log(colCount).
    let bestScore = Infinity;
    let bestCell = -1;
    for (let r = 0; r < H; r++) {
      const rc = this.rowRes[r];
      if (!rc) continue;
      const lr = Math.log(rc.count);
      for (let c = 0; c < W; c++) {
        if (grid[r * W + c] !== UNKNOWN) continue;
        const cc = this.colRes[c];
        if (!cc) continue;
        const score = lr + Math.log(cc.count);
        if (score < bestScore) {
          bestScore = score;
          bestCell = r * W + c;
        }
      }
    }
    if (bestCell < 0) return null;
    const r = Math.floor(bestCell / W);
    for (let c = 0; c < W; c++) this.knownBuf[c] = grid[r * W + c];
    const res = this.solveLineCached('r' + r + ':', this.rowDefs[r], this.knownBuf, true);
    const p = res.marginals ? res.marginals[bestCell % W] : 0.5;
    const order: [number, number] = p >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    return { kind: 'cell', idx: bestCell, order };
  }

  private allKnown(grid: Int8Array): boolean {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
    return true;
  }

  // The k most constrained unknown cells (lowest log rowCount + log colCount),
  // row-major order breaking ties.
  private candidateCells(grid: Int8Array, k: number): number[] {
    const { W, H } = this;
    const scored: [number, number][] = [];
    for (let r = 0; r < H; r++) {
      const rc = this.rowRes[r];
      if (!rc) continue;
      const lr = Math.log(rc.count);
      for (let c = 0; c < W; c++) {
        if (grid[r * W + c] !== UNKNOWN) continue;
        const cc = this.colRes[c];
        if (!cc) continue;
        scored.push([lr + Math.log(cc.count), r * W + c]);
      }
    }
    scored.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
    const out: number[] = [];
    for (let i = 0; i < Math.min(k, scored.length); i++) out.push(scored[i][1]);
    return out;
  }

  // Probe the most constrained cells: try both values with propagation.
  // Returns 0 on contradiction, 1 if nothing was fixed, 2 if cells were
  // fixed (listed in this.probeFixed). The grid is mutated only by fixes.
  // NOTE: propagation on the trial copies overwrites this.rowRes/colRes, so
  // they are saved and restored around each trial.
  private probe(grid: Int8Array, maxCands: number): number {
    this.probeFixed.length = 0;
    const cands = this.candidateCells(grid, maxCands);
    let fixedAny = false;
    for (const idx of cands) {
      if (this.probeLeft <= 0) break;
      if (grid[idx] !== UNKNOWN) continue;
      this.probeLeft--;
      // NOTE: each trial's propagation overwrites this.rowRes/colRes, so
      // they are saved and restored around EACH trial. A single save for
      // both trials is wrong: after the first restore the field aliases the
      // saved array, and the second trial would mutate the saved copy.
      const savedR1 = this.rowRes.slice();
      const savedC1 = this.colRes.slice();
      const gF = grid.slice();
      gF[idx] = FILLED;
      const okF = this.propagate(gF, [idx]);
      const setF: number[] = [];
      if (okF) {
        for (let i = 0; i < gF.length; i++) {
          if (gF[i] !== UNKNOWN && grid[i] === UNKNOWN) setF.push(i);
        }
      }
      this.rowRes = savedR1;
      this.colRes = savedC1;
      const savedR2 = this.rowRes.slice();
      const savedC2 = this.colRes.slice();
      const gE = grid.slice();
      gE[idx] = EMPTY;
      const okE = this.propagate(gE, [idx]);
      const setE: number[] = [];
      if (okE) {
        for (let i = 0; i < gE.length; i++) {
          if (gE[i] !== UNKNOWN && grid[i] === UNKNOWN) setE.push(i);
        }
      }
      this.rowRes = savedR2;
      this.colRes = savedC2;
      if (!okF && !okE) return 0;
      if (!okF) {
        grid[idx] = EMPTY;
        this.probeFixed.push(idx);
        fixedAny = true;
        continue;
      }
      if (!okE) {
        grid[idx] = FILLED;
        this.probeFixed.push(idx);
        fixedAny = true;
        continue;
      }
      // Consensus: cells set to the same value in both trials.
      for (const i of setE) this.mark[i] = 1;
      for (const i of setF) {
        if (this.mark[i] && gF[i] === gE[i] && grid[i] === UNKNOWN) {
          grid[i] = gF[i];
          this.probeFixed.push(i);
          fixedAny = true;
        }
      }
      for (const i of setE) this.mark[i] = 0;
    }
    return fixedAny ? 2 : 1;
  }

  // Full probing at the root: test every unknown cell with both values,
  // repeat to a fixed point. Returns false on contradiction.
  private rootProbe(grid: Int8Array): boolean {
    for (;;) {
      if (this.allKnown(grid)) return true;
      if (this.probeLeft <= 0) return true;
      const pr = this.probe(grid, Number.POSITIVE_INFINITY);
      if (pr === 0) return false;
      if (pr === 1) return true;
      if (!this.propagate(grid, this.probeFixed)) return false;
    }
  }

  private dfs(grid: Int8Array, seed: number[], depth: number): Int8Array | null {
    this.nodes++;
    if (this.nodes > this.budget) {
      this.exhausted = true;
      return null;
    }
    if (!this.propagate(grid, seed)) return null;
    for (;;) {
      if (this.allKnown(grid)) return grid;
      if (depth > PROBE_MAX_DEPTH || this.probeLeft <= 0) break;
      const pr = this.probe(grid, PROBE_CANDIDATES);
      if (pr === 0) return null;
      if (pr === 1) break;
      if (!this.propagate(grid, this.probeFixed)) return null;
    }
    if (this.allKnown(grid)) return grid;
    const branch = this.chooseBranch(grid);
    if (!branch) return null;
    if (branch.kind === 'line') {
      const { isRow, idx, placements } = branch;
      const def = isRow ? this.rowDefs[idx] : this.colDefs[idx];
      for (const mask of placements) {
        const g2 = grid.slice();
        const changed: number[] = [];
        if (isRow) {
          for (let i = 0; i < def.n; i++) {
            const at = idx * this.W + i;
            g2[at] = (mask >> BigInt(i)) & 1n ? FILLED : EMPTY;
            changed.push(at);
          }
        } else {
          for (let i = 0; i < def.n; i++) {
            const at = i * this.W + idx;
            g2[at] = (mask >> BigInt(i)) & 1n ? FILLED : EMPTY;
            changed.push(at);
          }
        }
        const found = this.dfs(g2, changed, depth + 1);
        if (found) return found;
        if (this.exhausted) return null;
      }
      return null;
    }
    for (const v of branch.order) {
      const g2 = grid.slice();
      g2[branch.idx] = v;
      const found = this.dfs(g2, [branch.idx], depth + 1);
      if (found) return found;
      if (this.exhausted) return null;
    }
    return null;
  }

  solve(budget: number): Int8Array {
    this.budget = budget;
    this.nodes = 0;
    this.exhausted = false;
    this.probeLeft = probeBudgetFor(Math.max(this.W, this.H));
    const { W, H } = this;
    const base = new Int8Array(W * H);
    if (!this.propagate(base, 'all')) {
      // No valid grid exists from the empty start (cannot happen for a
      // generated puzzle); fall back to an all-empty grid of the right size.
      return new Int8Array(W * H).fill(EMPTY);
    }
    let allKnown = true;
    for (let i = 0; i < base.length; i++) {
      if (base[i] === UNKNOWN) {
        allKnown = false;
        break;
      }
    }
    if (allKnown) return base;
    if (!this.rootProbe(base)) {
      // Root probing found a contradiction (cannot happen for a generated
      // puzzle); fall through to the best-effort fallback below.
      return this.fallbackGrid(base);
    }
    if (this.allKnown(base)) return base;
    const found = this.dfs(base.slice(), [], 0);
    if (found && verifyGrid(this, found)) return found;
    return this.fallbackGrid(base);
  }

  // Best-effort grid: the propagated grid with remaining unknowns filled
  // from each row's marginal fill probability.
  private fallbackGrid(base: Int8Array): Int8Array {
    const { W, H } = this;
    const out = base.slice();
    for (let r = 0; r < H; r++) {
      let hasUnknown = false;
      for (let c = 0; c < W; c++) {
        if (out[r * W + c] === UNKNOWN) {
          hasUnknown = true;
          break;
        }
      }
      if (!hasUnknown) continue;
      for (let c = 0; c < W; c++) this.knownBuf[c] = out[r * W + c];
      const res = this.solveLineCached('r' + r + ':', this.rowDefs[r], this.knownBuf, true);
      const marg = res.marginals;
      for (let c = 0; c < W; c++) {
        if (out[r * W + c] === UNKNOWN) {
          out[r * W + c] = marg && marg[c] >= 0.5 ? FILLED : EMPTY;
        }
      }
    }
    return out;
  }
}

function verifyGrid(p: Puzzle, grid: Int8Array): boolean {
  const { W, H } = p;
  for (let r = 0; r < H; r++) {
    if (!lineMatches(p.rowDefs[r].blocks, grid, r * W, 1, W)) return false;
  }
  for (let c = 0; c < W; c++) {
    if (!lineMatches(p.colDefs[c].blocks, grid, c, W, H)) return false;
  }
  return true;
}

function lineMatches(
  blocks: number[],
  grid: Int8Array,
  start: number,
  step: number,
  n: number,
): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    const v = grid[start + i * step];
    if (v === FILLED) {
      run++;
    } else {
      if (run > 0) {
        if (bi >= blocks.length || blocks[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
  }
  if (run > 0) {
    if (bi >= blocks.length || blocks[bi] !== run) return false;
    bi++;
  }
  return bi === blocks.length;
}

// =====================================================================
// Parsing and driver.
// =====================================================================

function parsePuzzle(text: string): { W: number; H: number; rows: number[][]; cols: number[][] } {
  const lines = text.split('\n');
  const [W, H] = lines[0]!.trim().split(/\s+/).map(Number);
  const parseClue = (line: string | undefined): number[] => {
    const t = (line ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let r = 0; r < H; r++) rows.push(parseClue(lines[1 + r]));
  const cols: number[][] = [];
  for (let c = 0; c < W; c++) cols.push(parseClue(lines[1 + H + c]));
  return { W, H, rows, cols };
}

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  let totalNodes = 0;
  for (const id of ids) {
    try {
      const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
      const { W, H, rows, cols } = parsePuzzle(text);
      const puzzle = new Puzzle(W, H, rows, cols);
      const maxSide = Math.max(W, H);
      let budget = nodeBudgetFor(maxSide);
      const remaining = GLOBAL_NODE_CAP - totalNodes;
      if (budget > remaining) budget = Math.max(0, remaining);
      const grid = puzzle.solve(budget);
      totalNodes += puzzle.nodes;
      const outLines: string[] = [];
      for (let r = 0; r < H; r++) {
        let line = '';
        for (let c = 0; c < W; c++) line += grid[r * W + c] === FILLED ? '#' : '.';
        outLines.push(line);
      }
      mkdirSync(join(O, id), { recursive: true });
      writeFileSync(join(O, id, 'solution.txt'), outLines.join('\n') + '\n');
    } catch {
      // Never leave an instance unanswered: write a best-effort grid.
      try {
        const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
        const { W, H } = parsePuzzle(text);
        const outLines: string[] = [];
        for (let r = 0; r < H; r++) outLines.push('.'.repeat(W));
        mkdirSync(join(O, id), { recursive: true });
        writeFileSync(join(O, id, 'solution.txt'), outLines.join('\n') + '\n');
      } catch {
        // Nothing more can be done for this instance.
      }
    }
  }
}

main();
