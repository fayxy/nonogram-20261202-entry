// Nonogram solver for make.fun's nonogram-solver-01-run-20261202 ($150, 50 places).
//
// Approach, written from scratch in this session:
//   1. Exact line solving: for each row/column, a forward/backward DP over the
//      block placements finds every cell that is the same in all consistent
//      placements. Lines are propagated to a fixed point with a work queue,
//      and propagation is incremental: after one cell changes, only its row
//      and column are re-solved, so a search node costs a few line solves.
//   2. Probing: when propagation stalls, try an unknown cell both ways with
//      propagation on a scratch copy; a side that contradicts rules the other
//      value in. Probing runs at shallow search depth and is work-budgeted.
//   3. Depth-first search: branch on the cell in the most constrained line
//      (fewest consistent placements, from a counting DP) whose fill count is
//      closest to half the placements, FILLED first, with propagation at
//      every node.
//   All budgets count work (line solves, search nodes), never the clock, so
//   the two grading executions produce identical output. No randomness, no
//   clock reads, no files outside /input, /bot and /output, no network.
//   A puzzle the budget cannot finish is still answered with its partial
//   grid (unknowns as '.'), a valid format, so the run never fails outright.
//
// Usage (as the grader runs it): node /bot/main.ts, reading /input/<id>/
// puzzle.txt and writing /output/<id>/solution.txt. Locally:
//   MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (counted, never timed, so the run is deterministic).
// A puzzle the root probe nearly finishes gets a generous search budget; a
// puzzle still thousands of cells short gets a small one, so it cannot eat
// the 60 s wall the other puzzles need.
const MAX_NODES_PER_PUZZLE = 100000; // depth-first search nodes, nearly solved
const MAX_NODES_HARD_PUZZLE = 800; // depth-first search nodes, far from solved
const NEARLY_SOLVED_CELLS = 200; // unknown cells left after root probing
const MAX_LINE_SOLVES_TOTAL = 3000000; // line solves across the whole set
const MAX_PROBES_PER_NODE = 64; // cells probed at one search node
const PROBE_MAX_DEPTH = 3; // probing only at shallow search depth
const PROBE_PASSES = 2; // probing passes per search node
const PROBE_WORK_PER_PUZZLE = 500000; // line solves allowed for root probing
const PROBE_WORK_BIG_PUZZLE = 40000; // root probing on a big puzzle (low yield)
const BIG_PUZZLE_CELLS = 2500; // above this, a puzzle counts as big
const COUNT_CAP = 1000000000; // placement counts are capped here

const state = { nodes: 0, lineSolves: 0, aborted: false };

// ---------------------------------------------------------------- puzzle ---

/** Read puzzle.txt: "W H", then H row clues, then W column clues; "0" = no blocks. */
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/** solution.txt's text for a grid: '#' filled, '.' anything else. */
function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ------------------------------------------------------------ line solver ---

// Scratch buffers, sized once per puzzle and reused by every line solve.
let fwd, bwd, emp, fil, canE, canF, lineBuf, cntF, cntB, fillScratch;

function initScratch(maxLen, maxBlocks) {
  const w = maxLen + 1;
  fwd = new Uint8Array((maxBlocks + 1) * w);
  bwd = new Uint8Array((maxBlocks + 1) * w);
  cntF = new Float64Array((maxBlocks + 1) * w);
  cntB = new Float64Array((maxBlocks + 1) * w);
  emp = new Int32Array(w);
  fil = new Int32Array(w);
  canE = new Uint8Array(maxLen);
  canF = new Uint8Array(maxLen);
  lineBuf = new Int8Array(maxLen);
  fillScratch = new Float64Array(maxLen);
}

function prefixSums(line, L) {
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
  }
}

/**
 * Solve one line exactly. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` its
 * block lengths. Writes the cells forced in every consistent placement into
 * `forced` (UNKNOWN where not forced). Returns false on contradiction.
 */
function solveLine(line, clue, forced) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  prefixSums(line, L);
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  const noFilled = (a, b) => fil[b] - fil[a] === 0;

  // fwd[j*W+i]: first j blocks fit in the first i cells. The fwd/bwd
  // scratch is reused across calls, so the boundary cells this loop does not
  // write (fwd[j][0] for j >= 1, bwd[j][L] for j < k) must be set to 0 here;
  // leaving them stale would invent placements that do not exist.
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1;
        }
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return false;

  // bwd[j*W+i]: blocks j..k-1 fit in cells [i, L). (Boundary: bwd[j][L] = 0
  // for j < k, as above.)
  for (let i = 0; i <= L; i++) bwd[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = bwd[j * W + i + 1] === 1 && line[i] !== FILLED;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
        }
      }
      bwd[j * W + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty if some split of the blocks leaves it out; it can be
  // filled if some block placement covers it.
  canE.fill(0, 0, L);
  for (let j = 0; j <= k; j++) {
    for (let i = 0; i < L; i++) {
      if (line[i] !== FILLED && fwd[j * W + i] === 1 && bwd[j * W + i + 1] === 1) canE[i] = 1;
    }
  }
  canF.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const pre = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!pre) continue;
      const e = s + len;
      const post =
        j === k - 1 ? bwd[k * W + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W + e + 1] === 1;
      if (!post) continue;
      for (let i = s; i < e; i++) canF[i] = 1;
    }
  }
  for (let i = 0; i < L; i++) {
    if (canE[i] === 0 && canF[i] === 0) return false;
    forced[i] = canF[i] === 1 && canE[i] === 0 ? FILLED : canE[i] === 1 && canF[i] === 0 ? EMPTY : UNKNOWN;
  }
  return true;
}

/**
 * Count the consistent placements of a line (capped at COUNT_CAP), and, when
 * wantFill, the number covering each cell (written into fillScratch). Returns
 * the total. Assumes the line is consistent.
 */
function countPlacements(line, clue, wantFill) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  prefixSums(line, L);
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  const noFilled = (a, b) => fil[b] - fil[a] === 0;
  const cap = (v) => (v > COUNT_CAP ? COUNT_CAP : v);

  for (let i = 0; i <= L; i++) cntF[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) cntF[j * W] = 0; // boundary, see solveLine
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let n = line[i - 1] !== FILLED ? cntF[j * W + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) n += cntF[s];
        else if (s >= 1 && line[s - 1] !== FILLED) n += cntF[(j - 1) * W + s - 1];
      }
      cntF[j * W + i] = cap(n);
    }
  }
  const total = cntF[k * W + L];
  if (!wantFill) return total;
  for (let i = 0; i <= L; i++) cntB[k * W + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) cntB[j * W + L] = 0; // boundary, see solveLine
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let n = line[i] !== FILLED ? cntB[j * W + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) n += cntB[k * W + e];
        else if (e < L && line[e] !== FILLED) n += cntB[(j + 1) * W + e + 1];
      }
      cntB[j * W + i] = cap(n);
    }
  }
  fillScratch.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const pre = j === 0 ? cntF[s] : s >= 1 && line[s - 1] !== FILLED ? cntF[j * W + s - 1] : 0;
      if (pre === 0) continue;
      const e = s + len;
      const post =
        j === k - 1 ? cntB[k * W + e] : e < L && line[e] !== FILLED ? cntB[(j + 1) * W + e + 1] : 0;
      if (post === 0) continue;
      const ways = cap(pre * post);
      for (let i = s; i < e; i++) fillScratch[i] = cap(fillScratch[i] + ways);
    }
  }
  return total;
}

// ------------------------------------------------------------ propagation ---

/**
 * Line-solve lines to a fixed point, starting from `seeds` (line ids: rows
 * 0..H-1, columns H+x; null seeds every line). `grid` is edited in place.
 * Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
 */
function propagate(puzzle, grid, seeds, limit = MAX_LINE_SOLVES_TOTAL) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowQ = new Uint8Array(H);
  const colQ = new Uint8Array(W);
  const queue = [];
  const seed = (id) => {
    if (id < H) {
      if (!rowQ[id]) {
        rowQ[id] = 1;
        queue.push(id);
      }
    } else if (!colQ[id - H]) {
      colQ[id - H] = 1;
      queue.push(id);
    }
  };
  if (seeds === null) {
    for (let y = 0; y < H; y++) seed(y);
    for (let x = 0; x < W; x++) seed(H + x);
  } else {
    for (const id of seeds) seed(id);
  }
  const forced = new Int8Array(Math.max(W, H));
  let qi = 0;
  while (qi < queue.length) {
    const id = queue[qi++];
    if (state.lineSolves >= limit) return 'budget';
    if (id < H) {
      const y = id;
      rowQ[y] = 0;
      const off = y * W;
      for (let x = 0; x < W; x++) lineBuf[x] = grid[off + x];
      state.lineSolves++;
      if (!solveLine(lineBuf.subarray(0, W), rows[y], forced)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (forced[x] !== UNKNOWN && grid[off + x] === UNKNOWN) {
          grid[off + x] = forced[x];
          seed(H + x);
        }
      }
    } else {
      const x = id - H;
      colQ[x] = 0;
      for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + x];
      state.lineSolves++;
      if (!solveLine(lineBuf.subarray(0, H), cols[x], forced)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (forced[y] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = forced[y];
          seed(y);
        }
      }
    }
  }
  for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return 'solved';
}

// ---------------------------------------------------------------- probing ---

/** Try setting cell (x, y) to v on a scratch copy; { status, grid }. */
function tryValue(puzzle, grid, x, y, v, limit = MAX_LINE_SOLVES_TOTAL) {
  const copy = grid.slice();
  copy[y * puzzle.width + x] = v;
  const status = propagate(puzzle, copy, [y, puzzle.height + x], limit);
  return { status, grid: copy };
}

/**
 * Probe unknown cells of the given line, one pass: try a cell both ways with
 * propagation. A trial that solves the puzzle wins outright; a trial that
 * contradicts hands the grid to the surviving trial (all it determined);
 * when both trials stand, the cells they agree on are forced. Returns
 * { fixedCells, solved, budget, contradiction }.
 */
function probe(puzzle, grid, cells, maxTries = MAX_PROBES_PER_NODE, limit = MAX_LINE_SOLVES_TOTAL) {
  const { width: W, height: H } = puzzle;
  const fixedCells = [];
  let tried = 0;
  for (const cell of cells) {
    if (tried >= maxTries) break;
    if (grid[cell] !== UNKNOWN) continue;
    if (state.lineSolves >= limit) return { fixedCells, solved: false, budget: true };
    tried++;
    const x = cell % W;
    const y = (cell / W) | 0;
    const a = tryValue(puzzle, grid, x, y, FILLED, limit);
    if (a.status === 'solved') {
      for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN) fixedCells.push(i);
      grid.set(a.grid);
      return { fixedCells, solved: true, budget: false };
    }
    if (a.status === 'budget') return { fixedCells, solved: false, budget: true };
    const b = tryValue(puzzle, grid, x, y, EMPTY, limit);
    if (b.status === 'solved') {
      for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN && b.grid[i] !== UNKNOWN) fixedCells.push(i);
      grid.set(b.grid);
      return { fixedCells, solved: true, budget: false };
    }
    if (b.status === 'budget') return { fixedCells, solved: false, budget: true };
    if (a.status === 'contradiction' && b.status === 'contradiction') {
      return { fixedCells, solved: false, budget: false, contradiction: true };
    }
    if (a.status === 'contradiction') {
      for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN && b.grid[i] !== UNKNOWN) fixedCells.push(i);
      grid.set(b.grid);
      continue;
    }
    if (b.status === 'contradiction') {
      for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN) fixedCells.push(i);
      grid.set(a.grid);
      continue;
    }
    // Both stand: force the cells both trials agree on.
    for (let i = 0; i < W * H; i++) {
      if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
        grid[i] = a.grid[i];
        fixedCells.push(i);
      }
    }
  }
  return { fixedCells, solved: false, budget: false };
}

/**
 * Full probing at the root: probe every unknown cell (most constrained
 * first), repeat passes until a full pass fixes nothing. Hitting the probe
 * work limit just stops probing; the grid stays valid for the search.
 * Returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
 */
function fullProbe(puzzle, grid, limit) {
  const { width: W, height: H } = puzzle;
  for (;;) {
    // Order the unknown cells by how constrained their row/column is.
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) rowUnk[y]++;
    for (let x = 0; x < W; x++)
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) colUnk[x]++;
    const cells = [];
    for (let i = 0; i < W * H; i++) {
      if (grid[i] === UNKNOWN) {
        const x = i % W;
        const y = (i / W) | 0;
        cells.push({ cell: i, key: Math.min(rowUnk[y], colUnk[x]) });
      }
    }
    if (cells.length === 0) return 'solved';
    cells.sort((a, b) => a.key - b.key);
    const r = probe(puzzle, grid, cells.map((c) => c.cell), cells.length, limit);
    if (r.solved) return 'solved';
    if (r.budget) return 'budget';
    if (r.contradiction) return 'contradiction';
    if (r.fixedCells.length === 0) return 'stuck';
    const reseed = [];
    for (const c of r.fixedCells) reseed.push((c / W) | 0, H + (c % W));
    const again = propagate(puzzle, grid, reseed, limit);
    if (again === 'contradiction') return 'contradiction';
    if (again === 'budget') return 'budget';
    if (again === 'solved') return 'solved';
  }
}

// ----------------------------------------------------------------- search ---

/**
 * Pick the branching cell: among the lines with the fewest unknowns, take the
 * one with the fewest consistent placements, then the unknown cell in it whose
 * fill count is closest to half the placements. Returns { cell, lineCells }.
 */
function chooseCell(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const candidates = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) candidates.push({ id: y, n, len: W });
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) candidates.push({ id: H + x, n, len: H });
  }
  candidates.sort((a, b) => a.n - b.n);
  const short = candidates.slice(0, 5);
  let best = null;
  for (const c of short) {
    const isRow = c.id < H;
    const idx = isRow ? c.id : c.id - H;
    const len = c.len;
    const clue = isRow ? rows[idx] : cols[idx];
    for (let i = 0; i < len; i++) {
      lineBuf[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
    }
    const total = countPlacements(lineBuf.subarray(0, len), clue, false);
    if (best === null || total < best.total) {
      best = { total, isRow, idx, len };
      if (total <= 2) break;
    }
  }
  // Fill counts for the chosen line only, then its unknown cell closest to half.
  const clue = best.isRow ? rows[best.idx] : cols[best.idx];
  for (let i = 0; i < best.len; i++) {
    lineBuf[i] = best.isRow ? grid[best.idx * W + i] : grid[i * W + best.idx];
  }
  countPlacements(lineBuf.subarray(0, best.len), clue, true);
  let cell = -1;
  let bestDiff = Infinity;
  const lineCells = [];
  for (let i = 0; i < best.len; i++) {
    const pos = best.isRow ? best.idx * W + i : i * W + best.idx;
    if (grid[pos] !== UNKNOWN) continue;
    lineCells.push(pos);
    const diff = Math.abs(fillScratch[i] - best.total / 2);
    if (diff < bestDiff) {
      bestDiff = diff;
      cell = pos;
    }
  }
  return { cell, lineCells };
}

/** Depth-first search with propagation (and shallow probing) at every node. */
function search(puzzle, grid, depth, nodeBudget, seeds) {
  if (state.aborted) return false;
  const status = propagate(puzzle, grid, seeds);
  if (status === 'contradiction' || status === 'budget') {
    if (status === 'budget') state.aborted = true;
    return false;
  }
  if (status === 'solved') return true;
  if (depth <= PROBE_MAX_DEPTH) {
    for (let pass = 0; pass < PROBE_PASSES; pass++) {
      const { lineCells } = chooseCell(puzzle, grid);
      const r = probe(puzzle, grid, lineCells);
      if (r.budget) {
        state.aborted = true;
        return false;
      }
      if (r.contradiction) return false;
      if (r.solved) return true;
      if (r.fixedCells.length === 0) break;
      const { width: W, height: H } = puzzle;
      const reseed = [];
      for (const c of r.fixedCells) reseed.push((c / W) | 0, H + (c % W));
      const again = propagate(puzzle, grid, reseed);
      if (again === 'contradiction' || again === 'budget') {
        if (again === 'budget') state.aborted = true;
        return false;
      }
      if (again === 'solved') return true;
    }
  }
  const { cell } = chooseCell(puzzle, grid);
  if (cell < 0) return true;
  const x = cell % puzzle.width;
  const y = (cell / puzzle.width) | 0;
  for (const v of [FILLED, EMPTY]) {
    if (state.aborted) return false;
    if (++state.nodes > nodeBudget) {
      state.aborted = true;
      return false;
    }
    const copy = grid.slice();
    copy[cell] = v;
    if (search(puzzle, copy, depth + 1, nodeBudget, [y, puzzle.height + x])) {
      grid.set(copy);
      return true;
    }
  }
  return false;
}

/** Solve one puzzle; always leaves a complete grid (unknowns as EMPTY). */
function solvePuzzle(puzzle) {
  const { width: W, height: H } = puzzle;
  let maxLen = Math.max(W, H);
  let maxBlocks = 0;
  for (const c of [...puzzle.rows, ...puzzle.cols]) maxBlocks = Math.max(maxBlocks, c.length);
  initScratch(maxLen, maxBlocks);
  const grid = new Int8Array(W * H);
  state.aborted = false;
  const before = state.nodes;
  // Root: line solving, then full probing over every unknown cell. This alone
  // finishes the easy puzzles and leaves the middling ones a few cells short.
  // A big puzzle's root probing barely dents it, so it gets a small probe
  // budget: the wall is worth more than a lottery ticket on it.
  const root = propagate(puzzle, grid, null);
  if (root !== 'solved' && root !== 'budget') {
    const probeBudget = W * H <= BIG_PUZZLE_CELLS ? PROBE_WORK_PER_PUZZLE : PROBE_WORK_BIG_PUZZLE;
    fullProbe(puzzle, grid, Math.min(MAX_LINE_SOLVES_TOTAL, state.lineSolves + probeBudget));
  }
  const unknownLeft = grid.reduce((a, v) => a + (v === UNKNOWN ? 1 : 0), 0);
  const nodeBudget =
    unknownLeft <= NEARLY_SOLVED_CELLS ? MAX_NODES_PER_PUZZLE : MAX_NODES_HARD_PUZZLE;
  search(puzzle, grid, 0, before + nodeBudget, null);
  for (let i = 0; i < W * H; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

// -------------------------------------------------------------------- main ---

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
