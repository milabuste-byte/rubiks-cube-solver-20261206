// Track B: optimal/near-optimal Rubik's Cube solver (make.fun rubiks-cube-solver-01-run-20261206)
// Authored from first principles. Plain JS (runs as .ts under Node 22 type stripping).
//
// Design (final, as measured in RESULTS.md):
//  - Cubie model (Kociemba convention): cp/co/ep/eo with 18 move tables.
//  - Kociemba two-phase search with OPTIMAL phase-2:
//      * Phase 1: IDA* enumeration by increasing phase-1 length (bounds h1..12) over
//        (twist, flip, slice) coordinates, heuristic max(twistSlice, flipSlice,
//        twistFlip) — BFS pattern databases generated at startup.
//      * Phase 2: optimal IDA* over (cornerPerm, udEdgePerm, slicePerm) with the
//        10 G1 moves, heuristic max(cornerSlice, edgeSlice), PDB-delta move ordering,
//        per-G1-state result cache.
//      * Four views of each cube (identity, inverse, rotX, rotZ) with budget shares;
//        leftover flows forward. Every candidate is replay-verified before acceptance.
//  - Budget: ONE shared cube-level node counter (ctr) checked by every phase-1 and
//    phase-2 expansion. ctr.limit is the current phase's ceiling (<= ctr.budget);
//    each view's allowance sets the limit, so no search can exceed the cube budget.
//    Node-count only (no clock/random in the solving path) -> deterministic.
//  - Fallback: a bounded first-solution search runs FIRST in the identity frame,
//    capped at FALLBACK_RESERVE nodes of the same counter. Measured cost over 230
//    cubes: median ~16k, max 402k nodes, so the 1M reserve covers the target
//    distribution (16-18 HTM scrambles) with >2x headroom; its solution seeds the
//    identity view, so a valid cube in-distribution is never answered blank.
//    (Cubes needing more than the reserve for a first solution still get the full
//    view budgets afterwards; only a cube whose first solution exceeds the whole
//    cube budget can come back blank.)
//  - Input is strictly validated as a physical cube before search (9 stickers per
//    colour, centres home, unique cubies, orientation sums, permutation parity);
//    every input ID gets a solution.txt, including on read/validation errors.
//
// (Earlier exploratory code — perimeter, 5-edge PDBs, full corner PDB — remains in
// this file for the test harness but is not on the production solving path.)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ============================== config ==============================
const PERIMETER_DEPTH = 5;      // 5 -> ~622k states; 6 -> ~8.24M states
const USE_CORNER_PDB = false;   // full 88M corner PDB (slow to generate; measure first)
const NODE_BUDGET_PER_CUBE = 4000000;
const FALLBACK_RESERVE = 1000000; // node cap for the fallback-first search (shared counter)

// ============================== Track F config ==============================
// Experiment switches (env-overridable for paired lever tests; defaults below
// are the shipped configuration — the grader runs with no env vars set).
// TF_VIEWS: '4' = Track B views (id, inv, rotX, rotZ);
//           '6' = + inverse-of-rotX, inverse-of-rotZ (the two missing
//                 axis-class x inverse combinations).
// TF_RANK:  '1' = ranked endpoint processing (twoPhaseRanked, single collect);
//           '2' = ranked v2 (bound-by-bound collect+rank, interleaved);
//           '0' = Track B twoPhaseEnum2.
// TF_BUDGET: per-cube node budget override (integer).
// TF_SHARES: 'front' = front-loaded view shares; 'equal' = equal shares.
// Track F configuration (baked defaults = shipped Track F config;
// env overrides remain for experiments only).
// TF_VIEWS: '4' (Track B) or '6' (adds inverse-rotated X/Z classes).
// TF_RANK: '0' Enum2 interleave (Track B), '1' collect-then-rank,
//          '2' bound-by-bound ranked, '3' Enum2 + sorted children + global cap.
// TF_BUDGET: per-cube node budget. TF_SHARES: 'front' | 'equal'.
// TF_MAXP1: phase-1 enumeration bound cap (default 12).
// TF_GLOBAL_CAP: total node cap for a 10-cube batch (0 = off). Scaled by
// batch size; per-cube budget is clamped so the batch total stays bounded
// while every cube keeps at least a 2M floor (fallback reserve intact).
const TF_VIEWS = process.env.TF_VIEWS ?? '6';
const TF_RANK = process.env.TF_RANK ?? '3';
const TF_BUDGET = process.env.TF_BUDGET ? parseInt(process.env.TF_BUDGET, 10) : 34000000;
const TF_SHARES = process.env.TF_SHARES ?? 'front';
let TF_MAXP1 = process.env.TF_MAXP1 ? parseInt(process.env.TF_MAXP1, 10) : 12;
let TF_MINP1 = 0; // Track 839: Phase B sets TF_MINP1=TF_MAXP1=13 (bound-13 only)
let TF_PHASEA = process.env.TF_PHASEA ? parseInt(process.env.TF_PHASEA, 10) : 16000000; // Track 839: node budget for bound-12 Phase A
let TF_SORTCHILDREN = true; // Track 839: Phase B (exhaustive) disables sorting overhead
const TF_B13MARGIN = process.env.TF_B13MARGIN ? parseInt(process.env.TF_B13MARGIN, 10) : 1; // Track 839: Phase B identity only if viewBest12 <= globalBest + margin
let TF_B13CAP = process.env.TF_B13CAP ? parseInt(process.env.TF_B13CAP, 10) : 80000000; // Track 839: per-cube Phase B node cap
const TF_PASS3MIN = process.env.TF_PASS3MIN ? parseInt(process.env.TF_PASS3MIN, 10) : 19; // Track 839: Pass 3 only on cubes still >= this length
let TF_PASS3CAP = process.env.TF_PASS3CAP ? parseInt(process.env.TF_PASS3CAP, 10) : 120000000; // Track 839: total Pass 3 node budget per 10 cubes (wall guard)
let TF_GLOBAL_CAP = process.env.TF_GLOBAL_CAP ? parseInt(process.env.TF_GLOBAL_CAP, 10) : 500000000;

// ============================== Track G config ==============================
// Track P (d): half Pass 2 + Pass 3 OFF, baked defaults. Base = Track G solver-g.ts (diff vs shipped: TG knob block only, verified).
// TG_PASS2: '1' = shipped Pass 2 (bound-13 identity, worst-first);
//           '0' = skip Pass 2 entirely (its nodes go to Pass 3 via the global cap);
//           'half' = Pass 2 for the worst half of eligible cubes only.
// TG_PASS3CAP: Pass 3 node sub-cap per 10 cubes (default 120M = shipped).
// TG_PASS3MIN: Pass 3 eligibility floor (default 19 = shipped).
// TG_WALL_STOP_MS: wall-clock guard, ms from process start (default 0 = OFF).
//   When > 0, no NEW Pass 2/3 improvement is started after the deadline;
//   Pass-1 answers are always already written, so the guard can only cost
//   score, never correctness. NOTE: enabling the guard makes the solving
//   path wall-dependent; determinism must be verified x2 whenever it is on.
//   Default OFF keeps the solver fully node-count deterministic.

const TG_PASS2 = process.env.TG_PASS2 ?? 'half'; // Track P (d): baked default half Pass 2
const TG_PASS3CAP_EFF = process.env.TG_PASS3CAP ? parseInt(process.env.TG_PASS3CAP, 10) : 0; // Track P (d): baked default Pass 3 OFF
const TG_PASS3MIN_EFF = process.env.TG_PASS3MIN ? parseInt(process.env.TG_PASS3MIN, 10) : TF_PASS3MIN;
const TG_WALL_STOP_MS = process.env.TG_WALL_STOP_MS ? parseInt(process.env.TG_WALL_STOP_MS, 10) : 0;

// ============================== cubie model ==============================
// Corners: 0 URF, 1 UFL, 2 ULB, 3 UBR, 4 DFR, 5 DLF, 6 DBL, 7 DRB
// Edges:   0 UR, 1 UF, 2 UL, 3 UB, 4 DR, 5 DF, 6 DL, 7 DB, 8 FR, 9 FL, 10 BL, 11 BR
// Move convention: new[i] = old[perm[i]], orient' = orient[perm[i]] + delta[i] (mod 3 / mod 2).
// Faces: 0 U, 1 R, 2 F, 3 D, 4 L, 5 B.  Move id = face*3 + power (0 = CW, 1 = half, 2 = CCW).
const FACE_CP = [
  [3,0,1,2,4,5,6,7], // U
  [4,1,2,0,7,5,6,3], // R
  [1,5,2,3,0,4,6,7], // F
  [0,1,2,3,5,6,7,4], // D
  [0,2,6,3,4,1,5,7], // L
  [0,1,3,7,4,5,2,6], // B
];
const FACE_CO = [
  [0,0,0,0,0,0,0,0],
  [2,0,0,1,1,0,0,2],
  [1,2,0,0,2,1,0,0],
  [0,0,0,0,0,0,0,0],
  [0,1,2,0,0,2,1,0],
  [0,0,1,2,0,0,2,1],
];
const FACE_EP = [
  [3,0,1,2,4,5,6,7,8,9,10,11],
  [8,1,2,3,11,5,6,7,4,9,10,0],
  [0,9,2,3,4,8,6,7,1,5,10,11],
  [0,1,2,3,5,6,7,4,8,9,10,11],
  [0,1,10,3,4,5,9,7,8,2,6,11],
  [0,1,2,11,4,5,6,10,8,9,3,7],
];
const FACE_EO = [
  [0,0,0,0,0,0,0,0,0,0,0,0],
  [0,0,0,0,0,0,0,0,0,0,0,0],
  [0,1,0,0,0,1,0,0,1,1,0,0],
  [0,0,0,0,0,0,0,0,0,0,0,0],
  [0,0,0,0,0,0,0,0,0,0,0,0],
  [0,0,0,1,0,0,0,1,0,0,1,1],
];
const MV_CP = [], MV_CO = [], MV_EP = [], MV_EO = [];
function composeMove(cp1, co1, ep1, eo1, cp2, co2, ep2, eo2) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[i] = cp1[cp2[i]]; co[i] = (co1[cp2[i]] + co2[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[i] = ep1[ep2[i]]; eo[i] = eo1[ep2[i]] ^ eo2[i]; }
  return [cp, co, ep, eo];
}
for (let f = 0; f < 6; f++) {
  let cp = FACE_CP[f], co = FACE_CO[f], ep = FACE_EP[f], eo = FACE_EO[f];
  MV_CP.push(cp); MV_CO.push(co); MV_EP.push(ep); MV_EO.push(eo);
  let h = composeMove(cp, co, ep, eo, cp, co, ep, eo);
  MV_CP.push(h[0]); MV_CO.push(h[1]); MV_EP.push(h[2]); MV_EO.push(h[3]);
  let q = composeMove(h[0], h[1], h[2], h[3], cp, co, ep, eo);
  MV_CP.push(q[0]); MV_CO.push(q[1]); MV_EP.push(q[2]); MV_EO.push(q[3]);
}
const MCP = new Uint8Array(18 * 8), MCO = new Uint8Array(18 * 8);
const MEP = new Uint8Array(18 * 12), MEO = new Uint8Array(18 * 12);
for (let m = 0; m < 18; m++) {
  for (let i = 0; i < 8; i++) { MCP[m * 8 + i] = MV_CP[m][i]; MCO[m * 8 + i] = MV_CO[m][i]; }
  for (let i = 0; i < 12; i++) { MEP[m * 12 + i] = MV_EP[m][i]; MEO[m * 12 + i] = MV_EO[m][i]; }
}
const INV_MOVE = new Int32Array(18);
for (let f = 0; f < 6; f++) { INV_MOVE[f * 3 + 0] = f * 3 + 2; INV_MOVE[f * 3 + 1] = f * 3 + 1; INV_MOVE[f * 3 + 2] = f * 3 + 0; }

// Facelet <-> cubie. Facelet order: U1..U9 R1..R9 F1..F9 D1..D9 L1..L9 B1..B9 (0-based below).
const CORNER_FACELET = [
  [8, 9, 20],   // URF: U9 R1 F3
  [6, 18, 38],  // UFL: U7 F1 L3
  [0, 36, 47],  // ULB: U1 L1 B3
  [2, 45, 11],  // UBR: U3 B1 R3
  [29, 26, 15], // DFR: D3 F9 R7
  [27, 44, 24], // DLF: D1 L9 F7
  [33, 53, 42], // DBL: D7 B9 L7
  [35, 17, 51], // DRB: D9 R9 B7
];
const CORNER_COLOR = [
  ['U','R','F'], ['U','F','L'], ['U','L','B'], ['U','B','R'],
  ['D','F','R'], ['D','L','F'], ['D','B','L'], ['D','R','B'],
];
const EDGE_FACELET = [
  [5, 10],  // UR: U6 R2
  [7, 19],  // UF: U8 F2
  [3, 37],  // UL: U4 L2
  [1, 46],  // UB: U2 B2
  [32, 16], // DR: D6 R8
  [28, 25], // DF: D2 F8
  [30, 43], // DL: D4 L8
  [34, 52], // DB: D8 B8
  [23, 12], // FR: F6 R4
  [21, 41], // FL: F4 L6
  [50, 39], // BL: B6 L4
  [48, 14], // BR: B4 R6
];
const EDGE_COLOR = [
  ['U','R'], ['U','F'], ['U','L'], ['U','B'],
  ['D','R'], ['D','F'], ['D','L'], ['D','B'],
  ['F','R'], ['F','L'], ['B','L'], ['B','R'],
];
function faceletToCubie(s) {
  const cp = new Uint8Array(8), co = new Uint8Array(8);
  const ep = new Uint8Array(12), eo = new Uint8Array(12);
  for (let i = 0; i < 8; i++) {
    const f = CORNER_FACELET[i];
    const c0 = s[f[0]], c1 = s[f[1]], c2 = s[f[2]];
    let ori = 0;
    if (c1 === 'U' || c1 === 'D') ori = 1;
    else if (c2 === 'U' || c2 === 'D') ori = 2;
    const a = [c0, c1, c2];
    const r0 = a[ori], r1 = a[(ori + 1) % 3], r2 = a[(ori + 2) % 3];
    let found = -1;
    for (let j = 0; j < 8; j++) {
      if (CORNER_COLOR[j][0] === r0 && CORNER_COLOR[j][1] === r1 && CORNER_COLOR[j][2] === r2) { found = j; break; }
    }
    if (found < 0) return null;
    cp[i] = found; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const f = EDGE_FACELET[i];
    const c0 = s[f[0]], c1 = s[f[1]];
    let found = -1, ori = 0;
    for (let j = 0; j < 12; j++) {
      if (EDGE_COLOR[j][0] === c0 && EDGE_COLOR[j][1] === c1) { found = j; ori = 0; break; }
      if (EDGE_COLOR[j][0] === c1 && EDGE_COLOR[j][1] === c0) { found = j; ori = 1; break; }
    }
    if (found < 0) return null;
    ep[i] = found; eo[i] = ori;
  }
  return { cp, co, ep, eo };
}
function cubieToFacelet(c) {
  const s = new Array(54);
  const faces = ['U','R','F','D','L','B'];
  for (let f = 0; f < 6; f++) s[f * 9 + 4] = faces[f];
  for (let i = 0; i < 8; i++) {
    const cub = c.cp[i], ori = c.co[i], f = CORNER_FACELET[i];
    for (let k = 0; k < 3; k++) s[f[(k + ori) % 3]] = CORNER_COLOR[cub][k];
  }
  for (let i = 0; i < 12; i++) {
    const cub = c.ep[i], ori = c.eo[i], f = EDGE_FACELET[i];
    s[f[ori]] = EDGE_COLOR[cub][0];
    s[f[1 - ori]] = EDGE_COLOR[cub][1];
  }
  return s.join('');
}
function applyMoveTo(c, m) {
  const cp = new Uint8Array(8), co = new Uint8Array(8), ep = new Uint8Array(12), eo = new Uint8Array(12);
  const b8 = m * 8, b12 = m * 12;
  for (let i = 0; i < 8; i++) { const p = MCP[b8 + i]; cp[i] = c.cp[p]; co[i] = (c.co[p] + MCO[b8 + i]) % 3; }
  for (let i = 0; i < 12; i++) { const p = MEP[b12 + i]; ep[i] = c.ep[p]; eo[i] = c.eo[p] ^ MEO[b12 + i]; }
  return { cp, co, ep, eo };
}
function isSolvedCubie(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}
function permParity(p) {
  let inv = 0;
  for (let i = 0; i < p.length; i++) for (let j = i + 1; j < p.length; j++) if (p[j] < p[i]) inv++;
  return inv & 1;
}
// Strict physical-cube validation of a 54-char facelet string (Kociemba order):
// 9 stickers per colour, centre stickers home, unique corner/edge cubies,
// corner-orientation sum % 3 == 0, edge-orientation sum % 2 == 0, and corner /
// edge permutation parities equal. Returns the cubie on success, null otherwise.
function validateFacelet(s) {
  if (typeof s !== 'string' || s.length !== 54) return null;
  const counts = { U: 0, R: 0, F: 0, D: 0, L: 0, B: 0 };
  for (let i = 0; i < 54; i++) {
    const ch = s[i];
    if (!(ch in counts)) return null;
    counts[ch]++;
  }
  for (const k in counts) if (counts[k] !== 9) return null;
  if (s[4] !== 'U' || s[13] !== 'R' || s[22] !== 'F' || s[31] !== 'D' || s[40] !== 'L' || s[49] !== 'B') return null;
  const c = faceletToCubie(s);
  if (!c) return null;
  if (new Set(c.cp).size !== 8 || new Set(c.ep).size !== 12) return null;
  let sco = 0, seo = 0;
  for (let i = 0; i < 8; i++) sco += c.co[i];
  for (let i = 0; i < 12; i++) seo += c.eo[i];
  if (sco % 3 !== 0 || seo % 2 !== 0) return null;
  if (permParity(c.cp) !== permParity(c.ep)) return null;
  return c;
}
// In-place apply with pre-allocated scratch (no allocation).
const _tcp = new Uint8Array(8), _tco = new Uint8Array(8), _tep = new Uint8Array(12), _teo = new Uint8Array(12);
function applyInPlace(cp, co, ep, eo, m) {
  const b8 = m * 8, b12 = m * 12;
  for (let i = 0; i < 8; i++) { const p = MCP[b8 + i]; _tcp[i] = cp[p]; _tco[i] = (co[p] + MCO[b8 + i]) % 3; }
  for (let i = 0; i < 12; i++) { const p = MEP[b12 + i]; _tep[i] = ep[p]; _teo[i] = eo[p] ^ MEO[b12 + i]; }
  cp.set(_tcp); co.set(_tco); ep.set(_tep); eo.set(_teo);
}

// ============================== coordinates ==============================
const FACT = [1,1,2,6,24,120,720,5040,40320,362880,3628800,39916800,479001600];
function permRank(p, n) {
  let r = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}
function permUnrank(r, n, out) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const k = Math.floor(r / f);
    r -= k * f;
    out[i] = avail[k];
    avail.splice(k, 1);
  }
}
function twistOf(co) { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + co[i]; return t; }
function flipOf(eo) { let f = 0; for (let i = 0; i < 11; i++) f = f * 2 + eo[i]; return f; }
const _slicePos = new Int32Array(4);
function sliceOf(ep) {
  let n = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) _slicePos[n++] = i;
  const C = (nn, k) => (k < 0 || k > nn ? 0 : FACT[nn] / (FACT[k] * FACT[nn - k]));
  return 494 - (C(_slicePos[0],1) + C(_slicePos[1],2) + C(_slicePos[2],3) + C(_slicePos[3],4));
}
function cornerPermOf(cp) { return permRank(cp, 8); }
function udEdgePermOf(ep) { return permRank(ep.slice(0, 8), 8); }
function slicePermOf(ep) {
  const p = [ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8];
  return permRank(p, 4);
}

function buildCoordMoveTables() {
  const twistMove = new Int32Array(2187 * 18);
  const flipMove = new Int32Array(2048 * 18);
  const sliceMove = new Int32Array(495 * 18);
  const cornerMove = new Int32Array(40320 * 18);
  const udEdgeMove = new Int32Array(40320 * 18);
  const slicePermMove = new Int32Array(24 * 18);
  for (let t = 0; t < 2187; t++) {
    const co = new Uint8Array(8);
    let x = t, sum = 0;
    for (let i = 6; i >= 0; i--) { co[i] = x % 3; sum += co[i]; x = Math.floor(x / 3); }
    co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const b = m * 8; let nt = 0;
      for (let i = 0; i < 7; i++) nt = nt * 3 + ((co[MCP[b + i]] + MCO[b + i]) % 3);
      twistMove[t * 18 + m] = nt;
    }
  }
  for (let f = 0; f < 2048; f++) {
    const eo = new Uint8Array(12);
    let x = f, sum = 0;
    for (let i = 10; i >= 0; i--) { eo[i] = x & 1; sum += eo[i]; x >>= 1; }
    eo[11] = sum & 1;
    for (let m = 0; m < 18; m++) {
      const b = m * 12; let nf = 0;
      for (let i = 0; i < 11; i++) nf = nf * 2 + (eo[MEP[b + i]] ^ MEO[b + i]);
      flipMove[f * 18 + m] = nf;
    }
  }
  const C = (nn, k) => (k < 0 || k > nn ? 0 : FACT[nn] / (FACT[k] * FACT[nn - k]));
  for (let s = 0; s < 495; s++) {
    let r = 494 - s;
    const pos = [0,0,0,0];
    for (let k = 4; k >= 1; k--) {
      let p = k - 1;
      while (C(p + 1, k) <= r) p++;
      pos[k - 1] = p; r -= C(p, k);
    }
    const ep = new Uint8Array(12);
    let sliceCub = 8, other = 0;
    const inSlice = new Set(pos);
    for (let i = 0; i < 12; i++) ep[i] = inSlice.has(i) ? sliceCub++ : other++;
    for (let m = 0; m < 18; m++) {
      const b = m * 12; const nep = new Uint8Array(12);
      for (let i = 0; i < 12; i++) nep[i] = ep[MEP[b + i]];
      sliceMove[s * 18 + m] = sliceOf(nep);
    }
  }
  const cp8 = new Uint8Array(8);
  for (let c = 0; c < 40320; c++) {
    permUnrank(c, 8, cp8);
    for (let m = 0; m < 18; m++) {
      const b = m * 8; const ncp = new Uint8Array(8);
      for (let i = 0; i < 8; i++) ncp[i] = cp8[MCP[b + i]];
      cornerMove[c * 18 + m] = permRank(ncp, 8);
    }
  }
  const ep8 = new Uint8Array(8);
  for (let c = 0; c < 40320; c++) {
    permUnrank(c, 8, ep8);
    const ep = new Uint8Array(12);
    for (let i = 0; i < 8; i++) ep[i] = ep8[i];
    for (let i = 8; i < 12; i++) ep[i] = i;
    for (let m = 0; m < 18; m++) {
      const b = m * 12; const nep = new Uint8Array(12);
      for (let i = 0; i < 12; i++) nep[i] = ep[MEP[b + i]];
      let ok = true;
      for (let i = 0; i < 8; i++) if (nep[i] >= 8) { ok = false; break; }
      udEdgeMove[c * 18 + m] = ok ? permRank(nep.slice(0, 8), 8) : -1;
    }
  }
  const sp4 = new Uint8Array(4);
  for (let c = 0; c < 24; c++) {
    permUnrank(c, 4, sp4);
    const ep = new Uint8Array(12);
    for (let i = 0; i < 8; i++) ep[i] = i;
    for (let i = 0; i < 4; i++) ep[8 + i] = sp4[i] + 8;
    for (let m = 0; m < 18; m++) {
      const b = m * 12; const nep = new Uint8Array(12);
      for (let i = 0; i < 12; i++) nep[i] = ep[MEP[b + i]];
      let ok = true;
      for (let i = 8; i < 12; i++) if (nep[i] < 8) { ok = false; break; }
      slicePermMove[c * 18 + m] = ok ? slicePermOf(nep) : -1;
    }
  }
  return { twistMove, flipMove, sliceMove, cornerMove, udEdgeMove, slicePermMove };
}

function bfsProduct(sizeA, sizeB, moveA, moveB, moves) {
  const dist = new Int8Array(sizeA * sizeB).fill(-1);
  const queue = new Int32Array(sizeA * sizeB);
  let qh = 0, qt = 0;
  dist[0] = 0; queue[qt++] = 0;
  while (qh < qt) {
    const idx = queue[qh++];
    const a = Math.floor(idx / sizeB), b = idx - a * sizeB;
    const d = dist[idx] + 1;
    for (let k = 0; k < moves.length; k++) {
      const m = moves[k];
      const na = moveA[a * 18 + m], nb = moveB[b * 18 + m];
      if (na < 0 || nb < 0) continue;
      const nidx = na * sizeB + nb;
      if (dist[nidx] < 0) { dist[nidx] = d; queue[qt++] = nidx; }
    }
  }
  return dist;
}
function bfsSingle(size, moveTable, moves) {
  const dist = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  let qh = 0, qt = 0;
  dist[0] = 0; queue[qt++] = 0;
  while (qh < qt) {
    const a = queue[qh++];
    const d = dist[a] + 1;
    for (let k = 0; k < moves.length; k++) {
      const na = moveTable[a * 18 + moves[k]];
      if (na >= 0 && dist[na] < 0) { dist[na] = d; queue[qt++] = na; }
    }
  }
  return dist;
}

// ============================== 5-edge PDBs ==============================
const _p5 = new Int32Array(5);
function perm5Rank(pos) {
  let rank = 0, usedMask = 0;
  for (let k = 0; k < 5; k++) {
    let c = 0;
    for (let v = 0; v < pos[k]; v++) if (!(usedMask & (1 << v))) c++;
    let ways = 1;
    for (let j = 0; j < 4 - k; j++) ways *= (11 - k - j);
    rank += c * ways;
    usedMask |= (1 << pos[k]);
  }
  return rank;
}
function perm5Unrank(rank, out) {
  let usedMask = 0;
  for (let k = 0; k < 5; k++) {
    let ways = 1;
    for (let j = 0; j < 4 - k; j++) ways *= (11 - k - j);
    let c = Math.floor(rank / ways);
    rank -= c * ways;
    let v = -1;
    while (c >= 0) { v++; if (!(usedMask & (1 << v))) c--; }
    out[k] = v;
    usedMask |= (1 << v);
  }
}
function buildEdge5PDB(tracked) {
  const NP = 95040, NO = 32, N = NP * NO;
  const permMove = new Int32Array(NP * 18);
  const oriMask = new Uint8Array(NP * 18);
  const pos = new Int32Array(5), npos = new Int32Array(5);
  const invPerm = new Int32Array(18 * 12);
  for (let m = 0; m < 18; m++) for (let i = 0; i < 12; i++) invPerm[m * 12 + MEP[m * 12 + i]] = i;
  for (let pr = 0; pr < NP; pr++) {
    perm5Unrank(pr, pos);
    for (let m = 0; m < 18; m++) {
      let mask = 0;
      for (let k = 0; k < 5; k++) {
        const np = invPerm[m * 12 + pos[k]];
        npos[k] = np;
        if (MEO[m * 12 + np]) mask |= (1 << k);
      }
      permMove[pr * 18 + m] = perm5Rank(npos);
      oriMask[pr * 18 + m] = mask;
    }
  }
  const dist = new Int8Array(N).fill(-1);
  const queue = new Int32Array(N);
  let qh = 0, qt = 0;
  const startIdx = perm5Rank(tracked) * 32;
  dist[startIdx] = 0; queue[qt++] = startIdx;
  while (qh < qt) {
    const idx = queue[qh++];
    const pr = Math.floor(idx / 32), ob = idx - pr * 32;
    const d = dist[idx] + 1;
    const base = pr * 18;
    for (let m = 0; m < 18; m++) {
      const nidx = permMove[base + m] * 32 + (ob ^ oriMask[base + m]);
      if (dist[nidx] < 0) { dist[nidx] = d; queue[qt++] = nidx; }
    }
  }
  return dist;
}
function edge5Index(eo, tracked, posOf) {
  let rank = 0, usedMask = 0, ob = 0;
  for (let k = 0; k < 5; k++) {
    const p = posOf[tracked[k]];
    let c = 0;
    for (let v = 0; v < p; v++) if (!(usedMask & (1 << v))) c++;
    let ways = 1;
    for (let j = 0; j < 4 - k; j++) ways *= (11 - k - j);
    rank += c * ways;
    usedMask |= (1 << p);
    if (eo[p]) ob |= (1 << k);
  }
  return rank * 32 + ob;
}

// ============================== corner PDB (88M, nibble-packed, optional) ==============================
function buildCornerPDB(cornerMove, twistMove) {
  const NP = 40320, NT = 2187, N = NP * NT;
  const pdb = new Uint8Array((N + 1) >> 1).fill(0xFF);
  const get = (i) => (i & 1) ? (pdb[i >> 1] >> 4) : (pdb[i >> 1] & 15);
  const set = (i, v) => { if (i & 1) pdb[i >> 1] = (pdb[i >> 1] & 15) | (v << 4); else pdb[i >> 1] = (pdb[i >> 1] & 0xF0) | v; };
  let frontier = new Int32Array(1024);
  let next = new Int32Array(1024);
  let fCount = 0;
  set(0, 0);
  frontier[fCount++] = 0;
  let depth = 0;
  while (fCount > 0) {
    depth++;
    let nCount = 0;
    for (let i = 0; i < fCount; i++) {
      const idx = frontier[i];
      const p = Math.floor(idx / NT), t = idx - p * NT;
      const pb = p * 18, tb = t * 18;
      for (let m = 0; m < 18; m++) {
        const nidx = cornerMove[pb + m] * NT + twistMove[tb + m];
        if (get(nidx) === 15) {
          set(nidx, depth);
          if (nCount === next.length) { const nn = new Int32Array(next.length * 2); nn.set(next); next = nn; }
          next[nCount++] = nidx;
        }
      }
    }
    const tmp = frontier; frontier = next; next = tmp;
    fCount = nCount;
  }
  return { pdb, maxDepth: depth - 1 };
}
function cornerPDBLookup(pdb, cornerPerm, twist) {
  const i = cornerPerm * 2187 + twist;
  return (i & 1) ? (pdb[i >> 1] >> 4) : (pdb[i >> 1] & 15);
}

// ============================== perimeter ==============================
function hashCubie(cp, co, ep, eo) {
  let h = 2166136261;
  for (let i = 0; i < 8; i++) { h ^= cp[i] + 1; h = Math.imul(h, 16777619); }
  for (let i = 0; i < 8; i++) { h ^= co[i] + 3; h = Math.imul(h, 16777619); }
  for (let i = 0; i < 12; i++) { h ^= ep[i] + 5; h = Math.imul(h, 16777619); }
  for (let i = 0; i < 12; i++) { h ^= eo[i] + 7; h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function moveAllowed(f, lastFace) {
  if (f === lastFace) return false;
  const opp = f < 3 ? f + 3 : f - 3;
  if (lastFace === opp && f < lastFace) return false;
  return true;
}
function buildPerimeter(P) {
  const cap = P <= 5 ? (1 << 22) : (1 << 24);
  const keys = new Uint32Array(cap);
  const paths = new Uint32Array(cap); // 5 bits per move, up to 6 moves
  const depths = new Uint8Array(cap);
  const mask = cap - 1;
  const cp = new Uint8Array(8), co = new Uint8Array(8), ep = new Uint8Array(12), eo = new Uint8Array(12);
  const scp = [], sco = [], sep = [], seo = [];
  for (let d = 0; d <= P; d++) { scp.push(new Uint8Array(8)); sco.push(new Uint8Array(8)); sep.push(new Uint8Array(12)); seo.push(new Uint8Array(12)); }
  const seq = new Int32Array(P);
  let count = 0;
  function insert(depth) {
    let h = hashCubie(cp, co, ep, eo);
    if (h === 0) h = 1;
    let slot = h & mask;
    while (keys[slot] !== 0) {
      if (keys[slot] === h) {
        if (depth < depths[slot]) { // keep shortest path found
          let packed = 0;
          for (let k = 0; k < depth; k++) packed |= (INV_MOVE[seq[depth - 1 - k]] << (k * 5));
          paths[slot] = packed >>> 0;
          depths[slot] = depth;
        }
        return;
      }
      slot = (slot + 1) & mask;
    }
    keys[slot] = h;
    let packed = 0;
    for (let k = 0; k < depth; k++) packed |= (INV_MOVE[seq[depth - 1 - k]] << (k * 5));
    paths[slot] = packed >>> 0;
    depths[slot] = depth;
    count++;
  }
  function dfs(depth, lastFace) {
    insert(depth);
    if (depth === P) return;
    scp[depth].set(cp); sco[depth].set(co); sep[depth].set(ep); seo[depth].set(eo);
    for (let f = 0; f < 6; f++) {
      if (!moveAllowed(f, lastFace)) continue;
      for (let p = 0; p < 3; p++) {
        const m = f * 3 + p;
        applyInPlace(cp, co, ep, eo, m);
        seq[depth] = m;
        dfs(depth + 1, f);
        cp.set(scp[depth]); co.set(sco[depth]); ep.set(sep[depth]); eo.set(seo[depth]);
      }
    }
  }
  for (let i = 0; i < 8; i++) cp[i] = i;
  for (let i = 0; i < 12; i++) ep[i] = i;
  dfs(0, -1);
  return { keys, paths, depths, mask, count };
}
function perimeterLookup(per, cp, co, ep, eo) {
  let h = hashCubie(cp, co, ep, eo);
  if (h === 0) h = 1;
  let slot = h & per.mask;
  while (per.keys[slot] !== 0) {
    if (per.keys[slot] === h) return slot;
    slot = (slot + 1) & per.mask;
  }
  return -1;
}

// ============================== two-phase total-length search ==============================
// Family #3 (min2phase-style): phase-1 IDA* over (twist, flip, slice) coordinates to
// reach subgroup G1, phase-2 IDA* over (cornerPerm, udEdgePerm, slicePerm) with G1
// moves. Improvement loop searches by TOTAL length target descending from the first
// solution's length; phase-2 attempts are node-capped and cached per G1 state.
const G1_MOVES = [0,1,2, 9,10,11, 4, 7, 13, 16];
const FACE_OF = new Int32Array(18);
for (let m = 0; m < 18; m++) FACE_OF[m] = Math.floor(m / 3);
const P2_CAP = 30000; // per-attempt phase-2 node cap (prevents budget death on bad entry points)

function simplifyMoves(moves) {
  const out = [];
  for (const m of moves) {
    const f = FACE_OF[m], p = m % 3;
    if (out.length && FACE_OF[out[out.length - 1]] === f) {
      const prev = out.pop() % 3;
      const total = (prev + 1 + p + 1) % 4;
      if (total !== 0) out.push(f * 3 + (total - 1));
    } else out.push(m);
  }
  return out;
}
function permRankRange(arr, start, n, base) {
  let r = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    const v = arr[start + i] - base;
    for (let j = i + 1; j < n; j++) if (arr[start + j] - base < v) c++;
    r += c * FACT[n - 1 - i];
  }
  return r;
}

// Phase-2 IDA* on coordinates. Returns {moves, exact}: moves=null if none <= maxLen;
// exact=true iff the search completed (found => optimal; null => proven optimal > maxLen).
function solvePhase2b(cp0, ep0, sp0, T, maxLen, ctr, cap) {
  const { cornerMove, udEdgeMove, slicePermMove, cornerSlice, edgeSlice } = T;
  if (cp0 === 0 && ep0 === 0 && sp0 === 0) return { moves: [], exact: true };
  const h0 = Math.max(cornerSlice[cp0 * 24 + sp0], edgeSlice[ep0 * 24 + sp0]);
  if (h0 > maxLen) return { moves: null, exact: true };
  const path = [];
  let solution = null;
  let local = 0;
  let aborted = false;
  const CM = [], CH = [], CC = [], CE = [], CS = [];
  for (let d = 0; d < 20; d++) { CM.push(new Int32Array(10)); CH.push(new Int32Array(10)); CC.push(new Int32Array(10)); CE.push(new Int32Array(10)); CS.push(new Int32Array(10)); }
  function dfs2(cp, ep, sp, g, lastFace, bound) {
    if (solution || aborted) return;
    local++; ctr.n++;
    if (local > cap || ctr.n > ctr.limit) { aborted = true; return; }
    const ha = cornerSlice[cp * 24 + sp], hb = edgeSlice[ep * 24 + sp];
    const h = ha > hb ? ha : hb;
    if (g + h > bound) return;
    if (cp === 0 && ep === 0 && sp === 0) { solution = path.slice(); return; }
    if (g >= bound) return;
    const cm = CM[g], ch = CH[g], cc = CC[g], ce = CE[g], cs = CS[g];
    let nc = 0;
    for (let k = 0; k < G1_MOVES.length; k++) {
      const m = G1_MOVES[k];
      const f = FACE_OF[m];
      if (f === lastFace) continue;
      const opp = f < 3 ? f + 3 : f - 3;
      if (lastFace === opp && f < lastFace) continue;
      const ncp = cornerMove[cp * 18 + m], nep = udEdgeMove[ep * 18 + m], nsp = slicePermMove[sp * 18 + m];
      if (ncp < 0 || nep < 0 || nsp < 0) continue;
      const a = cornerSlice[ncp * 24 + nsp], b = edgeSlice[nep * 24 + nsp];
      const qh = a > b ? a : b;
      if (g + 1 + qh > bound) continue;
      cm[nc] = m; ch[nc] = qh; cc[nc] = ncp; ce[nc] = nep; cs[nc] = nsp; nc++;
    }
    for (let i = 1; i < nc; i++) {
      const vm = cm[i], vh = ch[i], vc = cc[i], ve = ce[i], vs = cs[i];
      let j = i - 1;
      while (j >= 0 && ch[j] > vh) { cm[j+1]=cm[j]; ch[j+1]=ch[j]; cc[j+1]=cc[j]; ce[j+1]=ce[j]; cs[j+1]=cs[j]; j--; }
      cm[j+1]=vm; ch[j+1]=vh; cc[j+1]=vc; ce[j+1]=ve; cs[j+1]=vs;
    }
    for (let i = 0; i < nc; i++) {
      path.push(cm[i]);
      dfs2(cc[i], ce[i], cs[i], g + 1, FACE_OF[cm[i]], bound);
      path.pop();
      if (solution || aborted) return;
    }
  }
  for (let bound = h0; bound <= maxLen; bound++) {
    dfs2(cp0, ep0, sp0, 0, -1, bound);
    if (solution || aborted) break;
  }
  return { moves: solution, exact: !aborted };
}

// ============================== WASM phase-1 DFS (Track 839) ==============================
// Rust/WASM port of phase1DFS with identical traversal order, node counting
// and limit semantics (verified: node/hit counts match JS exactly).
// ~2.2x nodes/s vs JS. Falls back to the JS implementation if instantiation
// fails for any reason. Source: work/track839/wasm-dfs/src/lib.rs
// wasm sha256 f93a1dcd51ee7919f7c5c2b3590e4b32aafb6426fe210ac06872fcc478740a7e
const WASM_B64 = 'AGFzbQEAAAABTwxgA39/fwF/YAJ/fwF/YAJ/fwBgCH9/f39/f39/AGADf39/AGAAAX9gCH9/f39/f39/AX9gAX8AYAAAYAR/f39/AX9gBH9/f38AYAF/AX8DMC8DBAUFBgcCAggCBAEHCQEJAggICggLAgICBwcHBwECAgQKBwIAAQACAgECAgICAgQFAXABEhIFAwEAEQYJAX8BQYCAwAALB0AFBm1lbW9yeQIACGdldF9oaXRzAAILZ2V0X3N0b3BwZWQAAwpwaGFzZTFfZGZzAAQNdGFibGVfb2Zmc2V0cwAFCRcBAEEBCxEOCyIkJSYpKissGx0eHxYXIwrxigEvjhkBG38jgICAgABBEGsiCCSAgICAAAJAAkACQAJAIAAtAPBRDQAgACgC6FEiCSAAKALkUUoNACAAIAlBAWo2AuhRIAcgAiABQQt0akGV9sUKai0AACIJIAcgCUobIAVqIAAoAuBRIgpKDQACQAJAIAIgAXIgA3JFDQAgBSAKTg0CIAVBAWohCyAFQRhJDQEgA0HIAGwhDCACQcgAbCENIAFByABsIQ5BACECQQAhBwNAAkACQCAGIAdGDQACQCAHIAZODQAgBkF9QQMgB0EDSBtqIAdGDQELAkACQCALIA4gAmoiAUGAgIAIaigCAEHvA2wgDCACaiIAQZjOkghqKAIAIgRqQdD8xQlqLQAAIgkgBCANIAJqIgNBmM6JCGooAgBB7wNsakGVhogKai0AACIEIAkgBEsbaiAKTA0AIAsgAUGEgIAIaigCAEHvA2wgAEGczpIIaigCACIEakHQ/MUJai0AACIJIAQgA0GczokIaigCAEHvA2xqQZWGiApqLQAAIgQgCSAESxtqIApMDQAgCyABQYiAgAhqKAIAQe8DbCAAQaDOkghqKAIAIgFqQdD8xQlqLQAAIgAgASADQaDOiQhqKAIAQe8DbGpBlYaICmotAAAiASAAIAFLG2ogCkoNAQsgBUEYQYSDwIAAEIGAgIAAAAsgB0EFSA0BDAULIAdBBUYNBAsgB0EBaiEHIAJBDGohAgwACwsCQAJAIAAoAuxRIg9B/4j6AEsNACAIQQAtAO2n1wwiBjoABCAIQQAtAO6n1wwiAToABSAIQQAtAO+n1wwiAzoABiAIQQAtAPCn1wwiCToAByAIQQAtAPGn1wwiCjoACCAIQQAtAPKn1wwiDDoACSAIQQAtAPOn1wwiCzoACiAIQQAtAPSn1wwiDToACyAIQQAtAPWn1wwiDjoADCAIQQAtAPan1wwiEDoADSAIQQAtAPen1wwiEToADiAIQQAtAPin1wwiEjoADwJAIAVBAUgNACAAQYDRAGohAkEAIQcDQAJAAkAgB0EYRg0AIAIoAgBBDGwiBkGVptcMai0AACIBQQxPDQUgBkGWptcMai0AACIDQQtNDQEgAyEBDAULQRhBGEHEgsCAABCBgICAAAALAkAgBkGXptcMai0AACIJQQtNDQAgCSEBDAQLAkAgBkGYptcMai0AACIKQQtNDQAgCiEBDAQLAkAgBkGZptcMai0AACIMQQtNDQAgDCEBDAQLAkAgBkGaptcMai0AACILQQtNDQAgCyEBDAQLAkAgBkGbptcMai0AACINQQtNDQAgDSEBDAQLAkAgBkGcptcMai0AACIOQQtNDQAgDiEBDAQLAkAgBkGdptcMai0AACIQQQtNDQAgECEBDAQLAkAgBkGeptcMai0AACIRQQtNDQAgESEBDAQLAkAgBkGfptcMai0AACISQQtNDQAgEiEBDAQLAkAgBkGgptcMai0AACITQQtNDQAgEyEBDAQLIAhBBGogAWotAAAhBiAIQQRqIANqLQAAIQEgCEEEaiAJai0AACEDIAhBBGogCmotAAAhCSAIQQRqIAxqLQAAIQogCEEEaiALai0AACEMIAhBBGogDWotAAAhCyAIQQRqIA5qLQAAIQ0gCEEEaiAQai0AACEOIAhBBGogEWotAAAhECAIQQRqIBJqLQAAIREgCCAIQQRqIBNqLQAAIhI6AA8gCCAROgAOIAggEDoADSAIIA46AAwgCCANOgALIAggCzoACiAIIAw6AAkgCCAKOgAIIAggCToAByAIIAM6AAYgCCABOgAFIAggBjoABCACQQRqIQIgBSAHQQFqIgdHDQALCyAPQSRsIgcgEjoAk4CAECAHIBE6AJKAgBAgByAQOgCRgIAQIAcgDjoAkICAECAHIA06AI+AgBAgByALOgCOgIAQIAcgDDoAjYCAECAHIAo6AIyAgBAgByAJOgCLgIAQIAcgAzoAioCAECAHIAE6AImAgBAgByAGOgCIgIAQIAcgBDYChICAECAHIAU6AICAgBACQCAFQQBMDQAgByAAKAKAUToAlICAECAFQQFGDQAgByAAKAKEUToAlYCAECAFQQJGDQAgByAAKAKIUToAloCAECAFQQNGDQAgByAAKAKMUToAl4CAECAFQQRGDQAgByAAKAKQUToAmICAECAFQQVGDQAgByAAKAKUUToAmYCAECAFQQZGDQAgByAAKAKYUToAmoCAECAFQQdGDQAgByAAKAKcUToAm4CAECAFQQhGDQAgByAAKAKgUToAnICAECAFQQlGDQAgByAAKAKkUToAnYCAECAFQQpGDQAgByAAKAKoUToAnoCAECAFQQtGDQAgByAAKAKsUToAn4CAECAFQQxGDQAgByAAKAKwUToAoICAECAFQQ1GDQAgByAAKAK0UToAoYCAECAFQQ5GDQAgByAAKAK4UToAooCAECAFQQ9GDQAgByAAKAK8UToAo4CAECAFQRBGDQAgByAAKALAUToApICAECAFQRFGDQAgByAAKALEUToApYCAECAFQRJGDQAgByAAKALIUToApoCAECAFQRNGDQAgByAAKALMUToAp4CAECAFQRRGDQAgByAAKALQUToAqICAECAFQRVGDQAgByAAKALUUToAqYCAECAFQRZGDQAgByAAKALYUToAqoCAECAFQRdGDQAgByAAKALcUToAq4CAECAFQRhGDQBBGEEYQbSCwIAAEIGAgIAAAAsgACAPQQFqNgLsUSAALQDyUUEBRw0DCyAAQQE6APBRDAILIAFBDEHUgsCAABCBgICAAAALIARBEmwhFCADQRJsIRUgAkESbCEWIAFBEmwhFyAAIAVByABsaiISQYA2aiETIBJBwChqIQ8gEkGAG2ohGCASQcANaiEZIBJBwMMAaiEaQQAhB0EAIRsDQCAXIAdBA2wiAmohASAWIAJqIQMgFSACaiEEIAJBf2ohCQJAAkADQCAHQQFqIQICQCAGIAdGDQAgByAGTg0CIAZBfUEDIAdBA0gbaiAHRw0CCyABQQNqIQEgA0EDaiEDIARBA2ohBCAJQQNqIQkgAiEHIAJBBkcNAAwCCwsgG0ESIBtBEksbIRxBACEMA0AgDEEDIAxBA0obIR0gCSAMaiEeIAEgDGpBAnRBgICACGohDSADIAxqQQJ0QZjOiQhqIQ4gBCAMakECdEGYzpIIaiEQAkADQCAdIAxGDQEgDigCACEfIBAoAgAhESANKAIAISAgDUEEaiENIA5BBGoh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f3NBB3YgBUEGdnJBgYKECHEgAEEEaigCACIFQX9zQQd2IAVBBnZyQYGChAhxIAAoAgAiBUF/c0EHdiAFQQZ2ckGBgoQIcSALampqaiELIABBEGoiACAGRw0ACwsgCCAHayEIIAkgDWohBSALQQh2Qf+B/AdxIAtB/4H8B3FqQYGABGxBEHYgCmohCiAMRQ0ACyAJIAdB/AFxQQJ0aiILKAIAIgBBf3NBB3YgAEEGdnJBgYKECHEhAAJAIAxBAUYNACALKAIEIgVBf3NBB3YgBUEGdnJBgYKECHEgAGohACAMQQJGDQAgCygCCCILQX9zQQd2IAtBBnZyQYGChAhxIABqIQALIABBCHZB/4EccSAAQf+B/AdxakGBgARsQRB2IApqIQoMAgsCQCACDQBBACEKDAILIAJBA3EhC0EAIQVBACEKAkAgAkEESQ0AIAJBDHEhBkEAIQpBACEFA0AgCiADIAVqIgAsAABBv39KaiAAQQFqLAAAQb9/SmogAEECaiwAAEG/f0pqIABBA2osAABBv39KaiEKIAYgBUEEaiIFRw0ACyALRQ0CCyADIAVqIQADQCAKIAAsAABBv39KaiEKIABBAWohACALQX9qIgsNAAwCCwsCQAJAAkAgAS8BDiIKDQBBACECDAELIAMgAmohBkEAIQIgAyELIAohBQNAIAsiACAGRg0CAkACQCAALAAAIgtBf0wNACAAQQFqIQsMAQsCQCALQWBPDQAgAEECaiELDAELIABBBEEDIAtBb0sbaiELCyALIABrIAJqIQIgBUF/aiIFDQALC0EAIQULIAogBWshCgsgCiABLwEMIgBJDQELIAEoAgAgAyACIAEoAgQoAgwRgICAgACAgICAAA8LIAAgCmshCUEAIQBBACEIAkACQAJAIARBHXZBA3EOBAIAAQICCyAJIQgMAQsgCUH+/wNxQQF2IQgLIARB////AHEhCiABKAIEIQsgASgCACEFAkACQANAIABB//8DcSAIQf//A3FPDQFBASEGIABBAWohACAFIAogCygCEBGBgICAAICAgIAARQ0ADAILC0EBIQYgBSADIAIgCygCDBGAgICAAICAgIAADQAgCSAIa0H//wNxIQhBACEAA0ACQCAAQf//A3EgCEkNAEEADwtBASEGIABBAWohACAFIAogCygCEBGBgICAAICAgIAARQ0ACwsgBgs4AgF/AX4jgICAgABBEGsiASSAgICAACAAKQIAIQIgASAANgIMIAEgAjcCBCABQQRqEJmAgIAAAAv0BAEIfyOAgICAAEEQayIEJICAgIAAAkACQAJAIANBAXENACACLQAAIgUNAUEAIQUMAgsgACACIANBAXYgASgCDBGAgICAAICAgIAAIQUMAQsgASgCDCEGQQAhBwNAIAJBAWohCAJAAkACQAJAAkAgBcBBf0oNACAFQf8BcSIJQYABRg0BIAlBwAFHDQMgBCABNgIEIAQgADYCACAEQqCAgIAGNwIIIAMgB0EDdGoiBSgCACAEIAUoAgQRgYCAgACAgICAAEUNAkEBIQUMBgsCQCAAIAggBUH/AXEiBSAGEYCAgIAAgICAgAANACAIIAVqIQIMBAtBASEFDAULAkAgACACQQNqIgUgAi8AASICIAYRgICAgACAgICAAA0AIAUgAmohAgwDC0EBIQUMBAsgB0EBaiEHIAghAgwBC0GggICABiEKAkAgBUEBcUUNACACQQVqIQggAigAASEKC0EAIQkCQAJAIAVBAnENAEEAIQsgCCECDAELIAhBAmohAiAILwAAIQsLAkACQCAFQQRxDQAgAiEIDAELIAJBAmohCCACLwAAIQkLAkACQCAFQQhxDQAgCCECDAELIAhBAmohAiAILwAAIQcLAkAgBUEQcUUNACADIAtB//8DcUEDdGovAQQhCwsCQCAFQSBxRQ0AIAMgCUH//wNxQQN0ai8BBCEJCyAEIAk7AQ4gBCALOwEMIAQgCjYCCCAEIAE2AgQgBCAANgIAAkAgAyAHQQN0aiIFKAIAIAQgBSgCBBGBgICAAICAgIAARQ0AQQEhBQwDCyAHQQFqIQcLIAItAAAiBQ0AC0EAIQULIARBEGokgICAgAAgBQvfBgILfwF+I4CAgIAAQRBrIgIkgICAgABBCiEDIAAoAgAiBCEFAkAgBEHoB0kNAEEKIQMgBCEFA0AgAkEGaiADaiIGQXxqIAUiACAAQZDOAG4iBUGQzgBsayIHQf//A3FB5ABuIghBAXQvALiDwIAAOwAAIAZBfmogByAIQeQAbGtB//8DcUEBdC8AuIPAgAA7AAAgA0F8aiEDIABB/6ziBEsNAAsLAkACQCAFQQlLDQAgBSEADAELIAJBBmogA0F+aiIDaiAFIAVB//8DcUHkAG4iAEHkAGxrQf//A3FBAXQvALiDwIAAOwAACwJAAkAgBEUNACAARQ0BCyACQQZqIANBf2oiA2ogAEEBdC0AuYPAgAA6AAALQStBfyABKAIIIgBBgICAAXEiBRshBCAAQYCAgARxQRd2IQkgAkEGaiADaiEKAkACQCAFQRV2QQogA2siC2oiByABLwEMIghPDQACQAJAAkAgAEGAgIAIcQ0AIAggB2shDEEAIQNBACEIAkACQAJAIABBHXZBA3EOBAIAAQACCyAMIQgMAQsgDEH+/wNxQQF2IQgLIABB////AHEhByABKAIEIQYgASgCACEFA0AgA0H//wNxIAhB//8DcU8NAkEBIQAgA0EBaiEDIAUgByAGKAIQEYGAgIAAgICAgABFDQAMBQsLIAEgASkCCCINp0GAgID/eXFBsICAgAJyNgIIQQEhACABKAIAIgUgASgCBCIGIAQgCRCPgICAAA0DQQAhAyAIIAdrQf//A3EhBwNAIANB//8DcSAHTw0CQQEhACADQQFqIQMgBUEwIAYoAhARgYCAgACAgICAAEUNAAwECwtBASEAIAUgBiAEIAkQj4CAgAANAiAFIAogCyAGKAIMEYCAgIAAgICAgAANAiAMIAhrQf//A3EhCEEAIQMDQAJAIANB//8DcSAISQ0AQQAhAAwEC0EBIQAgA0EBaiEDIAUgByAGKAIQEYGAgIAAgICAgABFDQAMAwsLQQEhACAFIAogCyAGKAIMEYCAgIAAgICAgAANASABIA03AghBACEADAELQQEhACABKAIAIgMgASgCBCIFIAQgCRCPgICAAA0AIAMgCiALIAUoAgwRgICAgACAgICAACEACyACQRBqJICAgIAAIAALRgACQCACQX9GDQAgACACIAEoAhARgYCAgACAgICAAEUNAEEBDwsCQCADDQBBAA8LIAAgA0EAIAEoAgwRgICAgACAgICAAAsQACAAQd0AIAEQioCAgAAAC1IBAX8jgICAgABBEGsiACSAgICAACAAQRw2AgQgAEGch8CAADYCACAAQYKAgIAArUIghiAArYQ3AwhBtYDAgAAgAEEIakG4h8CAABCKgICAAAALFwBBgIXAgABBM0GMh8CAABCKgICAAAALyQEBAn8jgICAgABBEGsiBCSAgICAAEEAQQAoAsyLwIAAIgVBAWo2AsyLwIAAAkAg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TFdxdmpZa0dfNWFsbG9jN3Jhd192ZWMxN2NhcGFjaXR5X292ZXJmbG93CThfUk52Q3M2ZFdsSnpMSUoyWl83X19fcnVzdGMyNl9fX3J1c3RfYWxsb2NfZXJyb3JfaGFuZGxlcgosX1JOdk50Q3N6bVp6cmtBNkRDXzRjb3JlOXBhbmlja2luZzlwYW5pY19mbXQLN19STnZYczFpX050Q3N6bVp6cmtBNkRDXzRjb3JlM2ZtdFJlTnRCNl83RGlzcGxheTNmbXRCOF8MLl9STnZDczZkV2xKekxJSjJaXzdfX19ydXN0YzE3cnVzdF9iZWdpbl91bndpbmQNIl9STnZOdENzem1aenJrQTZEQ180Y29yZTNmbXQ1d3JpdGUOPl9STnZYc2lfTnROdE50Q3N6bVp6cmtBNkRDXzRjb3JlM2ZtdDNudW0zaW1wak50QjlfN0Rpc3BsYXkzZm10D01fUk52TnZNc2FfTnRDc3ptWnpya0E2RENfNGNvcmUzZm10TnRCN185Rm9ybWF0dGVyMTJwYWRfaW50ZWdyYWwxMndyaXRlX3ByZWZpeBAoX1JOdk50Q3N6bVp6cmtBNkRDXzRjb3JlOXBhbmlja2luZzVwYW5pYxEuX1JOdk50Q3N6bVp6cmtBNkRDXzRjb3JlNm9wdGlvbjEzZXhwZWN0X2ZhaWxlZBJKX1JOdk50TnRDc3ptWnpya0E2RENfNGNvcmU5cGFuaWNraW5nMTFwYW5pY19jb25zdDIzcGFuaWNfY29uc3RfZGl2X2J5X3plcm8TM19STnZOdENzZGJiclVFU2JodWpfM3N0ZDlwYW5pY2tpbmcxNXBhbmljX3dpdGhfaG9vaxQnX1JOdkNzNmRXbEp6TElKMlpfN19fX3J1c3RjMTBydXN0X3BhbmljFWVfUk52TXMwX050Q3Nld21GSzlrbk1oTV84ZGxtYWxsb2M4ZGxtYWxsb2NJTnRCNV84RGxtYWxsb2NOdE50QjdfM3N5czZTeXN0ZW1FNm1hbGxvY0NzZGJiclVFU2JodWpfM3N0ZBZ6X1JOdllJTnROdk50Q3NkYmJyVUVTYmh1al8zc3RkOXBhbmlja2luZzExYmVnaW5fcGFuaWM3UGF5bG9hZFJlRU50TnRDc2pHUExXcXZqWWtHXzVhbGxvYzlwYW5pY2tpbmcxMlBhbmljUGF5bG9hZDZhc19zdHJCOV8XQl9STnZYTnRDc3ptWnpya0E2RENfNGNvcmUzYW55UmVOdEIyXzNBbnk3dHlwZV9pZENzZGJiclVFU2JodWpfM3N0ZBhkX1JJTnZOdE50Q3NkYmJyVUVTYmh1al8zc3RkM3N5czliYWNrdHJhY2UyNl9fX3J1c3RfZW5kX3Nob3J0X2JhY2t0cmFjZU5DTnZOdEI2XzVhbGxvYzhydXN0X29vbTB6RUI2XxluX1JJTnZOdE50Q3NkYmJyVUVTYmh1al8zc3RkM3N5czliYWNrdHJhY2UyNl9fX3J1c3RfZW5kX3Nob3J0X2JhY2t0cmFjZU5DTnZOdEI2XzlwYW5pY2tpbmcxM3BhbmljX2hhbmRsZXIwekVCNl8aN19STkNOdk50Q3NkYmJyVUVTYmh1al8zc3RkOXBhbmlja2luZzEzcGFuaWNfaGFuZGxlcjBCNV8bcV9SSU52TnRDc3ptWnpya0E2RENfNGNvcmUzcHRyOWRyb3BfZ2x1ZU50TnZOdENzZGJiclVFU2JodWpfM3N0ZDlwYW5pY2tpbmcxM3BhbmljX2hhbmRsZXIxOUZvcm1hdFN0cmluZ1BheWxvYWRFQkdfHGNfUk52TXMwX050Q3Nld21GSzlrbk1oTV84ZGxtYWxsb2M4ZGxtYWxsb2NJTnRCNV84RGxtYWxsb2NOdE50QjdfM3N5czZTeXN0ZW1FNGZyZWVDc2RiYnJVRVNiaHVqXzNzdGQdd19STnZYczBfTnZOdENzZGJiclVFU2JodWpfM3N0ZDlwYW5pY2tpbmcxM3BhbmljX2hhbmRsZXJOdEI1XzE5Rm9ybWF0U3RyaW5nUGF5bG9hZE50TnRDc3ptWnpya0E2RENfNGNvcmUzZm10N0Rpc3BsYXkzZm10HokBX1JOdlhzX052TnRDc2RiYnJVRVNiaHVqXzNzdGQ5cGFuaWNraW5nMTNwYW5pY19oYW5kbGVyTnRCNF8xOUZvcm1hdFN0cmluZ1BheWxvYWROdE50Q3NqR1BMV3F2allrR181YWxsb2M5cGFuaWNraW5nMTJQYW5pY1BheWxvYWQ4dGFrZV9ib3gfhAFfUk52WHNfTnZOdENzZGJiclVFU2JodWpfM3N0ZDlwYW5pY2tpbmcxM3BhbmljX2hhbmRsZXJOdEI0XzE5Rm9ybWF0U3RyaW5nUGF5bG9hZE50TnRDc2pHUExXcXZqWWtHXzVhbGxvYzlwYW5pY2tpbmcxMlBhbmljUGF5bG9hZDNnZXQghAFfUklOdk52TXM1X050Q3NqR1BMV3F2allrR181YWxsb2M3cmF3X3ZlY0lOdEI4XzExUmF3VmVjSW5uZXJwRTdyZXNlcnZlMjFkb19yZXNlcnZlX2FuZF9oYW5kbGVOdE50QmFfNWFsbG9jNkdsb2JhbEVDc2RiYnJVRVNiaHVqXzNzdGQhV19STnZNczhfTnRDc2pHUExXcXZqWWtHXzVhbGxvYzdyYXdfdmVjTnRCNV8xMVJhd1ZlY0lubmVyMTFmaW5pc2hfZ3Jvd0NzZGJiclVFU2JodWpfM3N0ZCJgX1JJTnZOdENzem1aenJrQTZEQ180Y29yZTNwdHI5ZHJvcF9nbHVlTnROdENzakdQTFdxdmpZa0dfNWFsbG9jNnN0cmluZzZTdHJpbmdFQ3NkYmJyVUVTYmh1al8zc3RkI2ZfUk52WE50Q3N6bVp6cmtBNkRDXzRjb3JlM2FueU50TnRDc2pHUExXcXZqWWtHXzVhbGxvYzZzdHJpbmc2U3RyaW5nTnRCMl8zQW55N3R5cGVfaWRDc2RiYnJVRVNiaHVqXzNzdGQkXl9STnZYc1pfTnRDc2pHUExXcXZqWWtHXzVhbGxvYzZzdHJpbmdOdEI1XzZTdHJpbmdOdE50Q3N6bVp6cmtBNkRDXzRjb3JlM2ZtdDVXcml0ZTl3cml0ZV9zdHIuOTElYF9STnZYc1pfTnRDc2pHUExXcXZqWWtHXzVhbGxvYzZzdHJpbmdOdEI1XzZTdHJpbmdOdE50Q3N6bVp6cmtBNkRDXzRjb3JlM2ZtdDVXcml0ZTEwd3JpdGVfY2hhci45MiZnX1JOdllOdE50Q3NqR1BMV3F2allrR181YWxsb2M2c3RyaW5nNlN0cmluZ050TnRDc3ptWnpya0E2RENfNGNvcmUzZm10NVdyaXRlOXdyaXRlX2ZtdENzZGJiclVFU2JodWpfM3N0ZCdsX1JOdk1zMF9OdENzZXdtRks5a25NaE1fOGRsbWFsbG9jOGRsbWFsbG9jSU50QjVfOERsbWFsbG9jTnROdEI3XzNzeXM2U3lzdGVtRTEydW5saW5rX2NodW5rQ3NkYmJyVUVTYmh1al8zc3RkKG1fUk52TXMwX050Q3Nld21GSzlrbk1oTV84ZGxtYWxsb2M4ZGxtYWxsb2NJTnRCNV84RGxtYWxsb2NOdE50QjdfM3N5czZTeXN0ZW1FMTNkaXNwb3NlX2NodW5rQ3NkYmJyVUVTYmh1al8zc3RkKXRfUk52WHMyX052TnRDc2RiYnJVRVNiaHVqXzNzdGQ5cGFuaWNraW5nMTNwYW5pY19oYW5kbGVyTnRCNV8xNlN0YXRpY1N0clBheWxvYWROdE50Q3N6bVp6cmtBNkRDXzRjb3JlM2ZtdDdEaXNwbGF5M2ZtdCqHAV9STnZYczFfTnZOdENzZGJiclVFU2JodWpfM3N0ZDlwYW5pY2tpbmcxM3BhbmljX2hhbmRsZXJOdEI1XzE2U3RhdGljU3RyUGF5bG9hZE50TnRDc2pHUExXcXZqWWtHXzVhbGxvYzlwYW5pY2tpbmcxMlBhbmljUGF5bG9hZDh0YWtlX2JveCuCAV9STnZYczFfTnZOdENzZGJiclVFU2JodWpfM3N0ZDlwYW5pY2tpbmcxM3BhbmljX2hhbmRsZXJOdEI1XzE2U3RhdGljU3RyUGF5bG9hZE50TnRDc2pHUExXcXZqWWtHXzVhbGxvYzlwYW5pY2tpbmcxMlBhbmljUGF5bG9hZDNnZXQshQFfUk52WHMxX052TnRDc2RiYnJVRVNiaHVqXzNzdGQ5cGFuaWNraW5nMTNwYW5pY19oYW5kbGVyTnRCNV8xNlN0YXRpY1N0clBheWxvYWROdE50Q3NqR1BMV3F2allrR181YWxsb2M5cGFuaWNraW5nMTJQYW5pY1BheWxvYWQ2YXNfc3RyLXJfUk52TXMwX050Q3Nld21GSzlrbk1oTV84ZGxtYWxsb2M4ZGxtYWxsb2NJTnRCNV84RGxtYWxsb2NOdE50QjdfM3N5czZTeXN0ZW1FMThpbnNlcnRfbGFyZ2VfY2h1bmtDc2RiYnJVRVNiaHVqXzNzdGQuJ19STnZOdENzZGJiclVFU2JodWpfM3N0ZDVhbGxvYzhydXN0X29vbQcSAQAPX19zdGFja19wb2ludGVyCRECAAcucm9kYXRhAQUuZGF0YQBOCXByb2R1Y2VycwIIbGFuZ3VhZ2UBBFJ1c3QADHByb2Nlc3NlZC1ieQEFcnVzdGMeMS4xMDAuMSAoMjBkZGQwMTcxIDIwMjYtMTEtMjUpAJQBD3RhcmdldF9mZWF0dXJlcwgrC2J1bGstbWVtb3J5Kw9idWxrLW1lbW9yeS1vcHQrFmNhbGwtaW5kaXJlY3Qtb3ZlcmxvbmcrCm11bHRpdmFsdWUrD211dGFibGUtZ2xvYmFscysTbm9udHJhcHBpbmctZnB0b2ludCsPcmVmZXJlbmNlLXR5cGVzKwhzaWduLWV4dA==';
let WASM = null; // {exports, mem, offs}
function initWasm(T) {
  try {
    const bytes = Buffer.from(WASM_B64, 'base64');
    const mod = new WebAssembly.Module(bytes);
    const inst = new WebAssembly.Instance(mod, {});
    const mem = inst.exports.memory;
    const need = 128 * 1024 * 1024;
    if (mem.buffer.byteLength < need) mem.grow(Math.ceil((need - mem.buffer.byteLength) / 65536));
    const offPtr = 512;
    inst.exports.table_offsets(offPtr);
    const offs = new Int32Array(mem.buffer, offPtr, 10);
    const putI32 = (off, arr) => { new Int32Array(mem.buffer, off, arr.length).set(arr); };
    const putU8 = (off, arr) => { new Uint8Array(mem.buffer, off, arr.length).set(arr); };
    putI32(offs[0], T.twistMove); putI32(offs[1], T.flipMove); putI32(offs[2], T.sliceMove); putI32(offs[3], T.cornerMove);
    putU8(offs[4], T.twistSlice); putU8(offs[5], T.flipSlice); putU8(offs[6], T.twistFlip);
    putU8(offs[7], MEP);
    WASM = { exports: inst.exports, mem, offs };
    return true;
  } catch (e) {
    WASM = null;
    // JS fallback at WASM-tuned budgets would exceed the 60s wall; scale down.
    TF_PHASEA = 7000000; TF_B13CAP = 24000000; TF_PASS3CAP = 0; TF_GLOBAL_CAP = 150000000;
    return false;
  }
}
function phase1DFSWasm(cubie, T, bound, ctr, onG1, sortChildren, stopAtFirst) {
  const { exports: ex, mem, offs } = WASM;
  const ep0Off = offs[8], hitBufOff = offs[9];
  new Uint8Array(mem.buffer, ep0Off, 12).set(cubie.ep);
  const tw0 = twistOf(cubie.co), fl0 = flipOf(cubie.eo), sl0 = sliceOf(cubie.ep), cp0 = cornerPermOf(cubie.cp);
  let stopped = false;
  let skipFirst = false;
  for (let attempt = 0; attempt < 2; attempt++) {
    const remaining = ctr.limit - ctr.n;
    const nodes = ex.phase1_dfs(tw0, fl0, sl0, cp0, bound, remaining, sortChildren ? 1 : 0, (stopAtFirst && attempt === 0) ? 1 : 0);
    ctr.n += nodes;
    const hits = ex.get_hits();
    const buf = new Uint8Array(mem.buffer);
    const i32 = new Int32Array(mem.buffer);
    let consumed = false;
    for (let hi = 0; hi < hits; hi++) {
      if (skipFirst && hi === 0) continue;
      const rec = hitBufOff + hi * 36;
      const g = buf[rec];
      const cp = i32[(rec + 4) / 4];
      const ep = buf.slice(rec + 8, rec + 20);
      const path = [];
      for (let i = 0; i < g; i++) path.push(buf[rec + 20 + i]);
      if (onG1(g, cp, ep, path)) { stopped = true; consumed = true; break; }
    }
    if (consumed || !stopAtFirst || attempt === 1) break;
    // stopAtFirst hit did not satisfy onG1: re-run full exploration once.
    skipFirst = true;
  }
  if (ex.get_stopped() === 1 && !stopAtFirst) stopped = true; // MAX_HITS cap
  return stopped;
}

function phase1DFS(cubie, T, bound, ctr, onG1, sortChildren = false, stopAtFirst = false) {
  if (WASM && !process.env.TF_NOWASM) return phase1DFSWasm(cubie, T, bound, ctr, onG1, sortChildren, stopAtFirst);
  return phase1DFSJS(cubie, T, bound, ctr, onG1, sortChildren);
}

// Phase-1 DFS over coordinates (twist, flip, slice, cornerPerm). ep is NOT
// tracked during the search (Track 839 throughput change: 1.8x nodes/s);
// it is reconstructed by replaying `path` on cubie.ep at G1 hits only.
// Prunes g + h1 > bound. At G1 states calls onG1(g, cornerPerm, ep, path);
// if it returns true the search stops. Returns true if stopped by onG1.
function phase1DFSJS(cubie, T, bound, ctr, onG1, sortChildren = false) {
  const { twistMove, flipMove, sliceMove, cornerMove, twistSlice, flipSlice, twistFlip } = T;
  const path = [];
  let stopped = false;
  const CM = [], CH = [], CT = [], CF = [], CS = [], CC = [];
  for (let d = 0; d < 24; d++) { CM.push(new Int32Array(18)); CH.push(new Int32Array(18)); CT.push(new Int32Array(18)); CF.push(new Int32Array(18)); CS.push(new Int32Array(18)); CC.push(new Int32Array(18)); }
  const epHit = new Uint8Array(12);
  // Track 839 micro-opt: precomputed move lists per lastFace (-1 -> index 6),
  // preserving the exact f/p ascending order and opposite-face rule.
  const MOVES = [];
  for (let lf = -1; lf < 6; lf++) {
    const list = [];
    for (let f = 0; f < 6; f++) {
      if (f === lf) continue;
      const opp = f < 3 ? f + 3 : f - 3;
      if (lf === opp && f < lf) continue;
      for (let p = 0; p < 3; p++) list.push(f * 3 + p);
    }
    MOVES.push(list);
  }
  function dfs(twist, flip, slice, cornerPerm, g, lastFace, qh) {
    if (stopped || ctr.n > ctr.limit) return;
    ctr.n++;
    const hc = twistFlip[twist * 2048 + flip];
    const h = qh > hc ? qh : hc;
    if (g + h > bound) return;
    if (twist === 0 && flip === 0 && slice === 0) {
      epHit.set(cubie.ep);
      for (let i = 0; i < g; i++) {
        const b = path[i] * 12;
        for (let k = 0; k < 12; k++) _tep[k] = epHit[MEP[b + k]];
        epHit.set(_tep);
      }
      if (onG1(g, cornerPerm, epHit, path)) stopped = true;
      return;
    }
    if (g >= bound) return;
    const cm = CM[g], ch = CH[g], ct = CT[g], cf = CF[g], cs = CS[g], cc = CC[g];
    const moves = MOVES[lastFace + 1];
    let nc = 0;
    for (let mi = 0; mi < moves.length; mi++) {
      const m = moves[mi];
      const nt = twistMove[twist * 18 + m], nf = flipMove[flip * 18 + m], ns = sliceMove[slice * 18 + m];
      const a = twistSlice[nt * 495 + ns], b = flipSlice[nf * 495 + ns];
      const nqh = a > b ? a : b;
      if (g + 1 + nqh > bound) continue;
      cm[nc] = m; ch[nc] = nqh; ct[nc] = nt; cf[nc] = nf; cs[nc] = ns;
      cc[nc] = cornerMove[cornerPerm * 18 + m];
      nc++;
    }
    if (sortChildren) {
      for (let i = 1; i < nc; i++) {
        const vm = cm[i], vh = ch[i], vt = ct[i], vf = cf[i], vs = cs[i], vc = cc[i];
        let j = i - 1;
        while (j >= 0 && ch[j] > vh) { cm[j+1]=cm[j]; ch[j+1]=ch[j]; ct[j+1]=ct[j]; cf[j+1]=cf[j]; cs[j+1]=cs[j]; cc[j+1]=cc[j]; j--; }
        cm[j+1]=vm; ch[j+1]=vh; ct[j+1]=vt; cf[j+1]=vf; cs[j+1]=vs; cc[j+1]=vc;
      }
    }
    for (let i = 0; i < nc; i++) {
      path.push(cm[i]);
      dfs(ct[i], cf[i], cs[i], cc[i], g + 1, FACE_OF[cm[i]], ch[i]);
      path.pop();
      if (stopped || ctr.n > ctr.limit) return;
    }
  }
  const tw0 = twistOf(cubie.co), fl0 = flipOf(cubie.eo), sl0 = sliceOf(cubie.ep);
  const qh0 = Math.max(twistSlice[tw0 * 495 + sl0], flipSlice[fl0 * 495 + sl0]);
  dfs(tw0, fl0, sl0, cornerPermOf(cubie.cp), 0, -1, qh0);
  return stopped;
}
// First complete solution: phase-1 IDA* (increasing bound, first G1 hit) + optimal phase-2.
function firstSolution(cubie, T, ctr) {
  const { twistSlice, flipSlice, twistFlip } = T;
  const tw0 = twistOf(cubie.co), fl0 = flipOf(cubie.eo), sl0 = sliceOf(cubie.ep);
  if (tw0 === 0 && fl0 === 0 && sl0 === 0) {
    const r = solvePhase2b(cornerPermOf(cubie.cp), udEdgePermOf(cubie.ep), slicePermOf(cubie.ep), T, 30, ctr, Infinity);
    return r.moves;
  }
  let result = null;
  const h1 = Math.max(twistSlice[tw0 * 495 + sl0], flipSlice[fl0 * 495 + sl0], twistFlip[tw0 * 2048 + fl0]);
  for (let bound = h1; bound <= 12 && !result; bound++) {
    phase1DFS(cubie, T, bound, ctr, (g, cp, ep, path) => {
      const ep0 = permRankRange(ep, 0, 8, 0);
      const sp0 = permRankRange(ep, 8, 4, 8);
      const r = solvePhase2b(cp, ep0, sp0, T, 30, ctr, Infinity);
      if (r.moves) { result = path.slice(0, g).concat(r.moves); return true; }
      return false;
    }, false, true);
    if (ctr.n > ctr.limit) break;
  }
  return result;
}

// Search for any two-phase solution with total length <= target.
// Returns moves or null. Phase-2 results cached in p2cache (exact moves or proven lb).
function searchTotal(cubie, T, target, ctr, p2cache) {
  const { cornerSlice, edgeSlice } = T;
  let result = null;
  phase1DFS(cubie, T, target, ctr, (g, cp, ep, path) => {
    const ep0 = permRankRange(ep, 0, 8, 0);
    const sp0 = permRankRange(ep, 8, 4, 8);
    const key = (cp * 40320 + ep0) * 24 + sp0;
    const cached = p2cache.get(key);
    if (cached !== undefined) {
      if (cached.moves) {
        if (g + cached.moves.length <= target) {
          result = path.slice(0, g).concat(cached.moves);
          return true;
        }
        return false;
      }
      if (g + cached.lb > target) return false;
    }
    const h2 = Math.max(cornerSlice[cp * 24 + sp0], edgeSlice[ep0 * 24 + sp0]);
    if (g + h2 > target) return false;
    const r = solvePhase2b(cp, ep0, sp0, T, target - g, ctr, P2_CAP);
    if (r.moves) {
      p2cache.set(key, { moves: r.moves });
      result = path.slice(0, g).concat(r.moves);
      return true;
    }
    if (r.exact) p2cache.set(key, { lb: target - g + 1 });
    return false;
  }, false, true);
  return result;
}

function twoPhaseTotal(cubie, T, budget) {
  const ctr = { n: 0, budget, limit: budget };
  let best = firstSolution(cubie, T, ctr);
  if (!best) return { moves: null, nodes: ctr.n };
  best = simplifyMoves(best);
  let bestLen = best.length;
  const p2cache = new Map();
  const sl0 = sliceOf(cubie.ep);
  const lb = Math.max(T.twistSlice[twistOf(cubie.co) * 495 + sl0], T.flipSlice[flipOf(cubie.eo) * 495 + sl0]);
  let target = bestLen - 1;
  while (target >= lb && ctr.n <= ctr.limit) {
    const sol = searchTotal(cubie, T, target, ctr, p2cache);
    if (sol) {
      const s = simplifyMoves(sol);
      if (s.length < bestLen) { best = s; bestLen = s.length; }
      target = bestLen - 1;
    } else break;
  }
  return { moves: best, nodes: ctr.n };
}
// Alternative strategy: enumerate phase-1 solutions by increasing phase-1 length
// (IDA* bounds h1..12), solving phase-2 optimally (uncapped) at each new G1 state.
// Charges the caller's shared cube-level counter ctr (ctr.limit is this view's
// ceiling). seedBest, when given, is an already-found solution in this frame
// (the fallback-first result for the identity view) and skips the first-solution
// search. Returns nodes consumed from ctr during this call.
function twoPhaseEnum2(cubie, T, ctr, seedBest) {
  const { twistSlice, flipSlice, twistFlip, cornerSlice, edgeSlice } = T;
  const n0 = ctr.n;
  let best = seedBest ?? firstSolution(cubie, T, ctr);
  if (!best) return { moves: null, nodes: ctr.n - n0 };
  best = simplifyMoves(best);
  let bestLen = best.length;
  const p2cache = new Map();
  const tw0 = twistOf(cubie.co), fl0 = flipOf(cubie.eo), sl0 = sliceOf(cubie.ep);
  const h1 = Math.max(twistSlice[tw0 * 495 + sl0], flipSlice[fl0 * 495 + sl0], twistFlip[tw0 * 2048 + fl0]);
  for (let p1Bound = h1; p1Bound <= TF_MAXP1; p1Bound++) {
    if (p1Bound >= bestLen) break;
    phase1DFS(cubie, T, p1Bound, ctr, (g, cp, ep, path) => {
      const ep0 = permRankRange(ep, 0, 8, 0);
      const sp0 = permRankRange(ep, 8, 4, 8);
      const key = (cp * 40320 + ep0) * 24 + sp0;
      const cached = p2cache.get(key);
      if (cached !== undefined) {
        if (cached.moves) {
          if (g + cached.moves.length < bestLen) {
            best = simplifyMoves(path.slice(0, g).concat(cached.moves));
            bestLen = best.length;
          }
          return false;
        }
        if (g + cached.lb >= bestLen) return false;
        // else: fall through and try phase-2 (a shorter phase-1 path may now work)
      }
      const h2 = Math.max(cornerSlice[cp * 24 + sp0], edgeSlice[ep0 * 24 + sp0]);
      if (g + h2 >= bestLen) { p2cache.set(key, { lb: h2 }); return false; }
      const r = solvePhase2b(cp, ep0, sp0, T, bestLen - g - 1, ctr, Infinity);
      if (r.moves) {
        p2cache.set(key, { moves: r.moves });
        if (g + r.moves.length < bestLen) {
          best = simplifyMoves(path.slice(0, g).concat(r.moves));
          bestLen = best.length;
        }
      } else if (r.exact) {
        p2cache.set(key, { lb: bestLen - g });
      }
      return false;
    });
    if (ctr.n > ctr.limit) break;
  }
  return { moves: best, nodes: ctr.n - n0 };
}
// Track F ranked variant: ONE phase-1 DFS to bound min(12, cap-1) collecting
// every G1 endpoint (deduped by phase-2 coordinates, keeping the shortest
// phase-1 path), then phase-2 solved optimally in increasing (g + h2_lb)
// order, stopping as soon as no remaining endpoint can beat the current best.
// cap = min(view best, global best across views) so later views only search
// for strict improvements. Charges the shared counter ctr (ctr.limit is this
// view's ceiling). seedBest as in twoPhaseEnum2. Returns {moves, nodes}.
function twoPhaseRanked(cubie, T, ctr, seedBest, globalBestLen) {
  const { twistSlice, flipSlice, twistFlip, cornerSlice, edgeSlice } = T;
  const n0 = ctr.n;
  let best = seedBest ?? firstSolution(cubie, T, ctr);
  if (!best) return { moves: null, nodes: ctr.n - n0 };
  best = simplifyMoves(best);
  let bestLen = best.length;
  let cap = Math.min(bestLen, globalBestLen ?? Infinity);
  const tw0 = twistOf(cubie.co), fl0 = flipOf(cubie.eo), sl0 = sliceOf(cubie.ep);
  const h1 = Math.max(twistSlice[tw0 * 495 + sl0], flipSlice[fl0 * 495 + sl0], twistFlip[tw0 * 2048 + fl0]);
  const bound = Math.min(TF_MAXP1, cap - 1);
  if (bound < h1 || ctr.n > ctr.limit) return { moves: best, nodes: ctr.n - n0 };
  // Collect endpoints, deduped by phase-2 coordinate key, shortest g wins.
  const endpoints = new Map();
  phase1DFS(cubie, T, bound, ctr, (g, cp, ep, path) => {
    const ep0 = permRankRange(ep, 0, 8, 0);
    const sp0 = permRankRange(ep, 8, 4, 8);
    const key = (cp * 40320 + ep0) * 24 + sp0;
    const prev = endpoints.get(key);
    if (prev === undefined || g < prev.g) {
      const h2 = Math.max(cornerSlice[cp * 24 + sp0], edgeSlice[ep0 * 24 + sp0]);
      endpoints.set(key, { g, cp, ep0, sp0, h2, key, path: path.slice(0, g) });
    }
    return false;
  });
  // Rank by g + h2_lb ascending; deterministic tie-break on the numeric key.
  const ranked = [...endpoints.values()].sort((a, b) => (a.g + a.h2) - (b.g + b.h2) || a.key - b.key);
  for (const e of ranked) {
    if (ctr.n > ctr.limit) break;
    if (e.g + e.h2 >= cap) break; // sorted: nothing later can improve
    const r = solvePhase2b(e.cp, e.ep0, e.sp0, T, cap - e.g - 1, ctr, Infinity);
    if (r.moves) {
      const total = e.g + r.moves.length;
      if (total < cap) {
        const cand = simplifyMoves(e.path.concat(r.moves));
        if (cand.length < bestLen) { best = cand; bestLen = cand.length; }
        if (cand.length < cap) cap = cand.length;
      }
    }
  }
  return { moves: best, nodes: ctr.n - n0 };
}
// Track F ranked v2: bound-by-bound collect+rank. For each phase-1 bound
// h1..TF_MAXP1: collect endpoints (persistent dedup Map, shortest g wins),
// then solve phase-2 optimally for unprocessed endpoints in increasing
// (g + h2_lb) order until none can beat cap = min(view best, global best).
// Interleaving avoids ranked v1's collect-starvation: cheap bounds improve
// cap early, so expensive bounds' endpoints are mostly pruned unsearched.
// An endpoint is processed once: later bounds only add longer paths to it
// (dedup keeps min g) and cap only decreases, so a phase-2 proof at an
// earlier cap stays valid.
function twoPhaseRanked2(cubie, T, ctr, seedBest, globalBestLen) {
  const { twistSlice, flipSlice, twistFlip, cornerSlice, edgeSlice } = T;
  const n0 = ctr.n;
  let best = seedBest ?? firstSolution(cubie, T, ctr);
  if (!best) return { moves: null, nodes: ctr.n - n0 };
  best = simplifyMoves(best);
  let bestLen = best.length;
  let cap = Math.min(bestLen, globalBestLen ?? Infinity);
  const tw0 = twistOf(cubie.co), fl0 = flipOf(cubie.eo), sl0 = sliceOf(cubie.ep);
  const h1 = Math.max(twistSlice[tw0 * 495 + sl0], flipSlice[fl0 * 495 + sl0], twistFlip[tw0 * 2048 + fl0]);
  const endpoints = new Map();
  const processed = new Set();
  const maxBound = Math.min(TF_MAXP1, cap - 1);
  for (let bound = h1; bound <= maxBound; bound++) {
    if (bound >= cap) break;
    phase1DFS(cubie, T, bound, ctr, (g, cp, ep, path) => {
      const ep0 = permRankRange(ep, 0, 8, 0);
      const sp0 = permRankRange(ep, 8, 4, 8);
      const key = (cp * 40320 + ep0) * 24 + sp0;
      const prev = endpoints.get(key);
      if (prev === undefined || g < prev.g) {
        const h2 = Math.max(cornerSlice[cp * 24 + sp0], edgeSlice[ep0 * 24 + sp0]);
        endpoints.set(key, { g, cp, ep0, sp0, h2, key, path: path.slice(0, g) });
      }
      return false;
    });
    if (ctr.n > ctr.limit) break;
    const ranked = [...endpoints.values()]
      .filter((e) => !processed.has(e.key))
      .sort((a, b) => (a.g + a.h2) - (b.g + b.h2) || a.key - b.key);
    for (const e of ranked) {
      if (ctr.n > ctr.limit) break;
      if (e.g + e.h2 >= cap) break;
      processed.add(e.key);
      const r = solvePhase2b(e.cp, e.ep0, e.sp0, T, cap - e.g - 1, ctr, Infinity);
      if (r.moves) {
        const cand = simplifyMoves(e.path.concat(r.moves));
        if (cand.length < bestLen) { best = cand; bestLen = cand.length; }
        if (cand.length < cap) cap = cand.length;
      }
    }
    if (ctr.n > ctr.limit) break;
  }
  return { moves: best, nodes: ctr.n - n0 };
}
// Track F rank3: Enum2's interleaved enumeration (robust to budget
// truncation) + sorted phase-1 children (promising endpoints first) +
// global-best cap: phase-2 only searches for totals strictly below
// cap = min(view best, global best across views), so later views do not
// burn nodes proving bounds the global best already beats.
function twoPhaseEnum4(cubie, T, ctr, seedBest, globalBestLen) {
  const { twistSlice, flipSlice, twistFlip, cornerSlice, edgeSlice } = T;
  const n0 = ctr.n;
  let best = seedBest ?? firstSolution(cubie, T, ctr);
  if (!best) return { moves: null, nodes: ctr.n - n0 };
  best = simplifyMoves(best);
  let bestLen = best.length;
  let cap = Math.min(bestLen, globalBestLen ?? Infinity);
  const p2cache = new Map();
  const tw0 = twistOf(cubie.co), fl0 = flipOf(cubie.eo), sl0 = sliceOf(cubie.ep);
  const h1 = Math.max(twistSlice[tw0 * 495 + sl0], flipSlice[fl0 * 495 + sl0], twistFlip[tw0 * 2048 + fl0]);
  for (let p1Bound = Math.max(h1, TF_MINP1); p1Bound <= TF_MAXP1; p1Bound++) {
    if (p1Bound >= cap) break;
    phase1DFS(cubie, T, p1Bound, ctr, (g, cp, ep, path) => {
      const ep0 = permRankRange(ep, 0, 8, 0);
      const sp0 = permRankRange(ep, 8, 4, 8);
      const key = (cp * 40320 + ep0) * 24 + sp0;
      const cached = p2cache.get(key);
      if (cached !== undefined) {
        if (cached.moves) {
          if (g + cached.moves.length < cap) {
            const cand = simplifyMoves(path.slice(0, g).concat(cached.moves));
            if (cand.length < bestLen) { best = cand; bestLen = cand.length; }
            if (cand.length < cap) cap = cand.length;
          }
          return false;
        }
        if (g + cached.lb >= cap) return false;
      }
      const h2 = Math.max(cornerSlice[cp * 24 + sp0], edgeSlice[ep0 * 24 + sp0]);
      if (g + h2 >= cap) { p2cache.set(key, { lb: h2 }); return false; }
      const r = solvePhase2b(cp, ep0, sp0, T, cap - g - 1, ctr, Infinity);
      if (r.moves) {
        p2cache.set(key, { moves: r.moves });
        const cand = simplifyMoves(path.slice(0, g).concat(r.moves));
        if (cand.length < bestLen) { best = cand; bestLen = cand.length; }
        if (cand.length < cap) cap = cand.length;
      } else if (r.exact) {
        p2cache.set(key, { lb: cap - g });
      }
      return false;
    }, TF_SORTCHILDREN);
    if (ctr.n > ctr.limit) break;
  }
  return { moves: best, nodes: ctr.n - n0 };
}
function twoPhaseEnum(cubie, T, nodeBudget) { return twoPhaseTotal(cubie, T, nodeBudget); }
function twoPhase(cubie, T) { return twoPhaseTotal(cubie, T, FALLBACK_RESERVE).moves; }
// Variant: single phase-1 DFS to bound 12 collecting G1 hits bucketed by depth,
// then phase-2 attempts in increasing phase-1 length order. Avoids IDA* re-exploration.
function twoPhaseEnum3(cubie, T, budget) {
  const { twistSlice, flipSlice, twistFlip, cornerSlice, edgeSlice } = T;
  const ctr = { n: 0, budget, limit: budget };
  let best = firstSolution(cubie, T, ctr);
  if (!best) return { moves: null, nodes: ctr.n };
  best = simplifyMoves(best);
  let bestLen = best.length;
  const tw0 = twistOf(cubie.co), fl0 = flipOf(cubie.eo), sl0 = sliceOf(cubie.ep);
  const h1 = Math.max(twistSlice[tw0 * 495 + sl0], flipSlice[fl0 * 495 + sl0], twistFlip[tw0 * 2048 + fl0]);
  if (h1 === 0) return { moves: best, nodes: ctr.n };
  const buckets = [];
  for (let g = 0; g <= 12; g++) buckets.push([]);
  phase1DFS(cubie, T, 12, ctr, (g, cp, ep, path) => {
    const ep0 = permRankRange(ep, 0, 8, 0);
    const sp0 = permRankRange(ep, 8, 4, 8);
    buckets[g].push({ cp, ep0, sp0, path: path.slice(0, g) });
    return false;
  });
  const p2cache = new Map();
  for (let g = h1; g <= 12; g++) {
    if (g >= bestLen) break;
    for (const hit of buckets[g]) {
      if (ctr.n > ctr.limit) break;
      const { cp, ep0, sp0, path } = hit;
      const key = (cp * 40320 + ep0) * 24 + sp0;
      const cached = p2cache.get(key);
      if (cached !== undefined) {
        if (cached.moves) {
          if (g + cached.moves.length < bestLen) {
            best = simplifyMoves(path.concat(cached.moves));
            bestLen = best.length;
          }
          continue;
        }
        if (g + cached.lb >= bestLen) continue;
      }
      const h2 = Math.max(cornerSlice[cp * 24 + sp0], edgeSlice[ep0 * 24 + sp0]);
      if (g + h2 >= bestLen) { p2cache.set(key, { lb: h2 }); continue; }
      const r = solvePhase2b(cp, ep0, sp0, T, bestLen - g - 1, ctr, Infinity);
      if (r.moves) {
        p2cache.set(key, { moves: r.moves });
        if (g + r.moves.length < bestLen) {
          best = simplifyMoves(path.concat(r.moves));
          bestLen = best.length;
        }
      } else if (r.exact) {
        p2cache.set(key, { lb: bestLen - g });
      }
    }
    if (ctr.n > ctr.limit) break;
  }
  return { moves: best, nodes: ctr.n };
}

// ============================== views + solveCube ==============================
// Whole-cube rotation views: rotate the cube physically (facelet permutation from
// cubie position coordinates + sticker normals), relabel colors so centers are home,
// solve in the rotated frame, map solution faces back. Different rotations give
// different G1 subgroups -> different two-phase decompositions.
const CORNER_POS = [[1,1,1],[-1,1,1],[-1,1,-1],[1,1,-1],[1,-1,1],[-1,-1,1],[-1,-1,-1],[1,-1,-1]];
const EDGE_POS = [[1,1,0],[0,1,1],[-1,1,0],[0,1,-1],[1,-1,0],[0,-1,1],[-1,-1,0],[0,-1,-1],[1,0,1],[-1,0,1],[-1,0,-1],[1,0,-1]];
const N_U = [0,1,0], N_D = [0,-1,0], N_R = [1,0,0], N_L = [-1,0,0], N_F = [0,0,1], N_B = [0,0,-1];
const CORNER_NOR = [
  [N_U,N_R,N_F],[N_U,N_F,N_L],[N_U,N_L,N_B],[N_U,N_B,N_R],
  [N_D,N_F,N_R],[N_D,N_L,N_F],[N_D,N_B,N_L],[N_D,N_R,N_B],
];
const EDGE_NOR = [
  [N_U,N_R],[N_U,N_F],[N_U,N_L],[N_U,N_B],
  [N_D,N_R],[N_D,N_F],[N_D,N_L],[N_D,N_B],
  [N_F,N_R],[N_F,N_L],[N_B,N_L],[N_B,N_R],
];
const FACE_NOR = [N_U, N_R, N_F, N_D, N_L, N_B];
const FACE_LETTERS = ['U','R','F','D','L','B'];
function vecEq(a, b) { return a[0] === b[0] && a[1] === b[1] && a[2] === b[2]; }
function findPos(list, v) { for (let i = 0; i < list.length; i++) if (vecEq(list[i], v)) return i; return -1; }
// Build rotation data for a vector rotation rho: facelet perm (dest<-src via perm[dest]=src),
// letter relabel map, and face map (face index -> face index under rho).
function buildRotation(rho) {
  const perm = new Array(54);
  // corners
  for (let i = 0; i < 8; i++) {
    const j = findPos(CORNER_POS, rho(CORNER_POS[i]));
    for (let k = 0; k < 3; k++) {
      const rn = rho(CORNER_NOR[i][k]);
      let kk = -1;
      for (let t = 0; t < 3; t++) if (vecEq(CORNER_NOR[j][t], rn)) kk = t;
      perm[CORNER_FACELET[j][kk]] = CORNER_FACELET[i][k];
    }
  }
  // edges
  for (let i = 0; i < 12; i++) {
    const j = findPos(EDGE_POS, rho(EDGE_POS[i]));
    for (let k = 0; k < 2; k++) {
      const rn = rho(EDGE_NOR[i][k]);
      let kk = -1;
      for (let t = 0; t < 2; t++) if (vecEq(EDGE_NOR[j][t], rn)) kk = t;
      perm[EDGE_FACELET[j][kk]] = EDGE_FACELET[i][k];
    }
  }
  // centers
  const faceMap = new Array(6);
  for (let f = 0; f < 6; f++) {
    const g = findPos(FACE_NOR, rho(FACE_NOR[f]));
    faceMap[f] = g;
    perm[g * 9 + 4] = f * 9 + 4;
  }
  // letter relabel: after rotation, center of face g holds letter of face f where faceMap[f]=g.
  // We want center of face g to read FACE_LETTERS[g]: map letter FACE_LETTERS[f] -> FACE_LETTERS[g].
  const letterMap = {};
  for (let f = 0; f < 6; f++) letterMap[FACE_LETTERS[f]] = FACE_LETTERS[faceMap[f]];
  // inverse face map for solution mapping (filled by caller after verification of direction)
  const faceMapInv = new Array(6);
  for (let f = 0; f < 6; f++) faceMapInv[faceMap[f]] = f;
  return { perm, letterMap, faceMap, faceMapInv };
}
const ROT_X = buildRotation((v) => [v[0], v[2], -v[1]]);   // about x-axis, R-turn sense
const ROT_Z = buildRotation((v) => [v[1], -v[0], v[2]]);   // about z-axis, F-turn sense
const ROT_Y = buildRotation((v) => [-v[2], v[1], v[0]]);   // about y-axis, U-turn sense
function rotateCubie(cubie, rot) {
  const str = cubieToFacelet(cubie);
  const out = new Array(54);
  for (let i = 0; i < 54; i++) out[i] = rot.letterMap[str[rot.perm[i]]];
  return faceletToCubie(out.join(''));
}
function mapSolutionBack(moves, rot) {
  // Solution moves are in the rotated+relabeled frame; map faces back to original.
  // Direction verified by unit test: original face = faceMapInv[rotated face].
  return moves.map((m) => rot.faceMapInv[FACE_OF[m]] * 3 + (m % 3));
}
function invertCubie(c) {
  const cp = new Uint8Array(8), co = new Uint8Array(8), ep = new Uint8Array(12), eo = new Uint8Array(12);
  for (let i = 0; i < 8; i++) { cp[c.cp[i]] = i; co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[c.ep[i]] = i; eo[c.ep[i]] = c.eo[i]; }
  return { cp, co, ep, eo };
}
function invertSolution(moves) {
  const out = new Array(moves.length);
  for (let i = 0; i < moves.length; i++) out[i] = INV_MOVE[moves[moves.length - 1 - i]];
  return out;
}
// Track 839 Phase B: bound-13 improvement search on one view.
// (Measured: identity gives most gains; inverse/rotX add ~+0.17/cube at full
// exhaustive cost on P1x30, so they run selectively in Pass 3.)
// seedBest is in ORIGINAL frame; returns {moves (orig frame, improved or
// seed), nodes}.
function phaseBView(cubie, view, seedBest, nodeCap, p1Bound = 13) {
  const ctr = { n: 0, budget: nodeCap, limit: nodeCap };
  let vc = cubie;
  if (view.kind === 'inv') vc = invertCubie(cubie);
  else if (view.kind === 'rot') vc = rotateCubie(cubie, view.rot);
  else if (view.kind === 'invrot') vc = invertCubie(rotateCubie(cubie, view.rot));
  let seed = null;
  if (seedBest) {
    if (view.kind === 'id') seed = seedBest;
    else if (view.kind === 'inv') seed = invertSolution(seedBest);
    else if (view.kind === 'rot') seed = seedBest.map((m) => view.rot.faceMap[FACE_OF[m]] * 3 + (m % 3));
    else if (view.kind === 'invrot') seed = invertSolution(seedBest.map((m) => view.rot.faceMap[FACE_OF[m]] * 3 + (m % 3)));
  }
  TF_MINP1 = p1Bound; TF_MAXP1 = p1Bound; TF_SORTCHILDREN = false;
  const r = twoPhaseEnum4(vc, TABLES, ctr, seed, seedBest ? seedBest.length : Infinity);
  TF_MINP1 = 0; TF_MAXP1 = 12; TF_SORTCHILDREN = true;
  let moves = seedBest;
  if (r.moves) {
    let sol = r.moves;
    if (view.kind === 'inv') sol = invertSolution(sol);
    else if (view.kind === 'rot') sol = mapSolutionBack(sol, view.rot);
    else if (view.kind === 'invrot') sol = mapSolutionBack(invertSolution(sol), view.rot);
    sol = simplifyMoves(sol);
    if (!moves || sol.length < moves.length) moves = sol;
  }
  return { moves, nodes: ctr.n };
}
function phaseBIdentity(cubie, seedBest, nodeCap) {
  return phaseBView(cubie, { kind: 'id' }, seedBest, nodeCap);
}

function solveCube(cubie, nodeBudget, doPhaseB = true) {
  // One shared cube-level node counter for every phase-1/phase-2 expansion.
  // ctr.limit is the current phase's ceiling (always <= ctr.budget).
  const ctr = { n: 0, budget: nodeBudget, limit: nodeBudget };
  let best = null;
  // Bounded fallback FIRST (identity frame), capped at FALLBACK_RESERVE nodes of
  // the same counter. Its solution seeds the identity view, so a valid cube in
  // the target distribution is never answered blank.
  ctr.limit = Math.min(ctr.n + FALLBACK_RESERVE, ctr.budget);
  const fb = firstSolution(cubie, TABLES, ctr);
  ctr.limit = ctr.budget;
  let seedBest = null;
  if (fb) { seedBest = simplifyMoves(fb); best = seedBest; }
  TF_MINP1 = 0; TF_MAXP1 = 12; // Track 839 Phase A: bound-12 enumeration
  const phaseABudget = Math.min(nodeBudget, TF_PHASEA);
  const views = TF_VIEWS === '6'
    ? (TF_SHARES === 'equal'
      ? [
        { kind: 'id', share: 1 / 6 },
        { kind: 'rot', rot: ROT_X, share: 1 / 6 },
        { kind: 'inv', share: 1 / 6 },
        { kind: 'rot', rot: ROT_Z, share: 1 / 6 },
        { kind: 'invrot', rot: ROT_X, share: 1 / 6 },
        { kind: 'invrot', rot: ROT_Z, share: 1 / 6 },
      ]
      : [
        { kind: 'id', share: 0.45 },
        { kind: 'rot', rot: ROT_X, share: 0.14 },
        { kind: 'inv', share: 0.12 },
        { kind: 'rot', rot: ROT_Z, share: 0.08 },
        { kind: 'invrot', rot: ROT_X, share: 0.08 },
        { kind: 'invrot', rot: ROT_Z, share: 0.08 },
      ])
    : [
      { kind: 'id', share: 0.40 },
      { kind: 'inv', share: 0.25 },
      { kind: 'rot', rot: ROT_X, share: 0.175 },
      { kind: 'rot', rot: ROT_Z, share: 0.175 },
    ];
  let leftover = 0;
  const viewBestLen = new Array(views.length).fill(Infinity); // Track 839: per-view Phase A best
  const viewNodes = new Array(views.length).fill(0); // Track 839: per-view Phase A nodes
  for (let vi = 0; vi < views.length; vi++) {
    const remaining = phaseABudget - ctr.n;
    if (remaining <= 0) break;
    const view = views[vi];
    const allowance = vi === views.length - 1 ? remaining : Math.min(remaining, Math.floor(phaseABudget * view.share) + leftover);
    if (allowance <= 0) continue; // refuse to start a view with non-positive budget
    ctr.limit = ctr.n + allowance;
    let vc = cubie;
    if (view.kind === 'inv') vc = invertCubie(cubie);
    else if (view.kind === 'rot') vc = rotateCubie(cubie, view.rot);
    else if (view.kind === 'invrot') vc = invertCubie(rotateCubie(cubie, view.rot));
    const r = TF_RANK === '3'
      ? twoPhaseEnum4(vc, TABLES, ctr, view.kind === 'id' ? seedBest : null, best ? best.length : Infinity)
      : TF_RANK === '2'
      ? twoPhaseRanked2(vc, TABLES, ctr, view.kind === 'id' ? seedBest : null, best ? best.length : Infinity)
      : TF_RANK === '1'
        ? twoPhaseRanked(vc, TABLES, ctr, view.kind === 'id' ? seedBest : null, best ? best.length : Infinity)
        : twoPhaseEnum2(vc, TABLES, ctr, view.kind === 'id' ? seedBest : null);
    ctr.limit = ctr.budget;
    viewNodes[vi] = r.nodes;
    leftover = Math.max(0, allowance - r.nodes);
    if (r.moves) {
      let sol = r.moves;
      if (view.kind === 'inv') sol = invertSolution(sol);
      else if (view.kind === 'rot') sol = mapSolutionBack(sol, view.rot);
      else if (view.kind === 'invrot') sol = mapSolutionBack(invertSolution(sol), view.rot);
      viewBestLen[vi] = sol.length;
      if (!best || sol.length < best.length) best = sol;
    }
  }
  if (process.env.TF_DEBUG) console.error('DEBUG phaseA best=' + (best ? best.length : -1) + ' nodes=' + ctr.n + ' viewBest=' + viewBestLen.join(','));
  // Track 839 Phase B (in-cube mode): bound-13 identity improvement.
  if (doPhaseB && best && ctr.n < nodeBudget && viewBestLen[0] <= best.length + TF_B13MARGIN) {
    const rb = phaseBIdentity(cubie, best, Math.min(TF_B13CAP, nodeBudget - ctr.n));
    ctr.n += rb.nodes;
    if (rb.moves && rb.moves.length < best.length) best = rb.moves;
    if (process.env.TF_DEBUG) console.error('DEBUG phaseB id best=' + best.length + ' nodes=' + ctr.n);
  }
  if (best) {
    let c = cubie;
    for (const m of best) c = applyMoveTo(c, m);
    if (!isSolvedCubie(c)) best = null; // safety (should not happen)
  }
  const sl0 = sliceOf(cubie.ep);
  const lb = Math.max(TABLES.twistSlice[twistOf(cubie.co) * 495 + sl0], TABLES.flipSlice[flipOf(cubie.eo) * 495 + sl0], TABLES.twistFlip[twistOf(cubie.co) * 2048 + flipOf(cubie.eo)]);
  return { moves: best, nodes: ctr.n, proven: false, lb, ubLen: best ? best.length : 0, viewBestLen, viewNodes };
}

// ============================== startup ==============================
let TABLES = null;
function buildTables() {
  const t0 = Date.now();
  const coords = buildCoordMoveTables();
  const ALL = []; for (let m = 0; m < 18; m++) ALL.push(m);
  const twistSlice = bfsProduct(2187, 495, coords.twistMove, coords.sliceMove, ALL);
  const flipSlice = bfsProduct(2048, 495, coords.flipMove, coords.sliceMove, ALL);
  const twistFlip = bfsProduct(2187, 2048, coords.twistMove, coords.flipMove, ALL);
  const cornerSlice = bfsProduct(40320, 24, coords.cornerMove, coords.slicePermMove, G1_MOVES);
  const edgeSlice = bfsProduct(40320, 24, coords.udEdgeMove, coords.slicePermMove, G1_MOVES);
  const t1 = Date.now();
  return {
    ...coords, twistSlice, flipSlice, twistFlip, cornerSlice, edgeSlice,
    buildMs: t1 - t0,
  };
}

// ============================== main ==============================
const FACE_LETTER = ['U','R','F','D','L','B'];
function moveToString(m) {
  const f = FACE_LETTER[Math.floor(m / 3)], p = m % 3;
  return p === 0 ? f : p === 1 ? f + '2' : f + "'";
}
function main() {
  const TG_T0 = Date.now(); // Track G wall guard origin (process start, incl. table build).
  const tgWallLeft = () => TG_WALL_STOP_MS <= 0 || (Date.now() - TG_T0) < TG_WALL_STOP_MS;
  TABLES = buildTables();
  initWasm(TABLES);
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  const capTotal = TF_GLOBAL_CAP > 0 ? Math.floor(TF_GLOBAL_CAP * ids.length / 10) : Infinity;
  let usedTotal = 0;
  // Track 839 multi-pass: Pass 1 bound-12 Phase A for every cube (budget
  // protected, answers written immediately); Pass 2 bound-13 identity
  // (worst-first, cheap-tree-first within tier); Pass 3 bound-13 inverse +
  // rotX selectively on cubes still at >= TF_PASS3MIN moves.
  const jobs = [];
  for (const id of ids) {
    mkdirSync(join(O, id), { recursive: true });
    let text = null;
    try { text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim(); } catch { text = null; }
    const cubie = text !== null ? validateFacelet(text) : null;
    const job = { id, cubie, best: null, viewBestLen: null, viewNodes: null };
    if (cubie && !isSolvedCubie(cubie)) {
      const res = solveCube(cubie, TF_PHASEA, false);
      usedTotal += res.nodes;
      job.best = res.moves;
      job.viewBestLen = res.viewBestLen;
      job.viewNodes = res.viewNodes;
    }
    writeFileSync(join(O, id, 'solution.txt'), job.best ? job.best.map(moveToString).join(' ') + '\n' : '\n');
    jobs.push(job);
  }
  function tryImprove(job, view, cap) {
    const rb = phaseBView(job.cubie, view, job.best, cap);
    usedTotal += rb.nodes;    if (rb.moves && rb.moves.length < job.best.length) {
      let c = job.cubie;
      for (const m of rb.moves) c = applyMoveTo(c, m);
      if (isSolvedCubie(c)) {
        job.best = rb.moves;
        writeFileSync(join(O, job.id, 'solution.txt'), job.best.map(moveToString).join(' ') + '\n');
      }
    }
    if (process.env.TF_DEBUG) console.error('DEBUG improve ' + job.id + ' view=' + view.kind + ' best=' + job.best.length + ' usedTotal=' + usedTotal);
    return rb.nodes;
  }
  // Track G: Pass 2 (bound-13 identity) is policy-gated. '0' skips it so its
  // nodes stay in the global pool for Pass 3; 'half' runs it for the worst
  // half of eligible cubes only. Default '1' = shipped behaviour.
  let order2 = jobs.filter(j => j.cubie && j.best && j.viewBestLen && j.viewBestLen[0] <= j.best.length + TF_B13MARGIN)
    .sort((a, b) => (b.best.length - a.best.length) || ((a.viewNodes ? a.viewNodes[0] : 0) - (b.viewNodes ? b.viewNodes[0] : 0)) || (a.id < b.id ? -1 : 1));
  if (TG_PASS2 === 'half') order2 = order2.slice(0, Math.ceil(order2.length / 2));
  if (TG_PASS2 !== '0') {
    for (const job of order2) {
      if (!tgWallLeft()) break;
      const remaining = capTotal - usedTotal;
      if (remaining <= 0) break;
      tryImprove(job, { kind: 'id' }, Math.min(TF_B13CAP, remaining));
    }
  }
  // Pass 3: remaining views on cubes still >= TG_PASS3MIN_EFF, bounded by a
  // dedicated node sub-cap so worst-case wall stays inside the grader limit.
  // Track G: sub-cap / floor are env-overridable; the pool is fed by whatever
  // Pass 2 did not spend (global capTotal is shared).
  const pass3CapTotal = Math.floor(TG_PASS3CAP_EFF * ids.length / 10);
  let pass3Used = 0;
  const pass3Views = [{ kind: 'inv' }, { kind: 'rot', rot: ROT_X }, { kind: 'rot', rot: ROT_Z }, { kind: 'invrot', rot: ROT_X }, { kind: 'invrot', rot: ROT_Z }];
  const order3 = jobs.filter(j => j.cubie && j.best && j.best.length >= TG_PASS3MIN_EFF)
    .sort((a, b) => (b.best.length - a.best.length) || (a.id < b.id ? -1 : 1));
  for (const job of order3) {
    if (!tgWallLeft()) break;
    for (const view of pass3Views) {
      if (!tgWallLeft()) break;
      const remaining = Math.min(capTotal - usedTotal, pass3CapTotal - pass3Used);
      if (remaining <= 0) break;
      pass3Used += tryImprove(job, view, Math.min(TF_B13CAP, remaining));
    }
    if (pass3Used >= pass3CapTotal) break;
  }
}
export {
  faceletToCubie, cubieToFacelet, applyMoveTo, isSolvedCubie, validateFacelet, permParity,
  buildTables, solveCube, phaseBIdentity, phaseBView, twoPhase, twoPhaseEnum, twoPhaseTotal, twoPhaseEnum2, twoPhaseEnum3, twoPhaseRanked, twoPhaseRanked2, twoPhaseEnum4, solvePhase2b, moveToString,
  invertCubie, invertSolution, phase1DFS, firstSolution, searchTotal,
  rotateCubie, mapSolutionBack, ROT_X, ROT_Z, ROT_Y,
  buildPerimeter, perimeterLookup, hashCubie,
  twistOf, flipOf, sliceOf, cornerPermOf, udEdgePermOf, slicePermOf,
  buildEdge5PDB, edge5Index, buildCornerPDB, cornerPDBLookup,
  buildCoordMoveTables, bfsProduct, bfsSingle,
};
export function setTables(t) { TABLES = t; initWasm(t); }
export function getTables() { return TABLES; }
export function getSearchStats() { return { ttHits: 0, ttProbes: 0 }; }

if (process.env.TRACKB_TEST !== '1') main();
