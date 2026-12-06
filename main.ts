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
const TF_BUDGET = process.env.TF_BUDGET ? parseInt(process.env.TF_BUDGET, 10) : 6000000;
const TF_SHARES = process.env.TF_SHARES ?? 'front';
const TF_MAXP1 = process.env.TF_MAXP1 ? parseInt(process.env.TF_MAXP1, 10) : 12;
const TF_GLOBAL_CAP = process.env.TF_GLOBAL_CAP ? parseInt(process.env.TF_GLOBAL_CAP, 10) : 0;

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

// Phase-1 DFS over coordinates (twist, flip, slice, cornerPerm) + ep array (for
// phase-2 entry coordinates). Prunes g + h1 > bound. At G1 states calls
// onG1(g, cornerPerm, ep, path); if it returns true the search stops.
// Returns true if stopped by onG1.
function phase1DFS(cubie, T, bound, ctr, onG1, sortChildren = false) {
  const { twistMove, flipMove, sliceMove, cornerMove, twistSlice, flipSlice, twistFlip } = T;
  const ep = new Uint8Array(cubie.ep);
  const snapEp = [];
  for (let d = 0; d < 24; d++) snapEp.push(new Uint8Array(12));
  const path = [];
  let stopped = false;
  const CM = [], CH = [], CT = [], CF = [], CS = [], CC = [];
  for (let d = 0; d < 24; d++) { CM.push(new Int32Array(18)); CH.push(new Int32Array(18)); CT.push(new Int32Array(18)); CF.push(new Int32Array(18)); CS.push(new Int32Array(18)); CC.push(new Int32Array(18)); }
  function dfs(twist, flip, slice, cornerPerm, g, lastFace) {
    if (stopped || ctr.n > ctr.limit) return;
    ctr.n++;
    const ha = twistSlice[twist * 495 + slice], hb = flipSlice[flip * 495 + slice], hc = twistFlip[twist * 2048 + flip];
    const h = ha > hb ? (ha > hc ? ha : hc) : (hb > hc ? hb : hc);
    if (g + h > bound) return;
    if (twist === 0 && flip === 0 && slice === 0) {
      if (onG1(g, cornerPerm, ep, path)) stopped = true;
      return;
    }
    if (g >= bound) return;
    const cm = CM[g], ch = CH[g], ct = CT[g], cf = CF[g], cs = CS[g], cc = CC[g];
    let nc = 0;
    for (let f = 0; f < 6; f++) {
      if (f === lastFace) continue;
      const opp = f < 3 ? f + 3 : f - 3;
      if (lastFace === opp && f < lastFace) continue;
      for (let p = 0; p < 3; p++) {
        const m = f * 3 + p;
        const nt = twistMove[twist * 18 + m], nf = flipMove[flip * 18 + m], ns = sliceMove[slice * 18 + m];
        const a = twistSlice[nt * 495 + ns], b = flipSlice[nf * 495 + ns];
        const qh = a > b ? a : b;
        if (g + 1 + qh > bound) continue;
        cm[nc] = m; ch[nc] = qh; ct[nc] = nt; cf[nc] = nf; cs[nc] = ns;
        cc[nc] = cornerMove[cornerPerm * 18 + m];
        nc++;
      }
    }
    // Default: no sorting (enumeration visits all in-bound paths regardless
    // of order). With sortChildren (Track F rank3), children are visited in
    // increasing h order so promising G1 endpoints are reached (and their
    // phase-2 solved) before budget exhaustion truncates the DFS.
    if (sortChildren) {
      for (let i = 1; i < nc; i++) {
        const vm = cm[i], vh = ch[i], vt = ct[i], vf = cf[i], vs = cs[i], vc = cc[i];
        let j = i - 1;
        while (j >= 0 && ch[j] > vh) { cm[j+1]=cm[j]; ch[j+1]=ch[j]; ct[j+1]=ct[j]; cf[j+1]=cf[j]; cs[j+1]=cs[j]; cc[j+1]=cc[j]; j--; }
        cm[j+1]=vm; ch[j+1]=vh; ct[j+1]=vt; cf[j+1]=vf; cs[j+1]=vs; cc[j+1]=vc;
      }
    }
    snapEp[g].set(ep);
    for (let i = 0; i < nc; i++) {
      const m = cm[i], b = m * 12;
      for (let k = 0; k < 12; k++) _tep[k] = ep[MEP[b + k]];
      ep.set(_tep);
      path.push(m);
      dfs(ct[i], cf[i], cs[i], cc[i], g + 1, FACE_OF[m]);
      path.pop();
      ep.set(snapEp[g]);
      if (stopped || ctr.n > ctr.limit) return;
    }
  }
  dfs(twistOf(cubie.co), flipOf(cubie.eo), sliceOf(cubie.ep), cornerPermOf(cubie.cp), 0, -1);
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
    });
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
  });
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
  for (let p1Bound = h1; p1Bound <= TF_MAXP1; p1Bound++) {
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
    }, true);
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
function solveCube(cubie, nodeBudget) {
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
        { kind: 'id', share: 0.28 },
        { kind: 'rot', rot: ROT_X, share: 0.20 },
        { kind: 'inv', share: 0.16 },
        { kind: 'rot', rot: ROT_Z, share: 0.12 },
        { kind: 'invrot', rot: ROT_X, share: 0.12 },
        { kind: 'invrot', rot: ROT_Z, share: 0.12 },
      ])
    : [
      { kind: 'id', share: 0.40 },
      { kind: 'inv', share: 0.25 },
      { kind: 'rot', rot: ROT_X, share: 0.175 },
      { kind: 'rot', rot: ROT_Z, share: 0.175 },
    ];
  let leftover = 0;
  for (let vi = 0; vi < views.length; vi++) {
    const remaining = nodeBudget - ctr.n;
    if (remaining <= 0) break;
    const view = views[vi];
    const allowance = vi === views.length - 1 ? remaining : Math.min(remaining, Math.floor(nodeBudget * view.share) + leftover);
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
    leftover = Math.max(0, allowance - r.nodes);
    if (r.moves) {
      let sol = r.moves;
      if (view.kind === 'inv') sol = invertSolution(sol);
      else if (view.kind === 'rot') sol = mapSolutionBack(sol, view.rot);
      else if (view.kind === 'invrot') sol = mapSolutionBack(invertSolution(sol), view.rot);
      if (!best || sol.length < best.length) best = sol;
    }
  }
  if (best) {
    let c = cubie;
    for (const m of best) c = applyMoveTo(c, m);
    if (!isSolvedCubie(c)) best = null; // safety (should not happen)
  }
  const sl0 = sliceOf(cubie.ep);
  const lb = Math.max(TABLES.twistSlice[twistOf(cubie.co) * 495 + sl0], TABLES.flipSlice[flipOf(cubie.eo) * 495 + sl0], TABLES.twistFlip[twistOf(cubie.co) * 2048 + flipOf(cubie.eo)]);
  return { moves: best, nodes: ctr.n, proven: false, lb, ubLen: best ? best.length : 0 };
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
  TABLES = buildTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(I).sort();
  let usedTotal = 0;
  for (let idx = 0; idx < ids.length; idx++) {
    const id = ids[idx];
    mkdirSync(join(O, id), { recursive: true });
    let out = '\n';
    let text = null;
    try { text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim(); } catch { text = null; }
    const cubie = text !== null ? validateFacelet(text) : null;
    if (cubie && !isSolvedCubie(cubie)) {
      let budget = TF_BUDGET;
      if (TF_GLOBAL_CAP > 0) {
        const capTotal = Math.floor(TF_GLOBAL_CAP * ids.length / 10);
        const reserve = 2000000 * (ids.length - idx - 1);
        budget = Math.min(TF_BUDGET, Math.max(2000000, capTotal - usedTotal - reserve));
      }
      const res = solveCube(cubie, budget);
      usedTotal += res.nodes;
      if (res.moves) out = res.moves.map(moveToString).join(' ') + '\n';
    }
    writeFileSync(join(O, id, 'solution.txt'), out);
  }
}

export {
  faceletToCubie, cubieToFacelet, applyMoveTo, isSolvedCubie, validateFacelet, permParity,
  buildTables, solveCube, twoPhase, twoPhaseEnum, twoPhaseTotal, twoPhaseEnum2, twoPhaseEnum3, twoPhaseRanked, twoPhaseRanked2, twoPhaseEnum4, solvePhase2b, moveToString,
  invertCubie, invertSolution, phase1DFS, firstSolution, searchTotal,
  rotateCubie, mapSolutionBack, ROT_X, ROT_Z, ROT_Y,
  buildPerimeter, perimeterLookup, hashCubie,
  twistOf, flipOf, sliceOf, cornerPermOf,
  buildEdge5PDB, edge5Index, buildCornerPDB, cornerPDBLookup,
  buildCoordMoveTables, bfsProduct, bfsSingle,
};
export function setTables(t) { TABLES = t; }
export function getTables() { return TABLES; }
export function getSearchStats() { return { ttHits: 0, ttProbes: 0 }; }

if (process.env.TRACKB_TEST !== '1') main();
