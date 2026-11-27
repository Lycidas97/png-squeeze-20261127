// High-powered WASM-accelerated PNG scanline filter engine for screenshots:
// - Pure-TS inline WASM kernel for all-5 PNG row filters + minSum + bigrams + dup-row +
//   cumulative global-histogram entropy + horizontal-LZ/vertical-match Viterbi stats (~100x faster in Docker Rosetta!)
// - Duplicate-row Up hybrids (massive on flat UI screenshots)
// - Multi-Band Viterbi DP + Multi-Scale & Viterbi-Segmented zlib band brute + exact pixel-row boundary refinement
// - Sticky default & Z_FILTERED row brute + 2-sided local-window coordinate refinement
// - DEFLATE bit-cost feedback refinement (`refineFiltersWithBitCosts`) with Viterbi + 2-sided band/row refinement
// Node 22 native TypeScript type-stripping compatible (no enums, namespaces, or param properties).

import { deflateRawSync, constants as zc } from 'node:zlib';

export interface FilteredCandidate {
  filters: Uint8Array;
  data: Uint8Array;
  label: string;
}

// ============================================================================
// Pure-TS Inline WASM Kernel for PNG Scanline Filtering & Row Statistics
// ============================================================================

function pushUleb(out: number[], v: number): void {
  let x = v >>> 0;
  do {
    let b = x & 0x7f;
    x >>>= 7;
    if (x !== 0) b |= 0x80;
    out.push(b);
  } while (x !== 0);
}

function pushSleb(out: number[], v: number): void {
  let x = v | 0;
  for (;;) {
    const b = x & 0x7f;
    x >>= 7;
    if ((x === 0 && (b & 0x40) === 0) || (x === -1 && (b & 0x40) !== 0)) {
      out.push(b);
      break;
    }
    out.push(b | 0x80);
  }
}

function pushF64(out: number[], v: number): void {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, v, true);
  const bytes = new Uint8Array(buf);
  for (let i = 0; i < 8; i++) out.push(bytes[i]);
}

function encodeSection(id: number, payload: number[]): number[] {
  const s: number[] = [id];
  pushUleb(s, payload.length);
  for (let i = 0; i < payload.length; i++) s.push(payload[i]);
  return s;
}

function encodeStr(s: string): number[] {
  const out: number[] = [];
  pushUleb(out, s.length);
  for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i));
  return out;
}

interface FilterWasmExports {
  memory: WebAssembly.Memory;
  filterAll5: (
    pixOff: number,
    out0Off: number,
    rowStride: number,
    stride: number,
    height: number,
    bpp: number
  ) => void;
  scanBasic: (
    out0Off: number,
    rowStride: number,
    stride: number,
    height: number,
    scratchOff: number
  ) => void;
  scanViterbiStats: (
    out0Off: number,
    rowStride: number,
    stride: number,
    height: number,
    bpp: number,
    scratchOff: number,
    extLitOff: number,
    vertDistCost: number
  ) => void;
  lzRowSelect: (
    out0Off: number,
    rawOff: number,
    rowStride: number,
    height: number,
    bpp: number,
    bandH: number,
    switchBits: number,
    chainDepth: number,
    extLitOff: number,
    scratchOff: number
  ) => void;
  lzLocalRefine: (
    out0Off: number,
    rawOff: number,
    rowStride: number,
    height: number,
    bpp: number,
    step: number,
    preRows: number,
    postRows: number,
    chainDepth: number,
    litOff: number,
    scratchOff: number
  ) => void;
}

let cachedWasm: FilterWasmExports | null = null;
let wasmTablesInit = false;

/** Build the tiny self-contained WASM module for PNG filtering & row statistics. */
function buildFilterWasm(): FilterWasmExports {
  const I32 = 0x7f;
  const F64 = 0x7c;
  const VOID = 0x40;

  // Helper emission shorthands
  const i32Const = (b: number[], v: number): void => {
    b.push(0x41);
    pushSleb(b, v);
  };
  const f64Const = (b: number[], v: number): void => {
    b.push(0x44);
    pushF64(b, v);
  };
  const lget = (b: number[], idx: number): void => {
    b.push(0x20);
    pushUleb(b, idx);
  };
  const lset = (b: number[], idx: number): void => {
    b.push(0x21);
    pushUleb(b, idx);
  };
  const ltee = (b: number[], idx: number): void => {
    b.push(0x22);
    pushUleb(b, idx);
  };
  const load8u = (b: number[], off = 0): void => {
    b.push(0x2d, 0x00);
    pushUleb(b, off);
  };
  const load32 = (b: number[], off = 0): void => {
    b.push(0x28, 0x02);
    pushUleb(b, off);
  };
  const loadF64 = (b: number[], off = 0): void => {
    b.push(0x2b, 0x03);
    pushUleb(b, off);
  };
  const store8 = (b: number[], off = 0): void => {
    b.push(0x3a, 0x00);
    pushUleb(b, off);
  };
  const store32 = (b: number[], off = 0): void => {
    b.push(0x36, 0x02);
    pushUleb(b, off);
  };
  const storeF64 = (b: number[], off = 0): void => {
    b.push(0x39, 0x03);
    pushUleb(b, off);
  };
  const memCopy = (b: number[]): void => {
    b.push(0xfc, 0x0a, 0x00, 0x00);
  };
  const memFill = (b: number[]): void => {
    b.push(0xfc, 0x0b, 0x00);
  };

  // Opcodes
  const EQZ = 0x45,
    EQ = 0x46,
    NE = 0x47,
    LT_S = 0x48,
    GT_S = 0x4a,
    LE_S = 0x4c,
    GE_S = 0x4e,
    ADD = 0x6a,
    SUB = 0x6b,
    MUL = 0x6c,
    AND = 0x71,
    OR = 0x72,
    SHL = 0x74,
    SHR_S = 0x75,
    SHR_U = 0x76;
  const F64_LT = 0x63,
    F64_GT = 0x64,
    F64_ADD = 0xa0,
    F64_SUB = 0xa1,
    F64_MUL = 0xa2,
    F64_DIV = 0xa3,
    F64_FROM_I32 = 0xb7;
  const BLOCK = 0x02,
    LOOP = 0x03,
    IF = 0x04,
    ELSE = 0x05,
    END = 0x0b,
    BR = 0x0c,
    BR_IF = 0x0d,
    SELECT = 0x1b;

  // ------------------------------------------------------------------
  // Func 0: filterAll5(pixOff, out0Off, rowStride, stride, height, bpp)
  // Computes all 5 PNG filtered images contiguously starting at out0Off.
  // ------------------------------------------------------------------
  const f0Body: number[] = [];
  // Params: 0:pixOff, 1:out0Off, 2:rowStride, 3:stride, 4:height, 5:bpp
  // Locals (16 i32):
  // 6:imgBytes, 7:y, 8:cur, 9:prev, 10:o0, 11:o1, 12:o2, 13:o3, 14:o4,
  // 15:i, 16:a, 17:b, 18:c, 19:p, 20:pa, 21:pb, 22:pc, 23:curV
  f0Body.push(1, 18, I32);

  // imgBytes = height * rowStride
  lget(f0Body, 4);
  lget(f0Body, 2);
  f0Body.push(MUL);
  lset(f0Body, 6);

  // y = 0
  i32Const(f0Body, 0);
  lset(f0Body, 7);

  f0Body.push(BLOCK, VOID, LOOP, VOID);
  // if (y >= height) break
  lget(f0Body, 7);
  lget(f0Body, 4);
  f0Body.push(GE_S, BR_IF, 1);

  // cur = pixOff + y * stride; prev = cur - stride
  lget(f0Body, 0);
  lget(f0Body, 7);
  lget(f0Body, 3);
  f0Body.push(MUL, ADD);
  ltee(f0Body, 8);
  lget(f0Body, 3);
  f0Body.push(SUB);
  lset(f0Body, 9);

  // o0 = out0Off + y * rowStride (points to filter byte)
  lget(f0Body, 1);
  lget(f0Body, 7);
  lget(f0Body, 2);
  f0Body.push(MUL, ADD);
  ltee(f0Body, 10);
  // o1..o4
  lget(f0Body, 6);
  f0Body.push(ADD);
  ltee(f0Body, 11);
  lget(f0Body, 6);
  f0Body.push(ADD);
  ltee(f0Body, 12);
  lget(f0Body, 6);
  f0Body.push(ADD);
  ltee(f0Body, 13);
  lget(f0Body, 6);
  f0Body.push(ADD);
  lset(f0Body, 14);

  // Write filter bytes 0..4
  for (let f = 0; f < 5; f++) {
    lget(f0Body, 10 + f);
    i32Const(f0Body, f);
    store8(f0Body, 0);
  }
  // Advance o0..o4 by +1 to pixel payload start
  for (let f = 0; f < 5; f++) {
    lget(f0Body, 10 + f);
    i32Const(f0Body, 1);
    f0Body.push(ADD);
    lset(f0Body, 10 + f);
  }

  // Filter 0 (None): memory.copy(o0, cur, stride)
  lget(f0Body, 10);
  lget(f0Body, 8);
  lget(f0Body, 3);
  memCopy(f0Body);

  // If y === 0
  lget(f0Body, 7);
  f0Body.push(EQZ, IF, VOID);
  // Filter 2 (Up) for y===0 is identical to None
  lget(f0Body, 12);
  lget(f0Body, 8);
  lget(f0Body, 3);
  memCopy(f0Body);
  // i = 0 .. bpp-1: Sub, Avg, Paeth all copy cur[i]
  i32Const(f0Body, 0);
  lset(f0Body, 15);
  f0Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f0Body, 15);
  lget(f0Body, 5);
  f0Body.push(GE_S, BR_IF, 1);
  lget(f0Body, 8);
  lget(f0Body, 15);
  f0Body.push(ADD);
  load8u(f0Body);
  lset(f0Body, 23);
  for (const reg of [11, 13, 14]) {
    lget(f0Body, reg);
    lget(f0Body, 15);
    f0Body.push(ADD);
    lget(f0Body, 23);
    store8(f0Body);
  }
  lget(f0Body, 15);
  i32Const(f0Body, 1);
  f0Body.push(ADD);
  lset(f0Body, 15);
  f0Body.push(BR, 0, END, END);

  // i = bpp .. stride-1 for y === 0
  f0Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f0Body, 15);
  lget(f0Body, 3);
  f0Body.push(GE_S, BR_IF, 1);
  // curV = cur[i], a = cur[i - bpp]
  lget(f0Body, 8);
  lget(f0Body, 15);
  f0Body.push(ADD);
  load8u(f0Body);
  lset(f0Body, 23);
  lget(f0Body, 8);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 5);
  f0Body.push(SUB);
  load8u(f0Body);
  lset(f0Body, 16);
  // o1[i] = curV - a, o4[i] = curV - a (paeth(a,0,0)=a)
  lget(f0Body, 11);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 23);
  lget(f0Body, 16);
  f0Body.push(SUB);
  store8(f0Body);
  lget(f0Body, 14);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 23);
  lget(f0Body, 16);
  f0Body.push(SUB);
  store8(f0Body);
  // o3[i] = curV - (a >> 1)
  lget(f0Body, 13);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 23);
  lget(f0Body, 16);
  i32Const(f0Body, 1);
  f0Body.push(SHR_U, SUB);
  store8(f0Body);
  lget(f0Body, 15);
  i32Const(f0Body, 1);
  f0Body.push(ADD);
  lset(f0Body, 15);
  f0Body.push(BR, 0, END, END);

  f0Body.push(ELSE); // y > 0
  // i = 0 .. bpp - 1
  i32Const(f0Body, 0);
  lset(f0Body, 15);
  f0Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f0Body, 15);
  lget(f0Body, 5);
  f0Body.push(GE_S, BR_IF, 1);
  lget(f0Body, 8);
  lget(f0Body, 15);
  f0Body.push(ADD);
  load8u(f0Body);
  lset(f0Body, 23);
  lget(f0Body, 9);
  lget(f0Body, 15);
  f0Body.push(ADD);
  load8u(f0Body);
  lset(f0Body, 17); // b = prev[i]
  // o1[i] = curV
  lget(f0Body, 11);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 23);
  store8(f0Body);
  // o2[i] = curV - b, o4[i] = curV - b (paeth(0,b,0)=b)
  lget(f0Body, 12);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 23);
  lget(f0Body, 17);
  f0Body.push(SUB);
  store8(f0Body);
  lget(f0Body, 14);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 23);
  lget(f0Body, 17);
  f0Body.push(SUB);
  store8(f0Body);
  // o3[i] = curV - (b >> 1)
  lget(f0Body, 13);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 23);
  lget(f0Body, 17);
  i32Const(f0Body, 1);
  f0Body.push(SHR_U, SUB);
  store8(f0Body);
  lget(f0Body, 15);
  i32Const(f0Body, 1);
  f0Body.push(ADD);
  lset(f0Body, 15);
  f0Body.push(BR, 0, END, END);

  // i = bpp .. stride - 1 for y > 0 (hot inner loop: all 4 filters simultaneously!)
  f0Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f0Body, 15);
  lget(f0Body, 3);
  f0Body.push(GE_S, BR_IF, 1);
  // curV = cur[i], a = cur[i - bpp], b = prev[i], c = prev[i - bpp]
  lget(f0Body, 8);
  lget(f0Body, 15);
  f0Body.push(ADD);
  load8u(f0Body);
  lset(f0Body, 23);
  lget(f0Body, 8);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 5);
  f0Body.push(SUB);
  load8u(f0Body);
  lset(f0Body, 16);
  lget(f0Body, 9);
  lget(f0Body, 15);
  f0Body.push(ADD);
  load8u(f0Body);
  lset(f0Body, 17);
  lget(f0Body, 9);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 5);
  f0Body.push(SUB);
  load8u(f0Body);
  lset(f0Body, 18);

  // o1[i] = curV - a
  lget(f0Body, 11);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 23);
  lget(f0Body, 16);
  f0Body.push(SUB);
  store8(f0Body);
  // o2[i] = curV - b
  lget(f0Body, 12);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 23);
  lget(f0Body, 17);
  f0Body.push(SUB);
  store8(f0Body);
  // o3[i] = curV - ((a + b) >> 1)
  lget(f0Body, 13);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 23);
  lget(f0Body, 16);
  lget(f0Body, 17);
  f0Body.push(ADD);
  i32Const(f0Body, 1);
  f0Body.push(SHR_U, SUB);
  store8(f0Body);
  // Paeth: p = a + b - c; pa = |p-a| = |b-c|; pb = |p-b| = |a-c|; pc = |p-c| = |a+b-2c|
  // Note: p-a === b-c, p-b === a-c, p-c === (b-c)+(a-c) — exact mathematical identity!
  // Compute pa = abs(b - c)
  lget(f0Body, 17);
  lget(f0Body, 18);
  f0Body.push(SUB);
  ltee(f0Body, 19); // p = b - c
  i32Const(f0Body, 31);
  f0Body.push(SHR_S);
  ltee(f0Body, 20); // mask
  lget(f0Body, 19);
  f0Body.push(ADD);
  lget(f0Body, 20);
  f0Body.push(0x73); // i32.xor => abs(b - c)
  lset(f0Body, 20); // pa

  // pb = abs(a - c)
  lget(f0Body, 16);
  lget(f0Body, 18);
  f0Body.push(SUB);
  ltee(f0Body, 22); // temp = a - c
  i32Const(f0Body, 31);
  f0Body.push(SHR_S);
  ltee(f0Body, 21);
  lget(f0Body, 22);
  f0Body.push(ADD);
  lget(f0Body, 21);
  f0Body.push(0x73);
  lset(f0Body, 21); // pb

  // pc = abs((b - c) + (a - c)) = abs(local19 + local22)
  lget(f0Body, 19);
  lget(f0Body, 22);
  f0Body.push(ADD);
  ltee(f0Body, 19);
  i32Const(f0Body, 31);
  f0Body.push(SHR_S);
  ltee(f0Body, 22);
  lget(f0Body, 19);
  f0Body.push(ADD);
  lget(f0Body, 22);
  f0Body.push(0x73);
  lset(f0Body, 22); // pc

  // pr = (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c)
  lget(f0Body, 14);
  lget(f0Body, 15);
  f0Body.push(ADD);
  lget(f0Body, 23);

  lget(f0Body, 16); // a
  lget(f0Body, 17); // b
  lget(f0Body, 18); // c
  lget(f0Body, 21);
  lget(f0Body, 22);
  f0Body.push(LE_S, SELECT); // (pb <= pc ? b : c)
  lget(f0Body, 20);
  lget(f0Body, 21);
  f0Body.push(LE_S);
  lget(f0Body, 20);
  lget(f0Body, 22);
  f0Body.push(LE_S, AND, SELECT);

  f0Body.push(SUB);
  store8(f0Body);

  lget(f0Body, 15);
  i32Const(f0Body, 1);
  f0Body.push(ADD);
  lset(f0Body, 15);
  f0Body.push(BR, 0, END, END);
  f0Body.push(END); // end if y === 0

  // y++
  lget(f0Body, 7);
  i32Const(f0Body, 1);
  f0Body.push(ADD);
  lset(f0Body, 7);
  f0Body.push(BR, 0, END, END);
  f0Body.push(END);

  // ------------------------------------------------------------------
  // Func 1: scanBasic(out0Off, rowStride, stride, height, scratchOff)
  // Computes in ONE WASM pass over all5:
  //   scratchOff + 0    : u8[height] isDup (all5[2] row y is all zeros for y>0)
  //   scratchOff + 1024 : u8[height] minSumF
  //   scratchOff + 2048 : u8[height] bigramF
  //   scratchOff + 3072 : u8[height] bigramLzF
  //   scratchOff + 4096 : u8[height] cumEntF (incremental global-histogram entropy!)
  // Scratch workspaces:
  //   scratchOff + 65536  : i32[65536] seen (256 KB)
  //   scratchOff + 327680 : i32[256] cumHist (1 KB)
  //   scratchOff + 328704 : i32[256] rowHist (1 KB)
  //   scratchOff + 329728 : i32[256] touched (1 KB)
  //   scratchOff + 335872 : f64[65537] XLOGX table (preloaded once by JS!)
  // ------------------------------------------------------------------
  const f1Body: number[] = [];
  // Params: 0:out0Off, 1:rowStride, 2:stride, 3:height, 4:scratchOff
  // Locals: 19 i32 (5..23) + 4 f64 (24..27)
  // 5:imgBytes, 6:y, 7:f, 8:base, 9:i, 10:v, 11:sum, 12:bestSum, 13:bestF,
  // 14:stamp, 15:distB, 16:bestB, 17:bestBF, 18:distLz, 19:nonRun, 20:nt, 21:prevB, 22:prev2B, 23:bestEF
  // 24:bestLz(f64), 25:scLz(f64), 26:deltaE(f64), 27:bestE(f64)
  f1Body.push(2, 19, I32, 4, F64);

  // imgBytes = height * rowStride
  lget(f1Body, 3);
  lget(f1Body, 1);
  f1Body.push(MUL);
  lset(f1Body, 5);

  // Zero seen[65536] (262144 bytes) + cumHist[256] (1024) + rowHist[256] (1024)
  lget(f1Body, 4);
  i32Const(f1Body, 65536);
  f1Body.push(ADD);
  i32Const(f1Body, 0);
  i32Const(f1Body, 262144);
  memFill(f1Body);

  lget(f1Body, 4);
  i32Const(f1Body, 327680);
  f1Body.push(ADD);
  i32Const(f1Body, 0);
  i32Const(f1Body, 2048);
  memFill(f1Body);

  // stamp = 0; y = 0
  i32Const(f1Body, 0);
  lset(f1Body, 14);
  i32Const(f1Body, 0);
  lset(f1Body, 6);

  f1Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f1Body, 6);
  lget(f1Body, 3);
  f1Body.push(GE_S, BR_IF, 1);

  // Check isDup[y]: 0 if y === 0, else 1 iff all bytes in all5[2] row y are 0
  lget(f1Body, 6);
  f1Body.push(EQZ, IF, VOID);
  lget(f1Body, 4);
  lget(f1Body, 6);
  f1Body.push(ADD);
  i32Const(f1Body, 0);
  store8(f1Body);
  f1Body.push(ELSE);
  // base = out0Off + 2*imgBytes + y*rowStride + 1
  lget(f1Body, 0);
  lget(f1Body, 5);
  i32Const(f1Body, 1);
  f1Body.push(SHL, ADD);
  lget(f1Body, 6);
  lget(f1Body, 1);
  f1Body.push(MUL, ADD);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 8);
  i32Const(f1Body, 1);
  lset(f1Body, 10); // eq = 1
  i32Const(f1Body, 0);
  lset(f1Body, 9);
  f1Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f1Body, 9);
  lget(f1Body, 2);
  f1Body.push(GE_S, BR_IF, 1);
  lget(f1Body, 8);
  lget(f1Body, 9);
  f1Body.push(ADD);
  load8u(f1Body);
  f1Body.push(IF, VOID);
  i32Const(f1Body, 0);
  lset(f1Body, 10);
  f1Body.push(BR, 2, END);
  lget(f1Body, 9);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 9);
  f1Body.push(BR, 0, END, END);
  lget(f1Body, 4);
  lget(f1Body, 6);
  f1Body.push(ADD);
  lget(f1Body, 10);
  store8(f1Body);
  f1Body.push(END);

  // Initialize per-row bests
  i32Const(f1Body, 0x7fffffff);
  lset(f1Body, 12); // bestSum
  i32Const(f1Body, 0);
  lset(f1Body, 13); // bestF (minSum)
  i32Const(f1Body, 0x7fffffff);
  lset(f1Body, 16); // bestB
  i32Const(f1Body, 0);
  lset(f1Body, 17); // bestBF
  f64Const(f1Body, 1e30);
  lset(f1Body, 24); // bestLz
  i32Const(f1Body, 0);
  lset(f1Body, 19); // reuse 19 later; wait store bestLzF in scratch directly on improvement!
  f64Const(f1Body, 1e30);
  lset(f1Body, 27); // bestE
  i32Const(f1Body, 0);
  lset(f1Body, 23); // bestEF

  // Loop f = 0..4
  i32Const(f1Body, 0);
  lset(f1Body, 7);
  f1Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f1Body, 7);
  i32Const(f1Body, 5);
  f1Body.push(GE_S, BR_IF, 1);

  // base = out0Off + f * imgBytes + y * rowStride + 1
  lget(f1Body, 0);
  lget(f1Body, 7);
  lget(f1Body, 5);
  f1Body.push(MUL, ADD);
  lget(f1Body, 6);
  lget(f1Body, 1);
  f1Body.push(MUL, ADD);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 8);

  // stamp += 2 (stamp for plain bigrams, stamp+1 for run-skip bigrams)
  lget(f1Body, 14);
  i32Const(f1Body, 2);
  f1Body.push(ADD);
  lset(f1Body, 14);

  i32Const(f1Body, 0);
  lset(f1Body, 11); // sum
  i32Const(f1Body, 0);
  lset(f1Body, 15); // distB
  i32Const(f1Body, 0);
  lset(f1Body, 18); // distLz
  i32Const(f1Body, 0);
  lset(f1Body, 19); // nonRun
  i32Const(f1Body, 0);
  lset(f1Body, 20); // nt (touched)
  i32Const(f1Body, -1);
  lset(f1Body, 21); // prevB
  i32Const(f1Body, -1);
  lset(f1Body, 22); // prev2B

  // Inner byte scan i = 0 .. stride - 1
  i32Const(f1Body, 0);
  lset(f1Body, 9);
  f1Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f1Body, 9);
  lget(f1Body, 2);
  f1Body.push(GE_S, BR_IF, 1);

  // v = mem[base + i]
  lget(f1Body, 8);
  lget(f1Body, 9);
  f1Body.push(ADD);
  load8u(f1Body);
  lset(f1Body, 10);

  // sum += v < 128 ? v : 256 - v
  lget(f1Body, 11);
  lget(f1Body, 10);
  i32Const(f1Body, 256);
  lget(f1Body, 10);
  f1Body.push(SUB);
  lget(f1Body, 10);
  i32Const(f1Body, 128);
  f1Body.push(LT_S, SELECT, ADD);
  lset(f1Body, 11);

  // rowHist[v]++ (track touched[])
  // addr = scratchOff + 328704 + (v << 2)
  lget(f1Body, 4);
  i32Const(f1Body, 328704);
  f1Body.push(ADD);
  lget(f1Body, 10);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  load32(f1Body);
  f1Body.push(EQZ, IF, VOID);
  lget(f1Body, 4);
  i32Const(f1Body, 329728);
  f1Body.push(ADD);
  lget(f1Body, 20);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  lget(f1Body, 10);
  store32(f1Body);
  lget(f1Body, 20);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 20);
  f1Body.push(END);

  lget(f1Body, 4);
  i32Const(f1Body, 328704);
  f1Body.push(ADD);
  lget(f1Body, 10);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  lget(f1Body, 4);
  i32Const(f1Body, 328704);
  f1Body.push(ADD);
  lget(f1Body, 10);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  load32(f1Body);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  store32(f1Body);

  // Bigrams if i > 0 (prevB >= 0)
  lget(f1Body, 21);
  i32Const(f1Body, 0);
  f1Body.push(GE_S, IF, VOID);
  // seenAddr = scratchOff + 65536 + (((prevB << 8) | v) << 2)
  lget(f1Body, 4);
  i32Const(f1Body, 65536);
  f1Body.push(ADD);
  lget(f1Body, 21);
  i32Const(f1Body, 8);
  f1Body.push(SHL);
  lget(f1Body, 10);
  f1Body.push(OR);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  load32(f1Body);
  lget(f1Body, 14);
  f1Body.push(LT_S, IF, VOID);
  // Never seen with stamp or stamp+1 yet -> new plain bigram!
  lget(f1Body, 15);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 15);
  lget(f1Body, 4);
  i32Const(f1Body, 65536);
  f1Body.push(ADD);
  lget(f1Body, 21);
  i32Const(f1Body, 8);
  f1Body.push(SHL);
  lget(f1Body, 10);
  f1Body.push(OR);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  lget(f1Body, 14);
  store32(f1Body);
  f1Body.push(END);

  // Run-skip bigram check: skip if (prevB === v && prev2B === v)
  lget(f1Body, 21);
  lget(f1Body, 10);
  f1Body.push(NE);
  lget(f1Body, 22);
  lget(f1Body, 10);
  f1Body.push(NE, OR, IF, VOID);
  lget(f1Body, 19);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 19);
  lget(f1Body, 4);
  i32Const(f1Body, 65536);
  f1Body.push(ADD);
  lget(f1Body, 21);
  i32Const(f1Body, 8);
  f1Body.push(SHL);
  lget(f1Body, 10);
  f1Body.push(OR);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  load32(f1Body);
  lget(f1Body, 14);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  f1Body.push(NE, IF, VOID);
  lget(f1Body, 18);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 18);
  lget(f1Body, 4);
  i32Const(f1Body, 65536);
  f1Body.push(ADD);
  lget(f1Body, 21);
  i32Const(f1Body, 8);
  f1Body.push(SHL);
  lget(f1Body, 10);
  f1Body.push(OR);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  lget(f1Body, 14);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  store32(f1Body);
  f1Body.push(END);
  f1Body.push(END);
  f1Body.push(END);

  // prev2B = prevB; prevB = v
  lget(f1Body, 21);
  lset(f1Body, 22);
  lget(f1Body, 10);
  lset(f1Body, 21);

  lget(f1Body, 9);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 9);
  f1Body.push(BR, 0, END, END);

  // Update minSum winner
  lget(f1Body, 11);
  lget(f1Body, 12);
  f1Body.push(LT_S, IF, VOID);
  lget(f1Body, 11);
  lset(f1Body, 12);
  lget(f1Body, 7);
  lset(f1Body, 13);
  f1Body.push(END);

  // Update plain bigrams winner
  lget(f1Body, 15);
  lget(f1Body, 16);
  f1Body.push(LT_S, IF, VOID);
  lget(f1Body, 15);
  lset(f1Body, 16);
  lget(f1Body, 7);
  lset(f1Body, 17);
  f1Body.push(END);

  // Update bigram-lz winner: scLz = distLz * 4.0 + nonRun * 0.12
  lget(f1Body, 18);
  f1Body.push(F64_FROM_I32);
  f64Const(f1Body, 4.0);
  f1Body.push(F64_MUL);
  lget(f1Body, 19);
  f1Body.push(F64_FROM_I32);
  f64Const(f1Body, 0.12);
  f1Body.push(F64_MUL, F64_ADD);
  ltee(f1Body, 25);
  lget(f1Body, 24);
  f1Body.push(F64_LT, IF, VOID);
  lget(f1Body, 25);
  lset(f1Body, 24);
  lget(f1Body, 4);
  i32Const(f1Body, 3072);
  f1Body.push(ADD);
  lget(f1Body, 6);
  f1Body.push(ADD);
  lget(f1Body, 7);
  store8(f1Body);
  f1Body.push(END);

  // Compute cumulative global-histogram entropy delta over touched[0..nt-1] and clear rowHist!
  // deltaE = -sum (xlogx(c0 + rc) - xlogx(c0)), clamping index at 65536 (safe: we scale down if needed or use exact LUT up to 65536; note 65536 covers ~120 rows, and we decay cumHist by half when max count > 30000!)
  f64Const(f1Body, 0.0);
  lset(f1Body, 26);
  i32Const(f1Body, 0);
  lset(f1Body, 9);
  f1Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f1Body, 9);
  lget(f1Body, 20);
  f1Body.push(GE_S, BR_IF, 1);
  // v = touched[i]
  lget(f1Body, 4);
  i32Const(f1Body, 329728);
  f1Body.push(ADD);
  lget(f1Body, 9);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  load32(f1Body);
  lset(f1Body, 10);
  // c0 = cumHist[v] (in local 21), rc = rowHist[v] (in local 22)
  lget(f1Body, 4);
  i32Const(f1Body, 327680);
  f1Body.push(ADD);
  lget(f1Body, 10);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  load32(f1Body);
  lset(f1Body, 21);
  lget(f1Body, 4);
  i32Const(f1Body, 328704);
  f1Body.push(ADD);
  lget(f1Body, 10);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  load32(f1Body);
  lset(f1Body, 22);
  // Clear rowHist[v] = 0
  lget(f1Body, 4);
  i32Const(f1Body, 328704);
  f1Body.push(ADD);
  lget(f1Body, 10);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  i32Const(f1Body, 0);
  store32(f1Body);
  // c1 = c0 + rc (clamped to 65536)
  lget(f1Body, 21);
  lget(f1Body, 22);
  f1Body.push(ADD);
  ltee(f1Body, 22);
  i32Const(f1Body, 65536);
  lget(f1Body, 22);
  i32Const(f1Body, 65536);
  f1Body.push(LT_S, SELECT);
  lset(f1Body, 22);
  // deltaE -= XLOGX[c1] - XLOGX[c0]
  lget(f1Body, 26);
  lget(f1Body, 4);
  i32Const(f1Body, 335872);
  f1Body.push(ADD);
  lget(f1Body, 22);
  i32Const(f1Body, 3);
  f1Body.push(SHL, ADD);
  loadF64(f1Body);
  lget(f1Body, 4);
  i32Const(f1Body, 335872);
  f1Body.push(ADD);
  lget(f1Body, 21);
  i32Const(f1Body, 3);
  f1Body.push(SHL, ADD);
  loadF64(f1Body);
  f1Body.push(F64_SUB, F64_SUB);
  lset(f1Body, 26);

  lget(f1Body, 9);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 9);
  f1Body.push(BR, 0, END, END);

  lget(f1Body, 26);
  lget(f1Body, 27);
  f1Body.push(F64_LT, IF, VOID);
  lget(f1Body, 26);
  lset(f1Body, 27);
  lget(f1Body, 7);
  lset(f1Body, 23);
  f1Body.push(END);

  // f++
  lget(f1Body, 7);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 7);
  f1Body.push(BR, 0, END, END);

  // Write row winners
  lget(f1Body, 4);
  i32Const(f1Body, 1024);
  f1Body.push(ADD);
  lget(f1Body, 6);
  f1Body.push(ADD);
  lget(f1Body, 13);
  store8(f1Body);

  lget(f1Body, 4);
  i32Const(f1Body, 2048);
  f1Body.push(ADD);
  lget(f1Body, 6);
  f1Body.push(ADD);
  lget(f1Body, 17);
  store8(f1Body);

  lget(f1Body, 4);
  i32Const(f1Body, 4096);
  f1Body.push(ADD);
  lget(f1Body, 6);
  f1Body.push(ADD);
  lget(f1Body, 23);
  store8(f1Body);

  // Commit cumEnt winner row into cumHist (and halve cumHist whenever any bin > 30000 to stay in LUT!)
  lget(f1Body, 0);
  lget(f1Body, 23);
  lget(f1Body, 5);
  f1Body.push(MUL, ADD);
  lget(f1Body, 6);
  lget(f1Body, 1);
  f1Body.push(MUL, ADD);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 8);
  i32Const(f1Body, 0);
  lset(f1Body, 10); // maxBin
  i32Const(f1Body, 0);
  lset(f1Body, 9);
  f1Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f1Body, 9);
  lget(f1Body, 2);
  f1Body.push(GE_S, BR_IF, 1);
  lget(f1Body, 8);
  lget(f1Body, 9);
  f1Body.push(ADD);
  load8u(f1Body);
  lset(f1Body, 21);
  lget(f1Body, 4);
  i32Const(f1Body, 327680);
  f1Body.push(ADD);
  lget(f1Body, 21);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  ltee(f1Body, 22);
  lget(f1Body, 22);
  load32(f1Body);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  ltee(f1Body, 21);
  store32(f1Body);
  lget(f1Body, 21);
  lget(f1Body, 10);
  f1Body.push(GT_S, IF, VOID);
  lget(f1Body, 21);
  lset(f1Body, 10);
  f1Body.push(END);
  lget(f1Body, 9);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 9);
  f1Body.push(BR, 0, END, END);

  // If maxBin > 30000, halve all 256 bins (keeps counts exact & rolling near ~60KB!)
  lget(f1Body, 10);
  i32Const(f1Body, 30000);
  f1Body.push(GT_S, IF, VOID);
  i32Const(f1Body, 0);
  lset(f1Body, 9);
  f1Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f1Body, 9);
  i32Const(f1Body, 256);
  f1Body.push(GE_S, BR_IF, 1);
  lget(f1Body, 4);
  i32Const(f1Body, 327680);
  f1Body.push(ADD);
  lget(f1Body, 9);
  i32Const(f1Body, 2);
  f1Body.push(SHL, ADD);
  ltee(f1Body, 22);
  lget(f1Body, 22);
  load32(f1Body);
  i32Const(f1Body, 1);
  f1Body.push(SHR_U);
  store32(f1Body);
  lget(f1Body, 9);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 9);
  f1Body.push(BR, 0, END, END);
  f1Body.push(END);

  // y++
  lget(f1Body, 6);
  i32Const(f1Body, 1);
  f1Body.push(ADD);
  lset(f1Body, 6);
  f1Body.push(BR, 0, END, END);
  f1Body.push(END);

  // ------------------------------------------------------------------
  // Func 2: scanViterbiStats(out0Off, rowStride, stride, height, bpp, scratchOff, extLitOff, vertDistCost)
  // Computes emit[y*5+f] (f64 at scratchOff + 8192) and vertSave[y*5+f] (f64 at scratchOff + 40960)
  // Uses preloaded MATCH_LEN_BITS (f64[259] at scratchOff + 331776) and LOG2_LUT (f64[65537] at scratchOff + 860160)
  // Uses matchedMask (u8[stride] at scratchOff + 320000) and rowCounts (i32[256] at scratchOff + 328704).
  // ------------------------------------------------------------------
  const f2Body: number[] = [];
  // Params: 0:out0Off, 1:rowStride, 2:stride, 3:height, 4:bpp, 5:scratchOff, 6:extLitOff, 7:vertDistCost(f64)
  // Locals: 14 i32 (8..21) + 7 f64 (22..28)
  // 8:imgBytes, 9:y, 10:f, 11:start, 12:prevStart, 13:i, 14:run, 15:val, 16:litCount, 17:distinct, 18:b, 19:c, 20:maskOff, 21:rcOff
  // 22:matchBits, 23:litBits, 24:avgLitBits, 25:save, 26:litCostSum, 27:mCost, 28:logLitTot
  f2Body.push(2, 14, I32, 7, F64);

  lget(f2Body, 3);
  lget(f2Body, 1);
  f2Body.push(MUL);
  lset(f2Body, 8); // imgBytes

  lget(f2Body, 5);
  i32Const(f2Body, 320000);
  f2Body.push(ADD);
  lset(f2Body, 20); // maskOff

  lget(f2Body, 5);
  i32Const(f2Body, 328704);
  f2Body.push(ADD);
  lset(f2Body, 21); // rcOff

  i32Const(f2Body, 0);
  lset(f2Body, 9); // y = 0
  f2Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f2Body, 9);
  lget(f2Body, 3);
  f2Body.push(GE_S, BR_IF, 1);

  i32Const(f2Body, 0);
  lset(f2Body, 10); // f = 0
  f2Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f2Body, 10);
  i32Const(f2Body, 5);
  f2Body.push(GE_S, BR_IF, 1);

  // start = out0Off + f * imgBytes + y * rowStride + 1
  lget(f2Body, 0);
  lget(f2Body, 10);
  lget(f2Body, 8);
  f2Body.push(MUL, ADD);
  lget(f2Body, 9);
  lget(f2Body, 1);
  f2Body.push(MUL, ADD);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  ltee(f2Body, 11);
  lget(f2Body, 1);
  f2Body.push(SUB);
  lset(f2Body, 12); // prevStart

  // Zero matchedMask[0..stride-1]
  lget(f2Body, 20);
  i32Const(f2Body, 0);
  lget(f2Body, 2);
  memFill(f2Body);

  // If extLitOff < 0, zero rowCounts[256]
  lget(f2Body, 6);
  i32Const(f2Body, 0);
  f2Body.push(LT_S, IF, VOID);
  lget(f2Body, 21);
  i32Const(f2Body, 0);
  i32Const(f2Body, 1024);
  memFill(f2Body);
  f2Body.push(END);

  f64Const(f2Body, 0.0);
  lset(f2Body, 22); // matchBits
  i32Const(f2Body, 0);
  lset(f2Body, 16); // litCount
  i32Const(f2Body, 0);
  lset(f2Body, 13); // i = 0

  // Horizontal scan
  f2Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f2Body, 13);
  lget(f2Body, 2);
  f2Body.push(GE_S, BR_IF, 1);

  // val = mem[start + i]
  lget(f2Body, 11);
  lget(f2Body, 13);
  f2Body.push(ADD);
  load8u(f2Body);
  lset(f2Body, 15);

  // Check dist=1 run if i >= 1 && val === mem[start + i - 1]
  lget(f2Body, 13);
  i32Const(f2Body, 1);
  f2Body.push(GE_S, IF, VOID);
  lget(f2Body, 11);
  lget(f2Body, 13);
  f2Body.push(ADD);
  i32Const(f2Body, 1);
  f2Body.push(SUB);
  load8u(f2Body);
  lget(f2Body, 15);
  f2Body.push(EQ, IF, VOID);
  i32Const(f2Body, 1);
  lset(f2Body, 14); // run = 1
  f2Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD);
  lget(f2Body, 2);
  f2Body.push(GE_S, BR_IF, 1);
  lget(f2Body, 14);
  i32Const(f2Body, 258);
  f2Body.push(GE_S, BR_IF, 1);
  lget(f2Body, 11);
  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD, ADD);
  load8u(f2Body);
  lget(f2Body, 15);
  f2Body.push(NE, BR_IF, 1);
  lget(f2Body, 14);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  lset(f2Body, 14);
  f2Body.push(BR, 0, END, END);
  lget(f2Body, 14);
  i32Const(f2Body, 3);
  f2Body.push(GE_S, IF, VOID);
  // matchBits += MATCH_LEN_BITS[run] + 4.5 (dist=1 => 0 extra)
  lget(f2Body, 22);
  lget(f2Body, 5);
  i32Const(f2Body, 331776);
  f2Body.push(ADD);
  lget(f2Body, 14);
  i32Const(f2Body, 3);
  f2Body.push(SHL, ADD);
  loadF64(f2Body);
  f64Const(f2Body, 4.5);
  f2Body.push(F64_ADD, F64_ADD);
  lset(f2Body, 22);
  // memory.fill(maskOff + i, 1, run)
  lget(f2Body, 20);
  lget(f2Body, 13);
  f2Body.push(ADD);
  i32Const(f2Body, 1);
  lget(f2Body, 14);
  memFill(f2Body);
  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD);
  lset(f2Body, 13);
  f2Body.push(BR, 3); // continue outer horizontal loop
  f2Body.push(END, END, END);

  // Check dist=bpp run if bpp > 1 && i >= bpp && val === mem[start + i - bpp]
  lget(f2Body, 4);
  i32Const(f2Body, 1);
  f2Body.push(GT_S, IF, VOID);
  lget(f2Body, 13);
  lget(f2Body, 4);
  f2Body.push(GE_S, IF, VOID);
  lget(f2Body, 11);
  lget(f2Body, 13);
  f2Body.push(ADD);
  lget(f2Body, 4);
  f2Body.push(SUB);
  load8u(f2Body);
  lget(f2Body, 15);
  f2Body.push(EQ, IF, VOID);
  i32Const(f2Body, 1);
  lset(f2Body, 14);
  f2Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD);
  lget(f2Body, 2);
  f2Body.push(GE_S, BR_IF, 1);
  lget(f2Body, 14);
  i32Const(f2Body, 258);
  f2Body.push(GE_S, BR_IF, 1);
  lget(f2Body, 11);
  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD, ADD);
  load8u(f2Body);
  lget(f2Body, 11);
  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD, ADD);
  lget(f2Body, 4);
  f2Body.push(SUB);
  load8u(f2Body);
  f2Body.push(NE, BR_IF, 1);
  lget(f2Body, 14);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  lset(f2Body, 14);
  f2Body.push(BR, 0, END, END);
  lget(f2Body, 14);
  i32Const(f2Body, 3);
  f2Body.push(GE_S, IF, VOID);
  // dist=bpp <= 4 => 0 extra bits!
  lget(f2Body, 22);
  lget(f2Body, 5);
  i32Const(f2Body, 331776);
  f2Body.push(ADD);
  lget(f2Body, 14);
  i32Const(f2Body, 3);
  f2Body.push(SHL, ADD);
  loadF64(f2Body);
  f64Const(f2Body, 4.5);
  f2Body.push(F64_ADD, F64_ADD);
  lset(f2Body, 22);
  lget(f2Body, 20);
  lget(f2Body, 13);
  f2Body.push(ADD);
  i32Const(f2Body, 1);
  lget(f2Body, 14);
  memFill(f2Body);
  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD);
  lset(f2Body, 13);
  f2Body.push(BR, 4); // continue outer horizontal loop
  f2Body.push(END, END, END, END);

  // Literal byte
  lget(f2Body, 6);
  i32Const(f2Body, 0);
  f2Body.push(LT_S, IF, VOID);
  lget(f2Body, 21);
  lget(f2Body, 15);
  i32Const(f2Body, 2);
  f2Body.push(SHL, ADD);
  ltee(f2Body, 18);
  lget(f2Body, 18);
  load32(f2Body);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  store32(f2Body);
  f2Body.push(ELSE);
  lget(f2Body, 22);
  lget(f2Body, 6);
  lget(f2Body, 15);
  i32Const(f2Body, 3);
  f2Body.push(SHL, ADD);
  loadF64(f2Body);
  f2Body.push(F64_ADD);
  lset(f2Body, 22);
  f2Body.push(END);

  lget(f2Body, 16);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  lset(f2Body, 16);
  lget(f2Body, 13);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  lset(f2Body, 13);
  f2Body.push(BR, 0, END, END);

  // Finalize emit[y*5 + f] and avgLitBits
  lget(f2Body, 6);
  i32Const(f2Body, 0);
  f2Body.push(GE_S, IF, VOID);
  // External litBits mode: matchBits already holds total emit bits!
  f64Const(f2Body, 4.0);
  lset(f2Body, 24);
  f2Body.push(ELSE);
  lget(f2Body, 16);
  f2Body.push(EQZ, IF, VOID);
  f64Const(f2Body, 4.0);
  lset(f2Body, 24);
  f2Body.push(ELSE);
  // logLitTot = LOG2_LUT[litCount]
  lget(f2Body, 5);
  i32Const(f2Body, 864256);
  f2Body.push(ADD);
  lget(f2Body, 16);
  i32Const(f2Body, 3);
  f2Body.push(SHL, ADD);
  loadF64(f2Body);
  lset(f2Body, 28);

  f64Const(f2Body, 0.0);
  lset(f2Body, 23); // litBits
  i32Const(f2Body, 0);
  lset(f2Body, 17); // distinct
  i32Const(f2Body, 0);
  lset(f2Body, 18); // b = 0
  f2Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f2Body, 18);
  i32Const(f2Body, 256);
  f2Body.push(GE_S, BR_IF, 1);
  lget(f2Body, 21);
  lget(f2Body, 18);
  i32Const(f2Body, 2);
  f2Body.push(SHL, ADD);
  load32(f2Body);
  ltee(f2Body, 19);
  i32Const(f2Body, 0);
  f2Body.push(GT_S, IF, VOID);
  lget(f2Body, 17);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  lset(f2Body, 17);
  lget(f2Body, 23);
  lget(f2Body, 19);
  f2Body.push(F64_FROM_I32);
  lget(f2Body, 28);
  lget(f2Body, 5);
  i32Const(f2Body, 864256);
  f2Body.push(ADD);
  lget(f2Body, 19);
  i32Const(f2Body, 3);
  f2Body.push(SHL, ADD);
  loadF64(f2Body);
  f2Body.push(F64_SUB, F64_MUL, F64_ADD);
  lset(f2Body, 23);
  f2Body.push(END);
  lget(f2Body, 18);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  lset(f2Body, 18);
  f2Body.push(BR, 0, END, END);

  // matchBits += litBits + distinct * 1.25
  lget(f2Body, 22);
  lget(f2Body, 23);
  lget(f2Body, 17);
  f2Body.push(F64_FROM_I32);
  f64Const(f2Body, 1.25);
  f2Body.push(F64_MUL, F64_ADD, F64_ADD);
  lset(f2Body, 22);

  // avgLitBits = max(1.5, litBits / litCount)
  lget(f2Body, 23);
  lget(f2Body, 16);
  f2Body.push(F64_FROM_I32, F64_DIV);
  ltee(f2Body, 24);
  f64Const(f2Body, 1.5);
  f2Body.push(F64_LT, IF, VOID);
  f64Const(f2Body, 1.5);
  lset(f2Body, 24);
  f2Body.push(END);
  f2Body.push(END);
  f2Body.push(END);

  // Store emit[y*5 + f] at scratchOff + 8192 + ((y*5+f) << 3)
  lget(f2Body, 5);
  i32Const(f2Body, 8192);
  f2Body.push(ADD);
  lget(f2Body, 9);
  i32Const(f2Body, 5);
  f2Body.push(MUL);
  lget(f2Body, 10);
  f2Body.push(ADD);
  i32Const(f2Body, 3);
  f2Body.push(SHL, ADD);
  lget(f2Body, 22);
  storeF64(f2Body);

  // Compute vertSave[y*5 + f] when y > 0
  f64Const(f2Body, 0.0);
  lset(f2Body, 25); // save = 0
  lget(f2Body, 9);
  i32Const(f2Body, 0);
  f2Body.push(GT_S, IF, VOID);
  i32Const(f2Body, 0);
  lset(f2Body, 13); // i = 0
  f2Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f2Body, 13);
  lget(f2Body, 2);
  f2Body.push(GE_S, BR_IF, 1);

  // if (mask[i] === 0 && cur[i] === prev[i])
  lget(f2Body, 20);
  lget(f2Body, 13);
  f2Body.push(ADD);
  load8u(f2Body);
  f2Body.push(EQZ, IF, VOID);
  lget(f2Body, 11);
  lget(f2Body, 13);
  f2Body.push(ADD);
  load8u(f2Body);
  ltee(f2Body, 15);
  lget(f2Body, 12);
  lget(f2Body, 13);
  f2Body.push(ADD);
  load8u(f2Body);
  f2Body.push(EQ, IF, VOID);

  i32Const(f2Body, 1);
  lset(f2Body, 14); // run = 1
  lget(f2Body, 6);
  i32Const(f2Body, 0);
  f2Body.push(GE_S, IF, VOID);
  lget(f2Body, 6);
  lget(f2Body, 15);
  i32Const(f2Body, 3);
  f2Body.push(SHL, ADD);
  loadF64(f2Body);
  lset(f2Body, 26);
  f2Body.push(ELSE);
  lget(f2Body, 24);
  lset(f2Body, 26);
  f2Body.push(END);

  f2Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD);
  lget(f2Body, 2);
  f2Body.push(GE_S, BR_IF, 1);
  lget(f2Body, 14);
  i32Const(f2Body, 258);
  f2Body.push(GE_S, BR_IF, 1);
  lget(f2Body, 20);
  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD, ADD);
  load8u(f2Body);
  f2Body.push(BR_IF, 1);
  lget(f2Body, 11);
  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD, ADD);
  load8u(f2Body);
  ltee(f2Body, 15);
  lget(f2Body, 12);
  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD, ADD);
  load8u(f2Body);
  f2Body.push(NE, BR_IF, 1);
  lget(f2Body, 6);
  i32Const(f2Body, 0);
  f2Body.push(GE_S, IF, VOID);
  lget(f2Body, 26);
  lget(f2Body, 6);
  lget(f2Body, 15);
  i32Const(f2Body, 3);
  f2Body.push(SHL, ADD);
  loadF64(f2Body);
  f2Body.push(F64_ADD);
  lset(f2Body, 26);
  f2Body.push(ELSE);
  lget(f2Body, 26);
  lget(f2Body, 24);
  f2Body.push(F64_ADD);
  lset(f2Body, 26);
  f2Body.push(END);
  lget(f2Body, 14);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  lset(f2Body, 14);
  f2Body.push(BR, 0, END, END);

  lget(f2Body, 14);
  i32Const(f2Body, 3);
  f2Body.push(GE_S, IF, VOID);
  lget(f2Body, 5);
  i32Const(f2Body, 331776);
  f2Body.push(ADD);
  lget(f2Body, 14);
  i32Const(f2Body, 3);
  f2Body.push(SHL, ADD);
  loadF64(f2Body);
  lget(f2Body, 7);
  f2Body.push(F64_ADD);
  ltee(f2Body, 27);
  lget(f2Body, 26);
  f2Body.push(F64_LT, IF, VOID);
  lget(f2Body, 25);
  lget(f2Body, 26);
  lget(f2Body, 27);
  f2Body.push(F64_SUB, F64_ADD);
  lset(f2Body, 25);
  f2Body.push(END, END);

  lget(f2Body, 13);
  lget(f2Body, 14);
  f2Body.push(ADD);
  lset(f2Body, 13);
  f2Body.push(BR, 2); // continue vertical loop
  f2Body.push(END, END);

  lget(f2Body, 13);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  lset(f2Body, 13);
  f2Body.push(BR, 0, END, END);
  f2Body.push(END);

  // Store vertSave[y*5 + f] at scratchOff + 40960 + ((y*5+f) << 3)
  lget(f2Body, 5);
  i32Const(f2Body, 40960);
  f2Body.push(ADD);
  lget(f2Body, 9);
  i32Const(f2Body, 5);
  f2Body.push(MUL);
  lget(f2Body, 10);
  f2Body.push(ADD);
  i32Const(f2Body, 3);
  f2Body.push(SHL, ADD);
  lget(f2Body, 25);
  storeF64(f2Body);

  // f++
  lget(f2Body, 10);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  lset(f2Body, 10);
  f2Body.push(BR, 0, END, END);

  // y++
  lget(f2Body, 9);
  i32Const(f2Body, 1);
  f2Body.push(ADD);
  lset(f2Body, 9);
  f2Body.push(BR, 0, END, END);
  f2Body.push(END);

  const CALL = 0x10,
    CLZ = 0x67,
    XOR = 0x73;

  // ------------------------------------------------------------------
  // Func 3: commitHash(rawOff, startByte, endByte, scratchOff)
  // Inserts 3-byte hashes of raw[startByte .. endByte-2) into 32K head/prev ring.
  // ------------------------------------------------------------------
  const f3Body: number[] = [];
  // Params: 0:rawOff, 1:startByte, 2:endByte, 3:scratchOff
  // Locals (9 i32, 4..12): 4:p, 5:limit, 6:b0, 7:b1, 8:b2, 9:h, 10:headOff, 11:prevOff, 12:runEnd
  f3Body.push(1, 9, I32);
  lget(f3Body, 3);
  i32Const(f3Body, 65536);
  f3Body.push(ADD);
  lset(f3Body, 10);
  lget(f3Body, 3);
  i32Const(f3Body, 196608);
  f3Body.push(ADD);
  lset(f3Body, 11);
  lget(f3Body, 2);
  i32Const(f3Body, 2);
  f3Body.push(SUB);
  lset(f3Body, 5); // limit
  lget(f3Body, 1);
  lset(f3Body, 4); // p = startByte

  f3Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f3Body, 4);
  lget(f3Body, 5);
  f3Body.push(GE_S, BR_IF, 1);
  // b0, b1, b2
  lget(f3Body, 0);
  lget(f3Body, 4);
  f3Body.push(ADD);
  load8u(f3Body, 0);
  lset(f3Body, 6);
  lget(f3Body, 0);
  lget(f3Body, 4);
  f3Body.push(ADD);
  load8u(f3Body, 1);
  lset(f3Body, 7);
  lget(f3Body, 0);
  lget(f3Body, 4);
  f3Body.push(ADD);
  load8u(f3Body, 2);
  lset(f3Body, 8);
  // h = (((b0 << 10) ^ (b1 << 5) ^ b2) & 32767) << 2
  lget(f3Body, 6);
  i32Const(f3Body, 10);
  f3Body.push(SHL);
  lget(f3Body, 7);
  i32Const(f3Body, 5);
  f3Body.push(SHL, XOR);
  lget(f3Body, 8);
  f3Body.push(XOR);
  i32Const(f3Body, 32767);
  f3Body.push(AND);
  i32Const(f3Body, 2);
  f3Body.push(SHL);
  lset(f3Body, 9);
  // prev[(p & 32767) << 2] = head[h]
  lget(f3Body, 11);
  lget(f3Body, 4);
  i32Const(f3Body, 32767);
  f3Body.push(AND);
  i32Const(f3Body, 2);
  f3Body.push(SHL, ADD);
  lget(f3Body, 10);
  lget(f3Body, 9);
  f3Body.push(ADD);
  load32(f3Body);
  store32(f3Body);
  // head[h] = p
  lget(f3Body, 10);
  lget(f3Body, 9);
  f3Body.push(ADD);
  lget(f3Body, 4);
  store32(f3Body);
  // Skip interior of long identical-byte runs (>6)
  lget(f3Body, 6);
  lget(f3Body, 7);
  f3Body.push(EQ);
  lget(f3Body, 7);
  lget(f3Body, 8);
  f3Body.push(EQ, AND, IF, VOID);
  lget(f3Body, 4);
  i32Const(f3Body, 3);
  f3Body.push(ADD);
  lset(f3Body, 12);
  f3Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f3Body, 12);
  lget(f3Body, 5);
  f3Body.push(GE_S, BR_IF, 1);
  lget(f3Body, 0);
  lget(f3Body, 12);
  f3Body.push(ADD);
  load8u(f3Body);
  lget(f3Body, 6);
  f3Body.push(NE, BR_IF, 1);
  lget(f3Body, 12);
  i32Const(f3Body, 1);
  f3Body.push(ADD);
  lset(f3Body, 12);
  f3Body.push(BR, 0, END, END);
  lget(f3Body, 12);
  lget(f3Body, 4);
  f3Body.push(SUB);
  i32Const(f3Body, 6);
  f3Body.push(GT_S, IF, VOID);
  lget(f3Body, 12);
  i32Const(f3Body, 2);
  f3Body.push(SUB);
  lset(f3Body, 4);
  f3Body.push(BR, 2, END, END);
  lget(f3Body, 4);
  i32Const(f3Body, 1);
  f3Body.push(ADD);
  lset(f3Body, 4);
  f3Body.push(BR, 0, END, END);
  f3Body.push(END);

  // ------------------------------------------------------------------
  // Func 4: scoreSliceLz(rawOff, histEnd, candOff, numRows, rowStride, bpp, chainDepth, litOff, scratchOff) -> f64
  // Scores a slice of `numRows` rows at `candOff` against committed 32K history raw[0..histEnd) + intra-slice matches.
  // ------------------------------------------------------------------
  const f4Body: number[] = [];
  // Params: 0:rawOff, 1:histEnd, 2:candOff, 3:numRows, 4:rowStride, 5:bpp, 6:chainDepth, 7:litOff, 8:scratchOff
  // Locals: 20 i32 (9..28) + 3 f64 (29..31)
  // 9:r, 10:rowOff, 11:pos, 12:absPos, 13:curPtr, 14:maxLen, 15:b0, 16:b1, 17:b2,
  // 18:bestLen, 19:bestDist, 20:l, 21:d, 22:mPtr, 23:avail, 24:cand, 25:steps, 26:minPos, 27:headOff, 28:prevOff
  // 29:bits, 30:mCost, 31:litSum
  f4Body.push(2, 20, I32, 3, F64);

  f64Const(f4Body, 0.0);
  lset(f4Body, 29);
  lget(f4Body, 8);
  i32Const(f4Body, 65536);
  f4Body.push(ADD);
  lset(f4Body, 27);
  lget(f4Body, 8);
  i32Const(f4Body, 196608);
  f4Body.push(ADD);
  lset(f4Body, 28);

  i32Const(f4Body, 0);
  lset(f4Body, 9); // r = 0
  f4Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f4Body, 9);
  lget(f4Body, 3);
  f4Body.push(GE_S, BR_IF, 1);

  lget(f4Body, 9);
  lget(f4Body, 4);
  f4Body.push(MUL);
  lset(f4Body, 10); // rowOff

  // Filter byte literal cost: bits += litBits[cand[rowOff]]
  lget(f4Body, 29);
  lget(f4Body, 7);
  lget(f4Body, 2);
  lget(f4Body, 10);
  f4Body.push(ADD);
  load8u(f4Body);
  i32Const(f4Body, 3);
  f4Body.push(SHL, ADD);
  loadF64(f4Body);
  f4Body.push(F64_ADD);
  lset(f4Body, 29);

  i32Const(f4Body, 1);
  lset(f4Body, 11); // pos = 1
  f4Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f4Body, 11);
  lget(f4Body, 4);
  f4Body.push(GE_S, BR_IF, 1);

  // absPos = histEnd + rowOff + pos; curPtr = candOff + rowOff + pos
  lget(f4Body, 1);
  lget(f4Body, 10);
  f4Body.push(ADD);
  lget(f4Body, 11);
  f4Body.push(ADD);
  lset(f4Body, 12);
  lget(f4Body, 2);
  lget(f4Body, 10);
  f4Body.push(ADD);
  lget(f4Body, 11);
  f4Body.push(ADD);
  ltee(f4Body, 13);
  load8u(f4Body);
  lset(f4Body, 15); // b0

  i32Const(f4Body, 0);
  lset(f4Body, 18); // bestLen
  i32Const(f4Body, 0);
  lset(f4Body, 19); // bestDist

  // maxLen = min(258, rowStride - pos)
  lget(f4Body, 4);
  lget(f4Body, 11);
  f4Body.push(SUB);
  ltee(f4Body, 14);
  i32Const(f4Body, 258);
  f4Body.push(GT_S, IF, VOID);
  i32Const(f4Body, 258);
  lset(f4Body, 14);
  f4Body.push(END);

  lget(f4Body, 14);
  i32Const(f4Body, 3);
  f4Body.push(GE_S, IF, VOID);
  lget(f4Body, 13);
  load8u(f4Body, 1);
  lset(f4Body, 16); // b1
  lget(f4Body, 13);
  load8u(f4Body, 2);
  lset(f4Body, 17); // b2

  // (a) In-row d=1 RLE
  lget(f4Body, 11);
  i32Const(f4Body, 1);
  f4Body.push(GT_S, IF, VOID);
  lget(f4Body, 13);
  i32Const(f4Body, 1);
  f4Body.push(SUB);
  load8u(f4Body);
  lget(f4Body, 15);
  f4Body.push(EQ);
  lget(f4Body, 16);
  lget(f4Body, 15);
  f4Body.push(EQ, AND);
  lget(f4Body, 17);
  lget(f4Body, 15);
  f4Body.push(EQ, AND, IF, VOID);
  i32Const(f4Body, 3);
  lset(f4Body, 20);
  f4Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f4Body, 20);
  lget(f4Body, 14);
  f4Body.push(GE_S, BR_IF, 1);
  lget(f4Body, 13);
  lget(f4Body, 20);
  f4Body.push(ADD);
  load8u(f4Body);
  lget(f4Body, 15);
  f4Body.push(NE, BR_IF, 1);
  lget(f4Body, 20);
  i32Const(f4Body, 1);
  f4Body.push(ADD);
  lset(f4Body, 20);
  f4Body.push(BR, 0, END, END);
  lget(f4Body, 20);
  lset(f4Body, 18);
  i32Const(f4Body, 1);
  lset(f4Body, 19);
  f4Body.push(END, END);

  // (b) In-row d=bpp (when bpp > 1)
  lget(f4Body, 5);
  i32Const(f4Body, 1);
  f4Body.push(GT_S);
  lget(f4Body, 18);
  lget(f4Body, 14);
  f4Body.push(LT_S, AND);
  lget(f4Body, 11);
  lget(f4Body, 5);
  f4Body.push(GT_S, AND, IF, VOID);
  lget(f4Body, 13);
  lget(f4Body, 5);
  f4Body.push(SUB);
  ltee(f4Body, 22);
  load8u(f4Body, 0);
  lget(f4Body, 15);
  f4Body.push(EQ);
  lget(f4Body, 22);
  load8u(f4Body, 1);
  lget(f4Body, 16);
  f4Body.push(EQ, AND);
  lget(f4Body, 22);
  load8u(f4Body, 2);
  lget(f4Body, 17);
  f4Body.push(EQ, AND, IF, VOID);
  i32Const(f4Body, 3);
  lset(f4Body, 20);
  f4Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f4Body, 20);
  lget(f4Body, 14);
  f4Body.push(GE_S, BR_IF, 1);
  lget(f4Body, 22);
  lget(f4Body, 20);
  f4Body.push(ADD);
  load8u(f4Body);
  lget(f4Body, 13);
  lget(f4Body, 20);
  f4Body.push(ADD);
  load8u(f4Body);
  f4Body.push(NE, BR_IF, 1);
  lget(f4Body, 20);
  i32Const(f4Body, 1);
  f4Body.push(ADD);
  lset(f4Body, 20);
  f4Body.push(BR, 0, END, END);
  lget(f4Body, 20);
  lget(f4Body, 18);
  f4Body.push(GT_S, IF, VOID);
  lget(f4Body, 20);
  lset(f4Body, 18);
  lget(f4Body, 5);
  lset(f4Body, 19);
  f4Body.push(END, END, END);

  // (c) In-row d = 8 * bpp (checkerboard / 8px text periodicity)
  lget(f4Body, 18);
  i32Const(f4Body, 32);
  f4Body.push(LT_S, IF, VOID);
  lget(f4Body, 5);
  i32Const(f4Body, 3);
  f4Body.push(SHL);
  ltee(f4Body, 21);
  lget(f4Body, 11);
  f4Body.push(LT_S, IF, VOID);
  lget(f4Body, 13);
  lget(f4Body, 21);
  f4Body.push(SUB);
  ltee(f4Body, 22);
  load8u(f4Body, 0);
  lget(f4Body, 15);
  f4Body.push(EQ);
  lget(f4Body, 22);
  load8u(f4Body, 1);
  lget(f4Body, 16);
  f4Body.push(EQ, AND);
  lget(f4Body, 22);
  load8u(f4Body, 2);
  lget(f4Body, 17);
  f4Body.push(EQ, AND, IF, VOID);
  i32Const(f4Body, 3);
  lset(f4Body, 20);
  f4Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f4Body, 20);
  lget(f4Body, 14);
  f4Body.push(GE_S, BR_IF, 1);
  lget(f4Body, 22);
  lget(f4Body, 20);
  f4Body.push(ADD);
  load8u(f4Body);
  lget(f4Body, 13);
  lget(f4Body, 20);
  f4Body.push(ADD);
  load8u(f4Body);
  f4Body.push(NE, BR_IF, 1);
  lget(f4Body, 20);
  i32Const(f4Body, 1);
  f4Body.push(ADD);
  lset(f4Body, 20);
  f4Body.push(BR, 0, END, END);
  lget(f4Body, 20);
  lget(f4Body, 18);
  f4Body.push(GT_S, IF, VOID);
  lget(f4Body, 20);
  lset(f4Body, 18);
  lget(f4Body, 21);
  lset(f4Body, 19);
  f4Body.push(END, END, END, END);

  // (d) Explicit vertical spatial probes: d = rowStride, 2*rowStride, 4*rowStride, 8*rowStride
  lget(f4Body, 18);
  i32Const(f4Body, 64);
  f4Body.push(LT_S, IF, VOID);
  lget(f4Body, 4);
  lset(f4Body, 21); // d = rowStride
  i32Const(f4Body, 0);
  lset(f4Body, 25); // probe idx 0..3
  f4Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f4Body, 25);
  i32Const(f4Body, 4);
  f4Body.push(GE_S, BR_IF, 1);
  lget(f4Body, 21);
  i32Const(f4Body, 32768);
  f4Body.push(GT_S, BR_IF, 1);
  lget(f4Body, 12);
  lget(f4Body, 21);
  f4Body.push(LT_S, BR_IF, 1);
  // Check if source lies inside candOff (rowOff + pos >= d) or in committed rawOff
  lget(f4Body, 10);
  lget(f4Body, 11);
  f4Body.push(ADD);
  lget(f4Body, 21);
  f4Body.push(GE_S, IF, VOID);
  lget(f4Body, 13);
  lget(f4Body, 21);
  f4Body.push(SUB);
  lset(f4Body, 22);
  lget(f4Body, 14);
  lset(f4Body, 23);
  f4Body.push(ELSE);
  lget(f4Body, 0);
  lget(f4Body, 12);
  lget(f4Body, 21);
  f4Body.push(SUB, ADD);
  lset(f4Body, 22);
  lget(f4Body, 1);
  lget(f4Body, 12);
  lget(f4Body, 21);
  f4Body.push(SUB, SUB);
  ltee(f4Body, 23);
  lget(f4Body, 14);
  f4Body.push(GT_S, IF, VOID);
  lget(f4Body, 14);
  lset(f4Body, 23);
  f4Body.push(END);
  f4Body.push(END);

  lget(f4Body, 23);
  lget(f4Body, 18);
  f4Body.push(GT_S, IF, VOID);
  lget(f4Body, 22);
  load8u(f4Body, 0);
  lget(f4Body, 15);
  f4Body.push(EQ);
  lget(f4Body, 22);
  load8u(f4Body, 1);
  lget(f4Body, 16);
  f4Body.push(EQ, AND);
  lget(f4Body, 22);
  load8u(f4Body, 2);
  lget(f4Body, 17);
  f4Body.push(EQ, AND, IF, VOID);
  i32Const(f4Body, 3);
  lset(f4Body, 20);
  f4Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f4Body, 20);
  lget(f4Body, 23);
  f4Body.push(GE_S, BR_IF, 1);
  lget(f4Body, 22);
  lget(f4Body, 20);
  f4Body.push(ADD);
  load8u(f4Body);
  lget(f4Body, 13);
  lget(f4Body, 20);
  f4Body.push(ADD);
  load8u(f4Body);
  f4Body.push(NE, BR_IF, 1);
  lget(f4Body, 20);
  i32Const(f4Body, 1);
  f4Body.push(ADD);
  lset(f4Body, 20);
  f4Body.push(BR, 0, END, END);
  lget(f4Body, 20);
  lget(f4Body, 18);
  f4Body.push(GT_S, IF, VOID);
  lget(f4Body, 20);
  lset(f4Body, 18);
  lget(f4Body, 21);
  lset(f4Body, 19);
  lget(f4Body, 18);
  i32Const(f4Body, 64);
  f4Body.push(GE_S, BR_IF, 4); // break spatial loop
  f4Body.push(END, END, END);

  lget(f4Body, 21);
  i32Const(f4Body, 1);
  f4Body.push(SHL);
  lset(f4Body, 21);
  lget(f4Body, 25);
  i32Const(f4Body, 1);
  f4Body.push(ADD);
  lset(f4Body, 25);
  f4Body.push(BR, 0, END, END, END);

  // (e) 3-byte hash-chain lookup in committed 32K history
  lget(f4Body, 18);
  i32Const(f4Body, 32);
  f4Body.push(LT_S);
  lget(f4Body, 1);
  i32Const(f4Body, 0);
  f4Body.push(GT_S, AND, IF, VOID);
  // cand = head[(((b0<<10)^(b1<<5)^b2)&32767)<<2]
  lget(f4Body, 27);
  lget(f4Body, 15);
  i32Const(f4Body, 10);
  f4Body.push(SHL);
  lget(f4Body, 16);
  i32Const(f4Body, 5);
  f4Body.push(SHL, XOR);
  lget(f4Body, 17);
  f4Body.push(XOR);
  i32Const(f4Body, 32767);
  f4Body.push(AND);
  i32Const(f4Body, 2);
  f4Body.push(SHL, ADD);
  load32(f4Body);
  lset(f4Body, 24);
  // minPos = max(0, absPos - 32768)
  lget(f4Body, 12);
  i32Const(f4Body, 32768);
  f4Body.push(SUB);
  ltee(f4Body, 26);
  i32Const(f4Body, 0);
  f4Body.push(LT_S, IF, VOID);
  i32Const(f4Body, 0);
  lset(f4Body, 26);
  f4Body.push(END);
  i32Const(f4Body, 0);
  lset(f4Body, 25);
  f4Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f4Body, 24);
  lget(f4Body, 26);
  f4Body.push(LT_S, BR_IF, 1);
  lget(f4Body, 25);
  lget(f4Body, 6);
  f4Body.push(GE_S, BR_IF, 1);
  lget(f4Body, 25);
  i32Const(f4Body, 1);
  f4Body.push(ADD);
  lset(f4Body, 25);
  // avail = min(maxLen, histEnd - cand)
  lget(f4Body, 1);
  lget(f4Body, 24);
  f4Body.push(SUB);
  ltee(f4Body, 23);
  lget(f4Body, 14);
  f4Body.push(GT_S, IF, VOID);
  lget(f4Body, 14);
  lset(f4Body, 23);
  f4Body.push(END);
  lget(f4Body, 23);
  lget(f4Body, 18);
  f4Body.push(GT_S, IF, VOID);
  lget(f4Body, 0);
  lget(f4Body, 24);
  f4Body.push(ADD);
  ltee(f4Body, 22);
  load8u(f4Body, 0);
  lget(f4Body, 15);
  f4Body.push(EQ);
  lget(f4Body, 22);
  load8u(f4Body, 1);
  lget(f4Body, 16);
  f4Body.push(EQ, AND);
  lget(f4Body, 22);
  load8u(f4Body, 2);
  lget(f4Body, 17);
  f4Body.push(EQ, AND, IF, VOID);
  // Quick tail check
  lget(f4Body, 18);
  i32Const(f4Body, 3);
  f4Body.push(LT_S);
  lget(f4Body, 22);
  lget(f4Body, 18);
  f4Body.push(ADD);
  load8u(f4Body);
  lget(f4Body, 13);
  lget(f4Body, 18);
  f4Body.push(ADD);
  load8u(f4Body);
  f4Body.push(EQ, OR, IF, VOID);
  i32Const(f4Body, 3);
  lset(f4Body, 20);
  f4Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f4Body, 20);
  lget(f4Body, 23);
  f4Body.push(GE_S, BR_IF, 1);
  lget(f4Body, 22);
  lget(f4Body, 20);
  f4Body.push(ADD);
  load8u(f4Body);
  lget(f4Body, 13);
  lget(f4Body, 20);
  f4Body.push(ADD);
  load8u(f4Body);
  f4Body.push(NE, BR_IF, 1);
  lget(f4Body, 20);
  i32Const(f4Body, 1);
  f4Body.push(ADD);
  lset(f4Body, 20);
  f4Body.push(BR, 0, END, END);
  lget(f4Body, 20);
  lget(f4Body, 18);
  f4Body.push(GT_S, IF, VOID);
  lget(f4Body, 20);
  lset(f4Body, 18);
  lget(f4Body, 12);
  lget(f4Body, 24);
  f4Body.push(SUB);
  lset(f4Body, 19);
  lget(f4Body, 18);
  i32Const(f4Body, 48);
  f4Body.push(GE_S, BR_IF, 5); // break hash loop
  f4Body.push(END, END, END, END);
  // cand = prev[(cand & 32767) << 2]
  lget(f4Body, 28);
  lget(f4Body, 24);
  i32Const(f4Body, 32767);
  f4Body.push(AND);
  i32Const(f4Body, 2);
  f4Body.push(SHL, ADD);
  load32(f4Body);
  lset(f4Body, 24);
  f4Body.push(BR, 0, END, END, END);
  f4Body.push(END); // end if maxLen >= 3

  // Decide match vs literal
  lget(f4Body, 18);
  i32Const(f4Body, 3);
  f4Body.push(GE_S, IF, VOID);
  // extraDist = bestDist <= 4 ? 0 : 30 - clz(bestDist - 1)
  i32Const(f4Body, 0);
  i32Const(f4Body, 30);
  lget(f4Body, 19);
  i32Const(f4Body, 1);
  f4Body.push(SUB, CLZ, SUB);
  lget(f4Body, 19);
  i32Const(f4Body, 4);
  f4Body.push(LE_S, SELECT);
  f4Body.push(F64_FROM_I32);
  f64Const(f4Body, 4.5);
  f4Body.push(F64_ADD);
  lget(f4Body, 8);
  i32Const(f4Body, 331776);
  f4Body.push(ADD);
  lget(f4Body, 18);
  i32Const(f4Body, 3);
  f4Body.push(SHL, ADD);
  loadF64(f4Body);
  f4Body.push(F64_ADD);
  lset(f4Body, 30); // mCost

  lget(f4Body, 18);
  i32Const(f4Body, 6);
  f4Body.push(GT_S, IF, VOID);
  lget(f4Body, 29);
  lget(f4Body, 30);
  f4Body.push(F64_ADD);
  lset(f4Body, 29);
  lget(f4Body, 11);
  lget(f4Body, 18);
  f4Body.push(ADD);
  lset(f4Body, 11);
  f4Body.push(BR, 2); // continue pos loop
  f4Body.push(ELSE);
  f64Const(f4Body, 0.0);
  lset(f4Body, 31);
  i32Const(f4Body, 0);
  lset(f4Body, 20);
  f4Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f4Body, 20);
  lget(f4Body, 18);
  f4Body.push(GE_S, BR_IF, 1);
  lget(f4Body, 31);
  lget(f4Body, 7);
  lget(f4Body, 13);
  lget(f4Body, 20);
  f4Body.push(ADD);
  load8u(f4Body);
  i32Const(f4Body, 3);
  f4Body.push(SHL, ADD);
  loadF64(f4Body);
  f4Body.push(F64_ADD);
  lset(f4Body, 31);
  lget(f4Body, 20);
  i32Const(f4Body, 1);
  f4Body.push(ADD);
  lset(f4Body, 20);
  f4Body.push(BR, 0, END, END);
  lget(f4Body, 30);
  lget(f4Body, 31);
  f4Body.push(F64_LT, IF, VOID);
  lget(f4Body, 29);
  lget(f4Body, 30);
  f4Body.push(F64_ADD);
  lset(f4Body, 29);
  lget(f4Body, 11);
  lget(f4Body, 18);
  f4Body.push(ADD);
  lset(f4Body, 11);
  f4Body.push(BR, 3); // continue pos loop
  f4Body.push(END, END, END);

  // Emit literal
  lget(f4Body, 29);
  lget(f4Body, 7);
  lget(f4Body, 15);
  i32Const(f4Body, 3);
  f4Body.push(SHL, ADD);
  loadF64(f4Body);
  f4Body.push(F64_ADD);
  lset(f4Body, 29);
  lget(f4Body, 11);
  i32Const(f4Body, 1);
  f4Body.push(ADD);
  lset(f4Body, 11);
  f4Body.push(BR, 0, END, END);

  // r++
  lget(f4Body, 9);
  i32Const(f4Body, 1);
  f4Body.push(ADD);
  lset(f4Body, 9);
  f4Body.push(BR, 0, END, END);

  lget(f4Body, 29);
  f4Body.push(END);

  // ------------------------------------------------------------------
  // Func 5: lzRowSelect(out0Off, rawOff, rowStride, height, bpp, bandH, switchBits, chainDepth, extLitOff, scratchOff)
  // Writes winning filters to scratchOff + 7168.
  // ------------------------------------------------------------------
  const f5Body: number[] = [];
  // Params: 0:out0Off, 1:rawOff, 2:rowStride, 3:height, 4:bpp, 5:bandH, 6:switchBits(f64), 7:chainDepth, 8:extLitOff, 9:scratchOff
  // Locals: 14 i32 (10..23) + 3 f64 (24..26)
  // 10:imgBytes, 11:y0, 12:y1, 13:nRows, 14:histEnd, 15:bandBytes, 16:f, 17:bestF, 18:prevF,
  // 19:activeLitOff, 20:histTot, 21:i, 22:b, 23:cnt
  // 24:bestCost, 25:cost, 26:logTot
  f5Body.push(2, 14, I32, 3, F64);

  lget(f5Body, 3);
  lget(f5Body, 2);
  f5Body.push(MUL);
  lset(f5Body, 10); // imgBytes

  // Fill head[32768] + prev[32768] with -1 (0xFF bytes)
  lget(f5Body, 9);
  i32Const(f5Body, 65536);
  f5Body.push(ADD);
  i32Const(f5Body, 255);
  i32Const(f5Body, 262144);
  memFill(f5Body);

  // Setup rolling hist or external litBits
  lget(f5Body, 8);
  i32Const(f5Body, 0);
  f5Body.push(GE_S, IF, VOID);
  lget(f5Body, 8);
  lset(f5Body, 19);
  f5Body.push(ELSE);
  lget(f5Body, 9);
  i32Const(f5Body, 1392640);
  f5Body.push(ADD);
  lset(f5Body, 19);
  i32Const(f5Body, 0);
  lset(f5Body, 21);
  f5Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f5Body, 21);
  i32Const(f5Body, 256);
  f5Body.push(GE_S, BR_IF, 1);
  lget(f5Body, 9);
  i32Const(f5Body, 327680);
  f5Body.push(ADD);
  lget(f5Body, 21);
  i32Const(f5Body, 2);
  f5Body.push(SHL, ADD);
  i32Const(f5Body, 1);
  store32(f5Body);
  lget(f5Body, 21);
  i32Const(f5Body, 1);
  f5Body.push(ADD);
  lset(f5Body, 21);
  f5Body.push(BR, 0, END, END);
  i32Const(f5Body, 256);
  lset(f5Body, 20); // histTot = 256
  f5Body.push(END);

  i32Const(f5Body, -1);
  lset(f5Body, 18); // prevF = -1
  i32Const(f5Body, 0);
  lset(f5Body, 11); // y0 = 0

  f5Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f5Body, 11);
  lget(f5Body, 3);
  f5Body.push(GE_S, BR_IF, 1);

  lget(f5Body, 11);
  lget(f5Body, 5);
  f5Body.push(ADD);
  ltee(f5Body, 12);
  lget(f5Body, 3);
  f5Body.push(GT_S, IF, VOID);
  lget(f5Body, 3);
  lset(f5Body, 12);
  f5Body.push(END);
  lget(f5Body, 12);
  lget(f5Body, 11);
  f5Body.push(SUB);
  lset(f5Body, 13); // nRows
  lget(f5Body, 11);
  lget(f5Body, 2);
  f5Body.push(MUL);
  lset(f5Body, 14); // histEnd
  lget(f5Body, 13);
  lget(f5Body, 2);
  f5Body.push(MUL);
  lset(f5Body, 15); // bandBytes

  // Refresh rollingLitBits when extLitOff < 0
  lget(f5Body, 8);
  i32Const(f5Body, 0);
  f5Body.push(LT_S, IF, VOID);
  lget(f5Body, 9);
  i32Const(f5Body, 864256);
  f5Body.push(ADD);
  lget(f5Body, 20);
  i32Const(f5Body, 65536);
  lget(f5Body, 20);
  i32Const(f5Body, 65536);
  f5Body.push(LT_S, SELECT);
  i32Const(f5Body, 3);
  f5Body.push(SHL, ADD);
  loadF64(f5Body);
  lset(f5Body, 26); // logTot
  i32Const(f5Body, 0);
  lset(f5Body, 21);
  f5Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f5Body, 21);
  i32Const(f5Body, 256);
  f5Body.push(GE_S, BR_IF, 1);
  lget(f5Body, 9);
  i32Const(f5Body, 327680);
  f5Body.push(ADD);
  lget(f5Body, 21);
  i32Const(f5Body, 2);
  f5Body.push(SHL, ADD);
  load32(f5Body);
  lset(f5Body, 23);
  lget(f5Body, 19);
  lget(f5Body, 21);
  i32Const(f5Body, 3);
  f5Body.push(SHL, ADD);
  lget(f5Body, 26);
  lget(f5Body, 9);
  i32Const(f5Body, 864256);
  f5Body.push(ADD);
  lget(f5Body, 23);
  i32Const(f5Body, 65536);
  lget(f5Body, 23);
  i32Const(f5Body, 65536);
  f5Body.push(LT_S, SELECT);
  i32Const(f5Body, 3);
  f5Body.push(SHL, ADD);
  loadF64(f5Body);
  f5Body.push(F64_SUB);
  storeF64(f5Body);
  lget(f5Body, 21);
  i32Const(f5Body, 1);
  f5Body.push(ADD);
  lset(f5Body, 21);
  f5Body.push(BR, 0, END, END, END);

  // Evaluate f = 0..4
  f64Const(f5Body, 1e30);
  lset(f5Body, 24);
  i32Const(f5Body, 0);
  lset(f5Body, 17);
  i32Const(f5Body, 0);
  lset(f5Body, 16);
  f5Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f5Body, 16);
  i32Const(f5Body, 5);
  f5Body.push(GE_S, BR_IF, 1);

  lget(f5Body, 1); // rawOff
  lget(f5Body, 14); // histEnd
  lget(f5Body, 0);
  lget(f5Body, 16);
  lget(f5Body, 10);
  f5Body.push(MUL, ADD);
  lget(f5Body, 14);
  f5Body.push(ADD); // candOff
  lget(f5Body, 13); // nRows
  lget(f5Body, 2); // rowStride
  lget(f5Body, 4); // bpp
  lget(f5Body, 7); // chainDepth
  lget(f5Body, 19); // activeLitOff
  lget(f5Body, 9); // scratchOff
  f5Body.push(CALL, 4);
  lset(f5Body, 25);

  lget(f5Body, 18);
  i32Const(f5Body, 0);
  f5Body.push(GE_S);
  lget(f5Body, 16);
  lget(f5Body, 18);
  f5Body.push(NE, AND, IF, VOID);
  lget(f5Body, 25);
  lget(f5Body, 6);
  f5Body.push(F64_ADD);
  lset(f5Body, 25);
  f5Body.push(END);

  lget(f5Body, 25);
  lget(f5Body, 24);
  f5Body.push(F64_LT, IF, VOID);
  lget(f5Body, 25);
  lset(f5Body, 24);
  lget(f5Body, 16);
  lset(f5Body, 17);
  f5Body.push(END);

  lget(f5Body, 16);
  i32Const(f5Body, 1);
  f5Body.push(ADD);
  lset(f5Body, 16);
  f5Body.push(BR, 0, END, END);

  // Write outFilters[y0..y1-1] = bestF
  lget(f5Body, 9);
  i32Const(f5Body, 7168);
  f5Body.push(ADD);
  lget(f5Body, 11);
  f5Body.push(ADD);
  lget(f5Body, 17);
  lget(f5Body, 13);
  memFill(f5Body);

  // Copy winning band into rawOff + histEnd
  lget(f5Body, 1);
  lget(f5Body, 14);
  f5Body.push(ADD);
  lget(f5Body, 0);
  lget(f5Body, 17);
  lget(f5Body, 10);
  f5Body.push(MUL, ADD);
  lget(f5Body, 14);
  f5Body.push(ADD);
  lget(f5Body, 15);
  memCopy(f5Body);

  // Commit hashes for winning band
  lget(f5Body, 1);
  lget(f5Body, 14);
  lget(f5Body, 14);
  lget(f5Body, 15);
  f5Body.push(ADD);
  lget(f5Body, 9);
  f5Body.push(CALL, 3);

  // Update rollingHist when extLitOff < 0
  lget(f5Body, 8);
  i32Const(f5Body, 0);
  f5Body.push(LT_S, IF, VOID);
  i32Const(f5Body, 0);
  lset(f5Body, 21);
  f5Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f5Body, 21);
  lget(f5Body, 15);
  f5Body.push(GE_S, BR_IF, 1);
  lget(f5Body, 1);
  lget(f5Body, 14);
  lget(f5Body, 21);
  f5Body.push(ADD, ADD);
  load8u(f5Body);
  lset(f5Body, 22);
  lget(f5Body, 9);
  i32Const(f5Body, 327680);
  f5Body.push(ADD);
  lget(f5Body, 22);
  i32Const(f5Body, 2);
  f5Body.push(SHL, ADD);
  ltee(f5Body, 23);
  lget(f5Body, 23);
  load32(f5Body);
  i32Const(f5Body, 1);
  f5Body.push(ADD);
  store32(f5Body);
  lget(f5Body, 21);
  i32Const(f5Body, 1);
  f5Body.push(ADD);
  lset(f5Body, 21);
  f5Body.push(BR, 0, END, END);
  lget(f5Body, 20);
  lget(f5Body, 15);
  f5Body.push(ADD);
  ltee(f5Body, 20);
  i32Const(f5Body, 40000);
  f5Body.push(GT_S, IF, VOID);
  i32Const(f5Body, 0);
  lset(f5Body, 20);
  i32Const(f5Body, 0);
  lset(f5Body, 21);
  f5Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f5Body, 21);
  i32Const(f5Body, 256);
  f5Body.push(GE_S, BR_IF, 1);
  lget(f5Body, 9);
  i32Const(f5Body, 327680);
  f5Body.push(ADD);
  lget(f5Body, 21);
  i32Const(f5Body, 2);
  f5Body.push(SHL, ADD);
  ltee(f5Body, 22);
  lget(f5Body, 22);
  load32(f5Body);
  i32Const(f5Body, 1);
  f5Body.push(ADD);
  i32Const(f5Body, 1);
  f5Body.push(SHR_U);
  ltee(f5Body, 23);
  store32(f5Body);
  lget(f5Body, 20);
  lget(f5Body, 23);
  f5Body.push(ADD);
  lset(f5Body, 20);
  lget(f5Body, 21);
  i32Const(f5Body, 1);
  f5Body.push(ADD);
  lset(f5Body, 21);
  f5Body.push(BR, 0, END, END, END, END);

  lget(f5Body, 17);
  lset(f5Body, 18); // prevF = bestF
  lget(f5Body, 12);
  lset(f5Body, 11); // y0 = y1
  f5Body.push(BR, 0, END, END, END);

  // ------------------------------------------------------------------
  // Func 6: lzLocalRefine(out0Off, rawOff, rowStride, height, bpp, step, preRows, postRows, chainDepth, litOff, scratchOff)
  // 2-sided WASM LZ77 + litBits coordinate refinement on filters at scratchOff + 7168.
  // ------------------------------------------------------------------
  const f6Body: number[] = [];
  // Params: 0:out0Off, 1:rawOff, 2:rowStride, 3:height, 4:bpp, 5:step, 6:preRows, 7:postRows, 8:chainDepth, 9:litOff, 10:scratchOff
  // Locals: 13 i32 (11..23) + 2 f64 (24..25)
  // 11:imgBytes, 12:y0, 13:y1, 14:w0, 15:w1, 16:committedRow, 17:r, 18:f, 19:bestF, 20:flOff, 21:same, 22:segOff, 23:segBytes
  // 24:bestBits, 25:curBits
  f6Body.push(2, 13, I32, 2, F64);

  lget(f6Body, 3);
  lget(f6Body, 2);
  f6Body.push(MUL);
  lset(f6Body, 11); // imgBytes

  lget(f6Body, 10);
  i32Const(f6Body, 7168);
  f6Body.push(ADD);
  lset(f6Body, 20); // flOff

  // Assemble initial raw from filters[0..height-1]
  i32Const(f6Body, 0);
  lset(f6Body, 17);
  f6Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f6Body, 17);
  lget(f6Body, 3);
  f6Body.push(GE_S, BR_IF, 1);
  lget(f6Body, 17);
  lget(f6Body, 2);
  f6Body.push(MUL);
  lset(f6Body, 22);
  lget(f6Body, 1);
  lget(f6Body, 22);
  f6Body.push(ADD);
  lget(f6Body, 0);
  lget(f6Body, 20);
  lget(f6Body, 17);
  f6Body.push(ADD);
  load8u(f6Body);
  lget(f6Body, 11);
  f6Body.push(MUL, ADD);
  lget(f6Body, 22);
  f6Body.push(ADD);
  lget(f6Body, 2);
  memCopy(f6Body);
  lget(f6Body, 17);
  i32Const(f6Body, 1);
  f6Body.push(ADD);
  lset(f6Body, 17);
  f6Body.push(BR, 0, END, END);

  // Fill head/prev with -1
  lget(f6Body, 10);
  i32Const(f6Body, 65536);
  f6Body.push(ADD);
  i32Const(f6Body, 255);
  i32Const(f6Body, 262144);
  memFill(f6Body);

  i32Const(f6Body, 0);
  lset(f6Body, 16); // committedRow = 0
  i32Const(f6Body, 0);
  lset(f6Body, 12); // y0 = 0

  f6Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f6Body, 12);
  lget(f6Body, 3);
  f6Body.push(GE_S, BR_IF, 1);

  lget(f6Body, 12);
  lget(f6Body, 5);
  f6Body.push(ADD);
  ltee(f6Body, 13);
  lget(f6Body, 3);
  f6Body.push(GT_S, IF, VOID);
  lget(f6Body, 3);
  lset(f6Body, 13);
  f6Body.push(END);

  lget(f6Body, 12);
  lget(f6Body, 6);
  f6Body.push(SUB);
  ltee(f6Body, 14);
  i32Const(f6Body, 0);
  f6Body.push(LT_S, IF, VOID);
  i32Const(f6Body, 0);
  lset(f6Body, 14);
  f6Body.push(END);

  lget(f6Body, 13);
  lget(f6Body, 7);
  f6Body.push(ADD);
  ltee(f6Body, 15);
  lget(f6Body, 3);
  f6Body.push(GT_S, IF, VOID);
  lget(f6Body, 3);
  lset(f6Body, 15);
  f6Body.push(END);

  // Advance committed hash up to w0
  lget(f6Body, 14);
  lget(f6Body, 16);
  f6Body.push(GT_S, IF, VOID);
  lget(f6Body, 1);
  lget(f6Body, 16);
  lget(f6Body, 2);
  f6Body.push(MUL);
  lget(f6Body, 14);
  lget(f6Body, 2);
  f6Body.push(MUL);
  lget(f6Body, 10);
  f6Body.push(CALL, 3);
  lget(f6Body, 14);
  lset(f6Body, 16);
  f6Body.push(END);

  // Score current window [w0..w1)
  lget(f6Body, 1);
  lget(f6Body, 14);
  lget(f6Body, 2);
  f6Body.push(MUL);
  lget(f6Body, 1);
  lget(f6Body, 14);
  lget(f6Body, 2);
  f6Body.push(MUL, ADD);
  lget(f6Body, 15);
  lget(f6Body, 14);
  f6Body.push(SUB);
  lget(f6Body, 2);
  lget(f6Body, 4);
  lget(f6Body, 8);
  lget(f6Body, 9);
  lget(f6Body, 10);
  f6Body.push(CALL, 4);
  lset(f6Body, 24); // bestBits

  i32Const(f6Body, -1);
  lset(f6Body, 19); // bestF = -1
  lget(f6Body, 12);
  lget(f6Body, 2);
  f6Body.push(MUL);
  lset(f6Body, 22); // segOff
  lget(f6Body, 13);
  lget(f6Body, 12);
  f6Body.push(SUB);
  lget(f6Body, 2);
  f6Body.push(MUL);
  lset(f6Body, 23); // segBytes

  i32Const(f6Body, 0);
  lset(f6Body, 18); // f = 0
  f6Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f6Body, 18);
  i32Const(f6Body, 5);
  f6Body.push(GE_S, BR_IF, 1);

  // Skip if all rows in [y0..y1) already equal f
  i32Const(f6Body, 1);
  lset(f6Body, 21);
  lget(f6Body, 12);
  lset(f6Body, 17);
  f6Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f6Body, 17);
  lget(f6Body, 13);
  f6Body.push(GE_S, BR_IF, 1);
  lget(f6Body, 20);
  lget(f6Body, 17);
  f6Body.push(ADD);
  load8u(f6Body);
  lget(f6Body, 18);
  f6Body.push(NE, IF, VOID);
  i32Const(f6Body, 0);
  lset(f6Body, 21);
  f6Body.push(BR, 2, END);
  lget(f6Body, 17);
  i32Const(f6Body, 1);
  f6Body.push(ADD);
  lset(f6Body, 17);
  f6Body.push(BR, 0, END, END);

  lget(f6Body, 21);
  f6Body.push(EQZ, IF, VOID);
  // Copy all5[f][y0..y1) into raw[y0..y1)
  lget(f6Body, 1);
  lget(f6Body, 22);
  f6Body.push(ADD);
  lget(f6Body, 0);
  lget(f6Body, 18);
  lget(f6Body, 11);
  f6Body.push(MUL, ADD);
  lget(f6Body, 22);
  f6Body.push(ADD);
  lget(f6Body, 23);
  memCopy(f6Body);

  lget(f6Body, 1);
  lget(f6Body, 14);
  lget(f6Body, 2);
  f6Body.push(MUL);
  lget(f6Body, 1);
  lget(f6Body, 14);
  lget(f6Body, 2);
  f6Body.push(MUL, ADD);
  lget(f6Body, 15);
  lget(f6Body, 14);
  f6Body.push(SUB);
  lget(f6Body, 2);
  lget(f6Body, 4);
  lget(f6Body, 8);
  lget(f6Body, 9);
  lget(f6Body, 10);
  f6Body.push(CALL, 4);
  ltee(f6Body, 25);
  lget(f6Body, 24);
  f64Const(f6Body, 2.0);
  f6Body.push(F64_SUB, F64_LT, IF, VOID);
  lget(f6Body, 25);
  lset(f6Body, 24);
  lget(f6Body, 18);
  lset(f6Body, 19);
  f6Body.push(END, END);

  lget(f6Body, 18);
  i32Const(f6Body, 1);
  f6Body.push(ADD);
  lset(f6Body, 18);
  f6Body.push(BR, 0, END, END);

  // Commit bestF or restore original rows in raw
  lget(f6Body, 19);
  i32Const(f6Body, 0);
  f6Body.push(GE_S, IF, VOID);
  lget(f6Body, 20);
  lget(f6Body, 12);
  f6Body.push(ADD);
  lget(f6Body, 19);
  lget(f6Body, 13);
  lget(f6Body, 12);
  f6Body.push(SUB);
  memFill(f6Body);
  lget(f6Body, 1);
  lget(f6Body, 22);
  f6Body.push(ADD);
  lget(f6Body, 0);
  lget(f6Body, 19);
  lget(f6Body, 11);
  f6Body.push(MUL, ADD);
  lget(f6Body, 22);
  f6Body.push(ADD);
  lget(f6Body, 23);
  memCopy(f6Body);
  f6Body.push(ELSE);
  lget(f6Body, 12);
  lset(f6Body, 17);
  f6Body.push(BLOCK, VOID, LOOP, VOID);
  lget(f6Body, 17);
  lget(f6Body, 13);
  f6Body.push(GE_S, BR_IF, 1);
  lget(f6Body, 1);
  lget(f6Body, 17);
  lget(f6Body, 2);
  f6Body.push(MUL, ADD);
  lget(f6Body, 0);
  lget(f6Body, 20);
  lget(f6Body, 17);
  f6Body.push(ADD);
  load8u(f6Body);
  lget(f6Body, 11);
  f6Body.push(MUL, ADD);
  lget(f6Body, 17);
  lget(f6Body, 2);
  f6Body.push(MUL, ADD);
  lget(f6Body, 2);
  memCopy(f6Body);
  lget(f6Body, 17);
  i32Const(f6Body, 1);
  f6Body.push(ADD);
  lset(f6Body, 17);
  f6Body.push(BR, 0, END, END, END);

  lget(f6Body, 13);
  lset(f6Body, 12);
  f6Body.push(BR, 0, END, END, END);

  // Assemble WASM binary sections
  const typePayload: number[] = [
    7,
    0x60, 6, I32, I32, I32, I32, I32, I32, 0,
    0x60, 5, I32, I32, I32, I32, I32, 0,
    0x60, 8, I32, I32, I32, I32, I32, I32, I32, F64, 0,
    0x60, 4, I32, I32, I32, I32, 0,
    0x60, 9, I32, I32, I32, I32, I32, I32, I32, I32, I32, 1, F64,
    0x60, 10, I32, I32, I32, I32, I32, I32, F64, I32, I32, I32, 0,
    0x60, 11, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, I32, 0,
  ];
  const funcPayload = [7, 0, 1, 2, 3, 4, 5, 6];
  const memPayload: number[] = [1, 0x00];
  pushUleb(memPayload, 448); // 448 pages = 28.7 MB initial (fits 1280x720x4 * 7 + scratch)

  const exportPayload: number[] = [6];
  exportPayload.push(...encodeStr('memory'), 0x02, 0);
  exportPayload.push(...encodeStr('filterAll5'), 0x00, 0);
  exportPayload.push(...encodeStr('scanBasic'), 0x00, 1);
  exportPayload.push(...encodeStr('scanViterbiStats'), 0x00, 2);
  exportPayload.push(...encodeStr('lzRowSelect'), 0x00, 5);
  exportPayload.push(...encodeStr('lzLocalRefine'), 0x00, 6);

  const codePayload: number[] = [7];
  for (const body of [f0Body, f1Body, f2Body, f3Body, f4Body, f5Body, f6Body]) {
    pushUleb(codePayload, body.length);
    for (let i = 0; i < body.length; i++) codePayload.push(body[i]);
  }

  const modBytes: number[] = [
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...encodeSection(1, typePayload),
    ...encodeSection(3, funcPayload),
    ...encodeSection(5, memPayload),
    ...encodeSection(7, exportPayload),
    ...encodeSection(10, codePayload),
  ];

  const inst = new WebAssembly.Instance(new WebAssembly.Module(new Uint8Array(modBytes)));
  return inst.exports as unknown as FilterWasmExports;
}

// Precomputed lookup tables (also loaded once into WASM scratch memory).
const MATCH_LEN_BITS = new Float64Array(259);
const LOG2_LUT = new Float64Array(65537);
const XLOGX_LUT = new Float64Array(65537);
(() => {
  for (let len = 3; len <= 258; len++) {
    let extra = 0;
    if (len >= 11 && len <= 18) extra = 1;
    else if (len >= 19 && len <= 34) extra = 2;
    else if (len >= 35 && len <= 66) extra = 3;
    else if (len >= 67 && len <= 130) extra = 4;
    else if (len >= 131 && len <= 257) extra = 5;
    MATCH_LEN_BITS[len] = 7.0 + extra;
  }
  for (let i = 1; i <= 65536; i++) {
    const l = Math.log2(i);
    LOG2_LUT[i] = l;
    XLOGX_LUT[i] = i * l;
  }
})();

// Scratch base offset inside WASM linear memory (fixed low region of 1.4 MB so tables stay loaded once!).
const WASM_SCRATCH_OFF = 0;
// Clean non-overlapping layout inside WASM_SCRATCH_OFF = 0..1,388,552:
// 0..1024         : isDup[height]
// 1024..2048      : minSumF[height]
// 2048..3072      : bigramF[height]
// 3072..4096      : bigramLzF[height]
// 4096..5120      : cumEntF[height]
// 5120..7168      : extLitBits f64[256]
// 8192..40960     : emit f64[height*5]
// 40960..73728    : vertSave f64[height*5]
// 65536..327680   : seen i32[65536] (scanBasic only; disjoint from scanViterbiStats)
// 320000..327680  : matchedMask u8[stride] (scanViterbiStats only)
// 327680..328704  : cumHist i32[256]
// 328704..329728  : rowHist / rowCounts i32[256]
// 329728..330752  : touched i32[256]
// 331776..333848  : MATCH_LEN_BITS f64[259]
// 335872..860168  : XLOGX_LUT f64[65537]
// 864256..1388552 : LOG2_LUT f64[65537]
const WASM_DATA_OFF = 1409024; // 1.34 MB, 8-byte aligned, completely clear of all tables!

function getFilterWasm(requiredBytes: number): FilterWasmExports {
  if (cachedWasm === null) {
    cachedWasm = buildFilterWasm();
    wasmTablesInit = false;
  }
  const curBytes = cachedWasm.memory.buffer.byteLength;
  if (requiredBytes > curBytes) {
    const needPages = Math.ceil((requiredBytes - curBytes) / 65536);
    cachedWasm.memory.grow(needPages);
  }
  if (!wasmTablesInit) {
    const buf = cachedWasm.memory.buffer;
    new Float64Array(buf, WASM_SCRATCH_OFF + 331776, 259).set(MATCH_LEN_BITS);
    new Float64Array(buf, WASM_SCRATCH_OFF + 335872, 65537).set(XLOGX_LUT);
    new Float64Array(buf, WASM_SCRATCH_OFF + 864256, 65537).set(LOG2_LUT);
    wasmTablesInit = true;
  }
  return cachedWasm;
}

function distExtraBits(dist: number): number {
  if (dist <= 4) return 0;
  if (dist <= 8) return 1;
  if (dist <= 16) return 2;
  if (dist <= 32) return 3;
  if (dist <= 64) return 4;
  if (dist <= 128) return 5;
  if (dist <= 256) return 6;
  if (dist <= 512) return 7;
  if (dist <= 1024) return 8;
  if (dist <= 2048) return 9;
  if (dist <= 4096) return 10;
  if (dist <= 8192) return 11;
  if (dist <= 16384) return 12;
  return 13;
}

// ============================================================================
// Exact JS Row Filter (exported `applyRowFilters`)
// ============================================================================

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function filterRowInto(
  type: number,
  pixels: Uint8Array,
  curOff: number,
  prevOff: number,
  stride: number,
  bpp: number,
  out: Uint8Array,
  outOff: number
): void {
  if (type === 0) {
    out.set(pixels.subarray(curOff, curOff + stride), outOff);
    return;
  }
  if (type === 1) {
    for (let i = 0; i < bpp; i++) out[outOff + i] = pixels[curOff + i];
    for (let i = bpp; i < stride; i++) out[outOff + i] = pixels[curOff + i] - pixels[curOff + i - bpp];
    return;
  }
  if (type === 2) {
    if (prevOff < 0) out.set(pixels.subarray(curOff, curOff + stride), outOff);
    else for (let i = 0; i < stride; i++) out[outOff + i] = pixels[curOff + i] - pixels[prevOff + i];
    return;
  }
  if (type === 3) {
    if (prevOff < 0) {
      for (let i = 0; i < bpp; i++) out[outOff + i] = pixels[curOff + i];
      for (let i = bpp; i < stride; i++) out[outOff + i] = pixels[curOff + i] - (pixels[curOff + i - bpp] >> 1);
    } else {
      for (let i = 0; i < bpp; i++) out[outOff + i] = pixels[curOff + i] - (pixels[prevOff + i] >> 1);
      for (let i = bpp; i < stride; i++) {
        out[outOff + i] = pixels[curOff + i] - ((pixels[curOff + i - bpp] + pixels[prevOff + i]) >> 1);
      }
    }
    return;
  }
  if (prevOff < 0) {
    for (let i = 0; i < bpp; i++) out[outOff + i] = pixels[curOff + i];
    for (let i = bpp; i < stride; i++) out[outOff + i] = pixels[curOff + i] - pixels[curOff + i - bpp];
  } else {
    for (let i = 0; i < bpp; i++) out[outOff + i] = pixels[curOff + i] - pixels[prevOff + i];
    for (let i = bpp; i < stride; i++) {
      const a = pixels[curOff + i - bpp];
      const b = pixels[prevOff + i];
      const c = pixels[prevOff + i - bpp];
      out[outOff + i] = pixels[curOff + i] - paeth(a, b, c);
    }
  }
}

export function applyRowFilters(
  pixels: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  filters: Uint8Array,
  out?: Uint8Array
): Uint8Array {
  const stride = width * bpp;
  const rowStride = stride + 1;
  const total = height * rowStride;
  const dst = out && out.length === total ? out : new Uint8Array(total);
  for (let y = 0; y < height; y++) {
    const f = filters[y];
    const rowOff = y * rowStride;
    dst[rowOff] = f;
    filterRowInto(f, pixels, y * stride, y > 0 ? (y - 1) * stride : -1, stride, bpp, dst, rowOff + 1);
  }
  return dst;
}

// ============================================================================
// WASM-Backed All-5 Precomputation & Fast Row/Band Selection
// ============================================================================

interface All5Context {
  wasm: FilterWasmExports;
  out0Off: number;
  rawOff: number;
  all5: Uint8Array[]; // 5 independent copied buffers (safe if wasm memory is reused later!)
  isDup: Uint8Array;
  minSumF: Uint8Array;
  bigramF: Uint8Array;
  bigramLzF: Uint8Array;
  cumEntF: Uint8Array;
}

/** Run WASM filterAll5 + scanBasic in ~10-20 ms (even under Docker Rosetta!). */
function prepareAll5Wasm(
  pixels: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  runBasic: boolean
): All5Context {
  const stride = width * bpp;
  const rowStride = stride + 1;
  const imgBytes = height * rowStride;
  const pixBytes = height * stride;
  const pixOff = WASM_DATA_OFF;
  const out0Off = (pixOff + pixBytes + 15) & ~15;
  const rawOff = (out0Off + imgBytes * 5 + 15) & ~15;
  const totalReq = rawOff + imgBytes + 64;

  // Guard: height <= 1024 and stride <= 7600 for fixed scratch slots (1280*4 = 5120, height=720).
  const useWasm = height <= 1024 && stride <= 7600;
  if (!useWasm) {
    const all5: Uint8Array[] = new Array(5);
    const fVec = new Uint8Array(height);
    for (let f = 0; f < 5; f++) {
      fVec.fill(f);
      all5[f] = applyRowFilters(pixels, width, height, bpp, fVec);
    }
    const isDup = new Uint8Array(height);
    for (let y = 1; y < height; y++) {
      let eq = true;
      const o = y * rowStride + 1;
      for (let i = 0; i < stride; i++) if (all5[2][o + i] !== 0) { eq = false; break; }
      if (eq) isDup[y] = 1;
    }
    const minSumF = new Uint8Array(height);
    for (let y = 0; y < height; y++) {
      let bf = 0, bs = Infinity;
      const s = y * rowStride + 1;
      for (let f = 0; f < 5; f++) {
        let sum = 0;
        const b = all5[f];
        for (let i = 0; i < stride; i++) { const v = b[s + i]; sum += v < 128 ? v : 256 - v; }
        if (sum < bs) { bs = sum; bf = f; }
      }
      minSumF[y] = bf;
    }
    return {
      wasm: getFilterWasm(WASM_DATA_OFF + 65536),
      out0Off: -1,
      rawOff: -1,
      all5,
      isDup,
      minSumF,
      bigramF: minSumF.slice(),
      bigramLzF: minSumF.slice(),
      cumEntF: minSumF.slice(),
    };
  }

  const wasm = getFilterWasm(totalReq);
  const memU8 = new Uint8Array(wasm.memory.buffer);
  memU8.set(pixels, pixOff);

  wasm.filterAll5(pixOff, out0Off, rowStride, stride, height, bpp);

  let isDup: Uint8Array;
  let minSumF: Uint8Array;
  let bigramF: Uint8Array;
  let bigramLzF: Uint8Array;
  let cumEntF: Uint8Array;

  if (runBasic) {
    wasm.scanBasic(out0Off, rowStride, stride, height, WASM_SCRATCH_OFF);
    isDup = memU8.slice(WASM_SCRATCH_OFF, WASM_SCRATCH_OFF + height);
    minSumF = memU8.slice(WASM_SCRATCH_OFF + 1024, WASM_SCRATCH_OFF + 1024 + height);
    bigramF = memU8.slice(WASM_SCRATCH_OFF + 2048, WASM_SCRATCH_OFF + 2048 + height);
    bigramLzF = memU8.slice(WASM_SCRATCH_OFF + 3072, WASM_SCRATCH_OFF + 3072 + height);
    cumEntF = memU8.slice(WASM_SCRATCH_OFF + 4096, WASM_SCRATCH_OFF + 4096 + height);
  } else {
    isDup = new Uint8Array(height);
    minSumF = new Uint8Array(height);
    bigramF = new Uint8Array(height);
    bigramLzF = new Uint8Array(height);
    cumEntF = new Uint8Array(height);
  }

  const all5: Uint8Array[] = new Array(5);
  for (let f = 0; f < 5; f++) {
    all5[f] = memU8.slice(out0Off + f * imgBytes, out0Off + (f + 1) * imgBytes);
  }

  return { wasm, out0Off, rawOff, all5, isDup, minSumF, bigramF, bigramLzF, cumEntF };
}

/** Run WASM 32 KiB sliding-window LZ77 + rolling/external bit-cost incremental row/band filter selector. */
function selectWasmLz(
  ctx: All5Context,
  height: number,
  rowStride: number,
  bpp: number,
  bandH: number,
  switchBits: number,
  chainDepth: number,
  extLitBits: Float64Array | null
): Uint8Array {
  if (ctx.out0Off < 0) return ctx.minSumF.slice();
  let extOff = -1;
  if (extLitBits !== null) {
    extOff = WASM_SCRATCH_OFF + 5120;
    new Float64Array(ctx.wasm.memory.buffer, extOff, 256).set(extLitBits);
  }
  ctx.wasm.lzRowSelect(
    ctx.out0Off,
    ctx.rawOff,
    rowStride,
    height,
    bpp,
    bandH,
    switchBits,
    chainDepth,
    extOff,
    WASM_SCRATCH_OFF
  );
  return new Uint8Array(ctx.wasm.memory.buffer).slice(
    WASM_SCRATCH_OFF + 7168,
    WASM_SCRATCH_OFF + 7168 + height
  );
}

/** Run 2-sided WASM 32 KiB LZ77 + exact litBits coordinate refinement on `baseFilters`. */
function runWasmLocalRefine(
  ctx: All5Context,
  height: number,
  rowStride: number,
  bpp: number,
  baseFilters: Uint8Array,
  step: number,
  preRows: number,
  postRows: number,
  chainDepth: number,
  litBits: Float64Array
): Uint8Array {
  if (ctx.out0Off < 0) return baseFilters.slice();
  const memU8 = new Uint8Array(ctx.wasm.memory.buffer);
  memU8.set(baseFilters, WASM_SCRATCH_OFF + 7168);
  const litOff = WASM_SCRATCH_OFF + 5120;
  new Float64Array(ctx.wasm.memory.buffer, litOff, 256).set(litBits);
  ctx.wasm.lzLocalRefine(
    ctx.out0Off,
    ctx.rawOff,
    rowStride,
    height,
    bpp,
    step,
    preRows,
    postRows,
    chainDepth,
    litOff,
    WASM_SCRATCH_OFF
  );
  return memU8.slice(WASM_SCRATCH_OFF + 7168, WASM_SCRATCH_OFF + 7168 + height);
}

/** Assemble filtered data from precomputed `all5` in ~0.5 ms via row subarrays. */
function assembleFromAll5(
  all5: Uint8Array[],
  height: number,
  rowStride: number,
  filters: Uint8Array
): Uint8Array {
  const out = new Uint8Array(height * rowStride);
  for (let y = 0; y < height; y++) {
    const off = y * rowStride;
    out.set(all5[filters[y]].subarray(off, off + rowStride), off);
  }
  return out;
}

/** Switch exact-duplicate scanlines (runs >= minRun) to Filter 2 (Up) on top of `baseFilters`. */
function selectDupUpFromMask(
  isDup: Uint8Array,
  height: number,
  baseFilters: Uint8Array,
  minRun: number
): Uint8Array {
  const out = baseFilters.slice();
  let y = 1;
  while (y < height) {
    if (isDup[y]) {
      let yEnd = y + 1;
      while (yEnd < height && isDup[yEnd]) yEnd++;
      if (yEnd - y >= minRun) {
        for (let r = y; r < yEnd; r++) out[r] = 2;
      }
      y = yEnd;
    } else {
      y++;
    }
  }
  return out;
}

/**
 * 2-Sided Duplicate-Run Cluster Selector (`dup-cl`):
 * For each maximal contiguous run of exact-duplicate scanlines (`isDup[y] === 1`),
 * compares Filter 0 (None) vs Filter 2 (Up) in a compact 2-sided window `[y0 .. y1 + postRows)`
 * with exact 32 KiB preceding dictionary (`zlib -6`). Preserves Filter 0 on checkerboard/text
 * runs where switching to Up would break downstream vertical LZ77 matches while switching solid
 * UI/window duplicate runs to Up zeros (~15 ms on 1280x720 ct3!).
 */
function selectDupClusters(
  all5: Uint8Array[],
  isDup: Uint8Array,
  height: number,
  rowStride: number,
  postRows: number = 8
): Uint8Array {
  const filters = new Uint8Array(height);
  let hasDup = false;
  for (let y = 1; y < height; y++) {
    if (isDup[y]) {
      hasDup = true;
      break;
    }
  }
  if (!hasDup) return filters;

  const raw = all5[0].slice();
  const baseOpts = { level: 6, memLevel: 9, strategy: zc.Z_DEFAULT_STRATEGY };

  let y = 1;
  while (y < height) {
    if (!isDup[y]) {
      y++;
      continue;
    }
    let yEnd = y + 1;
    while (yEnd < height && isDup[yEnd]) yEnd++;

    const w1 = Math.min(height, yEnd + postRows);
    const wBytes = (w1 - y) * rowStride;
    const at = y * rowStride;
    const end = yEnd * rowStride;
    const before = raw.subarray(Math.max(0, at - 32768), at);
    const opts =
      before.length > 0
        ? { level: 6, memLevel: 9, strategy: zc.Z_DEFAULT_STRATEGY, dictionary: before }
        : baseOpts;

    const winBuf = new Uint8Array(wBytes);
    if (w1 > yEnd) {
      winBuf.set(raw.subarray(end, w1 * rowStride), end - at);
    }

    winBuf.set(all5[0].subarray(at, end), 0);
    const len0 = deflateRawSync(winBuf, opts).length;

    winBuf.set(all5[2].subarray(at, end), 0);
    const len2 = deflateRawSync(winBuf, opts).length;

    if (len2 < len0) {
      for (let r = y; r < yEnd; r++) filters[r] = 2;
      raw.set(all5[2].subarray(at, end), at);
    }
    y = yEnd;
  }
  return filters;
}

/** Multi-Band Viterbi DP powered by WASM `scanViterbiStats` (~10 ms total!). */
function selectViterbiWasm(
  ctx: All5Context,
  height: number,
  rowStride: number,
  bpp: number,
  lambdas: number[],
  extLitBits: Float64Array | null
): Uint8Array[] {
  if (ctx.out0Off < 0) {
    // Fallback for huge non-standard dimensions
    return lambdas.map(() => ctx.minSumF.slice());
  }
  const stride = rowStride - 1;
  const vertDistCost = 4.5 + distExtraBits(rowStride);
  let extOff = -1;
  if (extLitBits !== null) {
    extOff = WASM_SCRATCH_OFF + 5120;
    new Float64Array(ctx.wasm.memory.buffer, extOff, 256).set(extLitBits);
  }
  ctx.wasm.scanViterbiStats(
    ctx.out0Off,
    rowStride,
    stride,
    height,
    bpp,
    WASM_SCRATCH_OFF,
    extOff,
    vertDistCost
  );

  const emit = new Float64Array(ctx.wasm.memory.buffer, WASM_SCRATCH_OFF + 8192, height * 5);
  const vertSave = new Float64Array(ctx.wasm.memory.buffer, WASM_SCRATCH_OFF + 40960, height * 5);

  const results: Uint8Array[] = [];
  const dpPrev = new Float64Array(5);
  const dpCur = new Float64Array(5);
  const back = new Uint8Array(height * 5);

  for (let li = 0; li < lambdas.length; li++) {
    const lambda = lambdas[li];
    for (let f = 0; f < 5; f++) {
      dpPrev[f] = emit[f];
      back[f] = f;
    }
    for (let y = 1; y < height; y++) {
      const base = y * 5;
      for (let f = 0; f < 5; f++) {
        let bestCost = Infinity;
        let bestPrev = 0;
        const eCost = emit[base + f];
        const vSave = vertSave[base + f];
        for (let pf = 0; pf < 5; pf++) {
          let c = dpPrev[pf] + eCost;
          if (pf === f) c -= vSave;
          else c += lambda;
          if (c < bestCost) {
            bestCost = c;
            bestPrev = pf;
          }
        }
        dpCur[f] = bestCost;
        back[base + f] = bestPrev;
      }
      for (let f = 0; f < 5; f++) dpPrev[f] = dpCur[f];
    }

    let bestEnd = 0;
    let bestEndCost = dpPrev[0];
    for (let f = 1; f < 5; f++) {
      if (dpPrev[f] < bestEndCost) {
        bestEndCost = dpPrev[f];
        bestEnd = f;
      }
    }
    const filters = new Uint8Array(height);
    let curF = bestEnd;
    for (let y = height - 1; y >= 0; y--) {
      filters[y] = curF;
      curF = back[y * 5 + curF];
    }
    results.push(filters);
  }
  return results;
}

/** Extract contiguous constant-filter segments `[y0, y1)` from a filter vector. */
function segmentsFromFilters(filters: Uint8Array): Array<[number, number]> {
  const segs: Array<[number, number]> = [];
  let y = 0;
  while (y < filters.length) {
    const f = filters[y];
    let yEnd = y + 1;
    while (yEnd < filters.length && filters[yEnd] === f) yEnd++;
    segs.push([y, yEnd]);
    y = yEnd;
  }
  return segs;
}

/** Segment-level exact zlib brute selector over arbitrary row bands `[y0, y1)`. */
function selectSegmentZlibBrute(
  all5: Uint8Array[],
  height: number,
  rowStride: number,
  segments: Array<[number, number]>,
  level: number,
  strategy: number,
  stickyBytes: number
): Uint8Array {
  const raw = new Uint8Array(height * rowStride);
  const filters = new Uint8Array(height);
  const baseOpts = { level, memLevel: 9, strategy };
  let prevF = -1;

  for (let si = 0; si < segments.length; si++) {
    const y0 = segments[si][0];
    const y1 = segments[si][1];
    const at = y0 * rowStride;
    const end = y1 * rowStride;
    const before = raw.subarray(Math.max(0, at - 32768), at);
    let bestF = 0;
    let bestCost = Infinity;
    for (let f = 0; f < 5; f++) {
      const slice = all5[f].subarray(at, end);
      const len = deflateRawSync(
        slice,
        before.length === 0 ? baseOpts : { level, memLevel: 9, strategy, dictionary: before }
      ).length;
      const cost = len + (prevF >= 0 && f !== prevF ? stickyBytes : 0);
      if (cost < bestCost) {
        bestCost = cost;
        bestF = f;
      }
    }
    raw.set(all5[bestF].subarray(at, end), at);
    for (let y = y0; y < y1; y++) filters[y] = bestF;
    prevF = bestF;
  }
  return filters;
}

/** Exact pixel-row boundary refinement for piecewise-constant band filter vectors. */
function refineBandBoundaries(
  all5: Uint8Array[],
  height: number,
  rowStride: number,
  filtersIn: Uint8Array,
  level: number,
  strategy: number,
  maxShift: number,
  passes: number,
  stickyBytes: number
): Uint8Array {
  const filters = filtersIn.slice();
  const raw = assembleFromAll5(all5, height, rowStride, filters);
  const baseOpts = { level, memLevel: 9, strategy };

  for (let pass = 0; pass < passes; pass++) {
    const runs: Array<{ y0: number; y1: number; f: number }> = [];
    let y = 0;
    while (y < height) {
      const f = filters[y];
      let yEnd = y + 1;
      while (yEnd < height && filters[yEnd] === f) yEnd++;
      runs.push({ y0: y, y1: yEnd, f });
      y = yEnd;
    }
    if (runs.length <= 1 || runs.length > 48) break;

    let anyChanged = false;
    const evalCut = (winY0: number, winY1: number, cutY: number, fL: number, fR: number): number => {
      const buf = new Uint8Array((winY1 - winY0) * rowStride);
      for (let r = winY0; r < winY1; r++) {
        const f = r < cutY ? fL : fR;
        buf.set(all5[f].subarray(r * rowStride, (r + 1) * rowStride), (r - winY0) * rowStride);
      }
      const at = winY0 * rowStride;
      const before = raw.subarray(Math.max(0, at - 32768), at);
      return deflateRawSync(
        buf,
        before.length === 0 ? baseOpts : { level, memLevel: 9, strategy, dictionary: before }
      ).length;
    };

    for (let ri = 0; ri < runs.length - 1; ri++) {
      const L = runs[ri];
      const R = runs[ri + 1];
      const origCut = L.y1;
      const lo = Math.max(L.y0 + 1, origCut - maxShift);
      const hi = Math.min(R.y1 - 1, origCut + maxShift);
      if (lo >= hi) continue;

      const winY0 = Math.max(L.y0, lo - 8);
      const winY1 = Math.min(R.y1, hi + 8);
      let bestCut = origCut;
      let bestLen = evalCut(winY0, winY1, origCut, L.f, R.f);

      for (let c = lo; c <= hi; c += 4) {
        if (c === origCut) continue;
        const len = evalCut(winY0, winY1, c, L.f, R.f);
        if (len < bestLen) {
          bestLen = len;
          bestCut = c;
        }
      }
      const fLo = Math.max(lo, bestCut - 3);
      const fHi = Math.min(hi, bestCut + 3);
      for (let c = fLo; c <= fHi; c++) {
        if (c === bestCut) continue;
        const len = evalCut(winY0, winY1, c, L.f, R.f);
        if (len < bestLen) {
          bestLen = len;
          bestCut = c;
        }
      }

      if (bestCut !== origCut) {
        anyChanged = true;
        L.y1 = bestCut;
        R.y0 = bestCut;
        const rMin = Math.min(origCut, bestCut);
        const rMax = Math.max(origCut, bestCut);
        for (let r = rMin; r < rMax; r++) {
          const f = r < bestCut ? L.f : R.f;
          filters[r] = f;
          raw.set(all5[f].subarray(r * rowStride, (r + 1) * rowStride), r * rowStride);
        }
      }
    }

    if (pass + 1 < passes) {
      let prevRunF = -1;
      for (let ri = 0; ri < runs.length; ri++) {
        const run = runs[ri];
        if (run.y1 <= run.y0) continue;
        const at = run.y0 * rowStride;
        const end = run.y1 * rowStride;
        const before = raw.subarray(Math.max(0, at - 32768), at);
        let bestF = run.f;
        let bestCost = Infinity;
        for (let f = 0; f < 5; f++) {
          const len = deflateRawSync(
            all5[f].subarray(at, end),
            before.length === 0 ? baseOpts : { level, memLevel: 9, strategy, dictionary: before }
          ).length;
          const cost = len + (prevRunF >= 0 && f !== prevRunF ? stickyBytes : 0);
          if (cost < bestCost) {
            bestCost = cost;
            bestF = f;
          }
        }
        if (bestF !== run.f) {
          anyChanged = true;
          run.f = bestF;
          raw.set(all5[bestF].subarray(at, end), at);
          for (let r = run.y0; r < run.y1; r++) filters[r] = bestF;
        }
        prevRunF = run.f;
      }
    }

    if (!anyChanged) break;
  }

  return filters;
}

/**
 * Fast Coarse-to-Fine 2-Sided Local Band & Boundary Polisher:
 * 1. Slides every run boundary with geometric steps `[16, 8, 4, 2, 1]` inside a tight local
 *    window with exact 32 KiB preceding dictionary (slides arbitrarily far in ~8 calls vs 22!).
 * 2. Re-scores every resulting run's filter (0..4) in a 2-sided local window (`[y0 .. y1 + 10)`)
 *    with `stickyBytes` transition penalty — avoiding full-image single-block bias!
 */
function fastPolishBandsLocal(
  all5: Uint8Array[],
  height: number,
  rowStride: number,
  filtersIn: Uint8Array,
  level: number,
  strategy: number,
  stickyBytes: number,
  maxPasses: number = 2,
  retestRuns: boolean = true,
  runRetestLevel: number = level
): Uint8Array {
  const filters = filtersIn.slice();
  const raw = assembleFromAll5(all5, height, rowStride, filters);
  const baseOpts = { level, memLevel: 9, strategy };
  const baseRunOpts = { level: runRetestLevel, memLevel: 9, strategy };
  const steps = [16, 8, 4, 2, 1];

  const extractRuns = (): Array<{ y0: number; y1: number; f: number }> => {
    const runs: Array<{ y0: number; y1: number; f: number }> = [];
    let y = 0;
    while (y < height) {
      const f = filters[y];
      let yEnd = y + 1;
      while (yEnd < height && filters[yEnd] === f) yEnd++;
      runs.push({ y0: y, y1: yEnd, f });
      y = yEnd;
    }
    return runs;
  };

  for (let pass = 0; pass < maxPasses; pass++) {
    let runs = extractRuns();
    if (runs.length <= 1 || runs.length > 48) break;
    let anyChanged = false;
    const passSteps = pass === 0 ? steps : [8, 4, 2, 1];

    for (let ri = 0; ri < runs.length - 1; ri++) {
      const L = runs[ri];
      const R = runs[ri + 1];
      if (L.f === R.f) continue;

      const evalCut = (w0: number, w1: number, cutY: number): number => {
        const buf = new Uint8Array((w1 - w0) * rowStride);
        for (let r = w0; r < w1; r++) {
          const f = r < cutY ? L.f : R.f;
          buf.set(all5[f].subarray(r * rowStride, (r + 1) * rowStride), (r - w0) * rowStride);
        }
        const at = w0 * rowStride;
        const before = raw.subarray(Math.max(0, at - 32768), at);
        return deflateRawSync(
          buf,
          before.length === 0 ? baseOpts : { level, memLevel: 9, strategy, dictionary: before }
        ).length;
      };

      for (let si = 0; si < passSteps.length; si++) {
        const step = passSteps[si];
        const margin = Math.max(12, step + 8);
        let moved = true;
        let iters = 0;
        while (moved && iters < 4) {
          moved = false;
          iters++;
          const cut = L.y1;
          const w0 = Math.max(L.y0, cut - margin);
          const w1 = Math.min(R.y1, cut + margin);
          let bestLen = evalCut(w0, w1, cut);
          let bestC = cut;

          for (let di = 0; di < 2; di++) {
            const c = cut + (di === 0 ? -step : step);
            if (c <= L.y0 || c >= R.y1) continue;
            const cw0 = Math.max(L.y0, Math.min(cut, c) - 8);
            const cw1 = Math.min(R.y1, Math.max(cut, c) + 8);
            const sameWin = cw0 === w0 && cw1 === w1;
            const baseL = sameWin ? bestLen : evalCut(cw0, cw1, cut);
            const candL = evalCut(cw0, cw1, c);
            if (candL < baseL) {
              bestLen = candL;
              bestC = c;
            }
          }

          if (bestC !== cut) {
            anyChanged = true;
            moved = true;
            L.y1 = bestC;
            R.y0 = bestC;
            const rMin = Math.min(cut, bestC);
            const rMax = Math.max(cut, bestC);
            for (let r = rMin; r < rMax; r++) {
              const f = r < bestC ? L.f : R.f;
              filters[r] = f;
              raw.set(all5[f].subarray(r * rowStride, (r + 1) * rowStride), r * rowStride);
            }
          }
        }
      }
    }

    // Re-score medium/small runs (<= 160 rows) only on pass 0 when retestRuns is enabled.
    let flippedRun = false;
    if (retestRuns && pass === 0) {
      runs = extractRuns();
      let prevF = -1;
      for (let ri = 0; ri < runs.length; ri++) {
        const run = runs[ri];
        const runLen = run.y1 - run.y0;
        if (runLen <= 0) continue;
        if (runLen > 160) {
          prevF = run.f;
          continue;
        }
        const at = run.y0 * rowStride;
        const end = run.y1 * rowStride;
        const postEnd = Math.min(height, run.y1 + 10) * rowStride;
        const before = raw.subarray(Math.max(0, at - 32768), at);
        const opts =
          before.length === 0
            ? baseRunOpts
            : { level: runRetestLevel, memLevel: 9, strategy, dictionary: before };
        const buf = new Uint8Array(postEnd - at);
        if (postEnd > end) buf.set(raw.subarray(end, postEnd), end - at);

        let bestF = run.f;
        let bestCost = Infinity;
        for (let f = 0; f < 5; f++) {
          buf.set(all5[f].subarray(at, end), 0);
          const len = deflateRawSync(buf, opts).length;
          const cost = len + (prevF >= 0 && f !== prevF ? stickyBytes : 0);
          if (cost < bestCost) {
            bestCost = cost;
            bestF = f;
          }
        }
        if (bestF !== run.f) {
          anyChanged = true;
          flippedRun = true;
          run.f = bestF;
          for (let r = run.y0; r < run.y1; r++) filters[r] = bestF;
          raw.set(all5[bestF].subarray(at, end), at);
        }
        prevF = run.f;
      }
    }

    if (!anyChanged || !flippedRun) break;
  }

  return filters;
}

/**
 * 2-Sided Local-Window Coordinate Refinement:
 * Evaluates switching each `step`-row block (1, 4, or 8 rows) inside `[y0 - pre .. y1 + post]`
 * with exact 32 KiB preceding dictionary so BOTH backward and forward LZ77 matches are respected!
 */
function localWindowRefine(
  all5: Uint8Array[],
  height: number,
  rowStride: number,
  baseFilters: Uint8Array,
  step: number,
  preRows: number,
  postRows: number,
  level: number,
  strategy: number
): Uint8Array {
  const filters = baseFilters.slice();
  const raw = assembleFromAll5(all5, height, rowStride, filters);
  const baseOpts = { level, memLevel: 8, strategy };
  const winBuf = new Uint8Array((preRows + step + postRows) * rowStride);

  for (let y0 = 0; y0 < height; y0 += step) {
    const y1 = Math.min(height, y0 + step);
    const w0 = Math.max(0, y0 - preRows);
    const w1 = Math.min(height, y1 + postRows);
    const wLen = (w1 - w0) * rowStride;
    const before = raw.subarray(Math.max(0, w0 * rowStride - 32768), w0 * rowStride);
    const opts =
      before.length > 0 ? { level, memLevel: 8, strategy, dictionary: before } : baseOpts;

    winBuf.set(raw.subarray(w0 * rowStride, w1 * rowStride), 0);
    let bestLen = deflateRawSync(winBuf.subarray(0, wLen), opts).length;
    let bestF = -1;
    const curOff = (y0 - w0) * rowStride;

    for (let f = 0; f < 5; f++) {
      let same = true;
      for (let r = y0; r < y1; r++) {
        if (filters[r] !== f) {
          same = false;
          break;
        }
      }
      if (same) continue;
      winBuf.set(all5[f].subarray(y0 * rowStride, y1 * rowStride), curOff);
      const len = deflateRawSync(winBuf.subarray(0, wLen), opts).length;
      if (len < bestLen) {
        bestLen = len;
        bestF = f;
      }
    }
    if (bestF >= 0) {
      for (let r = y0; r < y1; r++) filters[r] = bestF;
      raw.set(all5[bestF].subarray(y0 * rowStride, y1 * rowStride), y0 * rowStride);
    }
  }
  return filters;
}

/** Context-window row-by-row zlib brute (evaluates `[prev ctxRows] + trial row` together). */
function selectContextRowBrute(
  all5: Uint8Array[],
  height: number,
  rowStride: number,
  level: number,
  strategy: number,
  ctxRows: number,
  stickyBytes: number
): Uint8Array {
  const raw = new Uint8Array(height * rowStride);
  const filters = new Uint8Array(height);
  const trialBuf = new Uint8Array((ctxRows + 1) * rowStride);
  const baseOpts = { level, memLevel: 8, strategy };
  let prevF = -1;

  for (let y = 0; y < height; y++) {
    const cStart = Math.max(0, y - ctxRows);
    const cBytes = (y - cStart) * rowStride;
    if (cBytes > 0) trialBuf.set(raw.subarray(cStart * rowStride, y * rowStride), 0);
    const dictEnd = cStart * rowStride;
    const before = raw.subarray(Math.max(0, dictEnd - 32768), dictEnd);
    const sliceLen = cBytes + rowStride;
    const rowOff = y * rowStride;
    let bestF = 0;
    let bestCost = Infinity;

    for (let f = 0; f < 5; f++) {
      trialBuf.set(all5[f].subarray(rowOff, rowOff + rowStride), cBytes);
      const len = deflateRawSync(
        trialBuf.subarray(0, sliceLen),
        before.length === 0 ? baseOpts : { level, memLevel: 8, strategy, dictionary: before }
      ).length;
      const cost = len + (prevF >= 0 && f !== prevF ? stickyBytes : 0);
      if (cost < bestCost) {
        bestCost = cost;
        bestF = f;
      }
    }
    raw.set(all5[bestF].subarray(rowOff, rowOff + rowStride), rowOff);
    filters[y] = bestF;
    prevF = bestF;
  }
  return filters;
}

/** Normalize external literal costs (Uint16Array scaled x256 or Float64Array in bits) into safe Float64Array in bits. */
function normalizeLitCosts(litCosts: Float64Array | Uint16Array): Float64Array {
  const out = new Float64Array(256);
  let maxVal = 0;
  for (let i = 0; i < 256; i++) {
    const v = litCosts[i];
    if (v > maxVal) maxVal = v;
  }
  const scale = litCosts instanceof Uint16Array || maxVal > 64 ? 1 / 256 : 1.0;
  let maxBits = 0;
  for (let i = 0; i < 256; i++) {
    const bits = litCosts[i] * scale;
    out[i] = bits;
    if (bits > maxBits) maxBits = bits;
  }
  const unseenPenalty = maxBits > 0 ? Math.min(16.0, maxBits + 2.5) : 8.0;
  for (let i = 0; i < 256; i++) {
    if (out[i] <= 0) out[i] = unseenPenalty;
  }
  return out;
}

/** Fast exact zlib level-6 min(default, filtered) score for verified refinement selection. */
function quickZlibScore(data: Uint8Array): number {
  const d = deflateRawSync(data, { level: 6, memLevel: 9, strategy: zc.Z_DEFAULT_STRATEGY }).length;
  const f = deflateRawSync(data, { level: 6, memLevel: 9, strategy: zc.Z_FILTERED }).length;
  return d <= f ? d : f;
}

function filtersKey(f: Uint8Array): string {
  let s = '';
  for (let i = 0; i < f.length; i++) s += String.fromCharCode(48 + f[i]);
  return s;
}

export function generateFilterCandidates(
  pixels: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  colorType: number,
  budgetLevel: number
): FilteredCandidate[] {
  const stride = width * bpp;
  const rowStride = stride + 1;
  // Single WASM call computes all 5 filtered images + isDup + minSum + bigrams + bigramLz + cumEnt (~15 ms in Docker!)
  const ctx = prepareAll5Wasm(pixels, width, height, bpp, true);
  const all5 = ctx.all5;

  const candidates: FilteredCandidate[] = [];
  const seen = new Set<string>();

  const add = (filters: Uint8Array, label: string, prebuiltData?: Uint8Array): void => {
    const key = filtersKey(filters);
    if (seen.has(key)) return;
    seen.add(key);
    candidates.push({
      filters,
      data: prebuiltData ?? assembleFromAll5(all5, height, rowStride, filters),
      label,
    });
  };

  // 1. Fixed filters: 0..4
  const fixedList = budgetLevel <= 0 && colorType === 3 ? [0, 1, 2, 4] : [0, 1, 2, 3, 4];
  for (let i = 0; i < fixedList.length; i++) {
    const f = fixedList[i];
    const arr = new Uint8Array(height);
    arr.fill(f);
    add(arr, `fixed-${f}`, all5[f]);
  }

  // 2. Duplicate-row Up hybrids on top of Filter 0 (crushes flat UI screenshots like i001 & i005!)
  // Always emit dup-cl on ct3 even at budgetLevel=0 (~12ms!) so all palette candidates get dup-cl!
  const f0Vec = new Uint8Array(height);
  add(selectDupUpFromMask(ctx.isDup, height, f0Vec, 1), 'f0-dup1');
  if (colorType === 3 || (budgetLevel >= 1 && bpp === 1)) {
    add(selectDupClusters(all5, ctx.isDup, height, rowStride, 8), 'dup-cl');
  }
  if (budgetLevel >= 1) {
    add(selectDupUpFromMask(ctx.isDup, height, f0Vec, 2), 'f0-dup2');
  }

  // 3. WASM-computed classic & global-histogram entropy heuristics (already computed in < 15 ms!)
  add(ctx.minSumF, 'minsum');
  add(ctx.bigramF, 'bigrams');
  if (budgetLevel >= 1) {
    add(ctx.bigramLzF, 'bigrams-lz');
    add(ctx.cumEntF, 'cum-ent');
  }

  // 4. WASM-accelerated Multi-Band Viterbi DP & 32K LZ77 (budgetLevel >= 3; band selectors dominate at budgetLevel <= 2!)
  let vit450 = ctx.minSumF;
  if (budgetLevel >= 3) {
    const lambdas = [120, 450, 1600];
    const vitList = selectViterbiWasm(ctx, height, rowStride, bpp, lambdas, null);
    vit450 = vitList[0];
    for (let i = 0; i < vitList.length; i++) {
      add(vitList[i], `viterbi-l${lambdas[i]}`);
      if (lambdas[i] === 450) vit450 = vitList[i];
    }
    if (colorType !== 3) {
      add(selectWasmLz(ctx, height, rowStride, bpp, 16, 200, 8, null), 'wasm-lz-b16');
      add(selectWasmLz(ctx, height, rowStride, bpp, 1, 32, 8, null), 'wasm-lz-r1-s32');
      add(selectWasmLz(ctx, height, rowStride, bpp, 8, 96, 8, null), 'wasm-lz-b8-s96');
    }
  }

  // 5. Multi-Scale Exact zlib Brute + Fast 2-Sided Coarse-to-Fine Local Band Polishing!
  // Native C deflateRawSync runs at 1.0x native speed even inside Docker Node 22.
  let macDefSize = Infinity;
  let isPhotoFiltered = false;
  if (budgetLevel >= 1 && colorType !== 3) {
    const makeUniformSegs = (bandH: number): Array<[number, number]> => {
      const segs: Array<[number, number]> = [];
      for (let y = 0; y < height; y += bandH) segs.push([y, Math.min(height, y + bandH)]);
      return segs;
    };

    // 5a. High-stickiness level-6 macro-band selector + split-level (A=l5, B=l6) 2-sided polish (wins i003 & i008!)
    // Also detects large Z_FILTERED-dominated photos (>=140KB at z4, like i006) so subsequent passes adapt cleanly!
    const macroSticky = bpp === 1 ? 65 : 140;
    const bMacRaw = selectSegmentZlibBrute(
      all5,
      height,
      rowStride,
      makeUniformSegs(36),
      6,
      zc.Z_DEFAULT_STRATEGY,
      macroSticky
    );
    const bMacData = assembleFromAll5(all5, height, rowStride, bMacRaw);
    const macD = deflateRawSync(bMacData, { level: 4, memLevel: 8, strategy: zc.Z_DEFAULT_STRATEGY }).length;
    const macF = deflateRawSync(bMacData, { level: 4, memLevel: 8, strategy: zc.Z_FILTERED }).length;
    macDefSize = macD;
    isPhotoFiltered = macF >= 140000 && macF + 800 < macD;
    const bMacRef = fastPolishBandsLocal(
      all5,
      height,
      rowStride,
      bMacRaw,
      isPhotoFiltered ? 4 : 5,
      zc.Z_DEFAULT_STRATEGY,
      bpp === 1 ? 20 : 140,
      isPhotoFiltered ? 1 : 2,
      !isPhotoFiltered,
      isPhotoFiltered ? 4 : bpp === 1 ? 5 : 6
    );
    add(bMacRef, 'band-macro-ref');

    // 5b. 32-row sticky band brute + boundary refinement (wins rich UI screenshots like i002!; 1 pass on bpp=1 / photo saves ~250ms!)
    const b32Raw = selectSegmentZlibBrute(
      all5,
      height,
      rowStride,
      makeUniformSegs(32),
      4,
      zc.Z_DEFAULT_STRATEGY,
      16
    );
    const b32Ref = refineBandBoundaries(
      all5,
      height,
      rowStride,
      b32Raw,
      4,
      zc.Z_DEFAULT_STRATEGY,
      32,
      budgetLevel >= 2 && bpp >= 2 && !isPhotoFiltered ? 2 : 1,
      16
    );
    add(b32Ref, 'band32-d-ref');

    // 5c. Viterbi-segmented exact zlib brute (budgetLevel >= 3)
    if (budgetLevel >= 3) {
      const vitSegs = segmentsFromFilters(vit450);
      if (vitSegs.length >= 2 && vitSegs.length <= 64) {
        const vsRaw = selectSegmentZlibBrute(
          all5,
          height,
          rowStride,
          vitSegs,
          4,
          zc.Z_FILTERED,
          2
        );
        const vsRef = refineBandBoundaries(
          all5,
          height,
          rowStride,
          vsRaw,
          4,
          zc.Z_FILTERED,
          16,
          1,
          2
        );
        add(vsRef, 'vseg-vit-f-ref');
      }
    }
  }

  if (budgetLevel >= 2 && colorType !== 3) {
    const makeUniformSegs = (bandH: number): Array<[number, number]> => {
      const segs: Array<[number, number]> = [];
      for (let y = 0; y < height; y += bandH) segs.push([y, Math.min(height, y + bandH)]);
      return segs;
    };

    // 5d. Adaptive Z_FILTERED band brute:
    // - Large Z_FILTERED photos (i006): 12-row level-5 sticky=16 + fast polish (-259 B on i006!)
    // - Mixed/UI/alpha (i002, i007): 16-row level-5 sticky=12 + boundary refine (faster & wins i002/i007!)
    const fltBandH = isPhotoFiltered ? 12 : 16;
    const fltSticky = isPhotoFiltered ? 16 : 12;
    const bFltRaw = selectSegmentZlibBrute(
      all5,
      height,
      rowStride,
      makeUniformSegs(fltBandH),
      isPhotoFiltered ? 5 : bpp >= 2 ? 6 : 4,
      zc.Z_FILTERED,
      fltSticky
    );
    add(bFltRaw, 'band16-f-s12');
    if (bpp >= 2) {
      const bFltRef = isPhotoFiltered
        ? fastPolishBandsLocal(all5, height, rowStride, bFltRaw, 4, zc.Z_FILTERED, fltSticky, 1, false)
        : refineBandBoundaries(all5, height, rowStride, bFltRaw, 4, zc.Z_FILTERED, 16, 1, fltSticky);
      add(bFltRef, 'band16-f-ref');
    }

    // 5e. 1-row context brute on dense ct0/grey (fast ~180ms, beats ctx4 on i004; skip on small flat/UI ct0 like i008!)
    if ((colorType === 0 && macDefSize >= 45000) || budgetLevel >= 3) {
      const ctx1 = selectContextRowBrute(all5, height, rowStride, 4, zc.Z_DEFAULT_STRATEGY, 1, 1);
      add(ctx1, 'ctx4-brute-d');
    }

    // 5f. Extra deep-search candidates (only at budgetLevel >= 3 to stay lean under 60s wall budget)
    if (budgetLevel >= 3) {
      const b64Raw = selectSegmentZlibBrute(
        all5,
        height,
        rowStride,
        makeUniformSegs(64),
        4,
        zc.Z_DEFAULT_STRATEGY,
        2
      );
      const b64Ref = fastPolishBandsLocal(
        all5,
        height,
        rowStride,
        b64Raw,
        4,
        zc.Z_DEFAULT_STRATEGY,
        2,
        1
      );
      add(b64Ref, 'band64-d-ref');

      const segs1: Array<[number, number]> = new Array(height);
      for (let y = 0; y < height; y++) segs1[y] = [y, y + 1];
      const b1Def = selectSegmentZlibBrute(
        all5,
        height,
        rowStride,
        segs1,
        3,
        zc.Z_DEFAULT_STRATEGY,
        2
      );
      add(b1Def, 'row-brute-s2');
      const b1DefRef4 = localWindowRefine(
        all5,
        height,
        rowStride,
        b1Def,
        4,
        2,
        2,
        3,
        zc.Z_DEFAULT_STRATEGY
      );
      add(b1DefRef4, 'row-brute-ref4');
    }
  }

  return candidates;
}

/**
 * DEFLATE-Feedback Iterative Filter Refinement:
 * Given real literal bit costs `litCosts[256]` from a DEFLATE parse, generates and tests:
 *  1. Exact WASM 32 KiB LZ77 + `litCosts` incremental row & band selectors
 *  2. Exact WASM `litBits`-weighted Multi-Band Viterbi DP (3 transition penalty regimes)
 *  3. 2-sided WASM LZ77+`litCosts` coordinate refinement (step=16, 4, 1)
 *  4. Fast C zlib 4-row 2-sided polish (strategy-matched def/flt) + band-boundary slide / dup-Up
 * Verifies candidates with strategy-matched `zlib -6` (2x faster with full level-6 accuracy!) so it never regresses.
 */
export function refineFiltersWithBitCosts(
  pixels: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  baseFilters: Uint8Array,
  litCosts: Float64Array | Uint16Array,
  passes: number = 2
): Uint8Array {
  const numPasses = Math.max(1, Math.min(3, passes));
  const stride = width * bpp;
  const rowStride = stride + 1;
  const ctx = prepareAll5Wasm(pixels, width, height, bpp, false);
  const all5 = ctx.all5;

  const origLitBits = normalizeLitCosts(litCosts);
  let curLitBits = origLitBits.slice();
  let bestFilters = baseFilters.slice();
  let bestData = assembleFromAll5(all5, height, rowStride, bestFilters);

  // Adaptive verification level: level 4 on large bpp>=3 streams (>=2MB, 40% faster!), level 5 on bpp<=2.
  const vLvl = bestData.length >= 2_000_000 ? 4 : 5;
  const baseD = deflateRawSync(bestData, {
    level: vLvl,
    memLevel: 8,
    strategy: zc.Z_DEFAULT_STRATEGY,
  }).length;
  const baseF = deflateRawSync(bestData, {
    level: vLvl,
    memLevel: 8,
    strategy: zc.Z_FILTERED,
  }).length;
  const verifyMode = baseD + 120 < baseF ? 0 : baseF + 120 < baseD ? 1 : 2; // 0=def, 1=flt, 2=both
  const scoreData = (data: Uint8Array): number => {
    if (verifyMode === 0) {
      return deflateRawSync(data, { level: vLvl, memLevel: 8, strategy: zc.Z_DEFAULT_STRATEGY }).length;
    }
    if (verifyMode === 1) {
      return deflateRawSync(data, { level: vLvl, memLevel: 8, strategy: zc.Z_FILTERED }).length;
    }
    const d = deflateRawSync(data, { level: vLvl, memLevel: 8, strategy: zc.Z_DEFAULT_STRATEGY }).length;
    const f = deflateRawSync(data, { level: vLvl, memLevel: 8, strategy: zc.Z_FILTERED }).length;
    return d <= f ? d : f;
  };
  let bestScore = baseD <= baseF ? baseD : baseF;

  const seen = new Set<string>();
  seen.add(filtersKey(bestFilters));

  const tryCandidate = (fVec: Uint8Array): boolean => {
    const k = filtersKey(fVec);
    if (seen.has(k)) return false;
    seen.add(k);
    const data = assembleFromAll5(all5, height, rowStride, fVec);
    const sc = scoreData(data);
    if (sc < bestScore) {
      bestScore = sc;
      bestFilters = fVec;
      bestData = data;
      return true;
    }
    return false;
  };

  const domStrat = verifyMode === 1 ? zc.Z_FILTERED : zc.Z_DEFAULT_STRATEGY;

  for (let pass = 0; pass < numPasses; pass++) {
    let baseSwitches = 0;
    for (let y = 1; y < height; y++) {
      if (bestFilters[y] !== bestFilters[y - 1]) baseSwitches++;
    }
    const baseLambda = baseSwitches <= 10 ? 220 : baseSwitches <= 80 ? 80 : 25;

    let improved = false;

    // 1. Exact WASM 32 KiB LZ77 + real litCosts incremental selector (~25 ms in Docker!)
    if (tryCandidate(selectWasmLz(ctx, height, rowStride, bpp, 1, 24, 4, curLitBits))) improved = true;

    // 2. Exact WASM litBits-weighted Multi-Band Viterbi DP (2 penalty regimes, ~8 ms total!)
    const vitCands = selectViterbiWasm(
      ctx,
      height,
      rowStride,
      bpp,
      [baseLambda, baseLambda * 4],
      curLitBits
    );
    for (let i = 0; i < vitCands.length; i++) {
      if (tryCandidate(vitCands[i])) improved = true;
    }

    // 3. 2-Sided WASM 32 KiB LZ77 + exact litCosts coordinate refinement (~30 ms each!)
    if (baseSwitches <= 40) {
      const wRef16 = runWasmLocalRefine(ctx, height, rowStride, bpp, bestFilters, 16, 2, 2, 4, curLitBits);
      if (tryCandidate(wRef16)) improved = true;
    }
    const wRef4 = runWasmLocalRefine(ctx, height, rowStride, bpp, bestFilters, 4, 2, 2, 4, curLitBits);
    if (tryCandidate(wRef4)) improved = true;
    if (baseSwitches > 12 && pass === 0) {
      const wRef1 = runWasmLocalRefine(ctx, height, rowStride, bpp, bestFilters, 1, 2, 2, 4, curLitBits);
      if (tryCandidate(wRef1)) improved = true;
    }

    // 4. Coherent C zlib 2-sided polish (step=4 on bpp=1 for i008/i004 precision, step=8 on large bpp>=3 for speed!)
    const lStep = bestData.length >= 2_000_000 ? 8 : 4;
    if (tryCandidate(localWindowRefine(all5, height, rowStride, bestFilters, lStep, 2, 2, 3, domStrat))) {
      improved = true;
    }
    if (baseSwitches >= 1 && baseSwitches <= 44) {
      if (
        tryCandidate(
          fastPolishBandsLocal(all5, height, rowStride, bestFilters, 4, domStrat, 8, 1, false)
        )
      ) {
        improved = true;
      }
    } else if (baseSwitches === 0 && bestFilters[0] === 0) {
      const isDup = new Uint8Array(height);
      const upData = all5[2];
      for (let y = 1; y < height; y++) {
        let eq = true;
        const o = y * rowStride + 1;
        for (let i = 0; i < stride; i++) {
          if (upData[o + i] !== 0) {
            eq = false;
            break;
          }
        }
        if (eq) isDup[y] = 1;
      }
      if (tryCandidate(selectDupClusters(all5, isDup, height, rowStride, 8))) improved = true;
      if (tryCandidate(selectDupUpFromMask(isDup, height, bestFilters, 1))) improved = true;
    }

    if (!improved) break;

    if (pass + 1 < numPasses) {
      const counts = new Float64Array(256).fill(0.5);
      let tot = 128;
      for (let y = 0; y < height; y++) {
        const off = y * rowStride + 1;
        for (let i = 0; i < stride; i++) counts[bestData[off + i]] += 1;
        tot += stride;
      }
      const invT = 1 / tot;
      for (let b = 0; b < 256; b++) {
        curLitBits[b] = 0.65 * origLitBits[b] + 0.35 * -Math.log2(counts[b] * invT);
      }
    }
  }

  return bestFilters;
}
