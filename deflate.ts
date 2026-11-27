// World-class optimal DEFLATE encoder powered by pure-TS WASM kernels (deflate_wasm.ts):
// - True WASM BT4 (O(log N) full 32 KiB window) + Deep HC3 + PNG spatial stride probes
// - In-WASM cost table expansion + zero-copy in-WASM DP frequency/extra-bits tallying
// - Exact Package-Merge length-limited canonical Huffman (15-bit litlen/dist, 7-bit CL)
// - Exact DP optimal Dynamic Tree Header RLE encoder + 4-variant Zopfli RLE count smoothing
// - Arbitrary-token multi-scale dynamic block splitting + exact single-token fine zoom + per-block DP
// - Multi-start blended entropy/Huffman + deterministic seeded perturbed restarts
// - Strictly deterministic, zero wall-clock cutoffs, minimal valid Zlib framing

import { getSharedDeflateWasm, DeflateWasmEngine } from './deflate_wasm.ts';

export interface DeflateOptions {
  maxChain?: number;
  dpIters?: number;
  splitMaxBlocks?: number;
  multiStart?: boolean;
  stride?: number;
  bpp?: number;
  level?: 'fast' | 'medium' | 'deep' | 'extreme';
}

export interface DeflateResult {
  zlib: Uint8Array;
  rawDeflateBytes: number;
  litCosts?: Uint16Array; // scaled bit costs (bits * 256) for literals 0..255
}

// --- RFC 1951 Static Tables ---

const COST_SCALE = 32; // 1/32 bit precision in WASM DP

const LEN_BASE = new Uint16Array([
  3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
  35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
]);
const LEN_EXTRA = new Uint8Array([
  0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
  3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
]);

const DIST_BASE = new Uint16Array([
  1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
  257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
]);
const DIST_EXTRA = new Uint8Array([
  0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
  7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
]);

const CL_ORDER = new Uint8Array([
  16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
]);

const LEN_SYM = new Uint16Array(259);
const LEN_EX_BITS = new Uint8Array(259);
const LEN_EX_VAL = new Uint8Array(259);

for (let i = 0; i < 29; i++) {
  const base = LEN_BASE[i];
  const ex = LEN_EXTRA[i];
  const span = i === 28 ? 1 : (1 << ex);
  for (let k = 0; k < span; k++) {
    const l = base + k;
    if (l <= 258) {
      LEN_SYM[l] = 257 + i;
      LEN_EX_BITS[l] = ex;
      LEN_EX_VAL[l] = k;
    }
  }
}

const DIST_SYM = new Uint8Array(32768);
const DIST_EX_BITS = new Uint8Array(32768);
const DIST_EX_VAL = new Uint16Array(32768);

for (let i = 0; i < 30; i++) {
  const base = DIST_BASE[i];
  const ex = DIST_EXTRA[i];
  const span = 1 << ex;
  for (let k = 0; k < span; k++) {
    const dM1 = base - 1 + k;
    if (dM1 < 32768) {
      DIST_SYM[dM1] = i;
      DIST_EX_BITS[dM1] = ex;
      DIST_EX_VAL[dM1] = k;
    }
  }
}

const FIXED_LIT_LENS = new Uint8Array(288);
for (let i = 0; i <= 143; i++) FIXED_LIT_LENS[i] = 8;
for (let i = 144; i <= 255; i++) FIXED_LIT_LENS[i] = 9;
for (let i = 256; i <= 279; i++) FIXED_LIT_LENS[i] = 7;
for (let i = 280; i <= 287; i++) FIXED_LIT_LENS[i] = 8;

const FIXED_DIST_LENS = new Uint8Array(32);
FIXED_DIST_LENS.fill(5);

function reverseBits(code: number, len: number): number {
  let rev = 0;
  for (let i = 0; i < len; i++) {
    rev = (rev << 1) | (code & 1);
    code >>>= 1;
  }
  return rev;
}

function buildCanonicalCodes(lens: Uint8Array, maxBits: number): Uint16Array {
  const n = lens.length;
  const blCount = new Int32Array(maxBits + 1);
  for (let i = 0; i < n; i++) {
    const l = lens[i];
    if (l > 0) blCount[l]++;
  }
  const nextCode = new Int32Array(maxBits + 1);
  let code = 0;
  for (let bits = 1; bits <= maxBits; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  const codes = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    const l = lens[i];
    if (l > 0) {
      codes[i] = reverseBits(nextCode[l]++, l);
    }
  }
  return codes;
}

const FIXED_LIT_CODES = buildCanonicalCodes(FIXED_LIT_LENS, 9);
const FIXED_DIST_CODES = buildCanonicalCodes(FIXED_DIST_LENS, 5);

// --- Exact Length-Limited Canonical Huffman (WASM Package-Merge, ~30x faster in Docker Rosetta!) ---

let activeWasmEngine: DeflateWasmEngine | null = null;

function buildHuffmanLengths(
  freqs: Uint32Array | Int32Array | Float64Array,
  numSyms: number,
  maxBits: number,
  outLens?: Uint8Array
): Uint8Array {
  return activeWasmEngine!.buildHuffmanLengthsWasm(freqs, numSyms, maxBits, outLens);
}

// --- Zopfli-style RLE Count Smoothing ---

function smoothCountsForRle(counts: Uint32Array, out: Float64Array, len: number, diffThresh = 4): void {
  for (let i = 0; i < len; i++) out[i] = counts[i];
  let limit = len;
  while (limit > 0 && counts[limit - 1] === 0) limit--;
  if (limit === 0) return;

  const good = new Uint8Array(limit);
  let symbol = counts[0];
  let stride = 0;
  for (let i = 0; i < limit + 1; i++) {
    if (i === limit || counts[i] !== symbol) {
      if ((symbol === 0 && stride >= 5) || (symbol !== 0 && stride >= 7)) {
        for (let k = 0; k < stride; k++) good[i - k - 1] = 1;
      }
      stride = 1;
      if (i !== limit) symbol = counts[i];
    } else {
      stride++;
    }
  }

  stride = 0;
  let sum = 0;
  let lim = counts[0];
  for (let i = 0; i < limit + 1; i++) {
    if (i === limit || good[i] || (counts[i] === 0 && lim !== 0) || (counts[i] !== 0 && lim === 0) || Math.abs(counts[i] - lim) >= diffThresh) {
      if (stride >= 4 || (stride >= 3 && sum === 0)) {
        let avg = Math.floor((sum + (stride >>> 1)) / stride);
        if (avg < 1 && sum > 0) avg = 1;
        if (sum === 0) avg = 0;
        for (let k = 0; k < stride; k++) {
          out[i - k - 1] = avg;
        }
      }
      stride = 0;
      sum = 0;
      if (i < limit - 3) {
        lim = Math.floor((counts[i] + counts[i + 1] + counts[i + 2] + counts[i + 3] + 2) / 4);
      } else if (i < limit) {
        lim = counts[i];
      } else {
        lim = 0;
      }
    }
    stride++;
    if (i !== limit) sum += counts[i];
  }
}

// --- Dynamic Tree Header Encoders (Fast Greedy Estimator for Splitting + Exact Multi-Start RLE DP) ---

interface DynamicHeaderPlan {
  numLitLen: number;
  numDist: number;
  numCL: number;
  clLens: Uint8Array;
  rleSyms: Uint8Array;
  rleExBits: Uint8Array;
  rleExVal: Uint8Array;
  rleCount: number;
  headerBits: number;
}

const rleDpCost = new Float64Array(320);
const rleDpPrev = new Int16Array(320);
const rleDpSym = new Uint8Array(320);
const rleDpExVal = new Uint8Array(320);
const rleDpExBits = new Uint8Array(320);
const rleCombined = new Uint8Array(320);
const rleClFreq = new Uint32Array(19);
const rleClCost = new Float64Array(19);
const fastClLens = new Uint8Array(19);

// Ultra-fast greedy RLE header bit estimator (~5x faster than DP, accurate within ~2 bits for split screening)
function estimateDynamicHeaderBitsFast(litLens: Uint8Array, distLens: Uint8Array): number {
  let numLitLen = 286;
  while (numLitLen > 257 && litLens[numLitLen - 1] === 0) numLitLen--;
  let numDist = 30;
  while (numDist > 1 && distLens[numDist - 1] === 0) numDist--;
  const total = numLitLen + numDist;
  for (let i = 0; i < numLitLen; i++) rleCombined[i] = litLens[i];
  for (let i = 0; i < numDist; i++) rleCombined[numLitLen + i] = distLens[i];

  rleClFreq.fill(0);
  let extraBits = 0;
  let i = 0;
  while (i < total) {
    const v = rleCombined[i];
    let run = 1;
    while (i + run < total && rleCombined[i + run] === v) run++;
    if (v === 0) {
      while (run >= 11) {
        const take = Math.min(138, run);
        rleClFreq[18]++;
        extraBits += 7;
        run -= take;
        i += take;
      }
      if (run >= 3) {
        rleClFreq[17]++;
        extraBits += 3;
        i += run;
      } else {
        rleClFreq[0] += run;
        i += run;
      }
    } else {
      rleClFreq[v]++;
      i++;
      run--;
      while (run >= 3) {
        const take = Math.min(6, run);
        rleClFreq[16]++;
        extraBits += 2;
        run -= take;
        i += take;
      }
      if (run > 0) {
        rleClFreq[v] += run;
        i += run;
      }
    }
  }
  buildHuffmanLengths(rleClFreq, 19, 7, fastClLens);
  let numCL = 19;
  while (numCL > 4 && fastClLens[CL_ORDER[numCL - 1]] === 0) numCL--;
  let symBits = 0;
  for (let s = 0; s < 19; s++) {
    if (rleClFreq[s] > 0) symBits += rleClFreq[s] * fastClLens[s];
  }
  return 14 + 3 * numCL + symBits + extraBits;
}

function runHeaderRleDp(total: number, clCost: Float64Array): {
  syms: Uint8Array;
  exBits: Uint8Array;
  exVal: Uint8Array;
  count: number;
} {
  for (let i = 1; i <= total; i++) rleDpCost[i] = 1e18;
  rleDpCost[0] = 0;

  for (let i = 0; i < total; i++) {
    const base = rleDpCost[i];
    const v = rleCombined[i];

    const cLit = base + clCost[v];
    if (cLit < rleDpCost[i + 1]) {
      rleDpCost[i + 1] = cLit;
      rleDpPrev[i + 1] = i;
      rleDpSym[i + 1] = v;
      rleDpExBits[i + 1] = 0;
      rleDpExVal[i + 1] = 0;
    }

    if (i > 0 && v === rleCombined[i - 1]) {
      const c16 = base + clCost[16] + 2;
      const maxR = Math.min(6, total - i);
      for (let r = 1; r <= maxR; r++) {
        if (rleCombined[i + r - 1] !== v) break;
        if (r >= 3 && c16 < rleDpCost[i + r]) {
          rleDpCost[i + r] = c16;
          rleDpPrev[i + r] = i;
          rleDpSym[i + r] = 16;
          rleDpExBits[i + r] = 2;
          rleDpExVal[i + r] = r - 3;
        }
      }
    }

    if (v === 0) {
      let zRun = 1;
      const maxZ = Math.min(138, total - i);
      while (zRun < maxZ && rleCombined[i + zRun] === 0) zRun++;
      if (zRun >= 3) {
        const c17 = base + clCost[17] + 3;
        const lim17 = Math.min(10, zRun);
        for (let r = 3; r <= lim17; r++) {
          if (c17 < rleDpCost[i + r]) {
            rleDpCost[i + r] = c17;
            rleDpPrev[i + r] = i;
            rleDpSym[i + r] = 17;
            rleDpExBits[i + r] = 3;
            rleDpExVal[i + r] = r - 3;
          }
        }
      }
      if (zRun >= 11) {
        const c18 = base + clCost[18] + 7;
        for (let r = 11; r <= zRun; r++) {
          if (c18 < rleDpCost[i + r]) {
            rleDpCost[i + r] = c18;
            rleDpPrev[i + r] = i;
            rleDpSym[i + r] = 18;
            rleDpExBits[i + r] = 7;
            rleDpExVal[i + r] = r - 11;
          }
        }
      }
    }
  }

  const revSyms = new Uint8Array(total);
  const revExBits = new Uint8Array(total);
  const revExVal = new Uint8Array(total);
  let count = 0;
  let cur = total;
  while (cur > 0) {
    revSyms[count] = rleDpSym[cur];
    revExBits[count] = rleDpExBits[cur];
    revExVal[count] = rleDpExVal[cur];
    count++;
    cur = rleDpPrev[cur];
  }

  const syms = new Uint8Array(count);
  const exBits = new Uint8Array(count);
  const exVal = new Uint8Array(count);
  for (let i = 0; i < count; i++) {
    syms[i] = revSyms[count - 1 - i];
    exBits[i] = revExBits[count - 1 - i];
    exVal[i] = revExVal[count - 1 - i];
  }
  return { syms, exBits, exVal, count };
}

function optimizeDynamicHeader(litLens: Uint8Array, distLens: Uint8Array, fastOnly = false): DynamicHeaderPlan {
  let numLitLen = 286;
  while (numLitLen > 257 && litLens[numLitLen - 1] === 0) numLitLen--;
  let numDist = 30;
  while (numDist > 1 && distLens[numDist - 1] === 0) numDist--;

  const total = numLitLen + numDist;
  for (let i = 0; i < numLitLen; i++) rleCombined[i] = litLens[i];
  for (let i = 0; i < numDist; i++) rleCombined[numLitLen + i] = distLens[i];

  let best: DynamicHeaderPlan | null = null;
  const starts = fastOnly ? 1 : 2;

  for (let start = 0; start < starts; start++) {
    for (let s = 0; s < 19; s++) rleClCost[s] = 3.0;
    if (start === 0) {
      rleClCost[16] = 2.8;
      rleClCost[17] = 2.8;
      rleClCost[18] = 2.8;
    } else {
      rleClCost[16] = 4.5;
      rleClCost[17] = 4.0;
      rleClCost[18] = 3.5;
    }

    const iters = fastOnly ? 2 : 3;
    for (let it = 0; it < iters; it++) {
      const rle = runHeaderRleDp(total, rleClCost);
      rleClFreq.fill(0);
      let extraTotal = 0;
      for (let i = 0; i < rle.count; i++) {
        rleClFreq[rle.syms[i]]++;
        extraTotal += rle.exBits[i];
      }
      const clLens = buildHuffmanLengths(rleClFreq, 19, 7);
      let numCL = 19;
      while (numCL > 4 && clLens[CL_ORDER[numCL - 1]] === 0) numCL--;

      let symBits = 0;
      for (let s = 0; s < 19; s++) {
        if (rleClFreq[s] > 0) symBits += rleClFreq[s] * clLens[s];
      }
      const headerBits = 14 + 3 * numCL + symBits + extraTotal;

      if (!best || headerBits < best.headerBits) {
        best = {
          numLitLen,
          numDist,
          numCL,
          clLens: clLens.slice(),
          rleSyms: rle.syms,
          rleExBits: rle.exBits,
          rleExVal: rle.exVal,
          rleCount: rle.count,
          headerBits,
        };
      }

      for (let s = 0; s < 19; s++) {
        rleClCost[s] = clLens[s] > 0 ? clLens[s] : 8.5;
      }
    }
  }

  return best!;
}

// --- Block Evaluation & Bit Cost Calculation ---

interface BlockEval {
  mode: 0 | 1 | 2;
  totalBits: number;
  litLens?: Uint8Array;
  distLens?: Uint8Array;
  header?: DynamicHeaderPlan;
}

function tallyTokens(
  tokens: Uint32Array,
  litFreq: Uint32Array,
  distFreq: Uint32Array
): number {
  litFreq.fill(0);
  distFreq.fill(0);
  let extraBits = 0;
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok < 256) {
      litFreq[tok]++;
    } else {
      const len = tok >>> 16;
      const dM1 = tok & 0xffff;
      litFreq[LEN_SYM[len]]++;
      distFreq[DIST_SYM[dM1]]++;
      extraBits += LEN_EX_BITS[len] + DIST_EX_BITS[dM1];
    }
  }
  litFreq[256] = 1;
  return extraBits;
}

function storedBlockBits(rawLen: number, bitOffset = -1): number {
  if (rawLen === 0) {
    const pad = bitOffset >= 0 ? (8 - ((bitOffset + 3) & 7)) & 7 : 7;
    return 3 + pad + 32;
  }
  const chunks = Math.ceil(rawLen / 65535);
  const firstPad = bitOffset >= 0 ? (8 - ((bitOffset + 3) & 7)) & 7 : 7;
  return (3 + firstPad + 32) + (chunks - 1) * (3 + 5 + 32) + rawLen * 8;
}

// Fast block bit estimator in WASM (~30x faster in Docker Rosetta!)
function estimateBlockBitsFast(
  litFreq: Uint32Array,
  distFreq: Uint32Array,
  extraBits: number,
  rawLen: number
): number {
  return activeWasmEngine!.evalFastBlock(litFreq, distFreq, extraBits, rawLen);
}

const evalSmoothLit = new Float64Array(286);
const evalSmoothDist = new Float64Array(30);

function evaluateBlockFromFreqs(
  litFreq: Uint32Array,
  distFreq: Uint32Array,
  extraBits: number,
  rawLen: number,
  fastOnly = false,
  bitOffset = -1
): BlockEval {
  let bestMode: 0 | 1 | 2 = 0;
  let bestBits = storedBlockBits(rawLen, bitOffset);
  let bestLitLens: Uint8Array | undefined;
  let bestDistLens: Uint8Array | undefined;
  let bestHeader: DynamicHeaderPlan | undefined;

  let fixedBits = 3 + extraBits;
  for (let s = 0; s < 286; s++) {
    if (litFreq[s] > 0) fixedBits += litFreq[s] * FIXED_LIT_LENS[s];
  }
  for (let d = 0; d < 30; d++) {
    if (distFreq[d] > 0) fixedBits += distFreq[d] * 5;
  }
  if (fixedBits < bestBits) {
    bestBits = fixedBits;
    bestMode = 1;
  }

  const rawLitLens = buildHuffmanLengths(litFreq, 286, 15);
  const rawDistLens = buildHuffmanLengths(distFreq, 30, 15);
  const rawHeader = optimizeDynamicHeader(rawLitLens, rawDistLens, fastOnly);
  let dynBody = extraBits;
  for (let s = 0; s < 286; s++) {
    if (litFreq[s] > 0) dynBody += litFreq[s] * rawLitLens[s];
  }
  for (let d = 0; d < 30; d++) {
    if (distFreq[d] > 0) dynBody += distFreq[d] * rawDistLens[d];
  }
  const rawDynBits = 3 + rawHeader.headerBits + dynBody;
  if (rawDynBits < bestBits) {
    bestBits = rawDynBits;
    bestMode = 2;
    bestLitLens = rawLitLens;
    bestDistLens = rawDistLens;
    bestHeader = rawHeader;
  }

  if (!fastOnly) {
    smoothCountsForRle(litFreq, evalSmoothLit, 286);
    smoothCountsForRle(distFreq, evalSmoothDist, 30);
    const smLitLens = buildHuffmanLengths(evalSmoothLit, 286, 15);
    const smDistLens = buildHuffmanLengths(evalSmoothDist, 30, 15);

    const tryDyn = (ll: Uint8Array, dl: Uint8Array) => {
      const hdr = optimizeDynamicHeader(ll, dl, false);
      let body = extraBits;
      for (let s = 0; s < 286; s++) {
        if (litFreq[s] > 0) body += litFreq[s] * ll[s];
      }
      for (let d = 0; d < 30; d++) {
        if (distFreq[d] > 0) body += distFreq[d] * dl[d];
      }
      const total = 3 + hdr.headerBits + body;
      if (total < bestBits) {
        bestBits = total;
        bestMode = 2;
        bestLitLens = ll;
        bestDistLens = dl;
        bestHeader = hdr;
      }
    };

    tryDyn(smLitLens, smDistLens);
    tryDyn(smLitLens, rawDistLens);
    tryDyn(rawLitLens, smDistLens);

    // Stronger RLE smoothing passes (diffThresh=10 and 20) + isolated 0-hole bridging for extra header bit savings!
    if (rawLen <= 262144) {
      smoothCountsForRle(litFreq, evalSmoothLit, 286, 10);
      const smLit10 = buildHuffmanLengths(evalSmoothLit, 286, 15);
      tryDyn(smLit10, rawDistLens);
      tryDyn(smLit10, smDistLens);

      if (rawLen <= 131072) {
        smoothCountsForRle(litFreq, evalSmoothLit, 286, 20);
        const smLit20 = buildHuffmanLengths(evalSmoothLit, 286, 15);
        tryDyn(smLit20, smDistLens);

        // Isolated 0-hole bridging: giving an unused symbol between two active symbols count=1 can turn 3 RLE tokens into 1!
        for (let s = 0; s < 286; s++) evalSmoothLit[s] = litFreq[s];
        let bridged = false;
        for (let s = 1; s < 285; s++) {
          if (litFreq[s] === 0 && litFreq[s - 1] > 0 && litFreq[s + 1] > 0) {
            evalSmoothLit[s] = 1;
            bridged = true;
          }
        }
        if (bridged) {
          const brLit = buildHuffmanLengths(evalSmoothLit, 286, 15);
          tryDyn(brLit, rawDistLens);
          tryDyn(brLit, smDistLens);
        }
      }
    }

    // Exact maxBits clamping (14..10): eliminating rare 15/14/13-bit lengths shrinks HCLEN & CL tree by 10-40 bits/block!
    let maxL = 0;
    for (let s = 0; s < 286; s++) if (rawLitLens[s] > maxL) maxL = rawLitLens[s];
    let maxD = 0;
    for (let d = 0; d < 30; d++) if (rawDistLens[d] > maxD) maxD = rawDistLens[d];
    const baseBestLit = bestLitLens ?? rawLitLens;
    const baseBestDist = bestDistLens ?? rawDistLens;
    if (maxL >= 11) {
      for (let mb = maxL - 1; mb >= 10; mb--) {
        const clLit = buildHuffmanLengths(litFreq, 286, mb);
        tryDyn(clLit, baseBestDist);
      }
    }
    if (maxD >= 10) {
      const curBestLit = bestLitLens ?? baseBestLit;
      for (let mb = maxD - 1; mb >= 9; mb--) {
        const clDist = buildHuffmanLengths(distFreq, 30, mb);
        tryDyn(curBestLit, clDist);
      }
    }
  }

  return {
    mode: bestMode,
    totalBits: bestBits,
    litLens: bestLitLens,
    distLens: bestDistLens,
    header: bestHeader,
  };
}

// --- Ultra-Fast Symbol-Level Cost Uploaders (expanded to 32 KiB tables inside WASM!) ---

const symLitLenCost = new Uint16Array(286);
const symDistCost = new Uint16Array(30);

function uploadFixedCosts(engine: DeflateWasmEngine): void {
  for (let i = 0; i < 286; i++) symLitLenCost[i] = FIXED_LIT_LENS[i] * COST_SCALE;
  for (let i = 0; i < 30; i++) symDistCost[i] = 5 * COST_SCALE;
  engine.setSymCosts(symLitLenCost, symDistCost);
}

function uploadEntropyCosts(
  engine: DeflateWasmEngine,
  litFreq: Float64Array,
  distFreq: Float64Array
): void {
  let litSum = 0;
  for (let i = 0; i < 286; i++) litSum += litFreq[i];
  let distSum = 0;
  for (let i = 0; i < 30; i++) distSum += distFreq[i];

  const invLog2 = 1 / Math.LN2;
  const logLitSum = litSum > 0 ? Math.log(litSum) * invLog2 : 8;
  const logDistSum = distSum > 0 ? Math.log(distSum) * invLog2 : 5;
  const unseenLit = Math.min(18, Math.max(12, logLitSum + 1.5));
  const unseenDist = Math.min(18, Math.max(8, logDistSum + 1.5));

  for (let i = 0; i < 286; i++) {
    const f = litFreq[i];
    const bits = f > 0 ? Math.max(1, Math.min(15, logLitSum - Math.log(f) * invLog2)) : unseenLit;
    symLitLenCost[i] = Math.round(bits * COST_SCALE);
  }
  for (let i = 0; i < 30; i++) {
    const f = distFreq[i];
    const bits = f > 0 ? Math.max(1, Math.min(15, logDistSum - Math.log(f) * invLog2)) : unseenDist;
    symDistCost[i] = Math.round(bits * COST_SCALE);
  }
  engine.setSymCosts(symLitLenCost, symDistCost);
}

function uploadHuffmanCosts(
  engine: DeflateWasmEngine,
  litLens: Uint8Array,
  distLens: Uint8Array,
  unseenPenalty = 16.5
): void {
  const pen = Math.round(unseenPenalty * COST_SCALE);
  for (let i = 0; i < 286; i++) {
    symLitLenCost[i] = litLens[i] > 0 ? litLens[i] * COST_SCALE : pen;
  }
  for (let i = 0; i < 30; i++) {
    symDistCost[i] = distLens[i] > 0 ? distLens[i] * COST_SCALE : pen;
  }
  engine.setSymCosts(symLitLenCost, symDistCost);
}

function uploadBlendedCosts(
  engine: DeflateWasmEngine,
  litFreq: Float64Array,
  distFreq: Float64Array,
  litLens: Uint8Array,
  distLens: Uint8Array
): void {
  let litSum = 0;
  for (let i = 0; i < 286; i++) litSum += litFreq[i];
  let distSum = 0;
  for (let i = 0; i < 30; i++) distSum += distFreq[i];

  const invLog2 = 1 / Math.LN2;
  const logLitSum = litSum > 0 ? Math.log(litSum) * invLog2 : 8;
  const logDistSum = distSum > 0 ? Math.log(distSum) * invLog2 : 5;
  const unseenLit = Math.min(18, Math.max(13, logLitSum + 1.5));
  const unseenDist = Math.min(18, Math.max(9, logDistSum + 1.5));

  for (let i = 0; i < 286; i++) {
    const f = litFreq[i];
    const ent = f > 0 ? Math.max(1, Math.min(15, logLitSum - Math.log(f) * invLog2)) : unseenLit;
    const huf = litLens[i] > 0 ? litLens[i] : unseenLit;
    symLitLenCost[i] = Math.round(0.5 * (ent + huf) * COST_SCALE);
  }
  for (let i = 0; i < 30; i++) {
    const f = distFreq[i];
    const ent = f > 0 ? Math.max(1, Math.min(15, logDistSum - Math.log(f) * invLog2)) : unseenDist;
    const huf = distLens[i] > 0 ? distLens[i] : unseenDist;
    symDistCost[i] = Math.round(0.5 * (ent + huf) * COST_SCALE);
  }
  engine.setSymCosts(symLitLenCost, symDistCost);
}

const rawByteHist = new Uint32Array(286);

function uploadLiteralFirstCosts(
  engine: DeflateWasmEngine,
  data: Uint8Array,
  byteStart: number,
  byteEnd: number
): void {
  rawByteHist.fill(0);
  for (let i = byteStart; i < byteEnd; i++) rawByteHist[data[i]]++;
  rawByteHist[256] = 1;
  const lens = buildHuffmanLengths(rawByteHist, 286, 15);
  for (let i = 0; i < 256; i++) {
    symLitLenCost[i] = (lens[i] > 0 ? lens[i] : 15) * COST_SCALE;
  }
  for (let i = 256; i < 286; i++) symLitLenCost[i] = 10 * COST_SCALE;
  for (let i = 0; i < 30; i++) symDistCost[i] = 8 * COST_SCALE;
  engine.setSymCosts(symLitLenCost, symDistCost);
}

// --- Iterative Optimal Block Parser (Zero-Copy WASM Tally + 4-Basin Match & Literal-First Attractors) ---

interface OptimizedBlock {
  byteStart: number;
  byteEnd: number;
  tokens: Uint32Array;
  evalInfo: BlockEval;
  litFreq: Uint32Array;
  distFreq: Uint32Array;
  extraBits: number;
}

function optimizeBlockParse(
  engine: DeflateWasmEngine,
  data: Uint8Array,
  byteStart: number,
  byteEnd: number,
  dpIters: number,
  multiStart: boolean,
  fastEval = false,
  exactTruncMode: 0 | 1 | 2 = 2,
  initLitFreq?: Uint32Array,
  initDistFreq?: Uint32Array,
  preferLitFirst = false
): OptimizedBlock {
  const rawLen = byteEnd - byteStart;
  const accLit = new Float64Array(286);
  const accDist = new Float64Array(30);
  const greedyLit = new Uint32Array(286);
  const greedyDist = new Uint32Array(30);

  let bestTokens: Uint32Array | null = null;
  let bestEval: BlockEval | null = null;
  let bestFastBits = 0x7fffffff;
  const bestLitFreq = new Uint32Array(286);
  const bestDistFreq = new Uint32Array(30);
  let bestExtra = 0;

  // Ultra-fast WASM-only comparison during DP search (zero JS runHeaderRleDp inside hot loop — saves 2.3s Docker!);
  // exact DP-RLE + Zopfli smoothing + maxBits clamping runs ONCE at the end on the winning block!
  const runAndEvalDp = (useExact: boolean): { improved: boolean; lit: Uint32Array; dist: Uint32Array } => {
    const res = engine.dpParseTally(byteStart, byteEnd, useExact);
    const quickBits = engine.evalLastDpFast(rawLen);
    if (bestTokens === null || quickBits < bestFastBits) {
      bestFastBits = quickBits;
      bestTokens = engine.copyLastTokens(res.count);
      bestLitFreq.set(res.litFreq);
      bestDistFreq.set(res.distFreq);
      bestExtra = res.extraBits;
      return { improved: true, lit: res.litFreq, dist: res.distFreq };
    }
    return { improved: false, lit: res.litFreq, dist: res.distFreq };
  };

  // O(1) i64 Ring Sparse Table RMQ makes exactTrunc=true 2.8x faster (nearly identical to DP0!), so use exactTrunc on ALL passes!
  const useExactAll = exactTruncMode >= 1;

  // Basin 1 (Primary): On Literal-First photos (preferLitFirst), start directly from block-local raw-byte histogram
  // (avoids wasting Fixed passes on every photo block!); otherwise start from Fixed + blended entropy/Huffman!
  {
    if (preferLitFirst) {
      uploadLiteralFirstCosts(engine, data, byteStart, byteEnd);
    } else {
      uploadFixedCosts(engine);
    }
    const seed = runAndEvalDp(useExactAll);
    for (let i = 0; i < 286; i++) accLit[i] = seed.lit[i];
    for (let i = 0; i < 30; i++) accDist[i] = seed.dist[i];

    const primaryIters = preferLitFirst ? Math.max(3, Math.min(5, dpIters)) : dpIters;
    let stale = 0;
    for (let it = 1; it < primaryIters; it++) {
      if (!preferLitFirst && it < primaryIters - 1 && it <= Math.max(2, primaryIters - 3) && (it & 1) === 1) {
        const curLitLens = buildHuffmanLengths(accLit, 286, 15);
        const curDistLens = buildHuffmanLengths(accDist, 30, 15);
        uploadBlendedCosts(engine, accLit, accDist, curLitLens, curDistLens);
      } else {
        const curLitLens = buildHuffmanLengths(it >= primaryIters - 1 ? bestLitFreq : accLit, 286, 15);
        const curDistLens = buildHuffmanLengths(it >= primaryIters - 1 ? bestDistFreq : accDist, 30, 15);
        uploadHuffmanCosts(engine, curLitLens, curDistLens, it >= primaryIters - 1 ? 17.0 : 15.5);
      }

      const step = runAndEvalDp(useExactAll);
      const alpha = it < 3 ? 0.45 : 0.6;
      const beta = 1 - alpha;
      for (let i = 0; i < 286; i++) accLit[i] = accLit[i] * alpha + step.lit[i] * beta;
      for (let i = 0; i < 30; i++) accDist[i] = accDist[i] * alpha + step.dist[i] * beta;

      if (step.improved) {
        stale = 0;
      } else {
        stale++;
        if (stale >= 2 && it >= 3) break;
      }
    }
  }
  const basin1Bits = bestFastBits;

  // Basin 2 (Opposite Attractor): Always probe the opposite attractor (Fixed if preferLitFirst, else block-local Literal-First!)
  if (dpIters >= 4 && rawLen >= 256) {
    const altIters = Math.max(2, Math.min(4, dpIters - 2));
    if (preferLitFirst) {
      uploadFixedCosts(engine);
    } else {
      uploadLiteralFirstCosts(engine, data, byteStart, byteEnd);
    }
    const aSeed = runAndEvalDp(useExactAll);
    const aSeedBits = engine.evalLastDpFast(rawLen);

    // Also test exact Pure-Literal (HDIST=1, 0 matches) candidate on small/medium blocks (0.01ms)
    if (!fastEval && rawLen <= 65536) {
      if (preferLitFirst) {
        rawByteHist.fill(0);
        for (let i = byteStart; i < byteEnd; i++) rawByteHist[data[i]]++;
        rawByteHist[256] = 1;
      }
      const zeroDist = new Uint32Array(30);
      const pureFast = estimateBlockBitsFast(rawByteHist, zeroDist, 0, rawLen);
      if (pureFast < bestFastBits) {
        const pureToks = new Uint32Array(rawLen);
        for (let i = 0; i < rawLen; i++) pureToks[i] = data[byteStart + i];
        bestTokens = pureToks;
        bestFastBits = pureFast;
        bestLitFreq.set(rawByteHist);
        bestDistFreq.fill(0);
        bestExtra = 0;
      }
    }

    if (aSeed.improved || aSeedBits < bestFastBits * 1.025) {
      for (let i = 0; i < 286; i++) accLit[i] = aSeed.lit[i];
      for (let i = 0; i < 30; i++) accDist[i] = aSeed.dist[i];

      let stale = 0;
      for (let it = 1; it < altIters; it++) {
        const curLitLens = buildHuffmanLengths(accLit, 286, 15);
        const curDistLens = buildHuffmanLengths(accDist, 30, 15);
        uploadHuffmanCosts(engine, curLitLens, curDistLens, it >= altIters - 1 ? 17.0 : 16.0);
        const step = runAndEvalDp(useExactAll);
        for (let i = 0; i < 286; i++) accLit[i] = accLit[i] * 0.5 + step.lit[i] * 0.5;
        for (let i = 0; i < 30; i++) accDist[i] = accDist[i] * 0.5 + step.dist[i] * 0.5;
        if (step.improved) stale = 0;
        else if (++stale >= 1 && it >= 2) break;
      }
    }
  }

  // Basins 3–4 (when multiStart): Greedy longest-match (small/extreme only) + Deterministic Zopfli-style perturbed restarts
  if (multiStart && dpIters >= 6) {
    const literalDominated = preferLitFirst ? bestFastBits >= basin1Bits * 0.99 : bestFastBits * 1.01 < basin1Bits;

    // Basin 3: Greedy longest-match seed (high-ROI only on small files <=1.1M or extreme!)
    if (!literalDominated && (engine.n <= 1_100_000 || dpIters >= 10)) {
      const greedyTok = engine.greedyParse(byteStart, byteEnd);
      const gEx = tallyTokens(greedyTok, greedyLit, greedyDist);
      const gFast = estimateBlockBitsFast(greedyLit, greedyDist, gEx, rawLen);
      if (gFast < bestFastBits) {
        bestTokens = greedyTok.slice();
        bestFastBits = gFast;
        bestLitFreq.set(greedyLit);
        bestDistFreq.set(greedyDist);
        bestExtra = gEx;
      }
      for (let i = 0; i < 286; i++) accLit[i] = greedyLit[i];
      for (let i = 0; i < 30; i++) accDist[i] = greedyDist[i];

      for (let it = 0; it < 2; it++) {
        if (it === 0) {
          uploadEntropyCosts(engine, accLit, accDist);
        } else {
          const curLitLens = buildHuffmanLengths(accLit, 286, 15);
          const curDistLens = buildHuffmanLengths(accDist, 30, 15);
          uploadHuffmanCosts(engine, curLitLens, curDistLens, 16.0);
        }
        const step = runAndEvalDp(useExactAll);
        if (it === 0 && !step.improved && engine.evalLastDpFast(rawLen) > bestFastBits * 1.012) {
          break;
        }
        for (let i = 0; i < 286; i++) accLit[i] = accLit[i] * 0.5 + step.lit[i] * 0.5;
        for (let i = 0; i < 30; i++) accDist[i] = accDist[i] * 0.5 + step.dist[i] * 0.5;
        if (!step.improved && it >= 1) break;
      }
    }

    // Basin 4: Deterministic Zopfli-style seeded frequency perturbations
    if (dpIters >= 7) {
      let rng = (0x9e3779b9 ^ (byteStart * 2654435761) ^ rawLen) >>> 0;
      if (rng === 0) rng = 0x12345678;
      const nextRand = () => {
        rng ^= rng << 13;
        rng ^= rng >>> 17;
        rng ^= rng << 5;
        return rng >>> 0;
      };

      const numPerturbs = dpIters >= 12 ? 3 : engine.n <= 1_100_000 ? 2 : 1;
      const stepsPerPerturb = 2;
      for (let p = 0; p < numPerturbs; p++) {
        for (let i = 0; i < 286; i++) {
          const base = bestLitFreq[i];
          if (base > 0) {
            const r = nextRand() & 15;
            accLit[i] = r === 0 ? Math.max(1, base * 0.5) : r === 1 ? base * 1.6 : base;
          } else {
            accLit[i] = 0;
          }
        }
        for (let i = 0; i < 30; i++) {
          const base = bestDistFreq[i];
          if (base > 0) {
            const r = nextRand() & 15;
            accDist[i] = r === 0 ? Math.max(1, base * 0.5) : r === 1 ? base * 1.6 : base;
          } else {
            accDist[i] = 0;
          }
        }
        for (let step = 0; step < stepsPerPerturb; step++) {
          const curLitLens = buildHuffmanLengths(accLit, 286, 15);
          const curDistLens = buildHuffmanLengths(accDist, 30, 15);
          uploadHuffmanCosts(engine, curLitLens, curDistLens, step === 0 ? 15.0 : 17.0);
          const res = runAndEvalDp(useExactAll);
          if (dpIters < 12 && step === 0 && !res.improved && engine.evalLastDpFast(rawLen) > bestFastBits * 1.006) {
            break;
          }
          for (let i = 0; i < 286; i++) accLit[i] = res.lit[i];
          for (let i = 0; i < 30; i++) accDist[i] = res.dist[i];
        }
      }
    }
  }

  // Exact Tail-Gap-Weighted Header-Aware Rare-Symbol & HLIT/HDIST Pruning Pass!
  if (!fastEval && dpIters >= 5 && rawLen >= 512) {
    const pLitLens = buildHuffmanLengths(bestLitFreq, 286, 15);
    const pDistLens = buildHuffmanLengths(bestDistFreq, 30, 15);

    let lastLit = 285;
    while (lastLit > 256 && bestLitFreq[lastLit] === 0) lastLit--;
    let litTailGap = 0;
    for (let i = lastLit - 1; i > 256 && bestLitFreq[i] === 0; i--) litTailGap++;

    let lastDist = 29;
    while (lastDist > 0 && bestDistFreq[lastDist] === 0) lastDist--;
    let distTailGap = 0;
    for (let i = lastDist - 1; i >= 0 && bestDistFreq[i] === 0; i--) distTailGap++;

    for (let i = 0; i < 286; i++) {
      let c = pLitLens[i] > 0 ? pLitLens[i] : 19.0;
      const f = bestLitFreq[i];
      if (f === 1) c += i === lastLit ? 10.0 + litTailGap * 2.8 : i >= 274 ? 9.0 : 5.5;
      else if (f === 2) c += i === lastLit ? 5.0 + litTailGap * 1.4 : i >= 274 ? 4.5 : 2.5;
      symLitLenCost[i] = Math.round(c * COST_SCALE);
    }
    for (let i = 0; i < 30; i++) {
      let c = pDistLens[i] > 0 ? pDistLens[i] : 19.0;
      const f = bestDistFreq[i];
      if (f === 1) c += i === lastDist ? 10.0 + distTailGap * 2.8 : i >= 22 ? 9.0 : 5.5;
      else if (f === 2) c += i === lastDist ? 5.0 + distTailGap * 1.4 : i >= 22 ? 4.5 : 2.5;
      symDistCost[i] = Math.round(c * COST_SCALE);
    }
    engine.setSymCosts(symLitLenCost, symDistCost);
    const pr = runAndEvalDp(useExactAll);
    if (pr.improved) {
      const rLitLens = buildHuffmanLengths(bestLitFreq, 286, 15);
      const rDistLens = buildHuffmanLengths(bestDistFreq, 30, 15);
      uploadHuffmanCosts(engine, rLitLens, rDistLens, 18.0);
      runAndEvalDp(useExactAll);
    }
  }

  // Final exact DP-RLE + Zopfli RLE-smoothing + maxBits clamping runs ONCE on the winning block!
  bestEval = evaluateBlockFromFreqs(bestLitFreq, bestDistFreq, bestExtra, rawLen, fastEval);

  return {
    byteStart,
    byteEnd,
    tokens: bestTokens!,
    evalInfo: bestEval!,
    litFreq: bestLitFreq,
    distFreq: bestDistFreq,
    extraBits: bestExtra,
  };
}

// Detect top structural row-transition byte offsets using 4-row-band 16-bin signed-residual L1 divergence (with mild NMS)
function findStructuralRowPeaks(data: Uint8Array, baseByte: number, byteLen: number, stride: number, maxPeaks: number): number[] {
  if (stride <= 0) return [];
  const rows = Math.floor(byteLen / stride);
  if (rows < 12) return [];
  const step = rows >= 64 ? 4 : 2;
  const nBands = Math.floor(rows / step);
  if (nBands < 3) return [];
  const sigs = new Float32Array(nBands * 16);
  const byteSampleStep = stride > 1024 ? 8 : 2;
  for (let b = 0; b < nBands; b++) {
    const start = baseByte + b * step * stride;
    const end = Math.min(baseByte + byteLen, start + step * stride);
    const off = b * 16;
    let cnt = 0;
    for (let i = start; i < end; i += byteSampleStep) {
      const v = data[i];
      const bin = v === 0 ? 0 : v === 1 ? 1 : v === 255 ? 2 : v <= 4 ? 3 : v >= 252 ? 4 : 5 + ((v * 11) >> 8);
      sigs[off + bin] += 1;
      cnt++;
    }
    const inv = 1 / Math.max(1, cnt);
    for (let k = 0; k < 16; k++) sigs[off + k] *= inv;
  }
  const scores: Array<{ b: number; bytePos: number; score: number }> = [];
  for (let b = 1; b < nBands; b++) {
    let l1 = 0;
    const o0 = (b - 1) * 16;
    const o1 = b * 16;
    for (let k = 0; k < 16; k++) l1 += Math.abs(sigs[o1 + k] - sigs[o0 + k]);
    scores.push({ b, bytePos: b * step * stride, score: l1 });
  }
  scores.sort((a, b) => (b.score !== a.score ? b.score - a.score : a.bytePos - b.bytePos));
  const out = scores.slice(0, maxPeaks).map((s) => s.bytePos);
  out.sort((a, b) => a - b);
  return out;
}

// Fast total-bit evaluation of any byteCuts partition over a token stream (< 0.5ms)
function evalByteCutsFast(tokens: Uint32Array, byteCuts: number[]): number {
  const lf = new Uint32Array(286);
  const df = new Uint32Array(30);
  let total = 0;
  let tIdx = 0;
  let bPos = 0;
  for (let bi = 0; bi < byteCuts.length - 1; bi++) {
    const bStart = byteCuts[bi];
    const bEnd = byteCuts[bi + 1];
    lf.fill(0);
    df.fill(0);
    let ex = 0;
    while (tIdx < tokens.length && bPos < bEnd) {
      const tok = tokens[tIdx++];
      if (tok < 256) {
        lf[tok]++;
        bPos++;
      } else {
        const l = tok >>> 16;
        const dM1 = tok & 0xffff;
        lf[LEN_SYM[l]]++;
        df[DIST_SYM[dM1]]++;
        ex += LEN_EX_BITS[l] + DIST_EX_BITS[dM1];
        bPos += l;
      }
    }
    lf[256] = 1;
    total += estimateBlockBitsFast(lf, df, ex, bEnd - bStart);
  }
  return total;
}

// Exact O(K^2) Global DP Block Partitioning in WASM + 2-level Arbitrary-Token Fine Zoom!
// Solves A-B-A screenshot islands globally (where greedy binary splitting fails!).
function findOptimalBlockSplitsDP(
  engine: DeflateWasmEngine,
  data: Uint8Array,
  baseByte: number,
  tokens: Uint32Array,
  totalBytes: number,
  maxK: number,
  stride: number,
  fineZoom: boolean
): number[] {
  const T = tokens.length;
  if (T < 256 || totalBytes < 4096) return [0, totalBytes];

  const Kcap = Math.min(120, Math.max(16, maxK));
  const halfK = Kcap >>> 1;
  const peakBytes = findStructuralRowPeaks(data, baseByte, totalBytes, stride, halfK);
  const tokStep = Math.max(1, Math.floor(T / (peakBytes.length > 0 ? halfK : Kcap)));

  const cpTokIdx: number[] = [0];
  const cpBytePos: number[] = [0];
  let bytePos = 0;
  let pIdx = 0;
  let nextTok = tokStep;

  for (let i = 0; i < T; i++) {
    const tok = tokens[i];
    bytePos += tok < 256 ? 1 : (tok >>> 16);
    let take = false;
    while (pIdx < peakBytes.length && peakBytes[pIdx] <= bytePos) {
      take = true;
      pIdx++;
    }
    if (i + 1 >= nextTok) {
      take = true;
      while (nextTok <= i + 1) nextTok += tokStep;
    }
    if (take && i + 1 < T && cpTokIdx.length < Kcap) {
      if (i + 1 > cpTokIdx[cpTokIdx.length - 1] && bytePos > cpBytePos[cpBytePos.length - 1]) {
        cpTokIdx.push(i + 1);
        cpBytePos.push(bytePos);
      }
    }
  }
  cpTokIdx.push(T);
  cpBytePos.push(totalBytes);

  const K = cpTokIdx.length - 1;
  if (K < 2) return [0, totalBytes];

  const litPref = new Uint32Array((K + 1) * 286);
  const distPref = new Uint32Array((K + 1) * 30);
  const extraPref = new Uint32Array(K + 1);

  const curLit = new Uint32Array(286);
  const curDist = new Uint32Array(30);
  let curExtra = 0;

  for (let c = 0; c < K; c++) {
    const t0 = cpTokIdx[c];
    const t1 = cpTokIdx[c + 1];
    for (let i = t0; i < t1; i++) {
      const tok = tokens[i];
      if (tok < 256) {
        curLit[tok]++;
      } else {
        const len = tok >>> 16;
        const dM1 = tok & 0xffff;
        curLit[LEN_SYM[len]]++;
        curDist[DIST_SYM[dM1]]++;
        curExtra += LEN_EX_BITS[len] + DIST_EX_BITS[dM1];
      }
    }
    litPref.set(curLit, (c + 1) * 286);
    distPref.set(curDist, (c + 1) * 30);
    extraPref[c + 1] = curExtra;
  }

  // Exact O(K^2) Shortest-Path DP completely inside WASM (~15ms even for K=96!)
  const cuts = engine.solveBlockPartitionDP(K, litPref, distPref, extraPref, cpBytePos, 24);
  const tokCuts = cuts.map((c) => cpTokIdx[c]);
  const byteCuts = cuts.map((c) => cpBytePos[c]);

  // 2-level Arbitrary-Token Fine Zoom around every interior cut!
  if (fineZoom && tokCuts.length > 2) {
    const lLit = new Uint32Array(286);
    const lDist = new Uint32Array(30);
    const rLit = new Uint32Array(286);
    const rDist = new Uint32Array(30);

    for (let ci = 1; ci < tokCuts.length - 1; ci++) {
      const cpLeft = Math.max(cuts[ci - 1], cuts[ci] - 1);
      const cpRight = Math.min(cuts[ci + 1], cuts[ci] + 1);
      const winStart = cpTokIdx[cpLeft];
      const winEnd = cpTokIdx[cpRight];
      if (winEnd - winStart <= 16) continue;

      const blkLeftTok = tokCuts[ci - 1];
      const blkRightTok = tokCuts[ci + 1];
      const blkLeftByte = byteCuts[ci - 1];
      const blkRightByte = byteCuts[ci + 1];
      const winLen = winEnd - winStart;

      const baseLLit = new Uint32Array(286);
      const baseLDist = new Uint32Array(30);
      let baseLEx = 0;
      const baseRLit = new Uint32Array(286);
      const baseRDist = new Uint32Array(30);
      let baseREx = 0;

      if (blkLeftTok === cpTokIdx[cuts[ci - 1]] && blkRightTok === cpTokIdx[cuts[ci + 1]]) {
        const offA = cuts[ci - 1] * 286;
        const offWL = cpLeft * 286;
        const offWR = cpRight * 286;
        const offB = cuts[ci + 1] * 286;
        for (let s = 0; s < 286; s++) {
          baseLLit[s] = litPref[offWL + s] - litPref[offA + s];
          baseRLit[s] = litPref[offB + s] - litPref[offWR + s];
        }
        const dA = cuts[ci - 1] * 30;
        const dWL = cpLeft * 30;
        const dWR = cpRight * 30;
        const dB = cuts[ci + 1] * 30;
        for (let d = 0; d < 30; d++) {
          baseLDist[d] = distPref[dWL + d] - distPref[dA + d];
          baseRDist[d] = distPref[dB + d] - distPref[dWR + d];
        }
        baseLEx = extraPref[cpLeft] - extraPref[cuts[ci - 1]];
        baseREx = extraPref[cuts[ci + 1]] - extraPref[cpRight];
      } else {
        for (let i = blkLeftTok; i < winStart; i++) {
          const tok = tokens[i];
          if (tok < 256) baseLLit[tok]++;
          else {
            const l = tok >>> 16;
            const dM1 = tok & 0xffff;
            baseLLit[LEN_SYM[l]]++;
            baseLDist[DIST_SYM[dM1]]++;
            baseLEx += LEN_EX_BITS[l] + DIST_EX_BITS[dM1];
          }
        }
        for (let i = winEnd; i < blkRightTok; i++) {
          const tok = tokens[i];
          if (tok < 256) baseRLit[tok]++;
          else {
            const l = tok >>> 16;
            const dM1 = tok & 0xffff;
            baseRLit[LEN_SYM[l]]++;
            baseRDist[DIST_SYM[dM1]]++;
            baseREx += LEN_EX_BITS[l] + DIST_EX_BITS[dM1];
          }
        }
      }

      const winBytes = new Int32Array(winLen + 1);
      winBytes[0] = cpBytePos[cpLeft];
      let bp = winBytes[0];
      for (let k = 0; k < winLen; k++) {
        const tok = tokens[winStart + k];
        bp += tok < 256 ? 1 : (tok >>> 16);
        winBytes[k + 1] = bp;
      }

      const totWinLit = new Uint32Array(286);
      const totWinDist = new Uint32Array(30);
      let totWinEx = 0;
      for (let k = 0; k < winLen; k++) {
        const tok = tokens[winStart + k];
        if (tok < 256) totWinLit[tok]++;
        else {
          const l = tok >>> 16;
          const dM1 = tok & 0xffff;
          totWinLit[LEN_SYM[l]]++;
          totWinDist[DIST_SYM[dM1]]++;
          totWinEx += LEN_EX_BITS[l] + DIST_EX_BITS[dM1];
        }
      }

      let lo = 0;
      let hi = winLen;
      let bestK = tokCuts[ci] - winStart;
      let bestCost = 1e18;

      for (let zoom = 0; zoom < 2; zoom++) {
        const numProbes = zoom === 0 ? 16 : 12;
        const step = Math.max(1, Math.floor((hi - lo) / numProbes));
        lLit.set(baseLLit);
        lDist.set(baseLDist);
        let lEx = baseLEx;
        for (let s = 0; s < 286; s++) rLit[s] = baseRLit[s] + totWinLit[s];
        for (let d = 0; d < 30; d++) rDist[d] = baseRDist[d] + totWinDist[d];
        let rEx = baseREx + totWinEx;

        let nextProbe = lo;
        for (let k = 0; k <= hi; k++) {
          if (k === nextProbe && k > 0 && k < winLen) {
            lLit[256] = 1;
            rLit[256] = 1;
            const cutByte = winBytes[k];
            const c =
              estimateBlockBitsFast(lLit, lDist, lEx, cutByte - blkLeftByte) +
              estimateBlockBitsFast(rLit, rDist, rEx, blkRightByte - cutByte);
            if (c < bestCost) {
              bestCost = c;
              bestK = k;
            }
            nextProbe += step;
          } else if (k === nextProbe) {
            nextProbe += step;
          }
          if (k < hi) {
            const tok = tokens[winStart + k];
            if (tok < 256) {
              lLit[tok]++;
              rLit[tok]--;
            } else {
              const l = tok >>> 16;
              const dM1 = tok & 0xffff;
              const ls = LEN_SYM[l];
              const ds = DIST_SYM[dM1];
              const ex = LEN_EX_BITS[l] + DIST_EX_BITS[dM1];
              lLit[ls]++;
              rLit[ls]--;
              lDist[ds]++;
              rDist[ds]--;
              lEx += ex;
              rEx -= ex;
            }
          }
        }
        lo = Math.max(1, bestK - step);
        hi = Math.min(winLen - 1, bestK + step);
        if (hi - lo <= 8) break;
      }

      if (bestK > 0 && bestK < winLen) {
        const newTok = winStart + bestK;
        const newByte = winBytes[bestK];
        if (newTok > tokCuts[ci - 1] && newTok < tokCuts[ci + 1] && newByte > byteCuts[ci - 1] && newByte < byteCuts[ci + 1]) {
          tokCuts[ci] = newTok;
          byteCuts[ci] = newByte;
        }
      }
    }
  }

  return byteCuts;
}

// --- Arbitrary-Token Multi-Scale Dynamic Block Splitting (Fast Greedy for fast-screen) ---

function findOptimalBlockSplits(
  tokens: Uint32Array,
  totalBytes: number,
  splitMaxBlocks: number,
  stride: number,
  fineZoom: boolean
): number[] {
  const T = tokens.length;
  if (splitMaxBlocks <= 1 || T < 256 || totalBytes < 4096) {
    return [0, totalBytes];
  }

  // Build hybrid checkpoint grid combining EVERY scanline row (up to 720) AND uniform token quantiles
  const useRows = stride > 0 && totalBytes >= stride * 8;
  const numRows = useRows ? Math.floor(totalBytes / stride) : 0;
  const rowStep = useRows ? Math.max(1, Math.ceil(numRows / 720)) : 0;
  const tokStep = Math.max(1, Math.floor(T / 400));

  const cpTokIdx: number[] = [0];
  const cpBytePos: number[] = [0];

  let bytePos = 0;
  let nextRowByte = useRows ? rowStep * stride : 0x7fffffff;
  let nextTok = tokStep;

  for (let i = 0; i < T; i++) {
    const tok = tokens[i];
    const len = tok < 256 ? 1 : (tok >>> 16);
    bytePos += len;
    if (i + 1 < T && (bytePos >= nextRowByte || i + 1 >= nextTok)) {
      if (i + 1 > cpTokIdx[cpTokIdx.length - 1] && bytePos > cpBytePos[cpBytePos.length - 1]) {
        cpTokIdx.push(i + 1);
        cpBytePos.push(bytePos);
      }
      while (nextRowByte <= bytePos) nextRowByte += rowStep * stride;
      while (nextTok <= i + 1) nextTok += tokStep;
    }
  }
  cpTokIdx.push(T);
  cpBytePos.push(totalBytes);

  const K = cpTokIdx.length - 1;
  if (K < 2) return [0, totalBytes];

  // Build prefix sums over checkpoints
  const litPref = new Uint32Array((K + 1) * 286);
  const distPref = new Uint32Array((K + 1) * 30);
  const extraPref = new Uint32Array(K + 1);

  const curLit = new Uint32Array(286);
  const curDist = new Uint32Array(30);
  let curExtra = 0;

  for (let c = 0; c < K; c++) {
    const t0 = cpTokIdx[c];
    const t1 = cpTokIdx[c + 1];
    for (let i = t0; i < t1; i++) {
      const tok = tokens[i];
      if (tok < 256) {
        curLit[tok]++;
      } else {
        const len = tok >>> 16;
        const dM1 = tok & 0xffff;
        curLit[LEN_SYM[len]]++;
        curDist[DIST_SYM[dM1]]++;
        curExtra += LEN_EX_BITS[len] + DIST_EX_BITS[dM1];
      }
    }
    litPref.set(curLit, (c + 1) * 286);
    distPref.set(curDist, (c + 1) * 30);
    extraPref[c + 1] = curExtra;
  }

  const subLit = new Uint32Array(286);
  const subDist = new Uint32Array(30);
  const costCache = new Map<number, number>();

  const intervalCost = (a: number, b: number): number => {
    const key = a * 65536 + b;
    const cached = costCache.get(key);
    if (cached !== undefined) return cached;
    const offA = a * 286;
    const offB = b * 286;
    for (let i = 0; i < 286; i++) subLit[i] = litPref[offB + i] - litPref[offA + i];
    subLit[256] = 1;
    const dOffA = a * 30;
    const dOffB = b * 30;
    for (let i = 0; i < 30; i++) subDist[i] = distPref[dOffB + i] - distPref[dOffA + i];
    const ex = extraPref[b] - extraPref[a];
    const rawLen = cpBytePos[b] - cpBytePos[a];
    const bits = estimateBlockBitsFast(subLit, subDist, ex, rawLen);
    costCache.set(key, bits);
    return bits;
  };

  // Multi-probe coarse scan + zoom to find optimal cut in (a, b)
  const findBestCut = (a: number, b: number): { cut: number; gain: number } => {
    if (b - a < 2) return { cut: -1, gain: 0 };
    const whole = intervalCost(a, b);
    let bestCut = -1;
    let bestSplitCost = whole;

    const span = b - a;
    if (span <= 24) {
      for (let c = a + 1; c < b; c++) {
        const sc = intervalCost(a, c) + intervalCost(c, b);
        if (sc < bestSplitCost) {
          bestSplitCost = sc;
          bestCut = c;
        }
      }
    } else {
      const step = Math.max(2, Math.floor(span / 32));
      let top1C = -1;
      let top1V = 1e18;
      let top2C = -1;
      let top2V = 1e18;

      for (let c = a + step; c < b; c += step) {
        const sc = intervalCost(a, c) + intervalCost(c, b);
        if (sc < top1V) {
          top2V = top1V;
          top2C = top1C;
          top1V = sc;
          top1C = c;
        } else if (sc < top2V) {
          top2V = sc;
          top2C = c;
        }
        if (sc < bestSplitCost) {
          bestSplitCost = sc;
          bestCut = c;
        }
      }

      const refineAround = (center: number) => {
        if (center < 0) return;
        let lo = Math.max(a + 1, center - step);
        let hi = Math.min(b - 1, center + step);
        let s = Math.max(1, step >>> 2);
        while (s >= 1) {
          let localBest = center;
          for (let c = lo; c <= hi; c += s) {
            const sc = intervalCost(a, c) + intervalCost(c, b);
            if (sc < bestSplitCost) {
              bestSplitCost = sc;
              bestCut = c;
              localBest = c;
            }
          }
          if (s === 1) break;
          lo = Math.max(a + 1, localBest - s);
          hi = Math.min(b - 1, localBest + s);
          s = s >>> 1;
        }
      };

      refineAround(top1C);
      refineAround(top2C);
    }

    return { cut: bestCut, gain: whole - bestSplitCost };
  };

  interface Seg {
    a: number;
    b: number;
    cut: number;
    gain: number;
  }

  const init = findBestCut(0, K);
  const segs: Seg[] = [{ a: 0, b: K, cut: init.cut, gain: init.gain }];

  while (segs.length < splitMaxBlocks) {
    let bestIdx = -1;
    let bestGain = 24;
    for (let i = 0; i < segs.length; i++) {
      if (segs[i].cut > 0 && segs[i].gain > bestGain) {
        bestGain = segs[i].gain;
        bestIdx = i;
      }
    }
    if (bestIdx < 0) break;

    const s = segs[bestIdx];
    const leftBest = findBestCut(s.a, s.cut);
    const rightBest = findBestCut(s.cut, s.b);
    segs.splice(
      bestIdx,
      1,
      { a: s.a, b: s.cut, cut: leftBest.cut, gain: leftBest.gain },
      { a: s.cut, b: s.b, cut: rightBest.cut, gain: rightBest.gain }
    );
  }

  const cuts: number[] = [0];
  for (const s of segs) cuts.push(s.b);

  // Coordinate-descent boundary shift on checkpoint grid
  for (let pass = 0; pass < 2; pass++) {
    let changed = false;
    for (let i = 1; i < cuts.length - 1; i++) {
      const a = cuts[i - 1];
      const b = cuts[i + 1];
      let bestC = cuts[i];
      let bestV = intervalCost(a, bestC) + intervalCost(bestC, b);
      const lo = Math.max(a + 1, bestC - 10);
      const hi = Math.min(b - 1, bestC + 10);
      for (let c = lo; c <= hi; c++) {
        if (c === bestC) continue;
        const v = intervalCost(a, c) + intervalCost(c, b);
        if (v < bestV) {
          bestV = v;
          bestC = c;
        }
      }
      if (bestC !== cuts[i]) {
        cuts[i] = bestC;
        changed = true;
      }
    }
    if (!changed) break;
  }

  // Adjacent merge pass on checkpoint grid
  let merged = true;
  while (merged && cuts.length > 2) {
    merged = false;
    for (let i = 1; i < cuts.length - 1; i++) {
      const a = cuts[i - 1];
      const c = cuts[i];
      const b = cuts[i + 1];
      if (intervalCost(a, b) <= intervalCost(a, c) + intervalCost(c, b)) {
        cuts.splice(i, 1);
        merged = true;
        break;
      }
    }
  }

  // Convert checkpoint cuts to exact token indices & byte positions
  const tokCuts = cuts.map((c) => cpTokIdx[c]);
  const byteCuts = cuts.map((c) => cpBytePos[c]);

  // Arbitrary-token fine zoom: refine every interior cut between adjacent checkpoints down to exact token index!
  if (fineZoom && tokCuts.length > 2) {
    const lLit = new Uint32Array(286);
    const lDist = new Uint32Array(30);
    const rLit = new Uint32Array(286);
    const rDist = new Uint32Array(30);

    for (let ci = 1; ci < tokCuts.length - 1; ci++) {
      const cpLeft = Math.max(cuts[ci - 1], cuts[ci] - 1);
      const cpRight = Math.min(cuts[ci + 1], cuts[ci] + 1);
      const winStart = cpTokIdx[cpLeft];
      const winEnd = cpTokIdx[cpRight];
      if (winEnd - winStart <= 16) continue;

      const blkLeftTok = tokCuts[ci - 1];
      const blkRightTok = tokCuts[ci + 1];
      const blkLeftByte = byteCuts[ci - 1];
      const blkRightByte = byteCuts[ci + 1];

      // Precompute base histograms for [blkLeftTok .. winStart) and [winEnd .. blkRightTok)
      // plus cumulative bytes inside [winStart .. winEnd]
      const winLen = winEnd - winStart;
      const baseLLit = new Uint32Array(286);
      const baseLDist = new Uint32Array(30);
      let baseLEx = 0;
      const baseRLit = new Uint32Array(286);
      const baseRDist = new Uint32Array(30);
      let baseREx = 0;

      // Use checkpoint prefix sums for the bulk outside [winStart..winEnd] when aligned, else direct scan
      const offA = cuts[ci - 1] * 286;
      const offWL = cpLeft * 286;
      const offWR = cpRight * 286;
      const offB = cuts[ci + 1] * 286;
      if (blkLeftTok === cpTokIdx[cuts[ci - 1]] && blkRightTok === cpTokIdx[cuts[ci + 1]]) {
        for (let s = 0; s < 286; s++) {
          baseLLit[s] = litPref[offWL + s] - litPref[offA + s];
          baseRLit[s] = litPref[offB + s] - litPref[offWR + s];
        }
        const dA = cuts[ci - 1] * 30;
        const dWL = cpLeft * 30;
        const dWR = cpRight * 30;
        const dB = cuts[ci + 1] * 30;
        for (let d = 0; d < 30; d++) {
          baseLDist[d] = distPref[dWL + d] - distPref[dA + d];
          baseRDist[d] = distPref[dB + d] - distPref[dWR + d];
        }
        baseLEx = extraPref[cpLeft] - extraPref[cuts[ci - 1]];
        baseREx = extraPref[cuts[ci + 1]] - extraPref[cpRight];
      } else {
        for (let i = blkLeftTok; i < winStart; i++) {
          const tok = tokens[i];
          if (tok < 256) baseLLit[tok]++;
          else {
            const l = tok >>> 16;
            const dM1 = tok & 0xffff;
            baseLLit[LEN_SYM[l]]++;
            baseLDist[DIST_SYM[dM1]]++;
            baseLEx += LEN_EX_BITS[l] + DIST_EX_BITS[dM1];
          }
        }
        for (let i = winEnd; i < blkRightTok; i++) {
          const tok = tokens[i];
          if (tok < 256) baseRLit[tok]++;
          else {
            const l = tok >>> 16;
            const dM1 = tok & 0xffff;
            baseRLit[LEN_SYM[l]]++;
            baseRDist[DIST_SYM[dM1]]++;
            baseREx += LEN_EX_BITS[l] + DIST_EX_BITS[dM1];
          }
        }
      }

      // Compute total window frequencies & byte offsets for fast incremental sliding
      const winBytes = new Int32Array(winLen + 1);
      winBytes[0] = cpBytePos[cpLeft];
      let bp = winBytes[0];
      for (let k = 0; k < winLen; k++) {
        const tok = tokens[winStart + k];
        bp += tok < 256 ? 1 : (tok >>> 16);
        winBytes[k + 1] = bp;
      }

      // Evaluate 16 evenly spaced arbitrary-token probes inside [winStart..winEnd] via a single left-to-right sweep!
      let lo = 0;
      let hi = winLen;
      let bestK = tokCuts[ci] - winStart;
      let bestCost = 1e18;

      // Total window tally so right = baseR + totalWin - prefix(k)
      const totWinLit = new Uint32Array(286);
      const totWinDist = new Uint32Array(30);
      let totWinEx = 0;
      for (let k = 0; k < winLen; k++) {
        const tok = tokens[winStart + k];
        if (tok < 256) totWinLit[tok]++;
        else {
          const l = tok >>> 16;
          const dM1 = tok & 0xffff;
          totWinLit[LEN_SYM[l]]++;
          totWinDist[DIST_SYM[dM1]]++;
          totWinEx += LEN_EX_BITS[l] + DIST_EX_BITS[dM1];
        }
      }

      // 2-level zoom sweep (16 probes -> zoom 8x -> 12 probes)
      for (let zoom = 0; zoom < 2; zoom++) {
        const numProbes = zoom === 0 ? 16 : 12;
        const step = Math.max(1, Math.floor((hi - lo) / numProbes));
        // Sweep incrementally from 0 to hi
        lLit.set(baseLLit);
        lDist.set(baseLDist);
        let lEx = baseLEx;
        for (let s = 0; s < 286; s++) rLit[s] = baseRLit[s] + totWinLit[s];
        for (let d = 0; d < 30; d++) rDist[d] = baseRDist[d] + totWinDist[d];
        let rEx = baseREx + totWinEx;

        let nextProbe = lo;
        for (let k = 0; k <= hi; k++) {
          if (k === nextProbe && k > 0 && k < winLen) {
            lLit[256] = 1;
            rLit[256] = 1;
            const cutByte = winBytes[k];
            const c =
              estimateBlockBitsFast(lLit, lDist, lEx, cutByte - blkLeftByte) +
              estimateBlockBitsFast(rLit, rDist, rEx, blkRightByte - cutByte);
            if (c < bestCost) {
              bestCost = c;
              bestK = k;
            }
            nextProbe += step;
          } else if (k === nextProbe) {
            nextProbe += step;
          }
          if (k < hi) {
            const tok = tokens[winStart + k];
            if (tok < 256) {
              lLit[tok]++;
              rLit[tok]--;
            } else {
              const l = tok >>> 16;
              const dM1 = tok & 0xffff;
              const ls = LEN_SYM[l];
              const ds = DIST_SYM[dM1];
              const ex = LEN_EX_BITS[l] + DIST_EX_BITS[dM1];
              lLit[ls]++;
              rLit[ls]--;
              lDist[ds]++;
              rDist[ds]--;
              lEx += ex;
              rEx -= ex;
            }
          }
        }
        lo = Math.max(1, bestK - step);
        hi = Math.min(winLen - 1, bestK + step);
        if (hi - lo <= 8) break;
      }

      if (bestK > 0 && bestK < winLen) {
        const newTok = winStart + bestK;
        const newByte = winBytes[bestK];
        if (newTok > tokCuts[ci - 1] && newTok < tokCuts[ci + 1] && newByte > byteCuts[ci - 1] && newByte < byteCuts[ci + 1]) {
          tokCuts[ci] = newTok;
          byteCuts[ci] = newByte;
        }
      }
    }
  }

  return byteCuts;
}

// --- Bitstream Writer & Adler-32 ---

class BitWriter {
  buf: Uint8Array;
  bytePos = 0;
  bitBuf = 0;
  bitCount = 0;

  constructor(cap = 4096) {
    this.buf = new Uint8Array(cap);
  }

  get totalBits(): number {
    return this.bytePos * 8 + this.bitCount;
  }

  private ensure(extraBytes: number): void {
    const need = this.bytePos + extraBytes + 8;
    if (need <= this.buf.length) return;
    let cap = this.buf.length;
    while (cap < need) cap *= 2;
    const next = new Uint8Array(cap);
    next.set(this.buf.subarray(0, this.bytePos));
    this.buf = next;
  }

  writeBits(val: number, nBits: number): void {
    this.bitBuf |= val << this.bitCount;
    this.bitCount += nBits;
    if (this.bitCount >= 16) {
      this.ensure(4);
      while (this.bitCount >= 8) {
        this.buf[this.bytePos++] = this.bitBuf & 0xff;
        this.bitBuf >>>= 8;
        this.bitCount -= 8;
      }
    }
  }

  alignToByte(): void {
    this.ensure(2);
    while (this.bitCount > 0) {
      this.buf[this.bytePos++] = this.bitBuf & 0xff;
      this.bitBuf >>>= 8;
      this.bitCount = Math.max(0, this.bitCount - 8);
    }
    this.bitBuf = 0;
    this.bitCount = 0;
  }

  writeByteAligned(b: number): void {
    this.ensure(1);
    this.buf[this.bytePos++] = b & 0xff;
  }

  writeBytesAligned(src: Uint8Array, start: number, len: number): void {
    this.ensure(len);
    this.buf.set(src.subarray(start, start + len), this.bytePos);
    this.bytePos += len;
  }

  finish(): Uint8Array {
    this.alignToByte();
    return this.buf.subarray(0, this.bytePos);
  }
}

function adler32(data: Uint8Array): number {
  let s1 = 1;
  let s2 = 0;
  const n = data.length;
  let i = 0;
  while (i < n) {
    const end = Math.min(n, i + 5552);
    while (i < end) {
      s1 += data[i++];
      s2 += s1;
    }
    s1 %= 65521;
    s2 %= 65521;
  }
  return ((s2 << 16) | s1) >>> 0;
}

function emitBlock(
  bw: BitWriter,
  data: Uint8Array,
  blk: OptimizedBlock,
  isFinal: boolean
): void {
  const rawLen = blk.byteEnd - blk.byteStart;
  const exactStoredBits = storedBlockBits(rawLen, bw.totalBits);
  const useStored = exactStoredBits < blk.evalInfo.totalBits || blk.evalInfo.mode === 0;

  if (useStored) {
    if (rawLen === 0) {
      bw.writeBits(isFinal ? 1 : 0, 1);
      bw.writeBits(0, 2);
      bw.alignToByte();
      bw.writeByteAligned(0);
      bw.writeByteAligned(0);
      bw.writeByteAligned(0xff);
      bw.writeByteAligned(0xff);
      return;
    }
    let pos = blk.byteStart;
    while (pos < blk.byteEnd) {
      const chunkLen = Math.min(65535, blk.byteEnd - pos);
      const chunkFinal = isFinal && pos + chunkLen === blk.byteEnd;
      bw.writeBits(chunkFinal ? 1 : 0, 1);
      bw.writeBits(0, 2);
      bw.alignToByte();
      const nlen = (~chunkLen) & 0xffff;
      bw.writeByteAligned(chunkLen & 0xff);
      bw.writeByteAligned((chunkLen >>> 8) & 0xff);
      bw.writeByteAligned(nlen & 0xff);
      bw.writeByteAligned((nlen >>> 8) & 0xff);
      bw.writeBytesAligned(data, pos, chunkLen);
      pos += chunkLen;
    }
    return;
  }

  const tokens = blk.tokens;
  if (blk.evalInfo.mode === 1) {
    bw.writeBits(isFinal ? 1 : 0, 1);
    bw.writeBits(1, 2);
    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (tok < 256) {
        bw.writeBits(FIXED_LIT_CODES[tok], FIXED_LIT_LENS[tok]);
      } else {
        const len = tok >>> 16;
        const dM1 = tok & 0xffff;
        const lSym = LEN_SYM[len];
        bw.writeBits(FIXED_LIT_CODES[lSym], FIXED_LIT_LENS[lSym]);
        const lEx = LEN_EX_BITS[len];
        if (lEx > 0) bw.writeBits(LEN_EX_VAL[len], lEx);
        const dSym = DIST_SYM[dM1];
        bw.writeBits(FIXED_DIST_CODES[dSym], 5);
        const dEx = DIST_EX_BITS[dM1];
        if (dEx > 0) bw.writeBits(DIST_EX_VAL[dM1], dEx);
      }
    }
    bw.writeBits(FIXED_LIT_CODES[256], FIXED_LIT_LENS[256]);
    return;
  }

  const litLens = blk.evalInfo.litLens!;
  const distLens = blk.evalInfo.distLens!;
  const hdr = blk.evalInfo.header!;
  const litCodes = buildCanonicalCodes(litLens, 15);
  const distCodes = buildCanonicalCodes(distLens, 15);
  const clCodes = buildCanonicalCodes(hdr.clLens, 7);

  bw.writeBits(isFinal ? 1 : 0, 1);
  bw.writeBits(2, 2);
  bw.writeBits(hdr.numLitLen - 257, 5);
  bw.writeBits(hdr.numDist - 1, 5);
  bw.writeBits(hdr.numCL - 4, 4);

  for (let i = 0; i < hdr.numCL; i++) {
    bw.writeBits(hdr.clLens[CL_ORDER[i]], 3);
  }
  for (let i = 0; i < hdr.rleCount; i++) {
    const sym = hdr.rleSyms[i];
    bw.writeBits(clCodes[sym], hdr.clLens[sym]);
    const eb = hdr.rleExBits[i];
    if (eb > 0) bw.writeBits(hdr.rleExVal[i], eb);
  }

  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok < 256) {
      bw.writeBits(litCodes[tok], litLens[tok]);
    } else {
      const len = tok >>> 16;
      const dM1 = tok & 0xffff;
      const lSym = LEN_SYM[len];
      bw.writeBits(litCodes[lSym], litLens[lSym]);
      const lEx = LEN_EX_BITS[len];
      if (lEx > 0) bw.writeBits(LEN_EX_VAL[len], lEx);
      const dSym = DIST_SYM[dM1];
      bw.writeBits(distCodes[dSym], distLens[dSym]);
      const dEx = DIST_EX_BITS[dM1];
      if (dEx > 0) bw.writeBits(DIST_EX_VAL[dM1], dEx);
    }
  }
  bw.writeBits(litCodes[256], litLens[256]);
}

// --- Preset Defaults & Public Entrypoint ---

function resolveOptions(opts?: DeflateOptions): {
  btDepth: number;
  dpIters: number;
  splitMaxBlocks: number;
  multiStart: boolean;
  stride: number;
  bpp: number;
  niceLen: number;
  exactTruncMode: 0 | 1 | 2;
  fineZoom: boolean;
  isFastScreen: boolean;
} {
  const level = opts?.level ?? 'medium';
  let btDepth = 128;
  let dpIters = 5;
  let splitMaxBlocks = 32;
  let multiStart = false;
  let niceLen = 258;
  let exactTruncMode: 0 | 1 | 2 = 1;
  let fineZoom = true;
  let isFastScreen = false;

  if (level === 'fast') {
    btDepth = 20;
    dpIters = 2;
    splitMaxBlocks = 8;
    multiStart = false;
    niceLen = 96;
    exactTruncMode = 0;
    fineZoom = false;
    isFastScreen = true;
  } else if (level === 'medium') {
    btDepth = 128;
    dpIters = 5;
    splitMaxBlocks = 32;
    multiStart = false;
    niceLen = 258;
    exactTruncMode = 1;
    fineZoom = true;
  } else if (level === 'deep') {
    btDepth = 256;
    dpIters = 7;
    splitMaxBlocks = 48;
    multiStart = true;
    niceLen = 258;
    exactTruncMode = 1;
    fineZoom = true;
  } else if (level === 'extreme') {
    btDepth = 512;
    dpIters = 14;
    splitMaxBlocks = 64;
    multiStart = true;
    niceLen = 258;
    exactTruncMode = 1;
    fineZoom = true;
  }

  if (opts?.maxChain !== undefined) {
    btDepth = Math.min(512, Math.max(16, opts.maxChain));
  }
  if (opts?.dpIters !== undefined && opts.dpIters >= 4) {
    isFastScreen = false;
  }

  return {
    btDepth,
    dpIters: opts?.dpIters ?? dpIters,
    splitMaxBlocks: opts?.splitMaxBlocks ?? splitMaxBlocks,
    multiStart: opts?.multiStart ?? multiStart,
    stride: opts?.stride ?? 0,
    bpp: opts?.bpp ?? 0,
    niceLen,
    exactTruncMode,
    fineZoom,
    isFastScreen,
  };
}

export function deflateZlib(data: Uint8Array, opts?: DeflateOptions): DeflateResult {
  const n = data.length;
  const cfg = resolveOptions(opts);

  if (n === 0) {
    const out = new Uint8Array([0x78, 0x01, 0x03, 0x00, 0x00, 0x00, 0x00, 0x01]);
    const litCosts = new Uint16Array(256);
    litCosts.fill(8 * 256);
    return { zlib: out, rawDeflateBytes: 2, litCosts };
  }

  const engine = getSharedDeflateWasm();
  activeWasmEngine = engine;
  engine.initStaticTables(LEN_SYM, LEN_EX_BITS, DIST_SYM, DIST_EX_BITS, FIXED_LIT_LENS, CL_ORDER);
  engine.prepareInput(data, cfg.btDepth, cfg.stride, cfg.bpp, cfg.niceLen);

  let blocks: OptimizedBlock[];

  if (cfg.splitMaxBlocks <= 1 || n < 4096) {
    blocks = [optimizeBlockParse(engine, data, 0, n, cfg.dpIters, cfg.multiStart, cfg.isFastScreen, cfg.exactTruncMode)];
  } else if (cfg.isFastScreen) {
    // Ultra-snappy fast screening path: check Fixed + Literal-First (when residual-skewed!) -> 8-block split -> direct slice!
    let wholeInit = optimizeBlockParse(engine, data, 0, n, cfg.dpIters, false, true, 0);
    // Strided sample check: if filtered residual photo stream (>25% in {0,1,255} AND not already ultra-flat),
    // also test 1 fast Literal-First pass (~60ms!) so Z_FILTERED winners (e.g. i006) rank accurately!
    if (wholeInit.evalInfo.totalBits * 4 > n) {
      let smallRes = 0;
      const sampleStep = Math.max(1, n >>> 12);
      let sampleCnt = 0;
      for (let i = 0; i < n; i += sampleStep) {
        const v = data[i];
        if (v === 0 || v === 1 || v === 255) smallRes++;
        sampleCnt++;
      }
      if (smallRes * 4 > sampleCnt) {
        uploadLiteralFirstCosts(engine, data, 0, n);
        const lRes = engine.dpParseTally(0, n, false);
        const lBits = engine.evalLastDpFast(n);
        if (lBits < wholeInit.evalInfo.totalBits) {
          const lLitLens = buildHuffmanLengths(lRes.litFreq, 286, 15);
          const lDistLens = buildHuffmanLengths(lRes.distFreq, 30, 15);
          uploadHuffmanCosts(engine, lLitLens, lDistLens, 16.5);
          const lRes2 = engine.dpParseTally(0, n, false);
          const ev2 = evaluateBlockFromFreqs(lRes2.litFreq, lRes2.distFreq, lRes2.extraBits, n, true);
          if (ev2.totalBits < wholeInit.evalInfo.totalBits) {
            wholeInit = {
              byteStart: 0,
              byteEnd: n,
              tokens: engine.copyLastTokens(lRes2.count),
              evalInfo: ev2,
              litFreq: lRes2.litFreq.slice(),
              distFreq: lRes2.distFreq.slice(),
              extraBits: lRes2.extraBits,
            };
          }
        }
      }
    }
    const byteCuts = findOptimalBlockSplitsDP(engine, data, 0, wholeInit.tokens, n, 16, cfg.stride, false);
    if (byteCuts.length <= 2) {
      blocks = [wholeInit];
    } else {
      blocks = [];
      const toks = wholeInit.tokens;
      let tIdx = 0;
      let bPos = 0;
      for (let bi = 0; bi < byteCuts.length - 1; bi++) {
        const bStart = byteCuts[bi];
        const bEnd = byteCuts[bi + 1];
        const tStart = tIdx;
        while (tIdx < toks.length && bPos < bEnd) {
          const tok = toks[tIdx++];
          bPos += tok < 256 ? 1 : (tok >>> 16);
        }
        const subToks = toks.subarray(tStart, tIdx);
        const lf = new Uint32Array(286);
        const df = new Uint32Array(30);
        const ex = tallyTokens(subToks, lf, df);
        const ev = evaluateBlockFromFreqs(lf, df, ex, bEnd - bStart, true);
        blocks.push({
          byteStart: bStart,
          byteEnd: bEnd,
          tokens: subToks,
          evalInfo: ev,
          litFreq: lf,
          distFreq: df,
          extraBits: ex,
        });
      }
    }
  } else {
    // Stage 1: Quick dual-attractor whole-file parse to seed block splitting accurately!
    const initIters = Math.min(cfg.dpIters, 2);
    let wholeInit = optimizeBlockParse(engine, data, 0, n, initIters, false, true, 0);
    let stage1WasLitFirst = false;
    if (cfg.dpIters >= 4 && wholeInit.evalInfo.totalBits * 4 > n) {
      uploadLiteralFirstCosts(engine, data, 0, n);
      const lRes = engine.dpParseTally(0, n, false);
      const lBits = engine.evalLastDpFast(n);
      if (lBits < wholeInit.evalInfo.totalBits) {
        const lLitLens = buildHuffmanLengths(lRes.litFreq, 286, 15);
        const lDistLens = buildHuffmanLengths(lRes.distFreq, 30, 15);
        uploadHuffmanCosts(engine, lLitLens, lDistLens, 16.5);
        const lRes2 = engine.dpParseTally(0, n, false);
        const lBits2 = engine.evalLastDpFast(n);
        if (lBits2 < wholeInit.evalInfo.totalBits) {
          stage1WasLitFirst = true;
          const ev2 = evaluateBlockFromFreqs(lRes2.litFreq, lRes2.distFreq, lRes2.extraBits, n, true);
          wholeInit = {
            byteStart: 0,
            byteEnd: n,
            tokens: engine.copyLastTokens(lRes2.count),
            evalInfo: ev2,
            litFreq: lRes2.litFreq.slice(),
            distFreq: lRes2.distFreq.slice(),
            extraBits: lRes2.extraBits,
          };
        }
      }
    }

    const effExactTrunc: 0 | 1 | 2 = cfg.exactTruncMode;

    // Stage 2: Exact O(K^2) Global DP Block Partition in WASM (solves A-B-A islands!) vs 720-row Greedy on extreme!
    const dpK = cfg.dpIters >= 10 ? 112 : 96;
    let byteCuts = findOptimalBlockSplitsDP(engine, data, 0, wholeInit.tokens, n, dpK, cfg.stride, cfg.fineZoom);
    if (cfg.dpIters >= 10) {
      const greedyCuts = findOptimalBlockSplits(wholeInit.tokens, n, cfg.splitMaxBlocks, cfg.stride, cfg.fineZoom);
      const dpPenScore = evalByteCutsFast(wholeInit.tokens, byteCuts) + Math.max(0, byteCuts.length - 2) * 24;
      const grPenScore = evalByteCutsFast(wholeInit.tokens, greedyCuts) + Math.max(0, greedyCuts.length - 2) * 24;
      if (grPenScore < dpPenScore) {
        byteCuts = greedyCuts;
      }
    }

    if (byteCuts.length <= 2) {
      const fullBlk =
        cfg.dpIters > initIters || cfg.multiStart || effExactTrunc > 0
          ? optimizeBlockParse(
              engine,
              data,
              0,
              n,
              cfg.dpIters,
              cfg.multiStart,
              false,
              effExactTrunc,
              undefined,
              undefined,
              stage1WasLitFirst
            )
          : optimizeBlockParse(engine, data, 0, n, initIters, false, false, 0);
      blocks = [fullBlk];
    } else {
      // Stage 3: Independent per-block multi-basin (Primary Attractor + Opposite Attractor + Greedy + Perturbed + Tail-Gap Pruning)
      blocks = [];
      for (let i = 0; i < byteCuts.length - 1; i++) {
        blocks.push(
          optimizeBlockParse(
            engine,
            data,
            byteCuts[i],
            byteCuts[i + 1],
            cfg.dpIters,
            cfg.multiStart,
            false,
            effExactTrunc,
            undefined,
            undefined,
            stage1WasLitFirst
          )
        );
      }

      // Stage 3b: Fast Pass-2 O(K^2) DP Split Check on large blocks (>= 16KB raw) with 32-bit fast-gain gate!
      if (cfg.dpIters >= 6 && blocks.length < cfg.splitMaxBlocks) {
        const refinedBlocks: OptimizedBlock[] = [];
        let remainingBudget = cfg.splitMaxBlocks - blocks.length;
        for (const blk of blocks) {
          if (remainingBudget > 0 && blk.tokens.length >= 1024 && blk.byteEnd - blk.byteStart >= 16384) {
            const subCuts = findOptimalBlockSplitsDP(
              engine,
              data,
              blk.byteStart,
              blk.tokens,
              blk.byteEnd - blk.byteStart,
              24,
              cfg.stride,
              true
            );
            if (subCuts.length > 2 && subCuts.length - 2 <= remainingBudget) {
              const blkFast = estimateBlockBitsFast(blk.litFreq, blk.distFreq, blk.extraBits, blk.byteEnd - blk.byteStart);
              const splitFast = evalByteCutsFast(blk.tokens, subCuts);
              if (blkFast - splitFast >= 32) {
                const subBlks: OptimizedBlock[] = [];
                let subBits = 0;
                for (let j = 0; j < subCuts.length - 1; j++) {
                  const sb = optimizeBlockParse(
                    engine,
                    data,
                    blk.byteStart + subCuts[j],
                    blk.byteStart + subCuts[j + 1],
                    Math.min(4, cfg.dpIters),
                    false,
                    false,
                    effExactTrunc,
                    undefined,
                    undefined,
                    stage1WasLitFirst
                  );
                  subBlks.push(sb);
                  subBits += sb.evalInfo.totalBits;
                }
                if (subBits < blk.evalInfo.totalBits) {
                  for (const sb of subBlks) refinedBlocks.push(sb);
                  remainingBudget -= subBlks.length - 1;
                  continue;
                }
              }
            }
          }
          refinedBlocks.push(blk);
        }
        blocks = refinedBlocks;
      }

      // Stage 3c (extreme only): Post-parse adjacent boundary slide on TRUE optimal tokens!
      if (cfg.dpIters >= 10 && blocks.length > 1) {
        const lLit = new Uint32Array(286);
        const lDist = new Uint32Array(30);
        const rLit = new Uint32Array(286);
        const rDist = new Uint32Array(30);
        for (let i = 0; i < blocks.length - 1; i++) {
          const a = blocks[i];
          const b = blocks[i + 1];
          const combLen = a.tokens.length + b.tokens.length;
          if (combLen < 128) continue;
          const comb = new Uint32Array(combLen);
          comb.set(a.tokens, 0);
          comb.set(b.tokens, a.tokens.length);
          const origCutTok = a.tokens.length;
          const rad = Math.min(origCutTok - 16, b.tokens.length - 16, Math.max(64, combLen >>> 3));
          if (rad < 16) continue;
          const winLo = origCutTok - rad;
          const winHi = origCutTok + rad;
          const step = Math.max(4, Math.floor((winHi - winLo) / 16));

          // Pre-tally left up to winLo, right from winLo to end
          lLit.fill(0);
          lDist.fill(0);
          let lEx = 0;
          let lBytes = 0;
          for (let t = 0; t < winLo; t++) {
            const tok = comb[t];
            if (tok < 256) {
              lLit[tok]++;
              lBytes++;
            } else {
              const l = tok >>> 16;
              const dM1 = tok & 0xffff;
              lLit[LEN_SYM[l]]++;
              lDist[DIST_SYM[dM1]]++;
              lEx += LEN_EX_BITS[l] + DIST_EX_BITS[dM1];
              lBytes += l;
            }
          }
          const totRaw = b.byteEnd - a.byteStart;
          for (let s = 0; s < 286; s++) rLit[s] = a.litFreq[s] + b.litFreq[s] - lLit[s];
          for (let d = 0; d < 30; d++) rDist[d] = a.distFreq[d] + b.distFreq[d] - lDist[d];
          let rEx = a.extraBits + b.extraBits - lEx;

          let bestCutByte = a.byteEnd;
          let bestFast =
            estimateBlockBitsFast(a.litFreq, a.distFreq, a.extraBits, a.byteEnd - a.byteStart) +
            estimateBlockBitsFast(b.litFreq, b.distFreq, b.extraBits, b.byteEnd - b.byteStart);
          const origFast = bestFast;

          let nextProbe = winLo;
          for (let t = winLo; t <= winHi; t++) {
            if (t === nextProbe) {
              lLit[256] = 1;
              rLit[256] = 1;
              const c =
                estimateBlockBitsFast(lLit, lDist, lEx, lBytes) +
                estimateBlockBitsFast(rLit, rDist, rEx, totRaw - lBytes);
              if (c < bestFast) {
                bestFast = c;
                bestCutByte = a.byteStart + lBytes;
              }
              nextProbe += step;
            }
            if (t < winHi) {
              const tok = comb[t];
              if (tok < 256) {
                lLit[tok]++;
                rLit[tok]--;
                lBytes++;
              } else {
                const l = tok >>> 16;
                const dM1 = tok & 0xffff;
                const ls = LEN_SYM[l];
                const ds = DIST_SYM[dM1];
                const ex = LEN_EX_BITS[l] + DIST_EX_BITS[dM1];
                lLit[ls]++;
                rLit[ls]--;
                lDist[ds]++;
                rDist[ds]--;
                lEx += ex;
                rEx -= ex;
                lBytes += l;
              }
            }
          }

          // Only re-parse the pair if sliding saved >= 48 bits (~6 bytes)
          if (bestCutByte !== a.byteEnd && origFast - bestFast >= 48) {
            const newA = optimizeBlockParse(engine, data, a.byteStart, bestCutByte, 4, false, false, cfg.exactTruncMode);
            const newB = optimizeBlockParse(engine, data, bestCutByte, b.byteEnd, 4, false, false, cfg.exactTruncMode);
            if (newA.evalInfo.totalBits + newB.evalInfo.totalBits < a.evalInfo.totalBits + b.evalInfo.totalBits) {
              blocks[i] = newA;
              blocks[i + 1] = newB;
            }
          }
        }
      }

      // Stage 4: Post-parse adjacent-block merge check (re-parses merged blocks in deep/extreme if smaller!)
      const mergedLit = new Uint32Array(286);
      const mergedDist = new Uint32Array(30);
      let didMerge = true;
      while (didMerge && blocks.length > 1) {
        didMerge = false;
        for (let i = 0; i < blocks.length - 1; i++) {
          const a = blocks[i];
          const b = blocks[i + 1];
          for (let s = 0; s < 286; s++) mergedLit[s] = a.litFreq[s] + b.litFreq[s];
          mergedLit[256] = 1;
          for (let d = 0; d < 30; d++) mergedDist[d] = a.distFreq[d] + b.distFreq[d];
          const ex = a.extraBits + b.extraBits;
          const rawLen = b.byteEnd - a.byteStart;
          const mergedEval = evaluateBlockFromFreqs(mergedLit, mergedDist, ex, rawLen, false);
          if (mergedEval.totalBits <= a.evalInfo.totalBits + b.evalInfo.totalBits) {
            let mergedBlk: OptimizedBlock;
            if (cfg.dpIters >= 8) {
              const reopt = optimizeBlockParse(engine, data, a.byteStart, b.byteEnd, 4, false, false, cfg.exactTruncMode);
              if (reopt.evalInfo.totalBits < mergedEval.totalBits) {
                mergedBlk = reopt;
              } else {
                const combinedTokens = new Uint32Array(a.tokens.length + b.tokens.length);
                combinedTokens.set(a.tokens, 0);
                combinedTokens.set(b.tokens, a.tokens.length);
                mergedBlk = {
                  byteStart: a.byteStart,
                  byteEnd: b.byteEnd,
                  tokens: combinedTokens,
                  evalInfo: mergedEval,
                  litFreq: mergedLit.slice(),
                  distFreq: mergedDist.slice(),
                  extraBits: ex,
                };
              }
            } else {
              const combinedTokens = new Uint32Array(a.tokens.length + b.tokens.length);
              combinedTokens.set(a.tokens, 0);
              combinedTokens.set(b.tokens, a.tokens.length);
              mergedBlk = {
                byteStart: a.byteStart,
                byteEnd: b.byteEnd,
                tokens: combinedTokens,
                evalInfo: mergedEval,
                litFreq: mergedLit.slice(),
                distFreq: mergedDist.slice(),
                extraBits: ex,
              };
            }
            blocks.splice(i, 2, mergedBlk);
            didMerge = true;
            break;
          }
        }
      }

      // Safety net: compare multi-block against single wholeInit block
      let multiBits = 0;
      for (const blk of blocks) multiBits += blk.evalInfo.totalBits;
      const wholeFullEval = evaluateBlockFromFreqs(
        wholeInit.litFreq,
        wholeInit.distFreq,
        wholeInit.extraBits,
        n,
        false
      );
      if (wholeFullEval.totalBits < multiBits) {
        wholeInit.evalInfo = wholeFullEval;
        blocks = [wholeInit];
      }
    }
  }

  let estBytes = 64;
  for (const b of blocks) estBytes += (b.evalInfo.totalBits >>> 3) + 16;
  const bw = new BitWriter(estBytes);

  for (let i = 0; i < blocks.length; i++) {
    emitBlock(bw, data, blocks[i], i === blocks.length - 1);
  }
  const rawDeflate = bw.finish();

  // Compute literal bit costs (scaled * 256) across final winning blocks
  const litWeightedBits = new Float64Array(256);
  const litTotalCounts = new Float64Array(256);
  for (const blk of blocks) {
    const mode = blk.evalInfo.mode;
    const lens = mode === 2 ? blk.evalInfo.litLens! : FIXED_LIT_LENS;
    for (let s = 0; s < 256; s++) {
      const c = blk.litFreq[s];
      if (c > 0) {
        const bl = mode === 0 ? 8 : lens[s];
        litWeightedBits[s] += c * bl;
        litTotalCounts[s] += c;
      }
    }
  }
  const litCosts = new Uint16Array(256);
  for (let s = 0; s < 256; s++) {
    if (litTotalCounts[s] > 0) {
      litCosts[s] = Math.round((litWeightedBits[s] / litTotalCounts[s]) * 256);
    } else {
      litCosts[s] = 16 * 256;
    }
  }

  const zlibOut = new Uint8Array(2 + rawDeflate.length + 4);
  zlibOut[0] = 0x78;
  zlibOut[1] = 0x01;
  zlibOut.set(rawDeflate, 2);
  const adler = adler32(data);
  const tail = 2 + rawDeflate.length;
  zlibOut[tail] = (adler >>> 24) & 0xff;
  zlibOut[tail + 1] = (adler >>> 16) & 0xff;
  zlibOut[tail + 2] = (adler >>> 8) & 0xff;
  zlibOut[tail + 3] = adler & 0xff;

  return {
    zlib: zlibOut,
    rawDeflateBytes: rawDeflate.length,
    litCosts,
  };
}
