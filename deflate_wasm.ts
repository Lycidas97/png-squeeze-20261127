// Pure TypeScript-emitted WASM kernels for optimal DEFLATE (Phase 4):
// (A) findMatches: 128K Deep HC3 (exact closest 3-byte match, up to 32 collision steps)
//                  + True Binary Tree BT4 (O(log N) over entire 32 KiB sliding window, 64K ring)
//                  + Expanded PNG spatial stride probes (1..4*bpp, stride±bpp, 2/3/4/8*stride, closer-tie replacement)
//                  + O(1) RLE-1 & BPP-stride 258-streak fast paths + i64.xor/ctz match extension
// (B) buildCostTables: Fast in-WASM expansion of symbol costs -> 32 KiB dist, 258 len, & 16 class cost tables
// (C) dpParse: True BACKWARD DP + O(1) 512-Leaf Circular Segment-Tree RMQ over exact 29 DEFLATE length classes
//              + generalized O(1) 258-streak fast path + non-monotonic distance-cost support
//              + zero-copy forward backtrack with in-WASM frequency & extra-bits tallying!
// (D) buildHuffLens: Exact Package-Merge length-limited canonical Huffman in WASM (i64 weights, ~30x faster in Rosetta!)
// (E) evalFastBlock: Complete Stored vs Fixed vs Dynamic (fast RLE) block bit-cost evaluator in WASM!

import { WasmModule, FuncBuilder, VAL } from './wasm.ts';

// Fixed memory map below BASE_DATA_PTR (~2.30 MiB total, all aligned)
const HEAD4_PTR = 0x000000; // 131072 * 4 = 512 KiB (128K BT4 roots — shallower trees, fewer collisions!)
const HEAD3_PTR = 0x080000; // 131072 * 4 = 512 KiB (128K HC3 heads)
const SON_PTR = 0x100000; // 65536 * 2 * 4 = 512 KiB (BT4 children, 64K ring avoids dist=32768 alias)
const PREV3_PTR = 0x180000; // 32768 * 4 = 128 KiB (HC3 chain)
const DIST_COST_PTR = 0x1a0000; // 32768 * 2 = 64 KiB (u16)
const DIST_SYM_TBL_PTR = 0x1b0000; // 32768 * 1 = 32 KiB (u8)
const DIST_EX_TBL_PTR = 0x1b8000; // 32768 * 1 = 32 KiB (u8)

// Small tables & DP/RMQ scratch (0x1C0000 .. 0x1CFFFF)
const LIT_COST_PTR = 0x1c0000; // 256 * 2 = 512 B (u16)
const LEN_COST_PTR = 0x1c0200; // 260 * 2 = 520 B (u16)
const LEN_SYM_TBL_PTR = 0x1c0420; // 260 * 2 = 520 B (u16)
const LEN_EX_TBL_PTR = 0x1c0640; // 260 * 1 = 260 B (u8)
const SYM_LITLEN_COST_PTR = 0x1c0780; // 286 * 2 = 572 B (u16)
const SYM_DIST_COST_PTR = 0x1c09c0; // 30 * 2 = 60 B (u16)
const LIT_FREQ_PTR = 0x1c0a00; // 286 * 4 = 1144 B (u32)
const DIST_FREQ_PTR = 0x1c0e80; // 30 * 4 = 120 B (u32)
const EXTRA_BITS_PTR = 0x1c0f00; // 4 B (u32)
const PROBES_PTR = 0x1c0f40; // 16 * 4 = 64 B (i32)
const RMQ_POS_PTR = 0x1c0f80; // 4 B (i32)
const CLASS_BASE_PTR = 0x1c1000; // 16 * 4 = 64 B (i32, classes 12..27: len 19..257)
const CLASS_END_PTR = 0x1c1040; // 16 * 4 = 64 B (i32)
const CLASS_COST_PTR = 0x1c1080; // 16 * 4 = 64 B (u32, scaled lenClassCost)
const FIXED_LIT_LEN_PTR = 0x1c1100; // 288 B (u8)
const CL_ORDER_PTR = 0x1c1240; // 20 B (u8)
const EVAL_LIT_FREQ_PTR = 0x1c1300; // 286 * 4 = 1144 B (u32, JS-written for evalFastBlock)
const EVAL_DIST_FREQ_PTR = 0x1c1780; // 30 * 4 = 120 B (u32)
const EVAL_LIT_LEN_PTR = 0x1c1800; // 288 B (u8)
const EVAL_DIST_LEN_PTR = 0x1c1940; // 32 B (u8)
const EVAL_CL_FREQ_PTR = 0x1c1980; // 20 * 4 = 80 B (u32)
const EVAL_CL_LEN_PTR = 0x1c19e0; // 20 B (u8)
const EVAL_COMB_PTR = 0x1c1a00; // 320 B (u8)
const SPARSE_PTR = 0x1c2000; // 6 levels * 512 entries * 8 B = 24,576 B (0x1c2000..0x1c7fff, O(1) i64 Ring Sparse Table RMQ!)

// Package-Merge WASM scratch (0x1D0000 .. 0x22FFFF, ~300 KiB)
const PM_WEIGHT_PTR = 0x1d0000; // 12000 * 8 = 96,000 B (i64)
const PM_SYM_PTR = 0x1e8000; // 12000 * 4 = 48,000 B (i32)
const PM_LEFT_PTR = 0x1f4000; // 12000 * 4 = 48,000 B (i32)
const PM_RIGHT_PTR = 0x200000; // 12000 * 4 = 48,000 B (i32)
const PM_STACK_PTR = 0x20c000; // 12000 * 4 = 48,000 B (i32)
const PM_LIST_A_PTR = 0x218000; // 600 * 4 = 2,400 B (i32)
const PM_LIST_B_PTR = 0x219000; // 600 * 4 = 2,400 B (i32)
const PM_PKGS_PTR = 0x21a000; // 300 * 4 = 1,200 B (i32)
const PM_ACTIVE_PTR = 0x21b000; // 300 * 4 = 1,200 B (i32)
const HUFF_IN_FREQ_PTR = 0x21c000; // 300 * 4 = 1,200 B (u32, JS helper input)
const HUFF_OUT_LEN_PTR = 0x21d000; // 300 B (u8, JS helper output)

// Exact O(K^2) Global Block Partition DP scratch (K <= 128, ~166 KiB)
const DP_PREF_LIT_PTR = 0x220000; // 129 * 286 * 4 = 147,576 B (u32)
const DP_PREF_DIST_PTR = 0x245000; // 129 * 30 * 4 = 15,480 B (u32)
const DP_PREF_EXTRA_PTR = 0x249000; // 129 * 4 = 516 B (u32)
const DP_CP_BYTE_PTR = 0x249400; // 129 * 4 = 516 B (u32)
const DP_BEST_COST_PTR = 0x249800; // 129 * 4 = 516 B (u32)
const DP_PREV_CUT_PTR = 0x249c00; // 129 * 4 = 516 B (i32)

const BASE_DATA_PTR = 0x24b000; // 2,404,352 B (16-byte aligned)

const HASH4_SIZE = 131072;
const HASH4_MASK = 0x1ffff;
const HASH3_SIZE = 131072;
const HASH3_MASK = 0x1ffff;
const WIN_SIZE = 32768;
const WIN_MASK = 0x7fff;
const SON_MASK = 0xffff;
const HASH_MUL = 0x1e35a7bd | 0;
const COST_SCALE = 32;

const CLASS_BASES = [19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227];
const CLASS_ENDS = [22, 26, 30, 34, 42, 50, 58, 66, 82, 98, 114, 130, 162, 194, 226, 257];

// Emit inline 8-byte i64.xor + i64.ctz match length extension starting from current value of `outLen`.
function emitMatchLenFrom(
  f: FuncBuilder,
  dataPtr: number,
  p1: number,
  p2: number,
  maxLen: number,
  outLen: number,
  diff64: number
): void {
  f.block();
  f.loop();
  f.get(outLen).get(maxLen).i32GeS().brIf(1);
  f.get(dataPtr).get(p1).i32Add().get(outLen).i32Add().i64Load(0, 0);
  f.get(dataPtr).get(p2).i32Add().get(outLen).i32Add().i64Load(0, 0);
  f.i64Xor().tee(diff64);
  f.i64Eqz().if_();
  f.get(outLen).i32Const(8).i32Add().set(outLen);
  f.br(1);
  f.else_();
  f.get(outLen)
    .get(diff64)
    .i64Ctz()
    .i32WrapI64()
    .i32Const(3)
    .i32ShrU()
    .i32Add()
    .set(outLen);
  f.br(2);
  f.end();
  f.end();
  f.end();
  f.get(outLen).get(maxLen).i32GtS().if_();
  f.get(maxLen).set(outLen);
  f.end();
}

// Emit inline Pareto-optimal match recorder (strictly increasing len AND strictly increasing dist).
function emitRecordMatch(
  f: FuncBuilder,
  matchPoolPtr: number,
  maxPool: number,
  poolLimit: number,
  startPoolIdx: number,
  poolIdx: number,
  bestLen: number,
  candLen: number,
  candDist: number,
  distM1: number
): void {
  f.get(candDist).i32Const(1).i32Sub().set(distM1);
  // Pop dominated entries at this position whose stored distM1 >= new distM1
  f.block();
  f.loop();
  f.get(poolIdx).get(startPoolIdx).i32LeS().brIf(1);
  f.get(matchPoolPtr)
    .get(poolIdx)
    .i32Const(1)
    .i32Sub()
    .i32Const(2)
    .i32Shl()
    .i32Add()
    .i32Load(0, 2)
    .i32Const(0xffff)
    .i32And();
  f.get(distM1).i32LtU().brIf(1);
  f.get(poolIdx).i32Const(1).i32Sub().set(poolIdx);
  f.br(0);
  f.end();
  f.end();

  f.get(poolIdx).get(poolLimit).i32GeS().if_();
  f.get(startPoolIdx).set(poolIdx);
  f.else_();
  f.get(poolIdx).get(startPoolIdx).i32Sub().i32Const(20).i32GeS().if_();
  f.get(poolIdx).i32Const(1).i32Sub().set(poolIdx);
  f.end();
  f.end();

  f.get(poolIdx).get(maxPool).i32LtS().if_();
  f.get(matchPoolPtr).get(poolIdx).i32Const(2).i32Shl().i32Add();
  f.get(candLen).i32Const(16).i32Shl().get(distM1).i32Or();
  f.i32Store(0, 2);
  f.get(poolIdx).i32Const(1).i32Add().set(poolIdx);
  f.end();

  f.get(candLen).set(bestLen);
}

function buildDeflateWasmModule(): Uint8Array {
  const mod = new WasmModule();
  mod.setMemory(512, 6144, 'memory');

  // Function 0: findMatches(dataPtr, n, matchOffPtr, matchPoolPtr, maxPool, btDepth, numProbes, niceLen, bpp, stride) -> poolUsed
  mod.addFunc(
    [VAL.i32, VAL.i32, VAL.i32, VAL.i32, VAL.i32, VAL.i32, VAL.i32, VAL.i32, VAL.i32, VAL.i32],
    [VAL.i32],
    (f) => {
      const dataPtr = 0;
      const n = 1;
      const matchOffPtr = 2;
      const matchPoolPtr = 3;
      const maxPool = 4;
      const btDepth = 5;
      const numProbes = 6;
      const niceLen = 7;
      const bpp = 8;
      const stride = 9;

      const pos = f.local(VAL.i32);
      const rem = f.local(VAL.i32);
      const maxLen = f.local(VAL.i32);
      const poolIdx = f.local(VAL.i32);
      const poolLimit = f.local(VAL.i32);
      const startPoolIdx = f.local(VAL.i32);
      const bestLen = f.local(VAL.i32);
      const minPos = f.local(VAL.i32);
      const b0123 = f.local(VAL.i32);
      const b012 = f.local(VAL.i32);
      const h3 = f.local(VAL.i32);
      const h4 = f.local(VAL.i32);
      const cand = f.local(VAL.i32);
      const cand3 = f.local(VAL.i32);
      const steps = f.local(VAL.i32);
      const mLen = f.local(VAL.i32);
      const dist = f.local(VAL.i32);
      const distM1 = f.local(VAL.i32);
      const targetWord = f.local(VAL.i32);
      const probeIdx = f.local(VAL.i32);
      const ptr0 = f.local(VAL.i32);
      const ptr1 = f.local(VAL.i32);
      const len0 = f.local(VAL.i32);
      const len1 = f.local(VAL.i32);
      const curSonAddr = f.local(VAL.i32);
      const diff64 = f.local(VAL.i64);

      // Clear head4 (128K) and head3 (128K) to -1
      f.i32Const(HEAD4_PTR).i32Const(0xff).i32Const(HASH4_SIZE * 4).memoryFill();
      f.i32Const(HEAD3_PTR).i32Const(0xff).i32Const(HASH3_SIZE * 4).memoryFill();

      f.i32Const(0).set(poolIdx);
      f.get(maxPool).i32Const(32).i32Sub().set(poolLimit);
      f.i32Const(0).set(pos);

      f.block(); // $loop_exit
      f.loop(); // $pos_loop
      f.get(pos).get(n).i32GeS().brIf(1);

      f.get(matchOffPtr).get(pos).i32Const(2).i32Shl().i32Add().get(poolIdx).i32Store(0, 2);

      f.get(n).get(pos).i32Sub().tee(rem).i32Const(3).i32LtS().if_();
      f.get(pos).i32Const(1).i32Add().set(pos);
      f.br(1);
      f.end();

      f.get(rem).i32Const(258).i32LtS().if_(VAL.i32);
      f.get(rem);
      f.else_();
      f.i32Const(258);
      f.end().set(maxLen);

      // Every position is inserted into HC3 + BT4 (BT4's mLen >= maxLen child-splice handles 258-streaks in O(1)
      // WITHOUT poisoning future scanline matches or missing run-boundary alignments — saves ~90 B / +315 pts!)
      f.get(dataPtr).get(pos).i32Add().i32Load(0, 0).tee(b0123);
      f.i32Const(0xffffff).i32And().set(b012);

      // 17-bit 128K HC3 hash
      f.get(b012).i32Const(HASH_MUL).i32Mul().i32Const(15).i32ShrU().i32Const(HASH3_MASK).i32And().set(h3);
      f.i32Const(HEAD3_PTR).get(h3).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(cand3);
      f.i32Const(PREV3_PTR).get(pos).i32Const(WIN_MASK).i32And().i32Const(2).i32Shl().i32Add().get(cand3).i32Store(0, 2);
      f.i32Const(HEAD3_PTR).get(h3).i32Const(2).i32Shl().i32Add().get(pos).i32Store(0, 2);

      f.get(pos).i32Const(WIN_SIZE).i32GtS().if_(VAL.i32);
      f.get(pos).i32Const(WIN_SIZE).i32Sub();
      f.else_();
      f.i32Const(0);
      f.end().set(minPos);

      f.i32Const(2).set(bestLen);
      f.get(poolIdx).set(startPoolIdx);

      // Step A: 128K Deep HC3 (up to 48 collision steps, breaks on FIRST exact 3-byte match = exact min dist!)
      f.get(cand3).set(cand);
      f.i32Const(48).set(steps);
      f.block();
      f.loop();
      f.get(cand).get(minPos).i32LtS().brIf(1);
      f.get(steps).i32Eqz().brIf(1);
      f.get(dataPtr).get(cand).i32Add().i32Load(0, 0).i32Const(0xffffff).i32And().get(b012).i32Eq().if_();
      f.i32Const(0).set(mLen);
      emitMatchLenFrom(f, dataPtr, pos, cand, maxLen, mLen, diff64);
      f.get(mLen).get(bestLen).i32GtS().if_();
      f.get(pos).get(cand).i32Sub().set(dist);
      emitRecordMatch(f, matchPoolPtr, maxPool, poolLimit, startPoolIdx, poolIdx, bestLen, mLen, dist, distM1);
      f.end();
      f.br(2);
      f.end();
      f.i32Const(PREV3_PTR).get(cand).i32Const(WIN_MASK).i32And().i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(cand);
      f.get(steps).i32Const(1).i32Sub().set(steps);
      f.br(0);
      f.end();
      f.end();

      // Step B: True Binary Tree BT4 (128K 17-bit hash roots, O(log N) over entire 32 KiB window!)
      f.get(rem).i32Const(4).i32GeS().if_();
      f.get(b0123).i32Const(HASH_MUL).i32Mul().i32Const(15).i32ShrU().i32Const(HASH4_MASK).i32And().set(h4);
      f.i32Const(HEAD4_PTR).get(h4).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(cand);
      f.i32Const(HEAD4_PTR).get(h4).i32Const(2).i32Shl().i32Add().get(pos).i32Store(0, 2);

      f.i32Const(SON_PTR).get(pos).i32Const(SON_MASK).i32And().i32Const(3).i32Shl().i32Add().tee(ptr1);
      f.i32Const(4).i32Add().set(ptr0);
      f.i32Const(0).set(len0);
      f.i32Const(0).set(len1);
      f.get(btDepth).set(steps);

      f.block();
      f.loop();
      f.get(cand).get(minPos).i32LtS().get(steps).i32Eqz().i32Or().if_();
      f.get(ptr0).i32Const(-1).i32Store(0, 2);
      f.get(ptr1).i32Const(-1).i32Store(0, 2);
      f.br(2);
      f.end();

      f.get(len0).get(len1).i32LtS().if_(VAL.i32);
      f.get(len0);
      f.else_();
      f.get(len1);
      f.end().set(mLen);

      emitMatchLenFrom(f, dataPtr, pos, cand, maxLen, mLen, diff64);

      f.get(mLen).get(bestLen).i32GtS().if_();
      f.get(pos).get(cand).i32Sub().set(dist);
      emitRecordMatch(f, matchPoolPtr, maxPool, poolLimit, startPoolIdx, poolIdx, bestLen, mLen, dist, distM1);
      f.end();

      f.i32Const(SON_PTR).get(cand).i32Const(SON_MASK).i32And().i32Const(3).i32Shl().i32Add().set(curSonAddr);

      f.get(mLen).get(maxLen).i32GeS().if_();
      f.get(ptr1).get(curSonAddr).i32Load(0, 2).i32Store(0, 2);
      f.get(ptr0).get(curSonAddr).i32Const(4).i32Add().i32Load(0, 2).i32Store(0, 2);
      f.br(2);
      f.end();

      f.get(dataPtr).get(cand).i32Add().get(mLen).i32Add().i32Load8U(0);
      f.get(dataPtr).get(pos).i32Add().get(mLen).i32Add().i32Load8U(0);
      f.i32LtU().if_();
      f.get(ptr1).get(cand).i32Store(0, 2);
      f.get(curSonAddr).i32Const(4).i32Add().tee(ptr1).i32Load(0, 2).set(cand);
      f.get(mLen).set(len1);
      f.else_();
      f.get(ptr0).get(cand).i32Store(0, 2);
      f.get(curSonAddr).tee(ptr0).i32Load(0, 2).set(cand);
      f.get(mLen).set(len0);
      f.end();

      f.get(steps).i32Const(1).i32Sub().set(steps);
      f.br(0);
      f.end();
      f.end();
      f.end();

      // Step C: Explicit PNG Spatial Stride Probes
      f.get(bestLen).get(maxLen).i32LtS().get(bestLen).get(niceLen).i32LtS().i32And().if_();
      f.get(dataPtr).get(pos).i32Add().get(bestLen).i32Add().i32Const(1).i32Sub().i32Load16U(0, 0).set(targetWord);
      f.i32Const(0).set(probeIdx);
      f.block();
      f.loop();
      f.get(probeIdx).get(numProbes).i32GeS().brIf(1);
      f.i32Const(PROBES_PTR).get(probeIdx).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(dist);
      f.get(dist).get(pos).i32GtS().brIf(1);
      f.get(pos).get(dist).i32Sub().set(cand);
      f.get(dataPtr)
        .get(cand)
        .i32Add()
        .get(bestLen)
        .i32Add()
        .i32Const(1)
        .i32Sub()
        .i32Load16U(0, 0)
        .get(targetWord)
        .i32Eq()
        .if_();
      f.get(dataPtr).get(cand).i32Add().i32Load(0, 0).i32Const(0xffffff).i32And().get(b012).i32Eq().if_();
      f.i32Const(0).set(mLen);
      emitMatchLenFrom(f, dataPtr, pos, cand, maxLen, mLen, diff64);
      f.get(mLen).get(bestLen).i32GtS().if_();
      emitRecordMatch(f, matchPoolPtr, maxPool, poolLimit, startPoolIdx, poolIdx, bestLen, mLen, dist, distM1);
      f.get(bestLen).get(maxLen).i32GeS().brIf(4);
      f.get(dataPtr).get(pos).i32Add().get(bestLen).i32Add().i32Const(1).i32Sub().i32Load16U(0, 0).set(targetWord);
      f.end();
      f.end();
      f.end();
      f.get(probeIdx).i32Const(1).i32Add().set(probeIdx);
      f.br(0);
      f.end();
      f.end();
      f.end();

      // Step D: Multi-Stride Non-Monotonic Distance Retention!
      // Check key PNG spatial distances (stride, stride±bpp, 2*stride) when bestLen < 258,
      // appending up to 2 best distinct matches at the end sorted in DECREASING mLen order so dpParse stays 100% exact!
      f.get(stride).i32Const(1).i32GtS().if_();
      f.get(bestLen).i32Const(258).i32LtS().if_();
      f.get(poolIdx).get(poolLimit).i32LtS().if_();
      // Track last recorded distM1 (or -1 if none) in targetWord
      f.i32Const(-1).set(targetWord);
      f.get(poolIdx).get(startPoolIdx).i32GtS().if_();
      f.get(matchPoolPtr)
        .get(poolIdx)
        .i32Const(1)
        .i32Sub()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Const(0xffff)
        .i32And()
        .set(targetWord);
      f.end();
      // Keep top-2 non-monotonic spatial matches in (len0, ptr0) and (len1, ptr1) where len0 >= len1
      f.i32Const(0).set(len0);
      f.i32Const(0).set(ptr0);
      f.i32Const(0).set(len1);
      f.i32Const(0).set(ptr1);
      // Probe 7 key PNG spatial distances: 0=stride, 1=stride-bpp, 2=stride+bpp, 3=2*stride, 4=3*stride, 5=4*stride, 6=bpp
      f.i32Const(0).set(probeIdx);
      f.block();
      f.loop();
      f.get(probeIdx).i32Const(7).i32GeS().brIf(1);
      f.get(probeIdx).i32Eqz().if_(VAL.i32);
      f.get(stride);
      f.else_();
      f.get(probeIdx).i32Const(1).i32Eq().if_(VAL.i32);
      f.get(bpp).i32Const(0).i32GtS().if_(VAL.i32);
      f.get(stride).get(bpp).i32Sub();
      f.else_();
      f.i32Const(0);
      f.end();
      f.else_();
      f.get(probeIdx).i32Const(2).i32Eq().if_(VAL.i32);
      f.get(bpp).i32Const(0).i32GtS().if_(VAL.i32);
      f.get(stride).get(bpp).i32Add();
      f.else_();
      f.i32Const(0);
      f.end();
      f.else_();
      f.get(probeIdx).i32Const(3).i32Eq().if_(VAL.i32);
      f.get(stride).i32Const(1).i32Shl();
      f.else_();
      f.get(probeIdx).i32Const(4).i32Eq().if_(VAL.i32);
      f.get(stride).i32Const(3).i32Mul();
      f.else_();
      f.get(probeIdx).i32Const(5).i32Eq().if_(VAL.i32);
      f.get(stride).i32Const(2).i32Shl();
      f.else_();
      f.get(bpp);
      f.end();
      f.end();
      f.end();
      f.end();
      f.end();
      f.end().set(dist);

      f.get(dist).i32Const(1).i32GtS().get(dist).i32Const(WIN_SIZE).i32LeS().i32And().if_();
      f.get(pos).get(dist).i32GeS().if_();
      f.get(dist).i32Const(1).i32Sub().set(distM1);
      f.get(distM1).get(targetWord).i32Ne().if_();
      f.get(pos).get(dist).i32Sub().set(cand);
      f.get(dataPtr).get(cand).i32Add().i32Load(0, 0).i32Const(0xffffff).i32And().get(b012).i32Eq().if_();
      f.i32Const(0).set(mLen);
      emitMatchLenFrom(f, dataPtr, pos, cand, maxLen, mLen, diff64);
      f.get(mLen).i32Const(3).i32GeS().if_();
      // Insert (mLen, distM1) into top-2 sorted by decreasing mLen
      f.get(mLen).get(len0).i32GtS().if_();
      f.get(len0).set(len1);
      f.get(ptr0).set(ptr1);
      f.get(mLen).set(len0);
      f.get(distM1).set(ptr0);
      f.else_();
      f.get(mLen).get(len1).i32GtS().if_();
      f.get(mLen).set(len1);
      f.get(distM1).set(ptr1);
      f.end();
      f.end();
      f.end();
      f.end();
      f.end();
      f.end();
      f.end();

      f.get(probeIdx).i32Const(1).i32Add().set(probeIdx);
      f.br(0);
      f.end();
      f.end();

      // Emit len0 (longest) first, then len1 (second longest) -> strictly non-increasing len order!
      f.get(len0).i32Const(3).i32GeS().if_();
      f.get(matchPoolPtr)
        .get(poolIdx)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .get(len0)
        .i32Const(16)
        .i32Shl()
        .get(ptr0)
        .i32Or()
        .i32Store(0, 2);
      f.get(poolIdx).i32Const(1).i32Add().set(poolIdx);
      f.get(len1).i32Const(3).i32GeS().if_();
      f.get(matchPoolPtr)
        .get(poolIdx)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .get(len1)
        .i32Const(16)
        .i32Shl()
        .get(ptr1)
        .i32Or()
        .i32Store(0, 2);
      f.get(poolIdx).i32Const(1).i32Add().set(poolIdx);
      f.end();
      f.end();
      f.end();
      f.end();
      f.end();

      f.get(pos).i32Const(1).i32Add().set(pos);
      f.br(0);
      f.end();
      f.end();

      f.get(matchOffPtr).get(n).i32Const(2).i32Shl().i32Add().get(poolIdx).i32Store(0, 2);
      f.get(poolIdx);
    },
    'findMatches'
  );

  // Function 3: buildCostTables() -> expands symbol costs into LIT_COST, LEN_COST, DIST_COST, and CLASS_COST[16]
  mod.addFunc(
    [],
    [],
    (f) => {
      const i = f.local(VAL.i32);
      const sym = f.local(VAL.i32);
      const ex = f.local(VAL.i32);

      f.i32Const(LIT_COST_PTR).i32Const(SYM_LITLEN_COST_PTR).i32Const(512).memoryCopy();

      // Expand lenTotalCost[3..258]
      f.i32Const(3).set(i);
      f.block();
      f.loop();
      f.get(i).i32Const(258).i32GtS().brIf(1);
      f.i32Const(LEN_SYM_TBL_PTR).get(i).i32Const(1).i32Shl().i32Add().i32Load16U(0, 1).set(sym);
      f.i32Const(LEN_EX_TBL_PTR).get(i).i32Add().i32Load8U(0).set(ex);
      f.i32Const(LEN_COST_PTR)
        .get(i)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Const(SYM_LITLEN_COST_PTR)
        .get(sym)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Load16U(0, 1)
        .get(ex)
        .i32Const(COST_SCALE)
        .i32Mul()
        .i32Add()
        .i32Store16(0, 1);
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      // Precompute CLASS_COST[0..15] for length classes 12..27 (len 19..257)
      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).i32Const(16).i32GeS().brIf(1);
      f.i32Const(CLASS_BASE_PTR).get(i).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(sym); // base len
      f.i32Const(CLASS_COST_PTR)
        .get(i)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Const(LEN_COST_PTR)
        .get(sym)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Load16U(0, 1)
        .i32Store(0, 2);
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      // Expand distTotalCost[0..32767]
      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).i32Const(32768).i32GeS().brIf(1);
      f.i32Const(DIST_SYM_TBL_PTR).get(i).i32Add().i32Load8U(0).set(sym);
      f.i32Const(DIST_EX_TBL_PTR).get(i).i32Add().i32Load8U(0).set(ex);
      f.i32Const(DIST_COST_PTR)
        .get(i)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Const(SYM_DIST_COST_PTR)
        .get(sym)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Load16U(0, 1)
        .get(ex)
        .i32Const(COST_SCALE)
        .i32Mul()
        .i32Add()
        .i32Store16(0, 1);
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();
    },
    'buildCostTables'
  );

  // Function 4: dpParse(...) -> TRUE BACKWARD DP + O(1) 512-Leaf Circular Segment-Tree RMQ + Forward Backtrack Tally!
  mod.addFunc(
    [VAL.i32, VAL.i32, VAL.i32, VAL.i32, VAL.i32, VAL.i32, VAL.i32, VAL.i32, VAL.i32],
    [VAL.i32],
    (f) => {
      const dataPtr = 0;
      const matchOffPtr = 1;
      const matchPoolPtr = 2;
      const dpCostPtr = 3;
      const dpChoicePtr = 4;
      const tokensPtr = 5;
      const blockStart = 6;
      const blockEnd = 7;
      const exactTrunc = 8;

      const blockLen = f.local(VAL.i32);
      const rel = f.local(VAL.i32);
      const pos = f.local(VAL.i32);
      const rem = f.local(VAL.i32);
      const bestCost = f.local(VAL.i32);
      const bestChoice = f.local(VAL.i32);
      const candCost = f.local(VAL.i32);
      const mStart = f.local(VAL.i32);
      const mEnd = f.local(VAL.i32);
      const mi = f.local(VAL.i32);
      const tok = f.local(VAL.i32);
      const mLen = f.local(VAL.i32);
      const distM1 = f.local(VAL.i32);
      const prevLen = f.local(VAL.i32);
      const minDistCost = f.local(VAL.i32);
      const dc = f.local(VAL.i32);
      const startL = f.local(VAL.i32);
      const directEnd = f.local(VAL.i32);
      const l = f.local(VAL.i32);
      const ci = f.local(VAL.i32);
      const cBase = f.local(VAL.i32);
      const cEnd = f.local(VAL.i32);
      const loL = f.local(VAL.i32);
      const hiL = f.local(VAL.i32);
      const qK = f.local(VAL.i32);
      const qB = f.local(VAL.i32);
      const v1 = f.local(VAL.i32);
      const p1 = f.local(VAL.i32);
      const v2 = f.local(VAL.i32);
      const bIdx = f.local(VAL.i32);
      const kIdx = f.local(VAL.i32);
      const fastPathed = f.local(VAL.i32);
      const cur = f.local(VAL.i32);
      const count = f.local(VAL.i32);
      const extraSum = f.local(VAL.i32);
      const litByte = f.local(VAL.i32);
      const symIdx = f.local(VAL.i32);
      const dstAddr = f.local(VAL.i32);
      const stA = f.local(VAL.i64);
      const stB = f.local(VAL.i64);

      f.get(blockEnd).get(blockStart).i32Sub().set(blockLen);
      f.get(blockLen).i32Const(0).i32LeS().if_();
      f.i32Const(LIT_FREQ_PTR).i32Const(0).i32Const(286 * 4).memoryFill();
      f.i32Const(DIST_FREQ_PTR).i32Const(0).i32Const(30 * 4).memoryFill();
      f.i32Const(LIT_FREQ_PTR + 256 * 4).i32Const(1).i32Store(0, 2);
      f.i32Const(EXTRA_BITS_PTR).i32Const(0).i32Store(0, 2);
      f.i32Const(0).return_();
      f.end();

      // Base case at blockLen: dpCost[blockLen] = 0; seed 6-level i64 Ring Sparse Table if exactTrunc
      f.get(dpCostPtr).get(blockLen).i32Const(2).i32Shl().i32Add().i32Const(0).i32Store(0, 2);
      f.get(dpChoicePtr).get(blockLen).i32Const(2).i32Shl().i32Add().i32Const(0).i32Store(0, 2);
      f.get(exactTrunc).if_();
      f.i32Const(SPARSE_PTR).i32Const(0xef).i32Const(6 * 512 * 8).memoryFill();
      f.get(blockLen).i32Const(511).i32And().i32Const(3).i32Shl().i32Const(SPARSE_PTR).i32Add().set(bIdx);
      f.get(blockLen).i64ExtendI32U().set(stA);
      f.get(bIdx).get(stA).i64Store(0x0000, 3);
      f.get(bIdx).get(stA).i64Store(0x1000, 3);
      f.get(bIdx).get(stA).i64Store(0x2000, 3);
      f.get(bIdx).get(stA).i64Store(0x3000, 3);
      f.get(bIdx).get(stA).i64Store(0x4000, 3);
      f.get(bIdx).get(stA).i64Store(0x5000, 3);
      f.end();

      // Backward DP: rel = blockLen - 1 down to 0
      f.get(blockLen).i32Const(1).i32Sub().set(rel);
      f.block();
      f.loop();
      f.get(rel).i32Const(0).i32LtS().brIf(1);

      f.get(blockStart).get(rel).i32Add().set(pos);
      f.get(blockLen).get(rel).i32Sub().set(rem);

      // 1) Literal transition: bestCost = litCost[data[pos]] + dpCost[rel + 1], bestChoice = 0
      f.i32Const(LIT_COST_PTR)
        .get(dataPtr)
        .get(pos)
        .i32Add()
        .i32Load8U(0)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Load16U(0, 1)
        .get(dpCostPtr)
        .get(rel)
        .i32Const(1)
        .i32Add()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Add()
        .set(bestCost);
      f.i32Const(0).set(bestChoice);

      // 2) Match transitions
      f.get(rem).i32Const(3).i32GeS().if_();
      f.get(matchOffPtr).get(pos).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(mStart);
      f.get(matchOffPtr).get(pos).i32Const(1).i32Add().i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(mEnd);

      f.get(mStart).get(mEnd).i32LtS().if_();

      // Generalized Deep-258-Streak O(1) Fast Path (covers d=1, d=bpp, d=stride)
      f.i32Const(0).set(fastPathed);
      f.get(rel).i32Const(258).i32GeS().if_();
      f.get(rem).i32Const(516).i32GeS().if_();
      f.get(matchPoolPtr)
        .get(mEnd)
        .i32Const(1)
        .i32Sub()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .tee(tok);
      f.i32Const(16).i32ShrU().i32Const(258).i32Eq().if_();
      f.get(matchOffPtr).get(pos).i32Const(257).i32Sub().i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(kIdx);
      f.get(kIdx)
        .get(matchOffPtr)
        .get(pos)
        .i32Const(258)
        .i32Sub()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32GtS()
        .if_();
      f.get(matchPoolPtr)
        .get(kIdx)
        .i32Const(1)
        .i32Sub()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .get(tok)
        .i32Eq()
        .if_();
      f.get(matchOffPtr).get(pos).i32Const(259).i32Add().i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(kIdx);
      f.get(kIdx)
        .get(matchOffPtr)
        .get(pos)
        .i32Const(258)
        .i32Add()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32GtS()
        .if_();
      f.get(matchPoolPtr)
        .get(kIdx)
        .i32Const(1)
        .i32Sub()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .get(tok)
        .i32Eq()
        .if_();
      f.get(tok).i32Const(0xffff).i32And().set(distM1);
      f.i32Const(DIST_COST_PTR)
        .get(distM1)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Load16U(0, 1)
        .i32Const(LEN_COST_PTR + 258 * 2)
        .i32Load16U(0, 1)
        .i32Add()
        .get(dpCostPtr)
        .get(rel)
        .i32Const(258)
        .i32Add()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Add()
        .tee(candCost);
      f.get(bestCost).i32LtU().if_();
      f.get(candCost).set(bestCost);
      f.get(tok).set(bestChoice);
      f.end();
      f.i32Const(1).set(fastPathed);
      f.end();
      f.end();
      f.end();
      f.end();
      f.end();
      f.end();
      f.end();

      // Normal Pareto match evaluation
      f.get(fastPathed).i32Eqz().if_();
      f.i32Const(2).set(prevLen);
      f.i32Const(-1).set(minDistCost);
      f.get(mStart).set(mi);

      f.block();
      f.loop();
      f.get(mi).get(mEnd).i32GeS().brIf(1);

      f.get(matchPoolPtr).get(mi).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(tok);
      f.get(tok).i32Const(16).i32ShrU().set(mLen);
      f.get(tok).i32Const(0xffff).i32And().set(distM1);
      f.get(mLen).get(rem).i32GtS().if_();
      f.get(rem).set(mLen);
      f.end();

      f.i32Const(DIST_COST_PTR).get(distM1).i32Const(1).i32Shl().i32Add().i32Load16U(0, 1).set(dc);

      f.get(dc).get(minDistCost).i32LtU().if_(VAL.i32);
      f.get(dc).set(minDistCost);
      f.i32Const(3);
      f.else_();
      f.get(prevLen).i32Const(1).i32Add();
      f.end().set(startL);

      f.get(startL).get(mLen).i32LeS().if_();

      f.get(exactTrunc).if_();
      // --- 100% EXACT Truncation via Direct [startL..min(mLen,18)] + O(1) Ring-RMQ for Classes [19..257] + Direct [258] ---
      // 1) Direct loop for l in [startL .. min(mLen, 18)]
      f.get(mLen).i32Const(18).i32LtS().if_(VAL.i32);
      f.get(mLen);
      f.else_();
      f.i32Const(18);
      f.end().set(directEnd);

      f.get(startL).set(l);
      f.block();
      f.loop();
      f.get(l).get(directEnd).i32GtS().brIf(1);
      f.get(dc)
        .i32Const(LEN_COST_PTR)
        .get(l)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Load16U(0, 1)
        .i32Add()
        .get(dpCostPtr)
        .get(rel)
        .get(l)
        .i32Add()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Add()
        .tee(candCost);
      f.get(bestCost).i32LtU().if_();
      f.get(candCost).set(bestCost);
      f.get(l).i32Const(16).i32Shl().get(distM1).i32Or().set(bestChoice);
      f.end();
      f.get(l).i32Const(1).i32Add().set(l);
      f.br(0);
      f.end();
      f.end();

      // 2) Exact O(1) Ring-RMQ over length classes 12..27 (len 19..257) if mLen >= 19
      f.get(mLen).i32Const(19).i32GeS().if_();
      f.i32Const(0).set(ci);
      f.block();
      f.loop();
      f.get(ci).i32Const(16).i32GeS().brIf(1);
      f.i32Const(CLASS_BASE_PTR).get(ci).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(cBase);
      f.get(cBase).get(mLen).i32GtS().brIf(1);
      f.i32Const(CLASS_END_PTR).get(ci).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(cEnd);
      f.get(cEnd).get(startL).i32GeS().if_();
      // loL = max(startL, cBase), hiL = min(mLen, cEnd)
      f.get(startL).get(cBase).i32GtS().if_(VAL.i32);
      f.get(startL);
      f.else_();
      f.get(cBase);
      f.end().set(loL);
      f.get(mLen).get(cEnd).i32LtS().if_(VAL.i32);
      f.get(mLen);
      f.else_();
      f.get(cEnd);
      f.end().set(hiL);

      // Exact O(1) ZERO-LOOP i64 Ring Sparse Table RMQ over [rel + loL .. rel + hiL]!
      f.get(rel).get(loL).i32Add().set(qK);
      f.get(rel).get(hiL).i32Add().set(qB);
      // k = 31 - clz(qB - qK + 1) in [0..5]
      f.i32Const(31).get(qB).get(qK).i32Sub().i32Const(1).i32Add().i32Clz().i32Sub().set(v2);
      // lvlOff = SPARSE_PTR + (k << 12)
      f.i32Const(SPARSE_PTR).get(v2).i32Const(12).i32Shl().i32Add().set(bIdx);
      // stA = tbl[k][qK & 511]
      f.get(bIdx).get(qK).i32Const(511).i32And().i32Const(3).i32Shl().i32Add().i64Load(0, 3).set(stA);
      // stB = tbl[k][(qB - (1 << k) + 1) & 511]
      f.get(bIdx)
        .get(qB)
        .i32Const(1)
        .get(v2)
        .i32Shl()
        .i32Sub()
        .i32Const(1)
        .i32Add()
        .i32Const(511)
        .i32And()
        .i32Const(3)
        .i32Shl()
        .i32Add()
        .i64Load(0, 3)
        .set(stB);
      // Branchless min_u64(stA, stB) -> (minCost << 32) | argminPos
      f.get(stA).get(stB).get(stA).get(stB).i64LtU().select().tee(stA);
      f.i64Const(32).i64ShrU().i32WrapI64().set(v1);
      f.get(stA).i32WrapI64().set(p1);

      // candCost = dc + CLASS_COST[ci] + v1
      f.get(dc)
        .i32Const(CLASS_COST_PTR)
        .get(ci)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Add()
        .get(v1)
        .i32Add()
        .tee(candCost);
      f.get(bestCost).i32LtU().if_();
      f.get(candCost).set(bestCost);
      f.get(p1).get(rel).i32Sub().i32Const(16).i32Shl().get(distM1).i32Or().set(bestChoice);
      f.end();
      f.end(); // if cEnd >= startL
      f.get(ci).i32Const(1).i32Add().set(ci);
      f.br(0);
      f.end();
      f.end();

      // 3) Direct check for l = 258
      f.get(mLen).i32Const(258).i32Eq().if_();
      f.get(dc)
        .i32Const(LEN_COST_PTR + 258 * 2)
        .i32Load16U(0, 1)
        .i32Add()
        .get(dpCostPtr)
        .get(rel)
        .i32Const(258)
        .i32Add()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Add()
        .tee(candCost);
      f.get(bestCost).i32LtU().if_();
      f.get(candCost).set(bestCost);
      f.i32Const(258 << 16).get(distM1).i32Or().set(bestChoice);
      f.end();
      f.end();
      f.end(); // if mLen >= 19

      f.else_();
      // --- Fast Truncation (no segment tree): exact 3..20 + sparse interior + tail [mLen-2..mLen] ---
      f.get(mLen).i32Const(24).i32LeS().if_();
      f.get(startL).set(l);
      f.block();
      f.loop();
      f.get(l).get(mLen).i32GtS().brIf(1);
      f.get(dc)
        .i32Const(LEN_COST_PTR)
        .get(l)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Load16U(0, 1)
        .i32Add()
        .get(dpCostPtr)
        .get(rel)
        .get(l)
        .i32Add()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Add()
        .tee(candCost);
      f.get(bestCost).i32LtU().if_();
      f.get(candCost).set(bestCost);
      f.get(l).i32Const(16).i32Shl().get(distM1).i32Or().set(bestChoice);
      f.end();
      f.get(l).i32Const(1).i32Add().set(l);
      f.br(0);
      f.end();
      f.end();
      f.else_();
      f.get(startL).set(l);
      f.block();
      f.loop();
      f.get(l).i32Const(20).i32GtS().brIf(1);
      f.get(dc)
        .i32Const(LEN_COST_PTR)
        .get(l)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Load16U(0, 1)
        .i32Add()
        .get(dpCostPtr)
        .get(rel)
        .get(l)
        .i32Add()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Add()
        .tee(candCost);
      f.get(bestCost).i32LtU().if_();
      f.get(candCost).set(bestCost);
      f.get(l).i32Const(16).i32Shl().get(distM1).i32Or().set(bestChoice);
      f.end();
      f.get(l).i32Const(1).i32Add().set(l);
      f.br(0);
      f.end();
      f.end();
      f.get(mLen).i32Const(3).i32Sub().set(directEnd);
      f.block();
      f.loop();
      f.get(l).get(directEnd).i32GeS().brIf(1);
      f.get(dc)
        .i32Const(LEN_COST_PTR)
        .get(l)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Load16U(0, 1)
        .i32Add()
        .get(dpCostPtr)
        .get(rel)
        .get(l)
        .i32Add()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Add()
        .tee(candCost);
      f.get(bestCost).i32LtU().if_();
      f.get(candCost).set(bestCost);
      f.get(l).i32Const(16).i32Shl().get(distM1).i32Or().set(bestChoice);
      f.end();
      f.get(l).i32Const(48).i32LtS().if_(VAL.i32);
      f.i32Const(4);
      f.else_();
      f.get(l).i32Const(112).i32LtS().if_(VAL.i32);
      f.i32Const(8);
      f.else_();
      f.i32Const(16);
      f.end();
      f.end();
      f.get(l).i32Add().set(l);
      f.br(0);
      f.end();
      f.end();
      f.get(mLen).i32Const(2).i32Sub().set(l);
      f.block();
      f.loop();
      f.get(l).get(mLen).i32GtS().brIf(1);
      f.get(dc)
        .i32Const(LEN_COST_PTR)
        .get(l)
        .i32Const(1)
        .i32Shl()
        .i32Add()
        .i32Load16U(0, 1)
        .i32Add()
        .get(dpCostPtr)
        .get(rel)
        .get(l)
        .i32Add()
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Add()
        .tee(candCost);
      f.get(bestCost).i32LtU().if_();
      f.get(candCost).set(bestCost);
      f.get(l).i32Const(16).i32Shl().get(distM1).i32Or().set(bestChoice);
      f.end();
      f.get(l).i32Const(1).i32Add().set(l);
      f.br(0);
      f.end();
      f.end();
      f.end(); // if mLen <= 24
      f.end(); // if exactTrunc
      f.end(); // if startL <= mLen

      f.get(mLen).get(prevLen).i32GtS().if_();
      f.get(mLen).set(prevLen);
      f.end();

      f.get(mi).i32Const(1).i32Add().set(mi);
      f.br(0);
      f.end();
      f.end();
      f.end(); // if !fastPathed
      f.end(); // if mStart < mEnd
      f.end(); // if rem >= 3

      // Store dpCost[rel] and dpChoice[rel] ONCE per position!
      f.get(dpCostPtr).get(rel).i32Const(2).i32Shl().i32Add().get(bestCost).i32Store(0, 2);
      f.get(dpChoicePtr).get(rel).i32Const(2).i32Shl().i32Add().get(bestChoice).i32Store(0, 2);

      // Update 6-level i64 Ring Sparse Table (5 branchless i64 min+select ops per byte in L1 cache!)
      f.get(exactTrunc).if_();
      f.get(rel).i32Const(511).i32And().i32Const(3).i32Shl().i32Const(SPARSE_PTR).i32Add().set(bIdx);
      // Level 0: stA = ((bestCost as u64) << 32) | (rel as u64)
      f.get(bestCost).i64ExtendI32U().i64Const(32).i64Shl().get(rel).i64ExtendI32U().i64Or().tee(stA);
      f.get(bIdx).get(stA).i64Store(0x0000, 3);
      f.drop();
      // Level 1 (span 2): min(stA, tbl0[(rel + 1) & 511])
      f.i32Const(SPARSE_PTR + 0x0000).get(rel).i32Const(1).i32Add().i32Const(511).i32And().i32Const(3).i32Shl().i32Add().i64Load(0, 3).set(stB);
      f.get(stA).get(stB).get(stA).get(stB).i64LtU().select().set(stA);
      f.get(bIdx).get(stA).i64Store(0x1000, 3);
      // Level 2 (span 4): min(stA, tbl1[(rel + 2) & 511])
      f.i32Const(SPARSE_PTR + 0x1000).get(rel).i32Const(2).i32Add().i32Const(511).i32And().i32Const(3).i32Shl().i32Add().i64Load(0, 3).set(stB);
      f.get(stA).get(stB).get(stA).get(stB).i64LtU().select().set(stA);
      f.get(bIdx).get(stA).i64Store(0x2000, 3);
      // Level 3 (span 8): min(stA, tbl2[(rel + 4) & 511])
      f.i32Const(SPARSE_PTR + 0x2000).get(rel).i32Const(4).i32Add().i32Const(511).i32And().i32Const(3).i32Shl().i32Add().i64Load(0, 3).set(stB);
      f.get(stA).get(stB).get(stA).get(stB).i64LtU().select().set(stA);
      f.get(bIdx).get(stA).i64Store(0x3000, 3);
      // Level 4 (span 16): min(stA, tbl3[(rel + 8) & 511])
      f.i32Const(SPARSE_PTR + 0x3000).get(rel).i32Const(8).i32Add().i32Const(511).i32And().i32Const(3).i32Shl().i32Add().i64Load(0, 3).set(stB);
      f.get(stA).get(stB).get(stA).get(stB).i64LtU().select().set(stA);
      f.get(bIdx).get(stA).i64Store(0x4000, 3);
      // Level 5 (span 32): min(stA, tbl4[(rel + 16) & 511])
      f.i32Const(SPARSE_PTR + 0x4000).get(rel).i32Const(16).i32Add().i32Const(511).i32And().i32Const(3).i32Shl().i32Add().i64Load(0, 3).set(stB);
      f.get(stA).get(stB).get(stA).get(stB).i64LtU().select().set(stA);
      f.get(bIdx).get(stA).i64Store(0x5000, 3);
      f.end();

      f.get(rel).i32Const(1).i32Sub().set(rel);
      f.br(0);
      f.end();
      f.end();

      // Forward backtrack from cur = 0 to blockLen (NO reversal pass needed!) + in-WASM frequency & extraBits tally
      f.i32Const(LIT_FREQ_PTR).i32Const(0).i32Const(286 * 4).memoryFill();
      f.i32Const(DIST_FREQ_PTR).i32Const(0).i32Const(30 * 4).memoryFill();
      f.i32Const(0).set(extraSum);
      f.i32Const(0).set(cur);
      f.i32Const(0).set(count);

      f.block();
      f.loop();
      f.get(cur).get(blockLen).i32GeS().brIf(1);
      f.get(dpChoicePtr).get(cur).i32Const(2).i32Shl().i32Add().i32Load(0, 2).tee(tok);
      f.i32Eqz().if_();
      f.get(dataPtr).get(blockStart).i32Add().get(cur).i32Add().i32Load8U(0).set(litByte);
      f.get(tokensPtr).get(count).i32Const(2).i32Shl().i32Add().get(litByte).i32Store(0, 2);
      f.i32Const(LIT_FREQ_PTR).get(litByte).i32Const(2).i32Shl().i32Add().tee(dstAddr);
      f.get(dstAddr).i32Load(0, 2).i32Const(1).i32Add().i32Store(0, 2);
      f.get(cur).i32Const(1).i32Add().set(cur);
      f.else_();
      f.get(tokensPtr).get(count).i32Const(2).i32Shl().i32Add().get(tok).i32Store(0, 2);
      f.get(tok).i32Const(16).i32ShrU().set(mLen);
      f.get(tok).i32Const(0xffff).i32And().set(distM1);
      f.i32Const(LEN_SYM_TBL_PTR).get(mLen).i32Const(1).i32Shl().i32Add().i32Load16U(0, 1).set(symIdx);
      f.i32Const(LIT_FREQ_PTR).get(symIdx).i32Const(2).i32Shl().i32Add().tee(dstAddr);
      f.get(dstAddr).i32Load(0, 2).i32Const(1).i32Add().i32Store(0, 2);
      f.i32Const(DIST_SYM_TBL_PTR).get(distM1).i32Add().i32Load8U(0).set(symIdx);
      f.i32Const(DIST_FREQ_PTR).get(symIdx).i32Const(2).i32Shl().i32Add().tee(dstAddr);
      f.get(dstAddr).i32Load(0, 2).i32Const(1).i32Add().i32Store(0, 2);
      f.get(extraSum)
        .i32Const(LEN_EX_TBL_PTR)
        .get(mLen)
        .i32Add()
        .i32Load8U(0)
        .i32Add()
        .i32Const(DIST_EX_TBL_PTR)
        .get(distM1)
        .i32Add()
        .i32Load8U(0)
        .i32Add()
        .set(extraSum);
      f.get(cur).get(mLen).i32Add().set(cur);
      f.end();
      f.get(count).i32Const(1).i32Add().set(count);
      f.br(0);
      f.end();
      f.end();

      f.i32Const(LIT_FREQ_PTR + 256 * 4).i32Const(1).i32Store(0, 2);
      f.i32Const(EXTRA_BITS_PTR).get(extraSum).i32Store(0, 2);
      f.get(count);
    },
    'dpParse'
  );

  // Function 5: buildHuffLens(freqPtr, numSyms, maxBits, outLenPtr) -> Exact Package-Merge in WASM (i64 weights)!
  const fnBuildHuffLens = mod.addFunc(
    [VAL.i32, VAL.i32, VAL.i32, VAL.i32],
    [],
    (f) => {
      const freqPtr = 0;
      const numSyms = 1;
      const maxBits = 2;
      const outLenPtr = 3;

      const i = f.local(VAL.i32);
      const j = f.local(VAL.i32);
      const activeCount = f.local(VAL.i32);
      const s = f.local(VAL.i32);
      const sj = f.local(VAL.i32);
      const w = f.local(VAL.i32);
      const wj = f.local(VAL.i32);
      const nodeCount = f.local(VAL.i32);
      const prevPtr = f.local(VAL.i32);
      const curPtr = f.local(VAL.i32);
      const prevLen = f.local(VAL.i32);
      const level = f.local(VAL.i32);
      const numPkgs = f.local(VAL.i32);
      const lNode = f.local(VAL.i32);
      const rNode = f.local(VAL.i32);
      const li = f.local(VAL.i32);
      const pi = f.local(VAL.i32);
      const ci = f.local(VAL.i32);
      const tmp = f.local(VAL.i32);
      const take = f.local(VAL.i32);
      const sp = f.local(VAL.i32);
      const node = f.local(VAL.i32);
      const sym = f.local(VAL.i32);

      // Zero outLenPtr[0..numSyms-1]
      f.get(outLenPtr).i32Const(0).get(numSyms).memoryFill();

      // Collect active symbols (freq > 0)
      f.i32Const(0).set(activeCount);
      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).get(numSyms).i32GeS().brIf(1);
      f.get(freqPtr).get(i).i32Const(2).i32Shl().i32Add().i32Load(0, 2).if_();
      f.i32Const(PM_ACTIVE_PTR).get(activeCount).i32Const(2).i32Shl().i32Add().get(i).i32Store(0, 2);
      f.get(activeCount).i32Const(1).i32Add().set(activeCount);
      f.end();
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      f.get(activeCount).i32Eqz().if_();
      f.return_();
      f.end();

      f.get(activeCount).i32Const(1).i32Eq().if_();
      f.get(outLenPtr).i32Const(PM_ACTIVE_PTR).i32Load(0, 2).i32Add().i32Const(1).i32Store8(0);
      f.return_();
      f.end();

      // Deterministic insertion sort by (freq asc, sym asc)
      f.i32Const(1).set(i);
      f.block();
      f.loop();
      f.get(i).get(activeCount).i32GeS().brIf(1);
      f.i32Const(PM_ACTIVE_PTR).get(i).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(s);
      f.get(freqPtr).get(s).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(w);
      f.get(i).i32Const(1).i32Sub().set(j);
      f.block();
      f.loop();
      f.get(j).i32Const(0).i32LtS().brIf(1);
      f.i32Const(PM_ACTIVE_PTR).get(j).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(sj);
      f.get(freqPtr).get(sj).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(wj);
      // if (wj < w || (wj == w && sj < s)) break
      f.get(wj).get(w).i32LtU().brIf(1);
      f.get(wj).get(w).i32Eq().get(sj).get(s).i32LtS().i32And().brIf(1);
      f.i32Const(PM_ACTIVE_PTR).get(j).i32Const(1).i32Add().i32Const(2).i32Shl().i32Add().get(sj).i32Store(0, 2);
      f.get(j).i32Const(1).i32Sub().set(j);
      f.br(0);
      f.end();
      f.end();
      f.i32Const(PM_ACTIVE_PTR).get(j).i32Const(1).i32Add().i32Const(2).i32Shl().i32Add().get(s).i32Store(0, 2);
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      // Build leaf nodes [0 .. activeCount - 1]
      f.get(activeCount).set(nodeCount);
      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).get(activeCount).i32GeS().brIf(1);
      f.i32Const(PM_ACTIVE_PTR).get(i).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(s);
      f.i32Const(PM_WEIGHT_PTR)
        .get(i)
        .i32Const(3)
        .i32Shl()
        .i32Add()
        .get(freqPtr)
        .get(s)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i64ExtendI32U()
        .i64Store(0, 3);
      f.i32Const(PM_SYM_PTR).get(i).i32Const(2).i32Shl().i32Add().get(s).i32Store(0, 2);
      f.i32Const(PM_LEFT_PTR).get(i).i32Const(2).i32Shl().i32Add().i32Const(-1).i32Store(0, 2);
      f.i32Const(PM_RIGHT_PTR).get(i).i32Const(2).i32Shl().i32Add().i32Const(-1).i32Store(0, 2);
      f.i32Const(PM_LIST_A_PTR).get(i).i32Const(2).i32Shl().i32Add().get(i).i32Store(0, 2);
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      f.i32Const(PM_LIST_A_PTR).set(prevPtr);
      f.i32Const(PM_LIST_B_PTR).set(curPtr);
      f.get(activeCount).set(prevLen);

      // Package-Merge levels 1 .. maxBits - 1
      f.i32Const(1).set(level);
      f.block();
      f.loop();
      f.get(level).get(maxBits).i32GeS().brIf(1);

      f.get(prevLen).i32Const(1).i32ShrU().set(numPkgs);
      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).get(numPkgs).i32GeS().brIf(1);
      f.get(prevPtr).get(i).i32Const(3).i32Shl().i32Add().i32Load(0, 2).set(lNode);
      f.get(prevPtr).get(i).i32Const(3).i32Shl().i32Add().i32Const(4).i32Add().i32Load(0, 2).set(rNode);
      // pmWeight[nodeCount] = pmWeight[lNode] + pmWeight[rNode]
      f.i32Const(PM_WEIGHT_PTR)
        .get(nodeCount)
        .i32Const(3)
        .i32Shl()
        .i32Add()
        .i32Const(PM_WEIGHT_PTR)
        .get(lNode)
        .i32Const(3)
        .i32Shl()
        .i32Add()
        .i64Load(0, 3)
        .i32Const(PM_WEIGHT_PTR)
        .get(rNode)
        .i32Const(3)
        .i32Shl()
        .i32Add()
        .i64Load(0, 3)
        .i64Add()
        .i64Store(0, 3);
      f.i32Const(PM_SYM_PTR).get(nodeCount).i32Const(2).i32Shl().i32Add().i32Const(-1).i32Store(0, 2);
      f.i32Const(PM_LEFT_PTR).get(nodeCount).i32Const(2).i32Shl().i32Add().get(lNode).i32Store(0, 2);
      f.i32Const(PM_RIGHT_PTR).get(nodeCount).i32Const(2).i32Shl().i32Add().get(rNode).i32Store(0, 2);
      f.i32Const(PM_PKGS_PTR).get(i).i32Const(2).i32Shl().i32Add().get(nodeCount).i32Store(0, 2);
      f.get(nodeCount).i32Const(1).i32Add().set(nodeCount);
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      // Merge sorted leaves (0..activeCount-1) and sorted PM_PKGS (0..numPkgs-1) into curPtr
      f.i32Const(0).set(li);
      f.i32Const(0).set(pi);
      f.i32Const(0).set(ci);
      f.block();
      f.loop();
      f.get(li).get(activeCount).i32GeS().get(pi).get(numPkgs).i32GeS().i32Or().brIf(1);
      f.i32Const(PM_PKGS_PTR).get(pi).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(rNode);
      // Compare pmWeight[li] <= pmWeight[rNode]
      f.i32Const(PM_WEIGHT_PTR).get(li).i32Const(3).i32Shl().i32Add().i64Load(0, 3);
      f.i32Const(PM_WEIGHT_PTR).get(rNode).i32Const(3).i32Shl().i32Add().i64Load(0, 3);
      f.op(0x57); // i64.le_s (weights are non-negative << 2^62)
      f.if_();
      f.get(curPtr).get(ci).i32Const(2).i32Shl().i32Add().get(li).i32Store(0, 2);
      f.get(li).i32Const(1).i32Add().set(li);
      f.else_();
      f.get(curPtr).get(ci).i32Const(2).i32Shl().i32Add().get(rNode).i32Store(0, 2);
      f.get(pi).i32Const(1).i32Add().set(pi);
      f.end();
      f.get(ci).i32Const(1).i32Add().set(ci);
      f.br(0);
      f.end();
      f.end();

      // Remaining leaves
      f.block();
      f.loop();
      f.get(li).get(activeCount).i32GeS().brIf(1);
      f.get(curPtr).get(ci).i32Const(2).i32Shl().i32Add().get(li).i32Store(0, 2);
      f.get(li).i32Const(1).i32Add().set(li);
      f.get(ci).i32Const(1).i32Add().set(ci);
      f.br(0);
      f.end();
      f.end();

      // Remaining packages
      f.block();
      f.loop();
      f.get(pi).get(numPkgs).i32GeS().brIf(1);
      f.get(curPtr)
        .get(ci)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Const(PM_PKGS_PTR)
        .get(pi)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Store(0, 2);
      f.get(pi).i32Const(1).i32Add().set(pi);
      f.get(ci).i32Const(1).i32Add().set(ci);
      f.br(0);
      f.end();
      f.end();

      // Swap prevPtr and curPtr
      f.get(prevPtr).set(tmp);
      f.get(curPtr).set(prevPtr);
      f.get(tmp).set(curPtr);
      f.get(ci).set(prevLen);

      f.get(level).i32Const(1).i32Add().set(level);
      f.br(0);
      f.end();
      f.end();

      // Traverse first 2*(activeCount - 1) nodes in prevPtr
      f.get(activeCount).i32Const(1).i32Sub().i32Const(1).i32Shl().set(take);
      f.i32Const(0).set(sp);
      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).get(take).i32GeS().brIf(1);
      f.i32Const(PM_STACK_PTR)
        .get(sp)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .get(prevPtr)
        .get(i)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Store(0, 2);
      f.get(sp).i32Const(1).i32Add().set(sp);
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      f.block();
      f.loop();
      f.get(sp).i32Eqz().brIf(1);
      f.get(sp).i32Const(1).i32Sub().tee(sp);
      f.i32Const(2).i32Shl().i32Const(PM_STACK_PTR).i32Add().i32Load(0, 2).set(node);
      f.i32Const(PM_SYM_PTR).get(node).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(sym);
      f.get(sym).i32Const(0).i32GeS().if_();
      // outLenPtr[sym]++
      f.get(outLenPtr)
        .get(sym)
        .i32Add()
        .get(outLenPtr)
        .get(sym)
        .i32Add()
        .i32Load8U(0)
        .i32Const(1)
        .i32Add()
        .i32Store8(0);
      f.else_();
      f.i32Const(PM_STACK_PTR)
        .get(sp)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Const(PM_LEFT_PTR)
        .get(node)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Store(0, 2);
      f.get(sp).i32Const(1).i32Add().set(sp);
      f.i32Const(PM_STACK_PTR)
        .get(sp)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Const(PM_RIGHT_PTR)
        .get(node)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Store(0, 2);
      f.get(sp).i32Const(1).i32Add().set(sp);
      f.end();
      f.br(0);
      f.end();
      f.end();
    },
    'buildHuffLens'
  );

  // Function 4: evalFastBlock(litFreqPtr, distFreqPtr, extraBits, rawLen) -> min(stored, fixed, fastDynamic) bits in WASM!
  const fnEvalFastBlock = mod.addFunc(
    [VAL.i32, VAL.i32, VAL.i32, VAL.i32],
    [VAL.i32],
    (f) => {
      const litFreqPtr = 0;
      const distFreqPtr = 1;
      const extraBits = 2;
      const rawLen = 3;

      const best = f.local(VAL.i32);
      const chunks = f.local(VAL.i32);
      const bits = f.local(VAL.i32);
      const i = f.local(VAL.i32);
      const freq = f.local(VAL.i32);
      const numLit = f.local(VAL.i32);
      const numDist = f.local(VAL.i32);
      const total = f.local(VAL.i32);
      const v = f.local(VAL.i32);
      const run = f.local(VAL.i32);
      const take = f.local(VAL.i32);
      const hdrEx = f.local(VAL.i32);
      const numCL = f.local(VAL.i32);

      // 1) Stored block bits (conservative alignment=7)
      f.get(rawLen).i32Eqz().if_();
      f.i32Const(42).set(best);
      f.else_();
      f.get(rawLen).i32Const(65534).i32Add().i32Const(65535).i32DivU().set(chunks);
      f.i32Const(42)
        .get(chunks)
        .i32Const(1)
        .i32Sub()
        .i32Const(40)
        .i32Mul()
        .i32Add()
        .get(rawLen)
        .i32Const(3)
        .i32Shl()
        .i32Add()
        .set(best);
      f.end();

      // 2) Fixed Huffman bits
      f.i32Const(3).get(extraBits).i32Add().set(bits);
      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).i32Const(286).i32GeS().brIf(1);
      f.get(litFreqPtr).get(i).i32Const(2).i32Shl().i32Add().i32Load(0, 2).tee(freq).if_();
      f.get(bits)
        .get(freq)
        .i32Const(FIXED_LIT_LEN_PTR)
        .get(i)
        .i32Add()
        .i32Load8U(0)
        .i32Mul()
        .i32Add()
        .set(bits);
      f.end();
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).i32Const(30).i32GeS().brIf(1);
      f.get(distFreqPtr).get(i).i32Const(2).i32Shl().i32Add().i32Load(0, 2).tee(freq).if_();
      f.get(bits).get(freq).i32Const(5).i32Mul().i32Add().set(bits);
      f.end();
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      f.get(bits).get(best).i32LtU().if_();
      f.get(bits).set(best);
      f.end();

      // 3) Dynamic Huffman (WASM Package-Merge + fast greedy RLE header)
      f.get(litFreqPtr).i32Const(286).i32Const(15).i32Const(EVAL_LIT_LEN_PTR).call(fnBuildHuffLens);
      f.get(distFreqPtr).i32Const(30).i32Const(15).i32Const(EVAL_DIST_LEN_PTR).call(fnBuildHuffLens);

      // Body bits
      f.i32Const(3).get(extraBits).i32Add().set(bits);
      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).i32Const(286).i32GeS().brIf(1);
      f.get(litFreqPtr).get(i).i32Const(2).i32Shl().i32Add().i32Load(0, 2).tee(freq).if_();
      f.get(bits)
        .get(freq)
        .i32Const(EVAL_LIT_LEN_PTR)
        .get(i)
        .i32Add()
        .i32Load8U(0)
        .i32Mul()
        .i32Add()
        .set(bits);
      f.end();
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).i32Const(30).i32GeS().brIf(1);
      f.get(distFreqPtr).get(i).i32Const(2).i32Shl().i32Add().i32Load(0, 2).tee(freq).if_();
      f.get(bits)
        .get(freq)
        .i32Const(EVAL_DIST_LEN_PTR)
        .get(i)
        .i32Add()
        .i32Load8U(0)
        .i32Mul()
        .i32Add()
        .set(bits);
      f.end();
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      // Trim numLit >= 257 and numDist >= 1
      f.i32Const(286).set(numLit);
      f.block();
      f.loop();
      f.get(numLit).i32Const(257).i32LeS().brIf(1);
      f.i32Const(EVAL_LIT_LEN_PTR).get(numLit).i32Const(1).i32Sub().i32Add().i32Load8U(0).brIf(1);
      f.get(numLit).i32Const(1).i32Sub().set(numLit);
      f.br(0);
      f.end();
      f.end();

      f.i32Const(30).set(numDist);
      f.block();
      f.loop();
      f.get(numDist).i32Const(1).i32LeS().brIf(1);
      f.i32Const(EVAL_DIST_LEN_PTR).get(numDist).i32Const(1).i32Sub().i32Add().i32Load8U(0).brIf(1);
      f.get(numDist).i32Const(1).i32Sub().set(numDist);
      f.br(0);
      f.end();
      f.end();

      // Combine into EVAL_COMB_PTR
      f.i32Const(EVAL_COMB_PTR).i32Const(EVAL_LIT_LEN_PTR).get(numLit).memoryCopy();
      f.i32Const(EVAL_COMB_PTR).get(numLit).i32Add().i32Const(EVAL_DIST_LEN_PTR).get(numDist).memoryCopy();
      f.get(numLit).get(numDist).i32Add().set(total);

      // Greedy RLE tally into EVAL_CL_FREQ_PTR[19]
      f.i32Const(EVAL_CL_FREQ_PTR).i32Const(0).i32Const(19 * 4).memoryFill();
      f.i32Const(0).set(hdrEx);
      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).get(total).i32GeS().brIf(1);
      f.i32Const(EVAL_COMB_PTR).get(i).i32Add().i32Load8U(0).set(v);
      f.i32Const(1).set(run);
      f.block();
      f.loop();
      f.get(i).get(run).i32Add().get(total).i32GeS().brIf(1);
      f.i32Const(EVAL_COMB_PTR).get(i).get(run).i32Add().i32Add().i32Load8U(0).get(v).i32Ne().brIf(1);
      f.get(run).i32Const(1).i32Add().set(run);
      f.br(0);
      f.end();
      f.end();

      f.get(v).i32Eqz().if_();
      // Zero run
      f.block();
      f.loop();
      f.get(run).i32Const(11).i32LtS().brIf(1);
      f.get(run).i32Const(138).i32LtS().if_(VAL.i32);
      f.get(run);
      f.else_();
      f.i32Const(138);
      f.end().set(take);
      f.i32Const(EVAL_CL_FREQ_PTR + 18 * 4)
        .i32Const(EVAL_CL_FREQ_PTR + 18 * 4)
        .i32Load(0, 2)
        .i32Const(1)
        .i32Add()
        .i32Store(0, 2);
      f.get(hdrEx).i32Const(7).i32Add().set(hdrEx);
      f.get(run).get(take).i32Sub().set(run);
      f.get(i).get(take).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();
      f.get(run).i32Const(3).i32GeS().if_();
      f.i32Const(EVAL_CL_FREQ_PTR + 17 * 4)
        .i32Const(EVAL_CL_FREQ_PTR + 17 * 4)
        .i32Load(0, 2)
        .i32Const(1)
        .i32Add()
        .i32Store(0, 2);
      f.get(hdrEx).i32Const(3).i32Add().set(hdrEx);
      f.get(i).get(run).i32Add().set(i);
      f.else_();
      f.i32Const(EVAL_CL_FREQ_PTR)
        .i32Const(EVAL_CL_FREQ_PTR)
        .i32Load(0, 2)
        .get(run)
        .i32Add()
        .i32Store(0, 2);
      f.get(i).get(run).i32Add().set(i);
      f.end();
      f.else_();
      // Nonzero run
      f.i32Const(EVAL_CL_FREQ_PTR)
        .get(v)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Const(EVAL_CL_FREQ_PTR)
        .get(v)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Const(1)
        .i32Add()
        .i32Store(0, 2);
      f.get(i).i32Const(1).i32Add().set(i);
      f.get(run).i32Const(1).i32Sub().set(run);
      f.block();
      f.loop();
      f.get(run).i32Const(3).i32LtS().brIf(1);
      f.get(run).i32Const(6).i32LtS().if_(VAL.i32);
      f.get(run);
      f.else_();
      f.i32Const(6);
      f.end().set(take);
      f.i32Const(EVAL_CL_FREQ_PTR + 16 * 4)
        .i32Const(EVAL_CL_FREQ_PTR + 16 * 4)
        .i32Load(0, 2)
        .i32Const(1)
        .i32Add()
        .i32Store(0, 2);
      f.get(hdrEx).i32Const(2).i32Add().set(hdrEx);
      f.get(run).get(take).i32Sub().set(run);
      f.get(i).get(take).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();
      f.get(run).i32Const(0).i32GtS().if_();
      f.i32Const(EVAL_CL_FREQ_PTR)
        .get(v)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Const(EVAL_CL_FREQ_PTR)
        .get(v)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .get(run)
        .i32Add()
        .i32Store(0, 2);
      f.get(i).get(run).i32Add().set(i);
      f.end();
      f.end();

      f.br(0);
      f.end();
      f.end();

      // Build CL Huffman lengths (max 7 bits)
      f.i32Const(EVAL_CL_FREQ_PTR).i32Const(19).i32Const(7).i32Const(EVAL_CL_LEN_PTR).call(fnBuildHuffLens);
      f.i32Const(19).set(numCL);
      f.block();
      f.loop();
      f.get(numCL).i32Const(4).i32LeS().brIf(1);
      f.i32Const(EVAL_CL_LEN_PTR)
        .i32Const(CL_ORDER_PTR)
        .get(numCL)
        .i32Const(1)
        .i32Sub()
        .i32Add()
        .i32Load8U(0)
        .i32Add()
        .i32Load8U(0)
        .brIf(1);
      f.get(numCL).i32Const(1).i32Sub().set(numCL);
      f.br(0);
      f.end();
      f.end();

      // Header bits = 14 + 3*numCL + hdrEx + sum(clFreq[s] * clLen[s])
      f.get(bits).i32Const(14).i32Add().get(numCL).i32Const(3).i32Mul().i32Add().get(hdrEx).i32Add().set(bits);
      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).i32Const(19).i32GeS().brIf(1);
      f.i32Const(EVAL_CL_FREQ_PTR).get(i).i32Const(2).i32Shl().i32Add().i32Load(0, 2).tee(freq).if_();
      f.get(bits)
        .get(freq)
        .i32Const(EVAL_CL_LEN_PTR)
        .get(i)
        .i32Add()
        .i32Load8U(0)
        .i32Mul()
        .i32Add()
        .set(bits);
      f.end();
      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      f.get(bits).get(best).i32LtU().if_();
      f.get(bits).set(best);
      f.end();

      f.get(best);
    },
    'evalFastBlock'
  );

  // Function 5: solveBlockPartitionDP(K, splitPenaltyBits) -> Exact O(K^2) globally optimal block partition in WASM!
  mod.addFunc(
    [VAL.i32, VAL.i32],
    [VAL.i32],
    (f) => {
      const K = 0;
      const splitPenalty = 1;

      const j = f.local(VAL.i32);
      const i = f.local(VAL.i32);
      const s = f.local(VAL.i32);
      const offJ = f.local(VAL.i32);
      const offI = f.local(VAL.i32);
      const dOffJ = f.local(VAL.i32);
      const dOffI = f.local(VAL.i32);
      const exJ = f.local(VAL.i32);
      const byteJ = f.local(VAL.i32);
      const bestJ = f.local(VAL.i32);
      const bestI = f.local(VAL.i32);
      const cand = f.local(VAL.i32);

      // dp[0] = 0; prev[0] = -1
      f.i32Const(DP_BEST_COST_PTR).i32Const(0).i32Store(0, 2);
      f.i32Const(DP_PREV_CUT_PTR).i32Const(-1).i32Store(0, 2);

      f.i32Const(1).set(j);
      f.block();
      f.loop();
      f.get(j).get(K).i32GtS().brIf(1);

      f.i32Const(0x7fffffff).set(bestJ);
      f.i32Const(0).set(bestI);
      f.get(j).i32Const(286 * 4).i32Mul().i32Const(DP_PREF_LIT_PTR).i32Add().set(offJ);
      f.get(j).i32Const(30 * 4).i32Mul().i32Const(DP_PREF_DIST_PTR).i32Add().set(dOffJ);
      f.i32Const(DP_PREF_EXTRA_PTR).get(j).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(exJ);
      f.i32Const(DP_CP_BYTE_PTR).get(j).i32Const(2).i32Shl().i32Add().i32Load(0, 2).set(byteJ);

      f.i32Const(0).set(i);
      f.block();
      f.loop();
      f.get(i).get(j).i32GeS().brIf(1);

      // Subtract prefLit[j] - prefLit[i] -> EVAL_LIT_FREQ_PTR[0..285]
      f.get(i).i32Const(286 * 4).i32Mul().i32Const(DP_PREF_LIT_PTR).i32Add().set(offI);
      f.i32Const(0).set(s);
      f.block();
      f.loop();
      f.get(s).i32Const(286 * 4).i32GeS().brIf(1);
      f.i32Const(EVAL_LIT_FREQ_PTR)
        .get(s)
        .i32Add()
        .get(offJ)
        .get(s)
        .i32Add()
        .i32Load(0, 2)
        .get(offI)
        .get(s)
        .i32Add()
        .i32Load(0, 2)
        .i32Sub()
        .i32Store(0, 2);
      f.get(s).i32Const(4).i32Add().set(s);
      f.br(0);
      f.end();
      f.end();
      f.i32Const(EVAL_LIT_FREQ_PTR + 256 * 4).i32Const(1).i32Store(0, 2);

      // Subtract prefDist[j] - prefDist[i] -> EVAL_DIST_FREQ_PTR[0..29]
      f.get(i).i32Const(30 * 4).i32Mul().i32Const(DP_PREF_DIST_PTR).i32Add().set(dOffI);
      f.i32Const(0).set(s);
      f.block();
      f.loop();
      f.get(s).i32Const(30 * 4).i32GeS().brIf(1);
      f.i32Const(EVAL_DIST_FREQ_PTR)
        .get(s)
        .i32Add()
        .get(dOffJ)
        .get(s)
        .i32Add()
        .i32Load(0, 2)
        .get(dOffI)
        .get(s)
        .i32Add()
        .i32Load(0, 2)
        .i32Sub()
        .i32Store(0, 2);
      f.get(s).i32Const(4).i32Add().set(s);
      f.br(0);
      f.end();
      f.end();

      // cand = dp[i] + evalFastBlock(lit, dist, exJ - exI, byteJ - byteI) + (i > 0 ? splitPenalty : 0)
      f.i32Const(DP_BEST_COST_PTR).get(i).i32Const(2).i32Shl().i32Add().i32Load(0, 2);
      f.i32Const(EVAL_LIT_FREQ_PTR)
        .i32Const(EVAL_DIST_FREQ_PTR)
        .get(exJ)
        .i32Const(DP_PREF_EXTRA_PTR)
        .get(i)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Sub()
        .get(byteJ)
        .i32Const(DP_CP_BYTE_PTR)
        .get(i)
        .i32Const(2)
        .i32Shl()
        .i32Add()
        .i32Load(0, 2)
        .i32Sub()
        .call(fnEvalFastBlock)
        .i32Add();
      f.get(i).i32Const(0).i32GtS().if_(VAL.i32);
      f.get(splitPenalty);
      f.else_();
      f.i32Const(0);
      f.end();
      f.i32Add().tee(cand);

      f.get(bestJ).i32LtU().if_();
      f.get(cand).set(bestJ);
      f.get(i).set(bestI);
      f.end();

      f.get(i).i32Const(1).i32Add().set(i);
      f.br(0);
      f.end();
      f.end();

      f.i32Const(DP_BEST_COST_PTR).get(j).i32Const(2).i32Shl().i32Add().get(bestJ).i32Store(0, 2);
      f.i32Const(DP_PREV_CUT_PTR).get(j).i32Const(2).i32Shl().i32Add().get(bestI).i32Store(0, 2);

      f.get(j).i32Const(1).i32Add().set(j);
      f.br(0);
      f.end();
      f.end();

      f.i32Const(DP_BEST_COST_PTR).get(K).i32Const(2).i32Shl().i32Add().i32Load(0, 2);
    },
    'solveBlockPartitionDP'
  );

  return mod.build();
}

interface DeflateWasmExports {
  memory: WebAssembly.Memory;
  findMatches(
    dataPtr: number,
    n: number,
    matchOffPtr: number,
    matchPoolPtr: number,
    maxPool: number,
    btDepth: number,
    numProbes: number,
    niceLen: number,
    bpp: number,
    stride: number
  ): number;
  buildCostTables(): void;
  dpParse(
    dataPtr: number,
    matchOffPtr: number,
    matchPoolPtr: number,
    dpCostPtr: number,
    dpChoicePtr: number,
    tokensPtr: number,
    blockStart: number,
    blockEnd: number,
    exactTrunc: number
  ): number;
  buildHuffLens(freqPtr: number, numSyms: number, maxBits: number, outLenPtr: number): void;
  evalFastBlock(litFreqPtr: number, distFreqPtr: number, extraBits: number, rawLen: number): number;
  solveBlockPartitionDP(K: number, splitPenaltyBits: number): number;
}

function align16(x: number): number {
  return (x + 15) & ~15;
}

export interface DpTallyResult {
  count: number;
  extraBits: number;
  litFreq: Uint32Array;
  distFreq: Uint32Array;
}

export class DeflateWasmEngine {
  private readonly exports: DeflateWasmExports;
  private u8: Uint8Array;
  private u16: Uint16Array;
  private u32: Uint32Array;
  private i32: Int32Array;
  private staticTablesLoaded = false;

  dataPtr = BASE_DATA_PTR;
  matchOffPtr = 0;
  dpCostPtr = 0;
  dpChoicePtr = 0;
  tokensPtr = 0;
  matchPoolPtr = 0;
  maxPool = 0;
  n = 0;

  constructor() {
    const bytes = buildDeflateWasmModule();
    const mod = new WebAssembly.Module(bytes);
    const inst = new WebAssembly.Instance(mod);
    this.exports = inst.exports as unknown as DeflateWasmExports;
    this.u8 = new Uint8Array(this.exports.memory.buffer);
    this.u16 = new Uint16Array(this.exports.memory.buffer);
    this.u32 = new Uint32Array(this.exports.memory.buffer);
    this.i32 = new Int32Array(this.exports.memory.buffer);
  }

  private refreshViews(): void {
    const buf = this.exports.memory.buffer;
    if (this.u8.buffer !== buf) {
      this.u8 = new Uint8Array(buf);
      this.u16 = new Uint16Array(buf);
      this.u32 = new Uint32Array(buf);
      this.i32 = new Int32Array(buf);
    }
  }

  private ensureBytes(totalBytes: number): void {
    const curBytes = this.exports.memory.buffer.byteLength;
    if (totalBytes <= curBytes) return;
    const needPages = Math.ceil((totalBytes - curBytes) / 65536);
    this.exports.memory.grow(needPages);
    this.refreshViews();
  }

  initStaticTables(
    lenSym: Uint16Array,
    lenExBits: Uint8Array,
    distSym: Uint8Array,
    distExBits: Uint8Array,
    fixedLitLens: Uint8Array,
    clOrder: Uint8Array
  ): void {
    if (this.staticTablesLoaded) return;
    this.refreshViews();
    this.u16.set(lenSym, LEN_SYM_TBL_PTR >>> 1);
    this.u8.set(lenExBits, LEN_EX_TBL_PTR);
    this.u8.set(distSym, DIST_SYM_TBL_PTR);
    this.u8.set(distExBits, DIST_EX_TBL_PTR);
    this.u8.set(fixedLitLens, FIXED_LIT_LEN_PTR);
    this.u8.set(clOrder, CL_ORDER_PTR);
    const cb = CLASS_BASE_PTR >>> 2;
    const ce = CLASS_END_PTR >>> 2;
    for (let i = 0; i < 16; i++) {
      this.i32[cb + i] = CLASS_BASES[i];
      this.i32[ce + i] = CLASS_ENDS[i];
    }
    this.staticTablesLoaded = true;
  }

  prepareInput(data: Uint8Array, btDepth: number, stride = 0, bpp = 0, niceLen = 258): number {
    const n = data.length;
    this.n = n;
    const dataBytes = align16(n + 16);
    const arrBytes = align16((n + 1) * 4);
    const tokBytes = align16(Math.max(n, 1) * 4);
    const maxPool = Math.min(18_000_000, Math.max(1_048_576, n * 5));

    this.dataPtr = BASE_DATA_PTR;
    this.matchOffPtr = this.dataPtr + dataBytes;
    this.dpCostPtr = this.matchOffPtr + arrBytes;
    this.dpChoicePtr = this.dpCostPtr + arrBytes;
    this.tokensPtr = this.dpChoicePtr + arrBytes;
    this.matchPoolPtr = this.tokensPtr + tokBytes;
    this.maxPool = maxPool;

    const totalBytes = this.matchPoolPtr + (maxPool + 4) * 4;
    this.ensureBytes(totalBytes);

    this.u8.set(data, this.dataPtr);
    this.u8.fill(0, this.dataPtr + n, this.dataPtr + n + 16);

    // Expanded PNG spatial stride probes (horizontal 1..4*bpp + vertical stride±bpp, 2/3/4/8*stride)
    const rawProbes: number[] = [1];
    if (bpp > 1) {
      rawProbes.push(bpp, bpp * 2, bpp * 3, bpp * 4);
    }
    if (stride > 0) {
      if (bpp > 0 && stride > bpp) rawProbes.push(stride - bpp);
      rawProbes.push(stride);
      if (bpp > 0) rawProbes.push(stride + bpp);
      rawProbes.push(stride * 2, stride * 3, stride * 4, stride * 8);
    }
    const probes = Array.from(new Set(rawProbes.filter((d) => d >= 1 && d <= 32768))).sort((a, b) => a - b);
    const numProbes = Math.min(probes.length, 16);
    const pBase = PROBES_PTR >>> 2;
    for (let i = 0; i < numProbes; i++) {
      this.i32[pBase + i] = probes[i];
    }

    return this.exports.findMatches(
      this.dataPtr,
      n,
      this.matchOffPtr,
      this.matchPoolPtr,
      this.maxPool,
      btDepth,
      numProbes,
      niceLen,
      bpp > 1 ? bpp : 0,
      stride > 1 && stride <= 32768 ? stride : 0
    );
  }

  setSymCosts(litLenSymCost: Uint16Array, distSymCost: Uint16Array): void {
    this.refreshViews();
    this.u16.set(litLenSymCost, SYM_LITLEN_COST_PTR >>> 1);
    this.u16.set(distSymCost, SYM_DIST_COST_PTR >>> 1);
    this.exports.buildCostTables();
  }

  dpParseTally(blockStart: number, blockEnd: number, exactTrunc = true): DpTallyResult {
    const count = this.exports.dpParse(
      this.dataPtr,
      this.matchOffPtr,
      this.matchPoolPtr,
      this.dpCostPtr,
      this.dpChoicePtr,
      this.tokensPtr,
      blockStart,
      blockEnd,
      exactTrunc ? 1 : 0
    );
    this.refreshViews();
    const extraBits = this.u32[EXTRA_BITS_PTR >>> 2];
    const litStart = LIT_FREQ_PTR >>> 2;
    const distStart = DIST_FREQ_PTR >>> 2;
    return {
      count,
      extraBits,
      litFreq: this.u32.subarray(litStart, litStart + 286),
      distFreq: this.u32.subarray(distStart, distStart + 30),
    };
  }

  // Zero-copy fast evaluation of the LAST dpParseTally result directly in WASM memory!
  evalLastDpFast(rawLen: number): number {
    const extraBits = this.u32[EXTRA_BITS_PTR >>> 2];
    return this.exports.evalFastBlock(LIT_FREQ_PTR, DIST_FREQ_PTR, extraBits, rawLen);
  }

  // Fast block bit estimator in WASM for arbitrary frequency arrays (used by block splitter!)
  evalFastBlock(litFreq: Uint32Array, distFreq: Uint32Array, extraBits: number, rawLen: number): number {
    this.refreshViews();
    this.u32.set(litFreq, EVAL_LIT_FREQ_PTR >>> 2);
    this.u32.set(distFreq, EVAL_DIST_FREQ_PTR >>> 2);
    return this.exports.evalFastBlock(EVAL_LIT_FREQ_PTR, EVAL_DIST_FREQ_PTR, extraBits, rawLen);
  }

  // Exact O(K^2) globally optimal block partition DP completely inside WASM (K <= 128 -> ~12ms!)
  solveBlockPartitionDP(
    K: number,
    litPref: Uint32Array,
    distPref: Uint32Array,
    extraPref: Uint32Array,
    cpBytePos: number[],
    splitPenaltyBits = 16
  ): number[] {
    this.refreshViews();
    this.u32.set(litPref.subarray(0, (K + 1) * 286), DP_PREF_LIT_PTR >>> 2);
    this.u32.set(distPref.subarray(0, (K + 1) * 30), DP_PREF_DIST_PTR >>> 2);
    this.u32.set(extraPref.subarray(0, K + 1), DP_PREF_EXTRA_PTR >>> 2);
    const bOff = DP_CP_BYTE_PTR >>> 2;
    for (let i = 0; i <= K; i++) this.u32[bOff + i] = cpBytePos[i];

    this.exports.solveBlockPartitionDP(K, splitPenaltyBits);

    const prevOff = DP_PREV_CUT_PTR >>> 2;
    const cuts: number[] = [];
    let cur = K;
    while (cur > 0) {
      cuts.push(cur);
      cur = this.i32[prevOff + cur];
    }
    cuts.push(0);
    cuts.reverse();
    return cuts;
  }

  // Exact Package-Merge in WASM (~30x faster in Docker Rosetta!)
  buildHuffmanLengthsWasm(
    freqs: Uint32Array | Int32Array | Float64Array,
    numSyms: number,
    maxBits: number,
    outLens?: Uint8Array
  ): Uint8Array {
    this.refreshViews();
    const inBase = HUFF_IN_FREQ_PTR >>> 2;
    if (freqs instanceof Uint32Array) {
      this.u32.set(freqs.subarray(0, numSyms), inBase);
    } else {
      for (let i = 0; i < numSyms; i++) {
        const v = freqs[i];
        this.u32[inBase + i] = v > 0 ? Math.max(1, Math.round(v)) : 0;
      }
    }
    this.exports.buildHuffLens(HUFF_IN_FREQ_PTR, numSyms, maxBits, HUFF_OUT_LEN_PTR);
    const out = outLens ?? new Uint8Array(numSyms);
    out.set(this.u8.subarray(HUFF_OUT_LEN_PTR, HUFF_OUT_LEN_PTR + numSyms));
    return out;
  }

  copyLastTokens(count: number): Uint32Array {
    this.refreshViews();
    const tokStart = this.tokensPtr >>> 2;
    return this.u32.slice(tokStart, tokStart + count);
  }

  dpParse(blockStart: number, blockEnd: number, exactTrunc = true): Uint32Array {
    const res = this.dpParseTally(blockStart, blockEnd, exactTrunc);
    return this.copyLastTokens(res.count);
  }

  greedyParse(blockStart: number, blockEnd: number): Uint32Array {
    this.refreshViews();
    const offBase = this.matchOffPtr >>> 2;
    const poolBase = this.matchPoolPtr >>> 2;
    const dataBase = this.dataPtr;
    const out = new Uint32Array(blockEnd - blockStart);
    let outLen = 0;
    let pos = blockStart;
    while (pos < blockEnd) {
      const mStart = this.u32[offBase + pos];
      const mEnd = this.u32[offBase + pos + 1];
      if (mStart < mEnd) {
        let tok = this.u32[poolBase + mEnd - 1];
        const scanFrom = Math.max(mStart, mEnd - 3);
        for (let k = mEnd - 2; k >= scanFrom; k--) {
          const candTok = this.u32[poolBase + k];
          if ((candTok >>> 16) > (tok >>> 16)) tok = candTok;
        }
        let len = tok >>> 16;
        const rem = blockEnd - pos;
        if (len > rem) len = rem;
        if (len >= 3) {
          out[outLen++] = (len << 16) | (tok & 0xffff);
          pos += len;
          continue;
        }
      }
      out[outLen++] = this.u8[dataBase + pos];
      pos++;
    }
    return out.subarray(0, outLen);
  }
}

let sharedEngine: DeflateWasmEngine | null = null;
export function getSharedDeflateWasm(): DeflateWasmEngine {
  if (!sharedEngine) {
    sharedEngine = new DeflateWasmEngine();
  }
  return sharedEngine;
}
