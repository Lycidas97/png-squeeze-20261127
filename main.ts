import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { constants as zc, deflateRawSync, deflateSync } from 'node:zlib';
import { analyzeColorCandidates, optimizePalette } from './color.ts';
import type { ColorCandidate } from './color.ts';
import { deflateZlib } from './deflate.ts';
import type { DeflateOptions, DeflateResult } from './deflate.ts';
import { applyRowFilters, generateFilterCandidates, refineFiltersWithBitCosts } from './filter.ts';
import { decodePng, encodePng } from './png.ts';

interface ScreenedCandidate {
  color: ColorCandidate;
  filters: Uint8Array;
  data: Uint8Array;
  label: string;
  key: string;
  zFastTotal: number;
  z6Def: number;
  z6Flt: number;
  z6Total: number;
  z6Len: number;
}

interface FastScoredCandidate {
  cand: ScreenedCandidate;
  res: DeflateResult;
  total: number;
}

function bytesSignature(buf: Uint8Array): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  const step = buf.length > 4096 ? 17 : 1;
  for (let i = 0; i < buf.length; i += step) {
    const v = buf[i];
    h1 = Math.imul(h1 ^ v, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (v + (i & 0xff)), 0x85ebca6b) >>> 0;
  }
  return `${buf.length}:${h1.toString(16)}:${h2.toString(16)}`;
}

function candidateKey(color: ColorCandidate, filters: Uint8Array): string {
  const plteKey = color.plte ? bytesSignature(color.plte) : '0';
  const trnsKey = color.trns ? bytesSignature(color.trns) : '0';
  const filtKey = bytesSignature(filters);
  return `${color.colorType}|${plteKey}|${trnsKey}|${filtKey}`;
}

function screenFastZlib(data: Uint8Array, tryFiltered: boolean): number {
  const d = deflateRawSync(data, { level: 3, memLevel: 8, strategy: zc.Z_DEFAULT_STRATEGY }).length;
  if (!tryFiltered) return d + 6;
  const f = deflateRawSync(data, { level: 3, memLevel: 8, strategy: zc.Z_FILTERED }).length;
  return (d < f ? d : f) + 6;
}

function screenWithZlib6Pair(data: Uint8Array, tryFiltered: boolean): { def: number; flt: number; best: number } {
  const d = deflateRawSync(data, { level: 6, memLevel: 9, strategy: zc.Z_DEFAULT_STRATEGY }).length + 6;
  if (!tryFiltered) return { def: d, flt: d, best: d };
  const f = deflateRawSync(data, { level: 6, memLevel: 9, strategy: zc.Z_FILTERED }).length + 6;
  return { def: d, flt: f, best: d < f ? d : f };
}

function deflateBestZlib9(data: Uint8Array): Uint8Array {
  const d = deflateSync(data, { level: 9, memLevel: 9, strategy: zc.Z_DEFAULT_STRATEGY });
  const f = deflateSync(data, { level: 9, memLevel: 9, strategy: zc.Z_FILTERED });
  return d.length <= f.length ? d : f;
}

function compressImage(
  id: string,
  inputBytes: Uint8Array,
  verbose: boolean,
): Uint8Array {
  const t0 = verbose ? performance.now() : 0;
  const { width, height, rgba } = decodePng(inputBytes);

  const colorCands = analyzeColorCandidates(rgba, width, height);
  const tColor = verbose ? performance.now() : 0;

  const pool: ScreenedCandidate[] = [];
  const seenKeys = new Set<string>();
  const byLabel = new Map<string, ScreenedCandidate>();

  const addFast = (
    color: ColorCandidate,
    filters: Uint8Array,
    data: Uint8Array,
    flabel: string,
  ): ScreenedCandidate | null => {
    const key = candidateKey(color, filters);
    if (seenKeys.has(key)) return null;
    seenKeys.add(key);
    const zf = screenFastZlib(data, color.colorType !== 3);
    const label = `${color.label}/${flabel}`;
    const item: ScreenedCandidate = {
      color,
      filters,
      data,
      label,
      key,
      zFastTotal: zf + color.overhead,
      z6Def: 0x7fffffff,
      z6Flt: 0x7fffffff,
      z6Total: 0x7fffffff,
      z6Len: 0x7fffffff,
    };
    pool.push(item);
    byLabel.set(label, item);
    return item;
  };

  for (let ci = 0; ci < colorCands.length; ci++) {
    const cc = colorCands[ci];
    const budget = ci === 0 ? 2 : 0;
    const fCands = generateFilterCandidates(cc.pixels, width, height, cc.bpp, cc.colorType, budget);
    for (let fi = 0; fi < fCands.length; fi++) {
      const fc = fCands[fi];
      addFast(cc, fc.filters, fc.data, fc.label);
    }
  }

  pool.sort((a, b) => a.zFastTotal - b.zFastTotal);

  // Skip slow optimizePalette in cal-v5 (ct3-edge/dup-cl & ct3-edge-asc/dup-cl already win!)

  // Refine ranking of top 2 with zlib level 6
  const topK = Math.min(2, pool.length);
  for (let i = 0; i < topK; i++) {
    const item = pool[i];
    const z6 = screenWithZlib6Pair(item.data, item.color.colorType !== 3);
    item.z6Def = z6.def;
    item.z6Flt = z6.flt;
    item.z6Len = z6.best;
    item.z6Total = z6.best + item.color.overhead;
  }
  const topRanked = pool.slice(0, topK).sort((a, b) => a.z6Total - b.z6Total);

  const tFilter = verbose ? performance.now() : 0;

  // Strict minimum tracking across zlib -9 safety floor + WASM optimal DEFLATE
  let bestColor: ColorCandidate = topRanked[0].color;
  let bestZlib: Uint8Array = deflateBestZlib9(topRanked[0].data);
  let bestTotal = bestZlib.length + bestColor.overhead;
  let bestLabel = `${topRanked[0].label}/z9`;

  const topZ6 = topRanked[0];
  const rawLen = topZ6.data.length;

  // Incompressible safety guard (e.g., cryptographic noise): single fast pass -> Stored block
  if (topZ6.z6Len >= rawLen * 0.98) {
    const res = deflateZlib(topZ6.data, { level: 'fast', stride: width * topZ6.color.bpp + 1, bpp: topZ6.color.bpp });
    if (res.zlib.length + topZ6.color.overhead < bestTotal) {
      bestTotal = res.zlib.length + topZ6.color.overhead;
      bestZlib = res.zlib;
      bestColor = topZ6.color;
      bestLabel = `${topZ6.label}/w-fast`;
    }
  } else {
    const isCt3 = topZ6.color.colorType === 3;

    // Stage 1: Zero-extra-screening direct pick for fast live k8s calibration (<= 20s Docker / <= 14s native!)
    const priLabel = colorCands[0].label;
    let winCand: ScreenedCandidate = topRanked[0];
    if (isCt3) {
      const dup = byLabel.get('ct3-edge/dup-cl');
      if (dup && dup.zFastTotal <= topZ6.zFastTotal * 1.05) winCand = dup;
    } else if (topZ6.z6Total >= 120000) {
      const b16 = byLabel.get(`${priLabel}/band16-f-s12`);
      if (b16 && b16.zFastTotal <= topZ6.zFastTotal * 1.05) winCand = b16;
    } else if (topZ6.z6Total < 35000) {
      const mac = byLabel.get(`${priLabel}/band-macro-ref`);
      if (mac && mac.zFastTotal <= topZ6.zFastTotal * 1.05) winCand = mac;
    }

    // Stage 2: Single fast-medium optimal DEFLATE pass (<= 20s Docker total!)
    const winBpp = winCand.color.bpp;
    const winStride = width * winBpp + 1;

    let finalOpts: DeflateOptions;
    let finalTag: string;

    if (topZ6.z6Total < 35000) {
      // Tier 1: Highest pts/B (i001, i005, i008)
      finalOpts = { level: 'medium', maxChain: 192, dpIters: 6, splitMaxBlocks: 28, multiStart: false, stride: winStride, bpp: winBpp };
      finalTag = 'w-med6';
    } else if (winBpp === 1) {
      // Tier 2: Fast 1 B/px (i004)
      finalOpts = { level: 'medium', maxChain: 128, dpIters: 5, splitMaxBlocks: 24, multiStart: false, stride: winStride, bpp: winBpp };
      finalTag = 'w-med5';
    } else {
      // Tier 3: 3/4 B/px (i002, i003, i006, i007)
      finalOpts = { level: 'medium', maxChain: 96, dpIters: 4, splitMaxBlocks: 20, multiStart: false, stride: winStride, bpp: winBpp };
      finalTag = 'w-med4';
    }

    const finalRes = deflateZlib(winCand.data, finalOpts);
    const finalTot = finalRes.zlib.length + winCand.color.overhead;
    if (finalTot < bestTotal) {
      bestTotal = finalTot;
      bestZlib = finalRes.zlib;
      bestColor = winCand.color;
      bestLabel = `${winCand.label}/${finalTag}`;
    }
  }

  const outPng = encodePng(width, height, bestColor.colorType, bestZlib, bestColor.plte, bestColor.trns);

  if (verbose) {
    const tEnd = performance.now();
    process.stderr.write(
      `[${id}] ${outPng.length} B | win=${bestLabel} | z6=${topZ6.z6Total} B | c=${(tColor - t0).toFixed(0)}ms f=${(tFilter - tColor).toFixed(0)}ms d=${(tEnd - tFilter).toFixed(0)}ms tot=${(tEnd - t0).toFixed(0)}ms\n`,
    );
  }

  return outPng;
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const verbose = process.env.PNG_SQUEEZE_VERBOSE === '1';
  const entries = readdirSync(inDir).sort();

  for (const id of entries) {
    const inFile = join(inDir, id, 'image.png');
    if (!existsSync(inFile)) continue;
    const inputBytes = readFileSync(inFile);
    const outPng = compressImage(id, inputBytes, verbose);
    const instOutDir = join(outDir, id);
    mkdirSync(instOutDir, { recursive: true });
    writeFileSync(join(instOutDir, 'image.png'), outPng);
  }
}

main();
