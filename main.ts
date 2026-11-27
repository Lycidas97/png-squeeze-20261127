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

  // Palette permutation optimization on ct3 (highest pts/B leverage: i001=6.15, i005=4.46!)
  if (pool.length > 0 && pool[0].color.colorType === 3) {
    const topCt3 = pool[0];
    const cc = topCt3.color;
    if (cc.palette !== undefined && cc.numTrans !== undefined && cc.palette.length >= 3) {
      const stride = width + 1;
      const scratch = new Uint8Array(height * stride);
      const winFilters = topCt3.filters;
      const opt = optimizePalette(
        rgba,
        width,
        height,
        cc.palette,
        cc.numTrans,
        (trialPixels: Uint8Array): number => {
          applyRowFilters(trialPixels, width, height, 1, winFilters, scratch);
          return deflateRawSync(scratch, { level: 4, memLevel: 8, strategy: zc.Z_DEFAULT_STRATEGY }).length;
        },
        28,
      );
      const optColor: ColorCandidate = {
        colorType: 3,
        bpp: 1,
        pixels: opt.pixels,
        plte: opt.plte,
        trns: opt.trns,
        overhead: opt.overhead,
        label: 'ct3-opt',
      };
      const optWinData = applyRowFilters(opt.pixels, width, height, 1, winFilters);
      addFast(optColor, winFilters, optWinData, 'opt-win');
      pool.sort((a, b) => a.zFastTotal - b.zFastTotal);
    }
  }

  // Refine ranking of top 5 with zlib level 6 (tracking both default & Z_FILTERED)
  const topK = Math.min(5, pool.length);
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
    // Detect large photo/alpha streams where Z_FILTERED beats Z_DEFAULT (needs Literal-First screening!)
    const isCt3 = topZ6.color.colorType === 3;
    const isFilteredPhoto = !isCt3 && topZ6.z6Total >= 120000 && topZ6.z6Flt + 500 < topZ6.z6Def;

    // Stage 1: Tight shortlist for fast WASM BT4 screening
    const shortlist: ScreenedCandidate[] = [];
    const shortlistKeys = new Set<string>();
    const pushShort = (c: ScreenedCandidate | undefined): void => {
      if (!c || shortlistKeys.has(c.key)) return;
      shortlistKeys.add(c.key);
      shortlist.push(c);
    };

    const maxShort = isCt3 ? 3 : 2;
    if (isFilteredPhoto) {
      const priLabel = colorCands[0].label;
      const b16 = byLabel.get(`${priLabel}/band16-f-s12`);
      const macro = byLabel.get(`${priLabel}/band-macro-ref`);
      // Prefer band-macro-ref & band16-f-s12 when competitive on large Z_FILTERED photo/alpha streams
      if (macro && macro.zFastTotal <= topZ6.zFastTotal * 1.05) pushShort(macro);
      if (b16 && b16.zFastTotal <= topZ6.zFastTotal * 1.05) pushShort(b16);
      if (shortlist.length < maxShort) pushShort(topRanked[0]);
    } else {
      pushShort(topRanked[0]);
    }

    if (isCt3) {
      // Screen ct3-edge, ct3-edge-asc, ct3-appear (fixed-0 & f0-dup1) + ct3-opt (~200ms each in Docker!)
      const mustKeep = [
        'ct3-edge/fixed-0',
        'ct3-edge/f0-dup1',
        'ct3-edge-asc/fixed-0',
        'ct3-opt/opt-win',
      ];
      for (let i = 0; i < mustKeep.length && shortlist.length < maxShort; i++) {
        const cand = byLabel.get(mustKeep[i]);
        if (cand && cand.zFastTotal <= topZ6.zFastTotal * 1.08) {
          pushShort(cand);
        }
      }
    } else if (!isFilteredPhoto) {
      const priLabel = colorCands[0].label;
      // Ensure high-value structural winners are always tested (band-macro-ref on i008/i003, ctx4-brute-d on i004!)
      const priorityLabels = [
        `${priLabel}/band-macro-ref`,
        `${priLabel}/ctx4-brute-d`,
        `${priLabel}/band16-f-s12`,
        `${priLabel}/band32-d-ref`,
      ];
      for (let i = 0; i < priorityLabels.length && shortlist.length < maxShort; i++) {
        const cand = byLabel.get(priorityLabels[i]);
        if (cand && cand.zFastTotal <= topZ6.zFastTotal * 1.06) {
          pushShort(cand);
        }
      }
      for (let i = 1; i < topRanked.length && shortlist.length < maxShort; i++) {
        if (topRanked[i].z6Total <= topZ6.z6Total * 1.03) {
          pushShort(topRanked[i]);
        }
      }
    }

    const screenOptsFor = (bpp: number): DeflateOptions => {
      const stride = width * bpp + 1;
      if (isFilteredPhoto) {
        // dpIters=4 enables Stage-1 Literal-First basin so Z_FILTERED winners (band16-f-s12 / band-macro-ref) win cleanly!
        return { level: 'fast', maxChain: 32, dpIters: 4, splitMaxBlocks: 8, stride, bpp };
      }
      return { level: 'fast', stride, bpp };
    };

    const fastScored: FastScoredCandidate[] = [];
    for (let i = 0; i < shortlist.length; i++) {
      const cand = shortlist[i];
      const res = deflateZlib(cand.data, screenOptsFor(cand.color.bpp));
      const tot = res.zlib.length + cand.color.overhead;
      fastScored.push({ cand, res, total: tot });
      if (tot < bestTotal) {
        bestTotal = tot;
        bestZlib = res.zlib;
        bestColor = cand.color;
        bestLabel = `${cand.label}/w-fast`;
      }
    }
    fastScored.sort((a, b) => a.total - b.total);

    // Stage 2: Single pass of WASM 2-sided DEFLATE-feedback filter refinement (skip on ct3 fixed-0/f0-dup1 & huge Z_FILTERED photos)
    const fastTop = fastScored[0];
    const skipRef =
      (isCt3 && (fastTop.cand.label.endsWith('/fixed-0') || fastTop.cand.label.endsWith('/f0-dup1'))) ||
      (isFilteredPhoto && fastTop.total >= 130000);
    if (!skipRef && fastTop.res.litCosts !== undefined) {
      const bc = fastTop.cand.color;
      const refFilters = refineFiltersWithBitCosts(
        bc.pixels,
        width,
        height,
        bc.bpp,
        fastTop.cand.filters,
        fastTop.res.litCosts,
        1,
      );
      const refKey = candidateKey(bc, refFilters);
      if (!seenKeys.has(refKey)) {
        seenKeys.add(refKey);
        const refData = applyRowFilters(bc.pixels, width, height, bc.bpp, refFilters);
        const refItem: ScreenedCandidate = {
          color: bc,
          filters: refFilters,
          data: refData,
          label: `${bc.label}/ref-lit`,
          key: refKey,
          zFastTotal: 0,
          z6Def: 0,
          z6Flt: 0,
          z6Total: 0,
          z6Len: 0,
        };
        const res = deflateZlib(refData, screenOptsFor(bc.bpp));
        const tot = res.zlib.length + bc.overhead;
        fastScored.push({ cand: refItem, res, total: tot });
        if (tot < bestTotal) {
          bestTotal = tot;
          bestZlib = res.zlib;
          bestColor = bc;
          bestLabel = `${refItem.label}/w-fast`;
        }
        fastScored.sort((a, b) => a.total - b.total);
      }
    }

    // Stage 3: Single high-effort optimal DEFLATE pass on the winning stream (deterministic pts/B + bpp budget)
    const winner = fastScored[0];
    const winCand = winner.cand;
    const winBpp = winCand.color.bpp;
    const winStride = width * winBpp + 1;

    let finalOpts: DeflateOptions;
    let finalTag: string;

    if (winner.total < 30000) {
      // Tier 1: Highest pts/B (i001, i005, i008: 3.1 - 6.15 pts/B)
      finalOpts = { level: 'extreme', dpIters: 14, stride: winStride, bpp: winBpp };
      finalTag = 'w-ext14';
    } else if (winBpp === 1) {
      // Tier 2: Fast 1 B/px photo (i004 -> -1,400 B at extreme!)
      finalOpts = { level: 'extreme', dpIters: 12, stride: winStride, bpp: winBpp };
      finalTag = 'w-ext12';
    } else {
      // Tier 3: 3/4 B/px images (i002, i003, i006, i007): exactTruncMode=1 warmup + exact final iters (~2.5-3.5s Docker each!)
      finalOpts = {
        level: 'medium',
        maxChain: 256,
        dpIters: 9,
        splitMaxBlocks: 44,
        multiStart: true,
        stride: winStride,
        bpp: winBpp,
      };
      finalTag = 'w-med256';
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
