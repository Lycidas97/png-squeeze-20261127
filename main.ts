import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { performance } from 'node:perf_hooks';
import { constants as zc, deflateRawSync, deflateSync } from 'node:zlib';
import { analyzeColorCandidates } from './color.ts';
import type { ColorCandidate } from './color.ts';
import { deflateZlib } from './deflate.ts';
import type { DeflateOptions } from './deflate.ts';
import { generateFilterCandidates } from './filter.ts';
import { decodePng, encodePng } from './png.ts';

// Wall-time budget is fixed by deterministic work only (never the clock): every image gets exactly one
// candidate-generation pass ranked by zlib-3, then one final optimal parse whose effort depends only on the
// winner's bytes per pixel and zlib-3 size.

interface Candidate {
  color: ColorCandidate;
  data: Uint8Array;
  label: string;
  key: string;
  z3: number; // zlib level-3 size + zlib framing + PLTE/tRNS overhead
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
  return `${color.colorType}|${plteKey}|${trnsKey}|${bytesSignature(filters)}`;
}

// zlib level 3 is only a ranking proxy (its filtered strategy never changed the ranking on any test set).
function zlib3Size(data: Uint8Array): number {
  return deflateRawSync(data, { level: 3, memLevel: 8, strategy: zc.Z_DEFAULT_STRATEGY }).length + 6;
}

function zlib9Best(data: Uint8Array): Uint8Array {
  const d = deflateSync(data, { level: 9, memLevel: 9, strategy: zc.Z_DEFAULT_STRATEGY });
  const f = deflateSync(data, { level: 9, memLevel: 9, strategy: zc.Z_FILTERED });
  return d.length <= f.length ? d : f;
}

function screenOptions(width: number, bpp: number): DeflateOptions {
  return { level: 'fast', stride: width * bpp + 1, bpp };
}

// Effort depends only on bytes per pixel (cost) and the zlib-3 size (points per byte ~ 1/size).
function finalOptions(width: number, bpp: number, z3: number): { opts: DeflateOptions; tag: string } {
  const stride = width * bpp + 1;
  if (bpp === 1) {
    if (z3 < 40000) return { opts: { level: 'extreme', dpIters: 10, stride, bpp }, tag: 'ext10' };
    return { opts: { level: 'deep', dpIters: 6, multiStart: false, stride, bpp }, tag: 'deep6n' };
  }
  if (z3 < 80000) return { opts: { level: 'deep', dpIters: 6, multiStart: false, stride, bpp }, tag: 'deep6n' };
  return { opts: { level: 'medium', stride, bpp }, tag: 'med5' };
}

function compressImage(id: string, inputBytes: Uint8Array, verbose: boolean): Uint8Array {
  const t0 = verbose ? performance.now() : 0;
  const { width, height, rgba } = decodePng(inputBytes);
  const colorCands = analyzeColorCandidates(rgba, width, height);

  const pool: Candidate[] = [];
  const seen = new Set<string>();
  const byLabel = new Map<string, Candidate>();
  for (let ci = 0; ci < colorCands.length; ci++) {
    const cc = colorCands[ci];
    const fCands = generateFilterCandidates(cc.pixels, width, height, cc.bpp, cc.colorType, ci === 0 ? 2 : 0);
    for (let fi = 0; fi < fCands.length; fi++) {
      const fc = fCands[fi];
      const key = candidateKey(cc, fc.filters);
      if (seen.has(key)) continue;
      seen.add(key);
      const label = `${cc.label}/${fc.label}`;
      const cand: Candidate = {
        color: cc,
        data: fc.data,
        label,
        key,
        z3: zlib3Size(fc.data) + cc.overhead,
      };
      pool.push(cand);
      byLabel.set(label, cand);
    }
  }
  pool.sort((a, b) => a.z3 - b.z3);
  const top = pool[0];
  const tFilter = verbose ? performance.now() : 0;

  let winner: Candidate = top;
  let bestZlib: Uint8Array | null = null;
  let bestLabel = '';
  const rawLen = top.data.length;

  if (top.z3 >= rawLen * 0.98) {
    // Incompressible input (noise): a single fast parse falls back to stored blocks.
    const res = deflateZlib(top.data, screenOptions(width, top.color.bpp));
    bestZlib = res.zlib;
    bestLabel = `${top.label}/fast`;
  } else {
    if (top.color.colorType === 3) {
      // Palette images: the edge-anchored ordering with duplicate-cluster Up rows wins under the optimal parse.
      const dup = byLabel.get('ct3-edge/dup-cl');
      if (dup !== undefined && dup.z3 <= top.z3 * 1.01) winner = dup;
    }

    const fin = finalOptions(width, winner.color.bpp, winner.z3);
    const res = deflateZlib(winner.data, fin.opts);
    bestZlib = res.zlib;
    bestLabel = `${winner.label}/${fin.tag}`;
    // Safety net: never ship anything larger than zlib itself would produce for the same filtered stream.
    if (bestZlib.length + winner.color.overhead > winner.z3) {
      const z9 = zlib9Best(winner.data);
      if (z9.length < bestZlib.length) {
        bestZlib = z9;
        bestLabel = `${winner.label}/z9`;
      }
    }
  }

  const color = winner.color;
  const outPng = encodePng(width, height, color.colorType, bestZlib, color.plte, color.trns);
  if (verbose) {
    const tEnd = performance.now();
    process.stderr.write(
      `[${id}] ${outPng.length} B | win=${bestLabel} | z3=${top.z3} (${top.label}) | pre=${(tFilter - t0).toFixed(0)}ms d=${(tEnd - tFilter).toFixed(0)}ms tot=${(tEnd - t0).toFixed(0)}ms\n`,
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
    const outPng = compressImage(id, readFileSync(inFile), verbose);
    const instOutDir = join(outDir, id);
    mkdirSync(instOutDir, { recursive: true });
    writeFileSync(join(instOutDir, 'image.png'), outPng);
  }
}

main();
