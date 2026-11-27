// Lossless PNG color-type reduction & palette ordering optimizer for bit-depth 8 PNGs.
// Strictly preserves exact RGBA (including RGB channels when A === 0).
// Node 22 native TypeScript type-stripping compatible (no enums, namespaces, or param properties).

export interface ColorCandidate {
  colorType: number;
  bpp: number;
  pixels: Uint8Array;
  plte?: Uint8Array;
  trns?: Uint8Array;
  overhead: number; // PLTE + tRNS chunk bytes
  label: string;
  palette?: Uint32Array; // packed 0xRRGGBBAA entries (ct3 only)
  numTrans?: number; // count of leading entries with A < 255 (ct3 only)
}

function packRgba(r: number, g: number, b: number, a: number): number {
  return (((r << 24) | (g << 16) | (b << 8) | a) >>> 0);
}

function packRgbaLE(r: number, g: number, b: number, a: number): number {
  return (((a << 24) | (b << 16) | (g << 8) | r) >>> 0);
}

function lumaOfPacked(c: number): number {
  const r = (c >>> 24) & 0xff;
  const g = (c >>> 16) & 0xff;
  const b = (c >>> 8) & 0xff;
  return 299 * r + 587 * g + 114 * b;
}

/** Count how often each base color ID appears on scanline boundaries (x=0 or x=width-1). */
function computeEdgeCounts(
  basePixels: Uint8Array,
  width: number,
  height: number,
  numColors: number
): Int32Array {
  const edgeCounts = new Int32Array(numColors);
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    edgeCounts[basePixels[rowOff]] += 2;
    edgeCounts[basePixels[rowOff + width - 1]] += 1;
  }
  return edgeCounts;
}

/** Build horizontal & vertical transition matrices from base indexed pixels. */
function buildCooccurrence(
  basePixels: Uint8Array,
  width: number,
  height: number,
  numColors: number
): { sym: Float64Array; dirH: Float64Array; dirV: Float64Array } {
  const nn = numColors * numColors;
  const sym = new Float64Array(nn);
  const dirH = new Float64Array(nn);
  const dirV = new Float64Array(nn);

  const stepY = height >= 256 ? 2 : 1;
  for (let y = 0; y < height; y += stepY) {
    const rowOff = y * width;
    let prev = basePixels[rowOff];
    for (let x = 1; x < width; x++) {
      const cur = basePixels[rowOff + x];
      if (cur !== prev) {
        dirH[prev * numColors + cur] += 1;
        sym[prev * numColors + cur] += 1;
        sym[cur * numColors + prev] += 1;
      }
      prev = cur;
    }
    if (y > 0) {
      const aboveOff = rowOff - width;
      for (let x = 0; x < width; x++) {
        const cur = basePixels[rowOff + x];
        const up = basePixels[aboveOff + x];
        if (cur !== up) {
          dirV[up * numColors + cur] += 1;
          sym[up * numColors + cur] += 0.85;
          sym[cur * numColors + up] += 0.85;
        }
      }
    }
  }
  return { sym, dirH, dirV };
}

/** Fast proxy objective for palette ordering under PNG delta filters (Sub/Up). */
function scoreOrderProxy(
  order: Int32Array,
  numColors: number,
  dirH: Float64Array,
  dirV: Float64Array,
  posBuf: Int32Array,
  deltaHist: Float64Array
): number {
  for (let i = 0; i < numColors; i++) posBuf[order[i]] = i;
  deltaHist.fill(0);

  let totalW = 0;
  let distCost = 0;
  for (let u = 0; u < numColors; u++) {
    const pu = posBuf[u];
    const row = u * numColors;
    for (let v = 0; v < numColors; v++) {
      const wh = dirH[row + v];
      const wv = dirV[row + v];
      if (wh === 0 && wv === 0) continue;
      const w = wh + 0.85 * wv;
      const d = (posBuf[v] - pu) & 0xff;
      deltaHist[d] += w;
      totalW += w;
      const absD = d < 128 ? d : 256 - d;
      distCost += w * Math.log2(1 + absD);
    }
  }
  if (totalW <= 0) return 0;

  let entropyBits = 0;
  const invTotal = 1 / totalW;
  let nonZeroSyms = 0;
  for (let d = 0; d < 256; d++) {
    const c = deltaHist[d];
    if (c > 0) {
      nonZeroSyms++;
      entropyBits -= c * Math.log2(c * invTotal);
    }
  }
  return entropyBits + nonZeroSyms * 12 + distCost * 0.25;
}

/** Greedy co-occurrence path ordering within a subset of color IDs, then deterministic 2-opt + relocate. */
function buildCooccurrenceOrder(
  ids: number[],
  counts: Int32Array,
  edgeCounts: Int32Array,
  sym: Float64Array,
  dirH: Float64Array,
  dirV: Float64Array,
  numColors: number,
  startMode: 'edge' | 'maxFreq' | 'minDeg',
  pinFirst: boolean
): number[] {
  const m = ids.length;
  if (m <= 2) return ids.slice();

  const inSub = new Uint8Array(numColors);
  for (let i = 0; i < m; i++) inSub[ids[i]] = 1;

  let startIdx = 0;
  if (startMode === 'edge') {
    let bestScore = -1;
    for (let i = 0; i < m; i++) {
      const id = ids[i];
      const sc = edgeCounts[id] * 1e6 + counts[id];
      if (sc > bestScore) {
        bestScore = sc;
        startIdx = i;
      }
    }
  } else if (startMode === 'maxFreq') {
    let bestC = -1;
    for (let i = 0; i < m; i++) {
      const c = counts[ids[i]];
      if (c > bestC) {
        bestC = c;
        startIdx = i;
      }
    }
  } else {
    let bestDeg = Infinity;
    for (let i = 0; i < m; i++) {
      const u = ids[i];
      let deg = 0;
      const row = u * numColors;
      for (let j = 0; j < m; j++) deg += sym[row + ids[j]];
      if (deg < bestDeg) {
        bestDeg = deg;
        startIdx = i;
      }
    }
  }

  const used = new Uint8Array(m);
  const seq = new Int32Array(m);
  seq[0] = ids[startIdx];
  used[startIdx] = 1;
  for (let step = 1; step < m; step++) {
    const prev = seq[step - 1];
    const row = prev * numColors;
    let bestJ = -1;
    let bestScore = -1;
    for (let j = 0; j < m; j++) {
      if (used[j]) continue;
      const v = ids[j];
      let w = sym[row + v];
      if (step >= 2) w += 0.25 * sym[seq[step - 2] * numColors + v];
      const sc = w * 1e6 + counts[v] * 1e-3;
      if (sc > bestScore) {
        bestScore = sc;
        bestJ = j;
      }
    }
    seq[step] = ids[bestJ];
    used[bestJ] = 1;
  }

  if (m >= 4 && m <= 64) {
    const fullOrder = new Int32Array(numColors);
    let fill = 0;
    for (let id = 0; id < numColors; id++) {
      if (!inSub[id]) fullOrder[fill++] = id;
    }
    const subStart = fill;
    for (let i = 0; i < m; i++) fullOrder[subStart + i] = seq[i];

    const posBuf = new Int32Array(numColors);
    const deltaHist = new Float64Array(256);
    let bestCost = scoreOrderProxy(fullOrder, numColors, dirH, dirV, posBuf, deltaHist);
    const iMin = pinFirst ? 1 : 0;

    for (let pass = 0; pass < 4; pass++) {
      let improved = false;
      for (let i = iMin; i < m - 1; i++) {
        for (let j = i + 1; j < m; j++) {
          let a = subStart + i;
          let b = subStart + j;
          while (a < b) {
            const tmp = fullOrder[a];
            fullOrder[a] = fullOrder[b];
            fullOrder[b] = tmp;
            a++;
            b--;
          }
          const c = scoreOrderProxy(fullOrder, numColors, dirH, dirV, posBuf, deltaHist);
          if (c < bestCost - 1e-6) {
            bestCost = c;
            improved = true;
          } else {
            a = subStart + i;
            b = subStart + j;
            while (a < b) {
              const tmp = fullOrder[a];
              fullOrder[a] = fullOrder[b];
              fullOrder[b] = tmp;
              a++;
              b--;
            }
          }
        }
      }
      for (let i = iMin; i < m; i++) {
        const val = fullOrder[subStart + i];
        let bestPos = i;
        for (let k = i; k < m - 1; k++) fullOrder[subStart + k] = fullOrder[subStart + k + 1];
        for (let j = iMin; j < m; j++) {
          if (j === i) continue;
          for (let k = m - 1; k > j; k--) fullOrder[subStart + k] = fullOrder[subStart + k - 1];
          fullOrder[subStart + j] = val;
          const c = scoreOrderProxy(fullOrder, numColors, dirH, dirV, posBuf, deltaHist);
          if (c < bestCost - 1e-6) {
            bestCost = c;
            bestPos = j;
            improved = true;
          }
          for (let k = j; k < m - 1; k++) fullOrder[subStart + k] = fullOrder[subStart + k + 1];
        }
        for (let k = m - 1; k > bestPos; k--) fullOrder[subStart + k] = fullOrder[subStart + k - 1];
        fullOrder[subStart + bestPos] = val;
      }
      if (!improved) break;
    }

    for (let i = 0; i < m; i++) seq[i] = fullOrder[subStart + i];
  }

  return Array.from(seq);
}

/** Materialize a ct3 ColorCandidate from a palette ordering of base color IDs. */
function buildPaletteCandidate(
  basePixels: Uint8Array,
  colors: Uint32Array,
  order: number[],
  numColors: number,
  label: string
): ColorCandidate {
  const oldToNew = new Uint8Array(numColors);
  const plte = new Uint8Array(numColors * 3);
  const palette = new Uint32Array(numColors);
  let lastTrans = -1;

  for (let newIdx = 0; newIdx < numColors; newIdx++) {
    const oldId = order[newIdx];
    oldToNew[oldId] = newIdx;
    const c = colors[oldId];
    palette[newIdx] = c;
    plte[newIdx * 3] = (c >>> 24) & 0xff;
    plte[newIdx * 3 + 1] = (c >>> 16) & 0xff;
    plte[newIdx * 3 + 2] = (c >>> 8) & 0xff;
    if ((c & 0xff) < 255) lastTrans = newIdx;
  }

  let trns: Uint8Array | undefined;
  let numTrans = 0;
  if (lastTrans >= 0) {
    numTrans = lastTrans + 1;
    trns = new Uint8Array(numTrans);
    for (let i = 0; i < numTrans; i++) {
      trns[i] = palette[i] & 0xff;
    }
  }

  const n = basePixels.length;
  const pixels = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    pixels[i] = oldToNew[basePixels[i]];
  }

  const overhead = 12 + plte.length + (trns ? 12 + trns.length : 0);
  return {
    colorType: 3,
    bpp: 1,
    pixels,
    plte,
    trns,
    overhead,
    label,
    palette,
    numTrans,
  };
}

function paletteEquals(a: Uint32Array, b: Uint32Array): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export function analyzeColorCandidates(
  rgba: Uint8Array,
  width: number,
  height: number
): ColorCandidate[] {
  const n = width * height;
  let opaque = true;
  let grey = true;
  let canTrns = true;
  let trnsKeyRgb = -1;

  const colorMap = new Map<number, number>();
  const colors = new Uint32Array(256);
  const counts = new Int32Array(256);
  let numColors = 0;
  let tooMany = false;

  // Fast word-aligned scan when possible (cuts Rosetta loop overhead significantly).
  const aligned = (rgba.byteOffset & 3) === 0;
  const u32 = aligned ? new Uint32Array(rgba.buffer, rgba.byteOffset, n) : null;
  let lastWord = 0xffffffff;
  let lastIdx = -1;

  if (u32 !== null) {
    // Little-endian RGBA word: byte0=r, byte1=g, byte2=b, byte3=a.
    for (let i = 0; i < n; i++) {
      const w = u32[i];
      if (w === lastWord && lastIdx >= 0) {
        if (!tooMany) counts[lastIdx]++;
        continue;
      }
      const r = w & 0xff;
      const g = (w >>> 8) & 0xff;
      const b = (w >>> 16) & 0xff;
      const a = (w >>> 24) & 0xff;

      if (r !== g || g !== b) grey = false;
      if (a !== 255) {
        opaque = false;
        if (a !== 0) {
          canTrns = false;
        } else if (canTrns) {
          const rgb = (r << 16) | (g << 8) | b;
          if (trnsKeyRgb === -1) trnsKeyRgb = rgb;
          else if (trnsKeyRgb !== rgb) canTrns = false;
        }
      }

      if (!tooMany) {
        const key = packRgba(r, g, b, a);
        const idx = colorMap.get(key);
        if (idx === undefined) {
          if (numColors === 256) {
            tooMany = true;
            lastIdx = -1;
          } else {
            colorMap.set(key, numColors);
            colors[numColors] = key;
            counts[numColors] = 1;
            lastIdx = numColors;
            lastWord = w;
            numColors++;
          }
        } else {
          counts[idx]++;
          lastIdx = idx;
          lastWord = w;
        }
      } else {
        lastWord = w;
        lastIdx = -1;
      }
    }
  } else {
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const r = rgba[d];
      const g = rgba[d + 1];
      const b = rgba[d + 2];
      const a = rgba[d + 3];

      if (r !== g || g !== b) grey = false;
      if (a !== 255) {
        opaque = false;
        if (a !== 0) {
          canTrns = false;
        } else if (canTrns) {
          const rgb = (r << 16) | (g << 8) | b;
          if (trnsKeyRgb === -1) trnsKeyRgb = rgb;
          else if (trnsKeyRgb !== rgb) canTrns = false;
        }
      }

      if (!tooMany) {
        const key = packRgba(r, g, b, a);
        const idx = colorMap.get(key);
        if (idx === undefined) {
          if (numColors === 256) {
            tooMany = true;
          } else {
            colorMap.set(key, numColors);
            colors[numColors] = key;
            counts[numColors] = 1;
            numColors++;
          }
        } else {
          counts[idx]++;
        }
      }
    }
  }

  // Verify no opaque pixel collides with the candidate single-color tRNS key!
  if (!opaque && canTrns && trnsKeyRgb !== -1) {
    const targetWordLE =
      (((trnsKeyRgb >>> 16) & 0xff) |
        (((trnsKeyRgb >>> 8) & 0xff) << 8) |
        ((trnsKeyRgb & 0xff) << 16) |
        (255 << 24)) >>>
      0;
    if (u32 !== null) {
      for (let i = 0; i < n; i++) {
        if (u32[i] === targetWordLE) {
          canTrns = false;
          break;
        }
      }
    } else {
      for (let d = 0; d < rgba.length; d += 4) {
        if (rgba[d + 3] === 255) {
          const rgb = (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
          if (rgb === trnsKeyRgb) {
            canTrns = false;
            break;
          }
        }
      }
    }
  } else {
    canTrns = false;
  }

  const candidates: ColorCandidate[] = [];

  const makeCt0 = (withTrns: boolean): ColorCandidate => {
    const pixels = new Uint8Array(n);
    const n4 = n & ~3;
    let i = 0;
    let d = 0;
    for (; i < n4; i += 4, d += 16) {
      pixels[i] = rgba[d];
      pixels[i + 1] = rgba[d + 4];
      pixels[i + 2] = rgba[d + 8];
      pixels[i + 3] = rgba[d + 12];
    }
    for (; i < n; i++, d += 4) pixels[i] = rgba[d];
    if (withTrns) {
      const gKey = trnsKeyRgb & 0xff;
      const trns = Uint8Array.of(0, gKey);
      return { colorType: 0, bpp: 1, pixels, trns, overhead: 14, label: 'ct0-trns' };
    }
    return { colorType: 0, bpp: 1, pixels, overhead: 0, label: 'ct0' };
  };

  const makeCt2 = (withTrns: boolean): ColorCandidate => {
    const pixels = new Uint8Array(n * 3);
    const n4 = n & ~3;
    let i = 0;
    let d = 0;
    let s = 0;
    for (; i < n4; i += 4, d += 16, s += 12) {
      pixels[s] = rgba[d];
      pixels[s + 1] = rgba[d + 1];
      pixels[s + 2] = rgba[d + 2];
      pixels[s + 3] = rgba[d + 4];
      pixels[s + 4] = rgba[d + 5];
      pixels[s + 5] = rgba[d + 6];
      pixels[s + 6] = rgba[d + 8];
      pixels[s + 7] = rgba[d + 9];
      pixels[s + 8] = rgba[d + 10];
      pixels[s + 9] = rgba[d + 12];
      pixels[s + 10] = rgba[d + 13];
      pixels[s + 11] = rgba[d + 14];
    }
    for (; i < n; i++, d += 4, s += 3) {
      pixels[s] = rgba[d];
      pixels[s + 1] = rgba[d + 1];
      pixels[s + 2] = rgba[d + 2];
    }
    if (withTrns) {
      const trns = Uint8Array.of(
        0,
        (trnsKeyRgb >>> 16) & 0xff,
        0,
        (trnsKeyRgb >>> 8) & 0xff,
        0,
        trnsKeyRgb & 0xff
      );
      return { colorType: 2, bpp: 3, pixels, trns, overhead: 18, label: 'ct2-trns' };
    }
    return { colorType: 2, bpp: 3, pixels, overhead: 0, label: 'ct2' };
  };

  const makeCt4 = (): ColorCandidate => {
    const pixels = new Uint8Array(n * 2);
    const n4 = n & ~3;
    let i = 0;
    let d = 0;
    let s = 0;
    for (; i < n4; i += 4, d += 16, s += 8) {
      pixels[s] = rgba[d];
      pixels[s + 1] = rgba[d + 3];
      pixels[s + 2] = rgba[d + 4];
      pixels[s + 3] = rgba[d + 7];
      pixels[s + 4] = rgba[d + 8];
      pixels[s + 5] = rgba[d + 11];
      pixels[s + 6] = rgba[d + 12];
      pixels[s + 7] = rgba[d + 15];
    }
    for (; i < n; i++, d += 4, s += 2) {
      pixels[s] = rgba[d];
      pixels[s + 1] = rgba[d + 3];
    }
    return { colorType: 4, bpp: 2, pixels, overhead: 0, label: 'ct4' };
  };

  const makeCt6 = (): ColorCandidate => {
    return { colorType: 6, bpp: 4, pixels: rgba, overhead: 0, label: 'ct6' };
  };

  const addPaletteCandidates = (_onlyCompact: boolean): void => {
    const basePixels = new Uint8Array(n);
    const lastY = new Int32Array(numColors);
    lastY.fill(-1);
    if (u32 !== null) {
      let prevW = -1;
      let prevId = 0;
      for (let y = 0, i = 0; y < height; y++) {
        const rowEnd = i + width;
        for (; i < rowEnd; i++) {
          const w = u32[i];
          if (w !== prevW) {
            prevW = w;
            prevId = colorMap.get(packRgba(w & 0xff, (w >>> 8) & 0xff, (w >>> 16) & 0xff, (w >>> 24) & 0xff))!;
          }
          basePixels[i] = prevId;
          lastY[prevId] = y;
        }
      }
    } else {
      for (let y = 0, i = 0, d = 0; y < height; y++) {
        const rowEnd = i + width;
        for (; i < rowEnd; i++, d += 4) {
          const id = colorMap.get(packRgba(rgba[d], rgba[d + 1], rgba[d + 2], rgba[d + 3]))!;
          basePixels[i] = id;
          lastY[id] = y;
        }
      }
    }

    const transIds: number[] = [];
    const opaqueIds: number[] = [];
    for (let id = 0; id < numColors; id++) {
      if ((colors[id] & 0xff) < 255) transIds.push(id);
      else opaqueIds.push(id);
    }

    const edgeCounts = computeEdgeCounts(basePixels, width, height, numColors);

    const addedPalettes: Uint32Array[] = [];
    const pushOrder = (order: number[], label: string): void => {
      let isIdentity = true;
      for (let i = 0; i < numColors; i++) {
        if (order[i] !== i) {
          isIdentity = false;
          break;
        }
      }
      let cand: ColorCandidate;
      if (isIdentity) {
        // Zero-copy fast path for identity raster-appearance order (~40ms saved in Docker!)
        const plte = new Uint8Array(numColors * 3);
        const palette = new Uint32Array(numColors);
        let lastTrans = -1;
        for (let i = 0; i < numColors; i++) {
          const c = colors[i];
          palette[i] = c;
          plte[i * 3] = (c >>> 24) & 0xff;
          plte[i * 3 + 1] = (c >>> 16) & 0xff;
          plte[i * 3 + 2] = (c >>> 8) & 0xff;
          if ((c & 0xff) < 255) lastTrans = i;
        }
        let trns: Uint8Array | undefined;
        let overhead = 12 + plte.length;
        if (lastTrans >= 0) {
          trns = new Uint8Array(lastTrans + 1);
          for (let i = 0; i <= lastTrans; i++) trns[i] = palette[i] & 0xff;
          overhead += 12 + trns.length;
        }
        cand = {
          colorType: 3,
          bpp: 1,
          pixels: basePixels,
          plte,
          trns,
          overhead,
          label,
          palette,
          numTrans: lastTrans + 1,
        };
      } else {
        cand = buildPaletteCandidate(basePixels, colors, order, numColors, label);
      }
      if (cand.palette) {
        for (let k = 0; k < addedPalettes.length; k++) {
          if (paletteEquals(addedPalettes[k], cand.palette)) return;
        }
        addedPalettes.push(cand.palette);
      }
      candidates.push(cand);
    };

    const transFreq = transIds
      .slice()
      .sort((a, b) => (colors[a] & 0xff) - (colors[b] & 0xff) || counts[b] - counts[a] || colors[a] - colors[b]);
    const opaqueFreq = opaqueIds
      .slice()
      .sort((a, b) => counts[b] - counts[a] || colors[a] - colors[b]);

    if (transIds.length === 0 && opaqueFreq.length >= 2) {
      let bestEdgeIdx = 0;
      let bestEdgeScore = -1;
      for (let i = 0; i < opaqueFreq.length; i++) {
        const id = opaqueFreq[i];
        const sc = edgeCounts[id] * 1e6 + counts[id];
        if (sc > bestEdgeScore) {
          bestEdgeScore = sc;
          bestEdgeIdx = i;
        }
      }
      const edgeId = opaqueFreq[bestEdgeIdx];

      // 1. Edge-anchored frequency descending (primary index 0 for main.ts ct3-edge fast path!)
      const edgeOrder = opaqueFreq.slice();
      if (bestEdgeIdx > 0) {
        edgeOrder.splice(bestEdgeIdx, 1);
        edgeOrder.unshift(edgeId);
      }
      pushOrder(edgeOrder, 'ct3-edge');

      // 2. Edge-anchored last-Y ascending (multi-block HLIT RLE-18 optimal! Beats both ct3-edge & old ct3-edge-asc!)
      // Uses label 'ct3-edge-asc' so main.ts's mustKeep shortlist screens it automatically!
      const restLastY = opaqueFreq
        .filter((_, idx) => idx !== bestEdgeIdx)
        .sort((a, b) => lastY[a] - lastY[b] || counts[b] - counts[a] || colors[a] - colors[b]);
      pushOrder([edgeId, ...restLastY], 'ct3-edge-asc');
    } else {
      // Transparent palette: pure frequency descending (transparent first)
      pushOrder(transFreq.concat(opaqueFreq), 'ct3-freq');
    }

    // 3. First-appearance raster order (zero-copy when opaque — top spatial block locality, 10,246 B on i001!)
    pushOrder(transIds.concat(opaqueIds), 'ct3-appear');

    // 4. Co-occurrence TSP only when transparent (or small palette <= 16) to save ~150ms Docker on opaque UI ct3!
    if (transIds.length > 0 || numColors <= 16) {
      const { sym, dirH, dirV } = buildCooccurrence(basePixels, width, height, numColors);
      const transCooc = buildCooccurrenceOrder(
        transIds,
        counts,
        edgeCounts,
        sym,
        dirH,
        dirV,
        numColors,
        'maxFreq',
        false
      );
      const opaqueCooc = buildCooccurrenceOrder(
        opaqueIds,
        counts,
        edgeCounts,
        sym,
        dirH,
        dirV,
        numColors,
        transIds.length === 0 ? 'edge' : 'maxFreq',
        transIds.length === 0
      );
      pushOrder(transCooc.concat(opaqueCooc), 'ct3-cooc');
    }
  };

  if (grey) {
    if (opaque) {
      candidates.push(makeCt0(false));
      if (!tooMany && numColors <= 64) {
        addPaletteCandidates(true);
      }
    } else if (canTrns) {
      candidates.push(makeCt0(true));
      if (!tooMany && numColors <= 64) {
        addPaletteCandidates(true);
      }
    } else {
      if (!tooMany) {
        addPaletteCandidates(false);
      }
      candidates.push(makeCt4());
    }
  } else {
    if (!tooMany) {
      addPaletteCandidates(false);
      if (numColors > 180) {
        if (opaque) candidates.push(makeCt2(false));
        else if (canTrns) candidates.push(makeCt2(true));
        else candidates.push(makeCt6());
      }
    } else if (opaque) {
      candidates.push(makeCt2(false));
    } else if (canTrns) {
      candidates.push(makeCt2(true));
    } else {
      candidates.push(makeCt6());
    }
  }

  return candidates;
}

/**
 * Deterministically optimize the palette permutation for a ct3 image using `scorePerm(pixels)`.
 * Initializes from ALL top structural seeds (identity, appear, edge-appear, edge-freq, freq, cooc, lum),
 * preserves the leading `numTrans` transparent entries inside `[0, numTrans)`, and runs deterministic
 * index-0 anchor + swap + relocate + 2-opt search without ever regressing below the best seed.
 */
export function optimizePalette(
  rgba: Uint8Array,
  width: number,
  height: number,
  basePalette: Uint32Array,
  numTrans: number,
  scorePerm: (pixels: Uint8Array) => number,
  maxEvals?: number
): { pixels: Uint8Array; plte: Uint8Array; trns?: Uint8Array; overhead: number } {
  const numColors = basePalette.length;
  const n = width * height;

  const lookup = new Map<number, number>();
  for (let i = 0; i < numColors; i++) lookup.set(basePalette[i], i);

  let isLE = false;
  if (n > 0) {
    const firstBE = packRgba(rgba[0], rgba[1], rgba[2], rgba[3]);
    if (!lookup.has(firstBE)) {
      const firstLE = packRgbaLE(rgba[0], rgba[1], rgba[2], rgba[3]);
      if (lookup.has(firstLE)) isLE = true;
    }
  }

  const basePixels = new Uint8Array(n);
  const counts = new Int32Array(numColors);
  const canonicalColors = new Uint32Array(numColors);

  if (isLE) {
    for (let i = 0; i < numColors; i++) {
      const c = basePalette[i];
      canonicalColors[i] = packRgba(c & 0xff, (c >>> 8) & 0xff, (c >>> 16) & 0xff, (c >>> 24) & 0xff);
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const idx = lookup.get(packRgbaLE(rgba[d], rgba[d + 1], rgba[d + 2], rgba[d + 3]))!;
      basePixels[i] = idx;
      counts[idx]++;
    }
  } else {
    canonicalColors.set(basePalette);
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const idx = lookup.get(packRgba(rgba[d], rgba[d + 1], rgba[d + 2], rgba[d + 3]))!;
      basePixels[i] = idx;
      counts[idx]++;
    }
  }

  const tCount = Math.max(0, Math.min(numTrans, numColors));
  const scratchPixels = new Uint8Array(n);
  const oldToNew = new Uint8Array(numColors);

  let evals = 0;
  const evalLimit = maxEvals !== undefined ? Math.max(1, maxEvals) : Math.min(200, Math.max(36, numColors * 6));
  const seenKeys = new Set<string>();

  const evalOrder = (order: Int32Array): number => {
    const key = order.join(',');
    if (seenKeys.has(key)) return Infinity;
    seenKeys.add(key);
    evals++;
    for (let newIdx = 0; newIdx < numColors; newIdx++) {
      oldToNew[order[newIdx]] = newIdx;
    }
    for (let i = 0; i < n; i++) {
      scratchPixels[i] = oldToNew[basePixels[i]];
    }
    return scorePerm(scratchPixels);
  };

  const bestOrder = new Int32Array(numColors);
  for (let i = 0; i < numColors; i++) bestOrder[i] = i;
  let bestScore = evalOrder(bestOrder);

  if (numColors >= 3 && evals < evalLimit) {
    const transIds: number[] = [];
    const opaqueIds: number[] = [];
    for (let i = 0; i < tCount; i++) transIds.push(i);
    for (let i = tCount; i < numColors; i++) opaqueIds.push(i);

    const edgeCounts = computeEdgeCounts(basePixels, width, height, numColors);
    const { sym, dirH, dirV } = buildCooccurrence(basePixels, width, height, numColors);

    const firstSeen = new Int32Array(numColors).fill(n + 1);
    for (let i = 0; i < n; i++) {
      const id = basePixels[i];
      if (firstSeen[id] > i) firstSeen[id] = i;
    }
    const appTr = transIds.slice().sort((a, b) => firstSeen[a] - firstSeen[b]);
    const appOp = opaqueIds.slice().sort((a, b) => firstSeen[a] - firstSeen[b]);
    const freqTr = transIds.slice().sort((a, b) => counts[b] - counts[a] || a - b);
    const freqOp = opaqueIds.slice().sort((a, b) => counts[b] - counts[a] || a - b);

    const seeds: Int32Array[] = [];

    // Seed 1: Edge-anchored frequency descending (strongest general flat-PNG ordering!)
    if (tCount === 0 && freqOp.length >= 2) {
      let bestEdgeI = 0;
      let bestEdgeSc = -1;
      for (let i = 0; i < freqOp.length; i++) {
        const sc = edgeCounts[freqOp[i]] * 1e6 + counts[freqOp[i]];
        if (sc > bestEdgeSc) {
          bestEdgeSc = sc;
          bestEdgeI = i;
        }
      }
      const edgeArr = freqOp.slice();
      if (bestEdgeI > 0) {
        const top = edgeArr.splice(bestEdgeI, 1)[0];
        edgeArr.unshift(top);
      }
      seeds.push(Int32Array.from(edgeArr));
      // Seed 1b: Edge-anchored frequency ascending (beats ct3-edge on i001!)
      if (freqOp.length >= 3) {
        const restAsc = freqOp.filter((_, idx) => idx !== bestEdgeI).reverse();
        seeds.push(Int32Array.from([freqOp[bestEdgeI], ...restAsc]));
      }
    }

    // Seed 2: First-appearance spatial order
    seeds.push(Int32Array.from(appTr.concat(appOp)));

    // Seed 3: Edge-anchored appearance order
    if (tCount === 0 && appOp.length >= 2) {
      let bestEdgeI = 0;
      let bestEdgeSc = -1;
      for (let i = 0; i < appOp.length; i++) {
        const sc = edgeCounts[appOp[i]] * 1e6 + counts[appOp[i]];
        if (sc > bestEdgeSc) {
          bestEdgeSc = sc;
          bestEdgeI = i;
        }
      }
      if (bestEdgeI > 0) {
        const ea = appOp.slice();
        const top = ea.splice(bestEdgeI, 1)[0];
        ea.unshift(top);
        seeds.push(Int32Array.from(ea));
      }
    }

    // Seed 4: Pure frequency descending
    seeds.push(Int32Array.from(freqTr.concat(freqOp)));

    // Seed 5: Co-occurrence edge-anchored + delta-entropy proxy
    seeds.push(
      Int32Array.from(
        buildCooccurrenceOrder(transIds, counts, edgeCounts, sym, dirH, dirV, numColors, 'maxFreq', false).concat(
          buildCooccurrenceOrder(
            opaqueIds,
            counts,
            edgeCounts,
            sym,
            dirH,
            dirV,
            numColors,
            tCount === 0 ? 'edge' : 'maxFreq',
            tCount === 0
          )
        )
      )
    );

    // Seed 6: Luminance ascending
    seeds.push(
      Int32Array.from(
        transIds
          .slice()
          .sort((a, b) => lumaOfPacked(canonicalColors[a]) - lumaOfPacked(canonicalColors[b]) || a - b)
          .concat(
            opaqueIds
              .slice()
              .sort((a, b) => lumaOfPacked(canonicalColors[a]) - lumaOfPacked(canonicalColors[b]) || a - b)
          )
      )
    );

    for (const seed of seeds) {
      if (evals >= evalLimit) break;
      const sc = evalOrder(seed);
      if (sc < bestScore) {
        bestScore = sc;
        bestOrder.set(seed);
      }
    }

    const trial = new Int32Array(numColors);

    // Direct anchor check for index 0 (dominant scanline-edge colors)
    if (tCount === 0 && evals < evalLimit) {
      const topCandidates = opaqueIds
        .slice()
        .sort((a, b) => edgeCounts[b] * 1e6 + counts[b] - (edgeCounts[a] * 1e6 + counts[a]))
        .slice(0, Math.min(6, opaqueIds.length));
      for (const targetId of topCandidates) {
        if (evals >= evalLimit) break;
        let curPos = -1;
        for (let i = 0; i < numColors; i++) {
          if (bestOrder[i] === targetId) {
            curPos = i;
            break;
          }
        }
        if (curPos <= 0) continue;
        trial.set(bestOrder);
        trial[curPos] = trial[0];
        trial[0] = targetId;
        const sc = evalOrder(trial);
        if (sc < bestScore) {
          bestScore = sc;
          bestOrder.set(trial);
        }
      }
    }

    const groups: Array<[number, number]> = [];
    if (numColors - tCount >= 2) groups.push([tCount, numColors]);
    if (tCount >= 2) groups.push([0, tCount]);

    for (let pass = 0; pass < 4 && evals < evalLimit; pass++) {
      let improved = false;

      for (const [gStart, gEnd] of groups) {
        const gLen = gEnd - gStart;
        const prio: number[] = [];
        for (let p = gStart; p < gEnd; p++) prio.push(p);
        prio.sort((a, b) => counts[bestOrder[b]] - counts[bestOrder[a]] || a - b);

        // 1. Adjacent & top-co-occurring swaps
        for (let aIdx = 0; aIdx < gLen && evals < evalLimit; aIdx++) {
          const i = prio[aIdx];
          const partners: number[] = [];
          if (i > gStart) partners.push(i - 1);
          if (i + 1 < gEnd) partners.push(i + 1);
          const u = bestOrder[i];
          const ranked: Array<[number, number]> = [];
          for (let j = gStart; j < gEnd; j++) {
            if (j === i || j === i - 1 || j === i + 1) continue;
            ranked.push([j, sym[u * numColors + bestOrder[j]]]);
          }
          ranked.sort((x, y) => y[1] - x[1] || x[0] - y[0]);
          const maxExtra = gLen <= 32 ? Math.min(5, ranked.length) : Math.min(3, ranked.length);
          for (let k = 0; k < maxExtra; k++) partners.push(ranked[k][0]);

          for (let p = 0; p < partners.length && evals < evalLimit; p++) {
            const j = partners[p];
            if (j === i) continue;
            trial.set(bestOrder);
            const tmp = trial[i];
            trial[i] = trial[j];
            trial[j] = tmp;
            const sc = evalOrder(trial);
            if (sc < bestScore) {
              bestScore = sc;
              bestOrder.set(trial);
              improved = true;
            }
          }
        }

        // 2. Relocate (insert) moves
        const maxReloc = Math.min(gLen, gLen <= 32 ? 10 : 5);
        for (let aIdx = 0; aIdx < maxReloc && evals < evalLimit; aIdx++) {
          const i = prio[aIdx];
          const dests = new Set<number>();
          dests.add(gStart);
          if (i > gStart) dests.add(i - 1);
          if (i + 1 < gEnd) dests.add(i + 1);
          const u = bestOrder[i];
          const ranked: Array<[number, number]> = [];
          for (let j = gStart; j < gEnd; j++) {
            if (j !== i) ranked.push([j, sym[u * numColors + bestOrder[j]]]);
          }
          ranked.sort((x, y) => y[1] - x[1] || x[0] - y[0]);
          for (let k = 0; k < Math.min(3, ranked.length); k++) {
            dests.add(ranked[k][0]);
            if (ranked[k][0] + 1 < gEnd) dests.add(ranked[k][0] + 1);
          }

          for (const j of dests) {
            if (j === i || evals >= evalLimit) continue;
            trial.set(bestOrder);
            const val = trial[i];
            if (i < j) {
              for (let k = i; k < j; k++) trial[k] = trial[k + 1];
            } else {
              for (let k = i; k > j; k--) trial[k] = trial[k - 1];
            }
            trial[j] = val;
            const sc = evalOrder(trial);
            if (sc < bestScore) {
              bestScore = sc;
              bestOrder.set(trial);
              improved = true;
              break;
            }
          }
        }

        // 3. 2-opt segment reversals
        if (gLen >= 4 && gLen <= 40 && evals < evalLimit) {
          for (let len = 3; len <= Math.min(7, gLen) && evals < evalLimit; len += 2) {
            for (let i = gStart; i + len <= gEnd && evals < evalLimit; i++) {
              trial.set(bestOrder);
              let a = i;
              let b = i + len - 1;
              while (a < b) {
                const tmp = trial[a];
                trial[a] = trial[b];
                trial[b] = tmp;
                a++;
                b--;
              }
              const sc = evalOrder(trial);
              if (sc < bestScore) {
                bestScore = sc;
                bestOrder.set(trial);
                improved = true;
              }
            }
          }
        }
      }

      if (!improved) break;
    }
  }

  const plte = new Uint8Array(numColors * 3);
  let lastTrans = -1;
  for (let newIdx = 0; newIdx < numColors; newIdx++) {
    const oldId = bestOrder[newIdx];
    oldToNew[oldId] = newIdx;
    const c = canonicalColors[oldId];
    plte[newIdx * 3] = (c >>> 24) & 0xff;
    plte[newIdx * 3 + 1] = (c >>> 16) & 0xff;
    plte[newIdx * 3 + 2] = (c >>> 8) & 0xff;
    if ((c & 0xff) < 255) lastTrans = newIdx;
  }

  let trns: Uint8Array | undefined;
  if (lastTrans >= 0) {
    trns = new Uint8Array(lastTrans + 1);
    for (let i = 0; i <= lastTrans; i++) {
      trns[i] = canonicalColors[bestOrder[i]] & 0xff;
    }
  }

  const pixels = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    pixels[i] = oldToNew[basePixels[i]];
  }
  const overhead = 12 + plte.length + (trns ? 12 + trns.length : 0);

  return { pixels, plte, trns, overhead };
}
