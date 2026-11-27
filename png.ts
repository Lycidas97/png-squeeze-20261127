import { inflateSync } from 'node:zlib';

const PNG_SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

const CRC_TABLE = new Int32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  }
  CRC_TABLE[n] = c;
}

export function crc32(data: Uint8Array, start = 0, len = data.length - start): number {
  let c = -1;
  const end = start + len;
  for (let i = start; i < end; i++) {
    c = CRC_TABLE[(c ^ data[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ -1) >>> 0;
}

export function adler32(data: Uint8Array, start = 0, len = data.length - start): number {
  let a = 1;
  let b = 0;
  let i = start;
  const end = start + len;
  while (i < end) {
    const blockEnd = i + 5552 < end ? i + 5552 : end;
    for (; i < blockEnd; i++) {
      a += data[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

function readU32BE(buf: Uint8Array, off: number): number {
  return ((buf[off] << 24) | (buf[off + 1] << 16) | (buf[off + 2] << 8) | buf[off + 3]) >>> 0;
}

function writeU32BE(buf: Uint8Array, off: number, val: number): void {
  buf[off] = (val >>> 24) & 0xff;
  buf[off + 1] = (val >>> 16) & 0xff;
  buf[off + 2] = (val >>> 8) & 0xff;
  buf[off + 3] = val & 0xff;
}

function fastDecodeStoredCt6(buf: Uint8Array): { width: number; height: number; rgba: Uint8Array } | null {
  if (buf.length < 57) return null;
  for (let i = 0; i < 8; i++) {
    if (buf[i] !== PNG_SIG[i]) return null;
  }
  // IHDR must be first, length 13
  if (readU32BE(buf, 8) !== 13 || readU32BE(buf, 12) !== 0x49484452) return null;
  const width = readU32BE(buf, 16);
  const height = readU32BE(buf, 20);
  if (width === 0 || height === 0) return null;
  if (buf[24] !== 8 || buf[25] !== 6 || buf[26] !== 0 || buf[27] !== 0 || buf[28] !== 0) return null;

  // Expect single IDAT followed immediately by empty IEND
  const idatOff = 33;
  const idatLen = readU32BE(buf, idatOff);
  if (readU32BE(buf, idatOff + 4) !== 0x49444154) return null;
  const iendOff = idatOff + 12 + idatLen;
  if (iendOff + 12 !== buf.length) return null;
  if (readU32BE(buf, iendOff) !== 0 || readU32BE(buf, iendOff + 4) !== 0x49454e44) return null;

  // Validate zlib header (CMF/FLG, no preset dictionary)
  if (idatLen < 6) return null;
  const zStart = idatOff + 8;
  const cmf = buf[zStart];
  const flg = buf[zStart + 1];
  if ((cmf & 0x0f) !== 8 || (((cmf << 8) | flg) % 31) !== 0 || (flg & 0x20) !== 0) return null;

  const stride = width * 4;
  const totalDst = stride * height;
  if (!Number.isSafeInteger(totalDst)) return null;

  const rgba = new Uint8Array(totalDst);
  const idatEnd = zStart + idatLen - 4; // exclude 4-byte Adler-32 trailer
  let p = zStart + 2;
  let dst = 0;
  let rowPos = 0; // 0 = filter byte, 1..stride = pixel byte offset + 1

  while (p < idatEnd) {
    if (p + 5 > idatEnd) return null;
    const hdr = buf[p];
    if ((hdr & 0x06) !== 0) return null; // must be stored block (BTYPE=00)
    const bfinal = hdr & 1;
    const blen = buf[p + 1] | (buf[p + 2] << 8);
    const nlen = buf[p + 3] | (buf[p + 4] << 8);
    if (((blen ^ nlen) & 0xffff) !== 0xffff) return null;
    p += 5;
    if (p + blen > idatEnd) return null;

    let rem = blen;
    while (rem > 0) {
      if (rowPos === 0) {
        if (buf[p] !== 0) return null; // only filter 0 in fast path
        p++;
        rem--;
        rowPos = 1;
      } else {
        const need = stride + 1 - rowPos;
        const take = rem < need ? rem : need;
        if (dst + take > totalDst) return null;
        rgba.set(buf.subarray(p, p + take), dst);
        dst += take;
        p += take;
        rem -= take;
        rowPos += take;
        if (rowPos > stride) rowPos = 0;
      }
    }

    if (bfinal === 1) {
      if (p === idatEnd && dst === totalDst && rowPos === 0) {
        return { width, height, rgba };
      }
      return null;
    }
  }
  return null;
}

export function decodePng(buf: Uint8Array): { width: number; height: number; rgba: Uint8Array } {
  const fast = fastDecodeStoredCt6(buf);
  if (fast !== null) return fast;

  if (buf.length < 8) throw new Error('PNG too short');
  for (let i = 0; i < 8; i++) {
    if (buf[i] !== PNG_SIG[i]) throw new Error('Invalid PNG signature');
  }

  let at = 8;
  let width = 0;
  let height = 0;
  let colorType = -1;
  let hasIhdr = false;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idatParts: Uint8Array[] = [];
  let ended = false;

  while (at < buf.length) {
    if (ended) throw new Error('Trailing bytes after IEND');
    if (at + 12 > buf.length) throw new Error('Truncated PNG chunk');
    const len = readU32BE(buf, at);
    if (len > 0x7fffffff || at + 12 + len > buf.length) throw new Error('Invalid PNG chunk length');
    const type = readU32BE(buf, at + 4);
    const dataStart = at + 8;
    const dataEnd = dataStart + len;
    const expectedCrc = readU32BE(buf, dataEnd);
    if (crc32(buf, at + 4, 4 + len) !== expectedCrc) throw new Error('PNG chunk CRC mismatch');
    const data = buf.subarray(dataStart, dataEnd);
    at = dataEnd + 4;

    if (type === 0x49484452) { // IHDR
      if (hasIhdr || len !== 13) throw new Error('Invalid IHDR');
      width = readU32BE(data, 0);
      height = readU32BE(data, 4);
      const depth = data[8];
      colorType = data[9];
      const comp = data[10];
      const filt = data[11];
      const interlace = data[12];
      if (width === 0 || height === 0 || depth !== 8 || comp !== 0 || filt !== 0 || interlace !== 0) {
        throw new Error('Unsupported PNG IHDR parameters');
      }
      if (colorType !== 0 && colorType !== 2 && colorType !== 3 && colorType !== 4 && colorType !== 6) {
        throw new Error(`Unsupported PNG colorType ${colorType}`);
      }
      hasIhdr = true;
    } else if (type === 0x504c5445) { // PLTE
      if (!hasIhdr || len === 0 || len % 3 !== 0 || len > 768) throw new Error('Invalid PLTE');
      palette = data;
    } else if (type === 0x74524e53) { // tRNS
      if (!hasIhdr) throw new Error('tRNS before IHDR');
      trns = data;
    } else if (type === 0x49444154) { // IDAT
      if (!hasIhdr) throw new Error('IDAT before IHDR');
      idatParts.push(data);
    } else if (type === 0x49454e44) { // IEND
      if (len !== 0) throw new Error('Non-empty IEND');
      ended = true;
    }
  }

  if (!hasIhdr || !ended || idatParts.length === 0) throw new Error('Incomplete PNG');

  let bpp: number;
  if (colorType === 0 || colorType === 3) bpp = 1;
  else if (colorType === 4) bpp = 2;
  else if (colorType === 2) bpp = 3;
  else bpp = 4;

  const stride = width * bpp;
  const expectedRawLen = height * (stride + 1);

  let idatJoined: Uint8Array;
  if (idatParts.length === 1) {
    idatJoined = idatParts[0];
  } else {
    let total = 0;
    for (let i = 0; i < idatParts.length; i++) total += idatParts[i].length;
    idatJoined = new Uint8Array(total);
    let off = 0;
    for (let i = 0; i < idatParts.length; i++) {
      idatJoined.set(idatParts[i], off);
      off += idatParts[i].length;
    }
  }

  const raw = inflateSync(idatJoined, { maxOutputLength: expectedRawLen + 1 });
  if (raw.length !== expectedRawLen) {
    throw new Error(`Inflated IDAT length ${raw.length} !== expected ${expectedRawLen}`);
  }

  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const srcOff = y * (stride + 1);
    const ft = raw[srcOff];
    const src = srcOff + 1;
    const dst = y * stride;
    const prev = dst - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), dst);
    } else if (ft === 1) {
      for (let i = 0; i < bpp && i < stride; i++) samples[dst + i] = raw[src + i];
      for (let i = bpp; i < stride; i++) samples[dst + i] = (raw[src + i] + samples[dst + i - bpp]) & 0xff;
    } else if (ft === 2) {
      if (y === 0) {
        samples.set(raw.subarray(src, src + stride), dst);
      } else {
        for (let i = 0; i < stride; i++) samples[dst + i] = (raw[src + i] + samples[prev + i]) & 0xff;
      }
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[dst + i - bpp] : 0;
        const b = y > 0 ? samples[prev + i] : 0;
        samples[dst + i] = (raw[src + i] + ((a + b) >> 1)) & 0xff;
      }
    } else if (ft === 4) {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[dst + i - bpp] : 0;
        const b = y > 0 ? samples[prev + i] : 0;
        const c = y > 0 && i >= bpp ? samples[prev + i - bpp] : 0;
        samples[dst + i] = (raw[src + i] + paethPredictor(a, b, c)) & 0xff;
      }
    } else {
      throw new Error(`Invalid PNG filter type ${ft}`);
    }
  }

  const n = width * height;
  if (colorType === 6) {
    return { width, height, rgba: samples };
  }

  const rgba = new Uint8Array(n * 4);
  if (colorType === 2) {
    const key = trns !== null && trns.length === 6 ? (trns[1] << 16) | (trns[3] << 8) | trns[5] : -1;
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      const r = samples[s];
      const g = samples[s + 1];
      const b = samples[s + 2];
      rgba[d] = r;
      rgba[d + 1] = g;
      rgba[d + 2] = b;
      rgba[d + 3] = ((r << 16) | (g << 8) | b) === key ? 0 : 255;
    }
  } else if (colorType === 0) {
    const key = trns !== null && trns.length === 2 ? trns[1] : -1;
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colorType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      const g = samples[s];
      rgba[d] = g;
      rgba[d + 1] = g;
      rgba[d + 2] = g;
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    if (palette === null) throw new Error('Missing PLTE for colorType 3');
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) throw new Error(`Palette index ${e} out of bounds (${entries})`);
      const o = e * 4;
      rgba[d] = lut[o];
      rgba[d + 1] = lut[o + 1];
      rgba[d + 2] = lut[o + 2];
      rgba[d + 3] = lut[o + 3];
    }
  }
  return { width, height, rgba };
}

function writeChunk(out: Uint8Array, off: number, typeU32: number, data: Uint8Array): number {
  const len = data.length;
  writeU32BE(out, off, len);
  writeU32BE(out, off + 4, typeU32);
  if (len > 0) out.set(data, off + 8);
  const crc = crc32(out, off + 4, 4 + len);
  writeU32BE(out, off + 8 + len, crc);
  return off + 12 + len;
}

export function encodePng(
  width: number,
  height: number,
  colorType: number,
  idatZlib: Uint8Array,
  plte?: Uint8Array,
  trns?: Uint8Array,
): Uint8Array {
  const hasPlte = colorType === 3 && plte !== undefined && plte.length > 0;
  let effectiveTrns: Uint8Array | undefined;
  if ((colorType === 0 || colorType === 2 || colorType === 3) && trns !== undefined && trns.length > 0) {
    if (colorType === 3) {
      let trimmedLen = trns.length;
      while (trimmedLen > 0 && trns[trimmedLen - 1] === 255) trimmedLen--;
      if (trimmedLen > 0) {
        effectiveTrns = trimmedLen === trns.length ? trns : trns.subarray(0, trimmedLen);
      }
    } else {
      effectiveTrns = trns;
    }
  }
  const hasTrns = effectiveTrns !== undefined;

  let total = 8 + 25 + 12 + idatZlib.length + 12;
  if (hasPlte) total += 12 + plte.length;
  if (hasTrns) total += 12 + effectiveTrns!.length;

  const out = new Uint8Array(total);
  out.set(PNG_SIG, 0);
  let off = 8;

  // IHDR
  writeU32BE(out, off, 13);
  writeU32BE(out, off + 4, 0x49484452); // 'IHDR'
  writeU32BE(out, off + 8, width);
  writeU32BE(out, off + 12, height);
  out[off + 16] = 8; // bit depth 8
  out[off + 17] = colorType;
  out[off + 18] = 0; // compression 0
  out[off + 19] = 0; // filter 0
  out[off + 20] = 0; // interlace 0
  writeU32BE(out, off + 21, crc32(out, off + 4, 17));
  off += 25;

  if (hasPlte) {
    off = writeChunk(out, off, 0x504c5445, plte); // 'PLTE'
  }
  if (hasTrns) {
    off = writeChunk(out, off, 0x74524e53, effectiveTrns!); // 'tRNS'
  }

  off = writeChunk(out, off, 0x49444154, idatZlib); // 'IDAT'

  // Empty IEND
  writeU32BE(out, off, 0);
  writeU32BE(out, off + 4, 0x49454e44); // 'IEND'
  writeU32BE(out, off + 8, 0xae426082); // CRC32('IEND')

  return out;
}
