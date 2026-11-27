// Pure TypeScript WebAssembly binary module builder (100% erasable TS syntax for Node 22).

export const VAL = {
  i32: 0x7f,
  i64: 0x7e,
  f32: 0x7d,
  f64: 0x7c,
  void: 0x40,
} as const;

export type ValType = (typeof VAL)[keyof typeof VAL];

export const OP = {
  unreachable: 0x00,
  nop: 0x01,
  block: 0x02,
  loop: 0x03,
  if: 0x04,
  else: 0x05,
  end: 0x0b,
  br: 0x0c,
  br_if: 0x0d,
  return: 0x0f,
  call: 0x10,
  drop: 0x1a,
  select: 0x1b,

  local_get: 0x20,
  local_set: 0x21,
  local_tee: 0x22,
  global_get: 0x23,
  global_set: 0x24,

  i32_load: 0x28,
  i64_load: 0x29,
  i32_load8_s: 0x2c,
  i32_load8_u: 0x2d,
  i32_load16_s: 0x2e,
  i32_load16_u: 0x2f,
  i32_store: 0x36,
  i64_store: 0x37,
  i32_store8: 0x3a,
  i32_store16: 0x3b,
  memory_size: 0x3f,
  memory_grow: 0x40,

  i32_const: 0x41,
  i64_const: 0x42,
  f32_const: 0x43,
  f64_const: 0x44,

  i32_eqz: 0x45,
  i32_eq: 0x46,
  i32_ne: 0x47,
  i32_lt_s: 0x48,
  i32_lt_u: 0x49,
  i32_gt_s: 0x4a,
  i32_gt_u: 0x4b,
  i32_le_s: 0x4c,
  i32_le_u: 0x4d,
  i32_ge_s: 0x4e,
  i32_ge_u: 0x4f,

  i64_eqz: 0x50,
  i64_eq: 0x51,
  i64_ne: 0x52,
  i64_lt_s: 0x53,
  i64_lt_u: 0x54,
  i64_gt_s: 0x55,
  i64_gt_u: 0x56,
  i64_le_s: 0x57,
  i64_le_u: 0x58,
  i64_ge_s: 0x59,
  i64_ge_u: 0x5a,

  i32_clz: 0x67,
  i32_ctz: 0x68,
  i32_popcnt: 0x69,
  i32_add: 0x6a,
  i32_sub: 0x6b,
  i32_mul: 0x6c,
  i32_div_s: 0x6d,
  i32_div_u: 0x6e,
  i32_rem_s: 0x6f,
  i32_rem_u: 0x70,
  i32_and: 0x71,
  i32_or: 0x72,
  i32_xor: 0x73,
  i32_shl: 0x74,
  i32_shr_s: 0x75,
  i32_shr_u: 0x76,
  i32_rotl: 0x77,
  i32_rotr: 0x78,

  i64_clz: 0x79,
  i64_ctz: 0x7a,
  i64_popcnt: 0x7b,
  i64_add: 0x7c,
  i64_sub: 0x7d,
  i64_mul: 0x7e,
  i64_div_s: 0x7f,
  i64_div_u: 0x80,
  i64_rem_s: 0x81,
  i64_rem_u: 0x82,
  i64_and: 0x83,
  i64_or: 0x84,
  i64_xor: 0x85,
  i64_shl: 0x86,
  i64_shr_s: 0x87,
  i64_shr_u: 0x88,

  i32_wrap_i64: 0xa7,
  i64_extend_i32_s: 0xac,
  i64_extend_i32_u: 0xad,

  prefix_fc: 0xfc,
} as const;

export class ByteBuf {
  buf: Uint8Array;
  len: number;

  constructor(cap = 256) {
    this.buf = new Uint8Array(cap);
    this.len = 0;
  }

  private ensure(extra: number): void {
    const need = this.len + extra;
    if (need <= this.buf.length) return;
    let cap = this.buf.length;
    while (cap < need) cap *= 2;
    const next = new Uint8Array(cap);
    next.set(this.buf.subarray(0, this.len));
    this.buf = next;
  }

  u8(v: number): this {
    this.ensure(1);
    this.buf[this.len++] = v & 0xff;
    return this;
  }

  bytes(arr: Uint8Array | number[]): this {
    this.ensure(arr.length);
    if (arr instanceof Uint8Array) {
      this.buf.set(arr, this.len);
      this.len += arr.length;
    } else {
      for (let i = 0; i < arr.length; i++) {
        this.buf[this.len++] = arr[i] & 0xff;
      }
    }
    return this;
  }

  uleb(v: number): this {
    let x = v >>> 0;
    this.ensure(5);
    while (x >= 0x80) {
      this.buf[this.len++] = (x & 0x7f) | 0x80;
      x >>>= 7;
    }
    this.buf[this.len++] = x;
    return this;
  }

  sleb32(v: number): this {
    let x = v | 0;
    this.ensure(5);
    while (true) {
      const byte = x & 0x7f;
      x >>= 7;
      if ((x === 0 && (byte & 0x40) === 0) || (x === -1 && (byte & 0x40) !== 0)) {
        this.buf[this.len++] = byte;
        break;
      }
      this.buf[this.len++] = byte | 0x80;
    }
    return this;
  }

  sleb64(v: bigint): this {
    let x = v;
    this.ensure(10);
    while (true) {
      const byte = Number(x & 0x7fn);
      x >>= 7n;
      if ((x === 0n && (byte & 0x40) === 0) || (x === -1n && (byte & 0x40) !== 0)) {
        this.buf[this.len++] = byte;
        break;
      }
      this.buf[this.len++] = byte | 0x80;
    }
    return this;
  }

  str(s: string): this {
    this.uleb(s.length);
    this.ensure(s.length);
    for (let i = 0; i < s.length; i++) {
      this.buf[this.len++] = s.charCodeAt(i) & 0xff;
    }
    return this;
  }

  toUint8Array(): Uint8Array {
    return this.buf.slice(0, this.len);
  }
}

export class FuncBuilder {
  readonly params: ValType[];
  readonly results: ValType[];
  readonly localTypes: ValType[];
  readonly code: ByteBuf;
  private nextLocal: number;

  constructor(params: ValType[], results: ValType[]) {
    this.params = params;
    this.results = results;
    this.localTypes = [];
    this.code = new ByteBuf(512);
    this.nextLocal = params.length;
  }

  local(type: ValType = VAL.i32): number {
    this.localTypes.push(type);
    return this.nextLocal++;
  }

  op(opcode: number): this {
    this.code.u8(opcode);
    return this;
  }

  // Control flow
  unreachable(): this { return this.op(OP.unreachable); }
  nop(): this { return this.op(OP.nop); }
  block(bt: ValType = VAL.void): this { this.code.u8(OP.block).u8(bt); return this; }
  loop(bt: ValType = VAL.void): this { this.code.u8(OP.loop).u8(bt); return this; }
  if_(bt: ValType = VAL.void): this { this.code.u8(OP.if).u8(bt); return this; }
  else_(): this { return this.op(OP.else); }
  end(): this { return this.op(OP.end); }
  br(depth: number): this { this.code.u8(OP.br).uleb(depth); return this; }
  brIf(depth: number): this { this.code.u8(OP.br_if).uleb(depth); return this; }
  return_(): this { return this.op(OP.return); }
  call(fnIdx: number): this { this.code.u8(OP.call).uleb(fnIdx); return this; }
  drop(): this { return this.op(OP.drop); }
  select(): this { return this.op(OP.select); }

  // Locals
  get(idx: number): this { this.code.u8(OP.local_get).uleb(idx); return this; }
  set(idx: number): this { this.code.u8(OP.local_set).uleb(idx); return this; }
  tee(idx: number): this { this.code.u8(OP.local_tee).uleb(idx); return this; }

  // Memory
  private memOp(opcode: number, align: number, offset: number): this {
    this.code.u8(opcode).uleb(align).uleb(offset);
    return this;
  }
  i32Load(offset = 0, align = 2): this { return this.memOp(OP.i32_load, align, offset); }
  i64Load(offset = 0, align = 0): this { return this.memOp(OP.i64_load, align, offset); }
  i32Load8U(offset = 0): this { return this.memOp(OP.i32_load8_u, 0, offset); }
  i32Load8S(offset = 0): this { return this.memOp(OP.i32_load8_s, 0, offset); }
  i32Load16U(offset = 0, align = 1): this { return this.memOp(OP.i32_load16_u, align, offset); }
  i32Load16S(offset = 0, align = 1): this { return this.memOp(OP.i32_load16_s, align, offset); }
  i32Store(offset = 0, align = 2): this { return this.memOp(OP.i32_store, align, offset); }
  i64Store(offset = 0, align = 0): this { return this.memOp(OP.i64_store, align, offset); }
  i32Store8(offset = 0): this { return this.memOp(OP.i32_store8, 0, offset); }
  i32Store16(offset = 0, align = 1): this { return this.memOp(OP.i32_store16, align, offset); }

  memorySize(): this { this.code.u8(OP.memory_size).u8(0); return this; }
  memoryGrow(): this { this.code.u8(OP.memory_grow).u8(0); return this; }
  memoryCopy(): this { this.code.u8(OP.prefix_fc).uleb(10).u8(0).u8(0); return this; }
  memoryFill(): this { this.code.u8(OP.prefix_fc).uleb(11).u8(0); return this; }

  // Constants
  i32Const(v: number): this { this.code.u8(OP.i32_const).sleb32(v); return this; }
  i64Const(v: bigint | number): this {
    this.code.u8(OP.i64_const).sleb64(typeof v === 'bigint' ? v : BigInt(v));
    return this;
  }

  // i32 comparisons & arithmetic
  i32Eqz(): this { return this.op(OP.i32_eqz); }
  i32Eq(): this { return this.op(OP.i32_eq); }
  i32Ne(): this { return this.op(OP.i32_ne); }
  i32LtS(): this { return this.op(OP.i32_lt_s); }
  i32LtU(): this { return this.op(OP.i32_lt_u); }
  i32GtS(): this { return this.op(OP.i32_gt_s); }
  i32GtU(): this { return this.op(OP.i32_gt_u); }
  i32LeS(): this { return this.op(OP.i32_le_s); }
  i32LeU(): this { return this.op(OP.i32_le_u); }
  i32GeS(): this { return this.op(OP.i32_ge_s); }
  i32GeU(): this { return this.op(OP.i32_ge_u); }

  i32Clz(): this { return this.op(OP.i32_clz); }
  i32Ctz(): this { return this.op(OP.i32_ctz); }
  i32Add(): this { return this.op(OP.i32_add); }
  i32Sub(): this { return this.op(OP.i32_sub); }
  i32Mul(): this { return this.op(OP.i32_mul); }
  i32DivS(): this { return this.op(OP.i32_div_s); }
  i32DivU(): this { return this.op(OP.i32_div_u); }
  i32And(): this { return this.op(OP.i32_and); }
  i32Or(): this { return this.op(OP.i32_or); }
  i32Xor(): this { return this.op(OP.i32_xor); }
  i32Shl(): this { return this.op(OP.i32_shl); }
  i32ShrS(): this { return this.op(OP.i32_shr_s); }
  i32ShrU(): this { return this.op(OP.i32_shr_u); }

  // i64 comparisons & arithmetic
  i64Eqz(): this { return this.op(OP.i64_eqz); }
  i64Eq(): this { return this.op(OP.i64_eq); }
  i64Ne(): this { return this.op(OP.i64_ne); }
  i64LtU(): this { return this.op(OP.i64_lt_u); }
  i64Ctz(): this { return this.op(OP.i64_ctz); }
  i64Or(): this { return this.op(OP.i64_or); }
  i64Xor(): this { return this.op(OP.i64_xor); }
  i64Add(): this { return this.op(OP.i64_add); }
  i64Sub(): this { return this.op(OP.i64_sub); }
  i64Mul(): this { return this.op(OP.i64_mul); }
  i64Shl(): this { return this.op(OP.i64_shl); }
  i64ShrU(): this { return this.op(OP.i64_shr_u); }

  // Conversions
  i32WrapI64(): this { return this.op(OP.i32_wrap_i64); }
  i64ExtendI32S(): this { return this.op(OP.i64_extend_i32_s); }
  i64ExtendI32U(): this { return this.op(OP.i64_extend_i32_u); }

  encodeBody(): Uint8Array {
    // Run-length encode local declarations by type
    const groups: Array<[number, ValType]> = [];
    for (let i = 0; i < this.localTypes.length; i++) {
      const t = this.localTypes[i];
      if (groups.length > 0 && groups[groups.length - 1][1] === t) {
        groups[groups.length - 1][0]++;
      } else {
        groups.push([1, t]);
      }
    }
    const body = new ByteBuf(this.code.len + groups.length * 4 + 16);
    body.uleb(groups.length);
    for (let i = 0; i < groups.length; i++) {
      body.uleb(groups[i][0]).u8(groups[i][1]);
    }
    body.bytes(this.code.buf.subarray(0, this.code.len));
    body.u8(OP.end);
    return body.toUint8Array();
  }
}

interface FuncEntry {
  typeIdx: number;
  builder: FuncBuilder;
  exportName?: string;
}

export class WasmModule {
  private types: Array<{ params: ValType[]; results: ValType[] }> = [];
  private funcs: FuncEntry[] = [];
  private memMin = 0;
  private memMax: number | null = null;
  private memExport: string | null = null;
  private hasMemory = false;

  setMemory(minPages: number, maxPages?: number, exportName = 'memory'): this {
    this.hasMemory = true;
    this.memMin = minPages;
    this.memMax = maxPages ?? null;
    this.memExport = exportName;
    return this;
  }

  private internType(params: ValType[], results: ValType[]): number {
    for (let i = 0; i < this.types.length; i++) {
      const t = this.types[i];
      if (t.params.length !== params.length || t.results.length !== results.length) continue;
      let same = true;
      for (let j = 0; j < params.length; j++) if (t.params[j] !== params[j]) { same = false; break; }
      if (!same) continue;
      for (let j = 0; j < results.length; j++) if (t.results[j] !== results[j]) { same = false; break; }
      if (same) return i;
    }
    const idx = this.types.length;
    this.types.push({ params, results });
    return idx;
  }

  addFunc(
    params: ValType[],
    results: ValType[],
    build: (f: FuncBuilder) => void,
    exportName?: string
  ): number {
    const typeIdx = this.internType(params, results);
    const builder = new FuncBuilder(params, results);
    build(builder);
    const fnIdx = this.funcs.length;
    this.funcs.push({ typeIdx, builder, exportName });
    return fnIdx;
  }

  private writeSection(out: ByteBuf, id: number, payload: ByteBuf): void {
    if (payload.len === 0) return;
    out.u8(id).uleb(payload.len).bytes(payload.buf.subarray(0, payload.len));
  }

  build(): Uint8Array {
    const out = new ByteBuf(1024);
    // Magic "\0asm" + version 1
    out.bytes([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);

    // Section 1: Type
    if (this.types.length > 0) {
      const sec = new ByteBuf(128);
      sec.uleb(this.types.length);
      for (const t of this.types) {
        sec.u8(0x60);
        sec.uleb(t.params.length);
        for (const p of t.params) sec.u8(p);
        sec.uleb(t.results.length);
        for (const r of t.results) sec.u8(r);
      }
      this.writeSection(out, 1, sec);
    }

    // Section 3: Function
    if (this.funcs.length > 0) {
      const sec = new ByteBuf(64);
      sec.uleb(this.funcs.length);
      for (const fn of this.funcs) sec.uleb(fn.typeIdx);
      this.writeSection(out, 3, sec);
    }

    // Section 5: Memory
    if (this.hasMemory) {
      const sec = new ByteBuf(16);
      sec.uleb(1);
      if (this.memMax !== null) {
        sec.u8(0x01).uleb(this.memMin).uleb(this.memMax);
      } else {
        sec.u8(0x00).uleb(this.memMin);
      }
      this.writeSection(out, 5, sec);
    }

    // Section 7: Export
    const exports: Array<{ name: string; kind: number; idx: number }> = [];
    if (this.hasMemory && this.memExport) {
      exports.push({ name: this.memExport, kind: 0x02, idx: 0 });
    }
    for (let i = 0; i < this.funcs.length; i++) {
      const fn = this.funcs[i];
      if (fn.exportName) exports.push({ name: fn.exportName, kind: 0x00, idx: i });
    }
    if (exports.length > 0) {
      const sec = new ByteBuf(128);
      sec.uleb(exports.length);
      for (const e of exports) {
        sec.str(e.name).u8(e.kind).uleb(e.idx);
      }
      this.writeSection(out, 7, sec);
    }

    // Section 10: Code
    if (this.funcs.length > 0) {
      const sec = new ByteBuf(1024);
      sec.uleb(this.funcs.length);
      for (const fn of this.funcs) {
        const body = fn.builder.encodeBody();
        sec.uleb(body.length).bytes(body);
      }
      this.writeSection(out, 10, sec);
    }

    return out.toUint8Array();
  }

  instantiate(imports?: WebAssembly.Imports): WebAssembly.Instance {
    const bytes = this.build();
    const mod = new WebAssembly.Module(bytes);
    return new WebAssembly.Instance(mod, imports);
  }
}
