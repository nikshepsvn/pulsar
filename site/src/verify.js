// Slice-ticket verifier, a line-for-line port of crates/pulsar-core (ticket.rs, noise.rs,
// merkle.rs, slice.rs). It exists to show that checking GPU work needs nothing but a hash
// function and one small matrix product, so any browser can do it.
import { blake3 } from './vendor/noble-hashes-1.4.0/blake3.js';

export const DESIGN = { n: 4096, t: 64, r: 256, s: 257 };
const INPUT_MIN = -64;
const INPUT_MAX = 63;
const FOLD_KEY_A = 0x9e3779b9;
const FOLD_KEY_B = 0x85ebca77;
const utf8 = (s) => new TextEncoder().encode(s);

const concat = (parts) => {
  const out = new Uint8Array(parts.reduce((n, p) => n + p.length, 0));
  parts.reduce((at, p) => (out.set(p, at), at + p.length), 0);
  return out;
};

const u32le = (v) => new Uint8Array(new Uint32Array([v >>> 0]).buffer);
const u64le = (v) => {
  const b = new Uint8Array(8);
  new DataView(b.buffer).setBigUint64(0, BigInt(v), true);
  return b;
};

// hash_parts: BLAKE3 derive-key mode, so each role (leaf, node, seed) has its own domain.
export const hashParts = (domain, parts) => blake3(concat(parts), { context: utf8(domain) });

// xof: keyed BLAKE3 over label ‖ index, read out to any length.
const xof = (key, label, index, len) => blake3(concat([utf8(label), u64le(index)]), { key, dkLen: len });

const u32Stream = (key, label, index, count) => {
  const bytes = xof(key, label, index, count * 4);
  const view = new DataView(bytes.buffer, bytes.byteOffset);
  return Array.from({ length: count }, (_, k) => view.getUint32(4 * k, true));
};

const denseVector = (seed, label, index, s) => Int8Array.from(xof(seed, label, index, s), (b) => (b & 63) - 32);

const permutation = (seed, label, index, s) => {
  const rnd = u32Stream(seed, label, index, s);
  const perm = Array.from({ length: s }, (_, k) => k);
  for (let i = s - 1; i >= 1; i--) {
    const j = rnd[i] % (i + 1);
    [perm[i], perm[j]] = [perm[j], perm[i]];
  }
  return perm;
};

// PermPath layout: column c of the chunk takes +1 at perm[c] and −1 at perm[c+1].
const pathMap = (seed, label, chunk, p) => {
  const perm = permutation(seed, label, chunk, p.s);
  return { plus: perm.slice(0, p.r), minus: perm.slice(1, p.r + 1) };
};

export const aPrimeBlock = (aBlock, seed, p, bi, l) => {
  const map = pathMap(seed, 'PE', l, p);
  const out = new Int8Array(p.t * p.r);
  for (let x = 0; x < p.t; x++) {
    const el = denseVector(seed, 'EL', bi * p.t + x, p.s);
    for (let c = 0; c < p.r; c++) out[x * p.r + c] = aBlock[x * p.r + c] + el[map.plus[c]] - el[map.minus[c]];
  }
  return out;
};

export const bPrimeBlock = (bBlock, seed, p, l, bj) => {
  const map = pathMap(seed, 'PF', l, p);
  const cols = Array.from({ length: p.t }, (_, y) => denseVector(seed, 'FR', bj * p.t + y, p.s));
  const out = new Int8Array(p.r * p.t);
  for (let c = 0; c < p.r; c++) {
    for (let y = 0; y < p.t; y++) out[c * p.t + y] = bBlock[c * p.t + y] + cols[y][map.plus[c]] - cols[y][map.minus[c]];
  }
  return out;
};

export const sliceProduct = (ap, bp, t, r) => {
  const bt = new Int32Array(t * r);
  for (let c = 0; c < r; c++) for (let y = 0; y < t; y++) bt[y * r + c] = bp[c * t + y];
  const out = new Int32Array(t * t);
  for (let x = 0; x < t; x++) {
    for (let y = 0; y < t; y++) {
      let acc = 0;
      for (let c = 0; c < r; c++) acc += ap[x * r + c] * bt[y * r + c];
      out[x * t + y] = acc;
    }
  }
  return out;
};

const fmix32 = (h) => {
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b);
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35);
  h ^= h >>> 16;
  return h >>> 0;
};

// Two-lane fold: a sum of scrambled entries, nonlinear in each one, so no sketch skips the product.
export const fold = (entries) =>
  entries.reduce(([fa, fb], v) => [(fa + fmix32(v ^ FOLD_KEY_A)) >>> 0, (fb + fmix32(v ^ FOLD_KEY_B)) >>> 0], [0, 0]);

export const ticketHash = (seed, i, j, l, [fa, fb]) => blake3(concat([seed, u32le(i), u32le(j), u32le(l), u32le(fa), u32le(fb)]));

export const score = (hash) => new DataView(hash.buffer, hash.byteOffset).getBigUint64(0, true);

const leafHash = (bytes) => hashParts('pulsar v0 merkle leaf', [bytes]);
const nodeHash = (left, right) => hashParts('pulsar v0 merkle node', [left, right]);
const depthFor = (leaves) => Math.ceil(Math.log2(Math.max(1, leaves)));
const equal = (a, b) => a.length === b.length && a.every((v, k) => v === b[k]);

const verifyPathExact = (root, leaf, index, path, leaves) => {
  if (index >= leaves || path.length !== depthFor(leaves)) return false;
  const acc = path.reduce(
    ([h, at], sibling) => [at % 2 === 0 ? nodeHash(h, sibling) : nodeHash(sibling, h), Math.floor(at / 2)],
    [leaf, index],
  )[0];
  return equal(acc, root);
};

export const parseTicket = (bytes, p) => {
  let at = 0;
  const take = (n) => {
    if (at + n > bytes.length) throw new Error('ticket is truncated');
    const out = bytes.slice(at, at + n);
    at += n;
    return out;
  };
  const u32 = () => new DataView(take(4).buffer).getUint32(0, true);
  const [beacon, miner, rootA, rootB] = [take(32), take(32), take(32), take(32)];
  const [i, j, l] = [u32(), u32(), u32()];
  const fold = [u32(), u32()];
  // Fallback nonce (0 for a job's inputs): kept as raw bytes, the verifier doesn't use it.
  const nonce = take(8);
  const aBlock = new Int8Array(take(p.t * p.r).buffer);
  const bBlock = new Int8Array(take(p.r * p.t).buffer);
  const path = () => Array.from({ length: take(1)[0] }, () => take(32));
  const [aPath, bPath] = [path(), path()];
  if (at !== bytes.length) throw new Error('trailing bytes after the ticket');
  return { beacon, miner, rootA, rootB, i, j, l, fold, nonce, aBlock, bBlock, aPath, bPath };
};

export const encodeTicket = (tk) => {
  const paths = [tk.aPath, tk.bPath].flatMap((ps) => [Uint8Array.of(ps.length), ...ps]);
  const blocks = [new Uint8Array(tk.aBlock.buffer), new Uint8Array(tk.bBlock.buffer)];
  return concat([tk.beacon, tk.miner, tk.rootA, tk.rootB, u32le(tk.i), u32le(tk.j), u32le(tk.l), u32le(tk.fold[0]), u32le(tk.fold[1]), tk.nonce, ...blocks, ...paths]);
};

const now = () => performance.now();
const inRange = (block) => block.every((v) => v >= INPUT_MIN && v <= INPUT_MAX);

// Runs every check in the order the Rust verifier does and reports each step with its time.
// Stops at the first failure, as a node would.
export const verifyTicket = (bytes, p, target) => {
  const steps = [];
  const step = (name, fn) => {
    const t0 = now();
    const value = fn();
    steps.push({ name, ms: now() - t0, ok: value !== false });
    return value;
  };
  const result = (verdict, extra = {}) => ({ verdict, steps, ...extra, totalMs: steps.reduce((s, x) => s + x.ms, 0) });

  let tk;
  try {
    tk = step('Read 33.5 KB of ticket', () => parseTicket(bytes, p));
  } catch (e) {
    return result('malformed', { reason: e.message });
  }
  const rowBlocks = p.n / p.t;
  const chunks = p.n / p.r;
  if (!step('Inputs are 7-bit numbers', () => inRange(tk.aBlock) && inRange(tk.bBlock))) return result('input-range', { tk });
  if (!step('Slice lies inside the job', () => tk.i < rowBlocks && tk.j < rowBlocks && tk.l < chunks)) return result('index', { tk });
  // The claimed fold decides the lottery before any work, as on a node.
  const seed = step('Derive the noise seed', () => hashParts('pulsar v0 slice seed', [tk.beacon, tk.miner, tk.rootA, tk.rootB]));
  const hash = step('Claimed fold hashes under the target', () => ticketHash(seed, tk.i, tk.j, tk.l, tk.fold));
  const s = score(hash);
  steps[steps.length - 1].ok = s < target;
  if (s >= target) return result('above-target', { tk, seed, hash, score: s });
  const leaves = rowBlocks * chunks;
  const aOk = step('A block matches its commitment', () =>
    verifyPathExact(tk.rootA, leafHash(new Uint8Array(tk.aBlock.buffer)), tk.i * chunks + tk.l, tk.aPath, leaves));
  if (!aOk) return result('opening-a', { tk });
  const bOk = step('B block matches its commitment', () =>
    verifyPathExact(tk.rootB, leafHash(new Uint8Array(tk.bBlock.buffer)), tk.l * rowBlocks + tk.j, tk.bPath, leaves));
  if (!bOk) return result('opening-b', { tk });
  const ap = step('Regenerate noise for A', () => aPrimeBlock(tk.aBlock, seed, p, tk.i, tk.l));
  const bp = step('Regenerate noise for B', () => bPrimeBlock(tk.bBlock, seed, p, tk.l, tk.j));
  const entries = step('Multiply 64 × 256 × 64', () => sliceProduct(ap, bp, p.t, p.r));
  const folded = step('Fold 4,096 entries', () => fold(entries));
  const same = step('Fold matches the claim', () => folded[0] === tk.fold[0] && folded[1] === tk.fold[1]);
  return result(same ? 'valid' : 'wrong-fold', { tk, seed, entries, folded, hash, score: s });
};

export const hexToBytes = (hex) => Uint8Array.from(hex.match(/../g), (h) => parseInt(h, 16));
export const bytesToHex = (bytes) => Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
