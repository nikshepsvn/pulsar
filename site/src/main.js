// Page behaviour: the hero's pulse replay, the live ticket verifier, the stage slider and the
// entrance motion. Every number shown comes from the data block that site/build.py fills from
// docs/results, or is measured live on the visitor's device.
import { DESIGN, verifyTicket, hexToBytes, bytesToHex, parseTicket, encodeTicket, hashParts, ticketHash, score } from './verify.js';

const data = JSON.parse(document.getElementById('pulsar-data').textContent);
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

document.documentElement.classList.add('js');

/* ---------- Hero: each pulse is one block the 7-node devnet finalized, replayed at real speed ---------- */

const sizeCanvas = (canvas) => {
  const dpr = Math.min(devicePixelRatio || 1, 2);
  const { width, height } = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(width * dpr));
  canvas.height = Math.max(1, Math.round(height * dpr));
  return dpr;
};

const pulseShape = (dx, sigma) => Math.exp(-(dx * dx) / (2 * sigma * sigma));

const drawTrace = (ctx, w, h, dpr, peaks) => {
  const base = h * 0.8;
  const sigma = 2.2 * dpr;
  ctx.clearRect(0, 0, w, h);
  ctx.beginPath();
  for (let x = 0; x <= w; x += dpr) {
    const y = peaks.reduce((acc, p) => acc - p.amp * h * 0.66 * pulseShape(x - p.x, sigma), base);
    x === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
  }
  ctx.lineWidth = 1.6 * dpr;
  ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();
  ctx.stroke();
};

const startBeam = (canvas, replay) => {
  const ctx = canvas.getContext('2d');
  let dpr = sizeCanvas(canvas);
  new ResizeObserver(() => (dpr = sizeCanvas(canvas))).observe(canvas);
  const span = replay[replay.length - 1][0] + 400;
  const windowMs = 2600;
  const t0 = performance.now();
  const peaksAt = (clock) =>
    [0, span].flatMap((shift) =>
      replay
        .map(([at, , txs]) => ({ age: clock - (at + shift), amp: 0.55 + 0.45 * Math.min(1, txs / 60) }))
        .filter((p) => p.age >= 0 && p.age <= windowMs),
    );
  const frame = (now) => {
    const clock = ((now - t0) % span) + span;
    const w = canvas.width;
    const peaks = peaksAt(clock).map((p) => ({ x: w - (p.age / windowMs) * w - 8 * dpr, amp: p.amp }));
    drawTrace(ctx, w, canvas.height, dpr, peaks);
  };
  if (reduceMotion) return frame(t0 + windowMs * 1.5);
  let visible = true;
  new IntersectionObserver(([e]) => (visible = e.isIntersecting)).observe(canvas);
  const loop = (now) => {
    if (visible && !document.hidden) frame(now);
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
};

/* ---------- Showcase: edit the ticket on the left, the verifier answers on the right ---------- */

const REASONS = {
  valid: ['Valid ticket', 'It opens against the miner’s commitments and its slice hashes under the target, so it wins a lottery draw.'],
  'above-target': ['Rejected before any work', 'The ticket claims the fold of its product, and the hash of that claim now misses the target: the slice, epoch or miner changed, so the claim is for a draw it did not win. One hash, no multiplying.'],
  'wrong-fold': ['Rejected: work not done', 'The claimed fold wins the draw, but the product does not fold to it. A miner that skips the multiply would have to guess 64 bits.'],
  'opening-a': ['Rejected: A block', 'This block of A does not match the miner’s Merkle commitment at that position.'],
  'opening-b': ['Rejected: B block', 'This block of B does not match the miner’s Merkle commitment at that position.'],
  'input-range': ['Rejected: input range', 'Inputs must be 7-bit numbers, from −64 to 63, so the noisy matrices fit in 8 bits.'],
  index: ['Rejected: no such slice', 'A 4096 × 4096 job has 64 row blocks, 64 column blocks and 16 chunks.'],
  malformed: ['Rejected: malformed', 'The bytes do not parse as one ticket.'],
};

const fmtMs = (ms) => (ms < 0.1 ? '<0.1' : ms.toFixed(1));
const sci = (big) => {
  const s = big.toString();
  return `${s[0]}.${s.slice(1, 3)} × 10${toSup(s.length - 1)}`;
};
const toSup = (n) => String(n).replace(/\d/g, (d) => '⁰¹²³⁴⁵⁶⁷⁸⁹'[d]);

const drawSlice = (canvas, entries, t) => {
  const ctx = canvas.getContext('2d');
  canvas.width = t;
  canvas.height = t;
  const img = ctx.createImageData(t, t);
  const peak = entries.reduce((m, v) => Math.max(m, Math.abs(v)), 1);
  entries.forEach((v, k) => {
    const a = Math.abs(v) / peak;
    const [r, g, b] = v >= 0 ? [11 + 120 * a, 13 + 198 * a, 17 + 238 * a] : [11 + 222 * a, 13 + 223 * a, 17 + 225 * a];
    img.data.set([r, g, b, 255], k * 4);
  });
  ctx.putImageData(img, 0, 0);
};

const renderSteps = (list, steps) => {
  list.replaceChildren(
    ...steps.map((s) => {
      const li = document.createElement('li');
      li.className = s.ok ? 'ok' : 'bad';
      li.innerHTML = `<span class="mark" aria-hidden="true"></span><span class="name"></span><span class="ms"></span>`;
      li.querySelector('.name').textContent = s.name;
      li.querySelector('.ms').textContent = `${fmtMs(s.ms)} ms`;
      li.setAttribute('aria-label', `${s.name}: ${s.ok ? 'passed' : 'failed'}, ${fmtMs(s.ms)} milliseconds`);
      return li;
    }),
  );
};

const showResult = (root, r, target) => {
  const [title, why] = REASONS[r.verdict];
  root.dataset.verdict = r.verdict;
  $('.verdict', root).textContent = title;
  $('.why', root).textContent = why;
  renderSteps($('.steps', root), r.steps);
  $('.total', root).textContent = `${fmtMs(r.totalMs)} ms`;
  const hasProduct = Boolean(r.entries);
  root.classList.toggle('has-product', hasProduct);
  if (hasProduct) {
    drawSlice($('canvas', root), r.entries, DESIGN.t);
    $('.score', root).textContent = `Score ${sci(r.score)} ${r.score < target ? '<' : '≥'} target ${sci(target)}`;
  }
};

const readForm = (form, base) => {
  const tk = parseTicket(base, DESIGN);
  const hex = (name, fallback) => {
    const v = form.elements[name].value.trim().toLowerCase();
    return /^[0-9a-f]{64}$/.test(v) ? hexToBytes(v) : fallback;
  };
  const int = (name, fallback) => {
    const v = Number.parseInt(form.elements[name].value, 10);
    return Number.isFinite(v) ? v : fallback;
  };
  tk.beacon = hex('beacon', tk.beacon);
  tk.miner = hex('miner', tk.miner);
  tk.i = Math.max(0, int('i', tk.i)) >>> 0;
  tk.j = Math.max(0, int('j', tk.j)) >>> 0;
  tk.l = Math.max(0, int('l', tk.l)) >>> 0;
  tk.aBlock[0] = Math.max(-128, Math.min(127, int('a0', tk.aBlock[0])));
  const claimed = form.elements.fold.value.split(',').map((x) => Number.parseInt(x, 10) >>> 0);
  if (claimed.length === 2 && claimed.every(Number.isFinite)) tk.fold = claimed;
  return encodeTicket(tk);
};

const fillForm = (form, tk) => {
  form.elements.beacon.value = bytesToHex(tk.beacon);
  form.elements.miner.value = bytesToHex(tk.miner);
  form.elements.i.value = tk.i;
  form.elements.j.value = tk.j;
  form.elements.l.value = tk.l;
  form.elements.a0.value = tk.aBlock[0];
  form.elements.fold.value = tk.fold.join(',');
};

const flipHex = (hex) => (hex[0] === 'f' ? '0' : 'f') + hex.slice(1);

// What a miner that skipped the multiply could do: grind a claimed fold until its hash wins.
const winningFakeFold = (tk) => {
  const target = BigInt(data.ticket.target);
  const seed = sliceSeed(tk);
  for (let k = 1; ; k += 1) {
    const fold = [(tk.fold[0] + k) >>> 0, tk.fold[1]];
    if (score(ticketHash(seed, tk.i, tk.j, tk.l, fold)) < target) return fold;
  }
};
const sliceSeed = (tk) => hashParts('pulsar v0 slice seed', [tk.beacon, tk.miner, tk.rootA, tk.rootB]);

const EXAMPLES = {
  real: (tk) => tk,
  input: (tk) => ({ ...tk, aBlock: Int8Array.from(tk.aBlock, (v, k) => (k === 0 ? (v === 63 ? 62 : v + 1) : v)) }),
  chunk: (tk) => ({ ...tk, l: (tk.l + 1) % 16 }),
  epoch: (tk) => ({ ...tk, beacon: hexToBytes(flipHex(bytesToHex(tk.beacon))) }),
  steal: (tk) => ({ ...tk, miner: hexToBytes(flipHex(bytesToHex(tk.miner))) }),
  skip: (tk) => ({ ...tk, fold: winningFakeFold(tk) }),
};

const startVerifier = () => {
  const form = $('#ticket-form');
  const out = $('#verifier');
  const base = hexToBytes(data.ticket.hex);
  const target = BigInt(data.ticket.target);
  const original = parseTicket(base, DESIGN);
  const run = () => showResult(out, verifyTicket(readForm(form, base), DESIGN, target), target);
  let pending = 0;
  const schedule = () => {
    clearTimeout(pending);
    pending = setTimeout(run, 120);
  };
  form.addEventListener('input', schedule);
  form.addEventListener('submit', (e) => {
    e.preventDefault();
    run();
  });
  $$('[data-example]').forEach((btn) =>
    btn.addEventListener('click', () => {
      fillForm(form, EXAMPLES[btn.dataset.example](parseTicket(base, DESIGN)));
      $$('[data-example]').forEach((b) => b.setAttribute('aria-pressed', String(b === btn)));
      run();
    }),
  );
  fillForm(form, original);
  // Warm the JIT once so the first visible timing is not mostly compilation.
  verifyTicket(base, DESIGN, target);
  run();
};

/* ---------- How it works: one slider drives the clause and the fragment ---------- */

const startStages = () => {
  const range = $('#stage-range');
  const clauses = $$('[data-clause]');
  const notes = $$('[data-note]');
  const frags = $$('[data-frag]');
  const names = $$('[data-stage-name]');
  const show = (k) => {
    [clauses, notes, frags].forEach((set) => set.forEach((el, n) => el.classList.toggle('is-on', n === k)));
    names.forEach((el, n) => el.classList.toggle('is-on', n === k));
    $(".rail").style.setProperty("--fill", `${(k / 3) * 100}%`);
    range.setAttribute('aria-valuetext', names[k].textContent);
  };
  range.addEventListener('input', () => show(Number(range.value)));
  names.forEach((el, n) =>
    el.addEventListener('click', () => {
      range.value = String(n);
      show(n);
    }),
  );
  show(Number(range.value));
};

// The demo job's 64 × 64 output blocks at a 3 px pitch: every block a faint cell, and the
// blocks that hold a winning slice lit in the accent.
const drawWinners = (canvas, winners) => {
  const pitch = 3;
  canvas.width = canvas.height = 64 * pitch;
  const ctx = canvas.getContext('2d');
  const css = getComputedStyle(document.documentElement);
  ctx.fillStyle = css.getPropertyValue('--ground-3').trim();
  for (let i = 0; i < 64; i++) for (let j = 0; j < 64; j++) ctx.fillRect(j * pitch, i * pitch, pitch - 1, pitch - 1);
  ctx.fillStyle = css.getPropertyValue('--accent').trim();
  winners.forEach(([i, j]) => ctx.fillRect(j * pitch - 1, i * pitch - 1, pitch + 1, pitch + 1));
};

/* ---------- Entrances: each section's parts rise once, staggered; content never depends on it ---------- */

const startReveals = () => {
  const groups = $$('[data-reveal]');
  if (reduceMotion || !('IntersectionObserver' in window)) return groups.forEach((g) => g.classList.add('is-in'));
  groups.forEach((g) => $$('.rise', g).forEach((el, k) => el.style.setProperty('--d', `${k * 75}ms`)));
  const io = new IntersectionObserver(
    (entries) =>
      entries.filter((e) => e.isIntersecting).forEach((e) => {
        e.target.classList.add('is-in');
        io.unobserve(e.target);
      }),
    { threshold: 0 },
  );
  groups.forEach((g) => io.observe(g));
};

// The intro photographs drift a little against the pinned sentence as they pass it.
const startDrift = () => {
  if (reduceMotion) return;
  const imgs = $$('.pass img');
  let ticking = false;
  const update = () => {
    const vh = innerHeight;
    imgs.forEach((img) => {
      const box = img.parentElement.getBoundingClientRect();
      const t = (box.top + box.height / 2 - vh / 2) / vh;
      img.style.transform = `translate3d(0, ${(t * -6).toFixed(2)}%, 0) scale(1.12)`;
    });
    ticking = false;
  };
  addEventListener('scroll', () => ticking || ((ticking = true), requestAnimationFrame(update)), { passive: true });
  update();
};

// The one moving picture: plays only while on screen, and not at all under reduced motion.
const startClip = (video) => {
  if (!video) return;
  if (reduceMotion) return video.pause();
  new IntersectionObserver(([e]) => (e.isIntersecting ? video.play().catch(() => {}) : video.pause())).observe(video);
};

const start = () => {
  startBeam($('#beam'), data.replay);
  requestAnimationFrame(() => $('.strip').classList.add('is-in'));
  startVerifier();
  startStages();
  drawWinners($('#grid64'), data.winners);
  startReveals();
  startDrift();
  startClip($('.pass video'));
};

start();
