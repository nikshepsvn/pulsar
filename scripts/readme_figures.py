"""Draw the README's images from docs/results/.

Every number in these images is read from a result file at run time; nothing is typed in.
The only constants are design targets (marked as such) and labels. The script fails loudly if
a result file no longer supports a sentence it draws.

Usage:
    pip install matplotlib==3.10.0 fonttools==4.55.3
    python3 scripts/readme_figures.py          # writes assets/readme/*.png

Type is Newsreader (SIL OFL), the landing page's face. It is downloaded once from the Google
Fonts repository into ~/.cache/pulsar-readme-fonts (or $PULSAR_FONT_CACHE) and cut into static
instances there. Images are PNG at 2x on their own near-black card, so they read the same on
GitHub's light and dark themes.
"""

from __future__ import annotations

import json
import math
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.font_manager import FontProperties, findfont  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "docs" / "results"
OUT = ROOT / "assets" / "readme"

# Landing-page tokens (site/src/index.html :root).
GROUND = "#090b0f"
GROUND_2 = "#10141b"
GROUND_3 = "#1a212b"
EDGE = "#222a35"
INK = "#e9edf2"
SOFT = "#a3adba"
FAINT = "#6b7686"
ACCENT = "#8fd3ff"
# Chart marks: the accent and the page's warning colour stepped to pass the dataviz validator on
# GROUND_2 (lightness band, chroma, colour-blind separation, contrast).
HELD = "#45a0da"
BROKE = "#e8705a"
BEFORE = "#4a5464"
# Whitepaper claim labels, dark theme (paper/whitepaper.template.html).
LABEL = {"MEASURED": "#7fcb9e", "SIMULATED": "#9fb0f2", "DERIVED": "#c9a2ea", "CONJECTURE": "#e8b15e",
         "TARGET": "#a1a6b2", "STUB": "#ff8f7a"}

# Design targets, not results (docs/phase2-mvp.md, "Targets").
TARGET_FINALITY_MS = 400
TARGET_VERIFY_US = 1000

FONT_URLS = {
    "roman": "https://github.com/google/fonts/raw/main/ofl/newsreader/Newsreader%5Bopsz,wght%5D.ttf",
    "italic": "https://github.com/google/fonts/raw/main/ofl/newsreader/Newsreader-Italic%5Bopsz,wght%5D.ttf",
}

SCALE = 2  # output pixels per layout pixel
PT_PER_PX = 0.72  # figure is laid out at 100 layout px per inch


def load(name: str) -> dict:
    return json.loads((RES / name).read_text())


# ----------------------------------------------------------------------------- fonts


def font_cache() -> Path:
    path = Path(os.environ.get("PULSAR_FONT_CACHE", Path.home() / ".cache" / "pulsar-readme-fonts"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def variable_font(kind: str) -> Path:
    path = font_cache() / f"Newsreader-{kind}-variable.ttf"
    if not path.exists():
        urllib.request.urlretrieve(FONT_URLS[kind], path)
    return path


def static_font(weight: int, opsz: int, italic: bool = False) -> FontProperties:
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont

    kind = "italic" if italic else "roman"
    path = font_cache() / f"Newsreader-{kind}-w{weight}-o{opsz}.ttf"
    if not path.exists():
        font = instantiateVariableFont(TTFont(variable_font(kind)), {"wght": weight, "opsz": opsz})
        font.save(path)
    return FontProperties(fname=str(path))


@dataclass(frozen=True)
class Fonts:
    display: FontProperties
    head: FontProperties
    text: FontProperties
    medium: FontProperties
    italic: FontProperties
    mono: FontProperties


def make_fonts() -> Fonts:
    return Fonts(
        display=static_font(300, 72),
        head=static_font(400, 36),
        text=static_font(400, 14),
        medium=static_font(560, 14),
        italic=static_font(400, 14, italic=True),
        mono=FontProperties(fname=findfont(FontProperties(family="DejaVu Sans Mono"))),
    )


# ----------------------------------------------------------------------------- canvas


class Canvas:
    """A figure laid out in CSS-like pixels, y growing downward, on a rounded near-black card."""

    def __init__(self, width: int, height: int, fonts: Fonts):
        self.w, self.h, self.f = width, height, fonts
        self.fig = plt.figure(figsize=(width / 100, height / 100), dpi=100 * SCALE)
        self.fig.patch.set_alpha(0)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")
        self.rect(0.5, 0.5, width - 1, height - 1, GROUND, radius=18, edge=EDGE)

    def rect(self, x: float, y: float, w: float, h: float, color: str, radius: float = 0,
             edge: str | None = None, lw: float = 1, dashed: bool = False, z: float = 1) -> None:
        if radius > 0:
            r = min(radius, w / 2, h / 2)
            patch = FancyBboxPatch((x + r, y + r), max(w - 2 * r, 0.01), max(h - 2 * r, 0.01),
                                   boxstyle=f"round,pad={r}", fc=color, ec=edge or "none", lw=lw, zorder=z)
        else:
            patch = Rectangle((x, y), w, h, fc=color, ec=edge or "none", lw=lw, zorder=z)
        if dashed:
            patch.set_linestyle((0, (4, 3)))
        self.ax.add_patch(patch)

    def line(self, xs: list[float], ys: list[float], color: str, lw: float = 1, dashed: bool = False,
             z: float = 2) -> None:
        self.ax.plot(xs, ys, color=color, lw=lw * PT_PER_PX * 1.0, ls=(0, (4, 3)) if dashed else "-",
                     solid_capstyle="round", zorder=z)

    def text(self, x: float, y: float, s: str, size: float, color: str = INK, font: str = "text",
             ha: str = "left", va: str = "baseline", z: float = 5, alpha: float = 1) -> None:
        self.ax.text(x, y, s, fontproperties=getattr(self.f, font), fontsize=size * PT_PER_PX, color=color,
                     ha=ha, va=va, zorder=z, alpha=alpha)

    def measure(self, s: str, size: float, font: str = "text") -> float:
        """Advance width of s in layout px."""
        return TextPath((0, 0), s + "|", size=size, prop=getattr(self.f, font)).get_extents().width - \
            TextPath((0, 0), "|", size=size, prop=getattr(self.f, font)).get_extents().width

    def wrap(self, s: str, size: float, width: float, font: str = "text") -> list[str]:
        lines, cur = [], ""
        for word in s.split():
            trial = f"{cur} {word}".strip()
            if cur and self.measure(trial, size, font) > width:
                lines.append(cur)
                cur = word
            else:
                cur = trial
        return lines + ([cur] if cur else [])

    def paragraph(self, x: float, y: float, s: str, size: float, width: float, color: str = INK,
                  font: str = "text", leading: float = 1.4) -> float:
        """Draws wrapped text from baseline y; returns the baseline after the last line."""
        for i, ln in enumerate(self.wrap(s, size, width, font)):
            self.text(x, y + i * size * leading, ln, size, color, font)
        return y + (len(self.wrap(s, size, width, font)) - 1) * size * leading

    def pill(self, x: float, y: float, label: str, color: str, size: float = 11, ha: str = "left") -> float:
        """Outlined uppercase label like the whitepaper's; y is the top. Returns its width."""
        w = self.measure(label, size, "medium") + 16
        left = x - w if ha == "right" else x
        self.rect(left, y, w, size + 10, "none", radius=4, edge=color, lw=1.1)
        self.text(left + w / 2, y + size + 3.2, label, size, color, "medium", ha="center")
        return w

    def save(self, name: str) -> Path:
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / name
        self.fig.savefig(path, dpi=100 * SCALE, transparent=True)
        plt.close(self.fig)
        return path


def header(c: Canvas, title: str, sub: str, label: str | None, width: float | None = None) -> float:
    """Chart title (the finding), a subtitle with units and sample sizes, and the claim label."""
    pad = 36
    lab_w = c.pill(c.w - pad, 30, label, LABEL[label], ha="right") if label else 0
    tw = (width or c.w - 2 * pad) - lab_w - 16
    y = c.paragraph(pad, 52, title, 23, tw, INK, "head", leading=1.22)
    return c.paragraph(pad, y + 30, sub, 14, c.w - 2 * pad, SOFT, "text", leading=1.45)


def footer(c: Canvas, source: str) -> None:
    c.text(36, c.h - 22, source, 11.5, FAINT, "mono")


# ----------------------------------------------------------------------------- formatting


def us(x: float) -> str:
    return f"{x:.0f}"


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


# ----------------------------------------------------------------------------- hero


def pulse_times(seconds: float) -> list[tuple[float, int]]:
    """Blocks node 0 of the seven-node devnet finalized, as (ms after start, txs); as site/build.py."""
    blocks = load("devnet_n7_regions/node-0.json")["blocks"][20:]
    start = blocks[0]["finalized_ms"]
    return [(b["finalized_ms"] - start, b["txs"]) for b in blocks if b["finalized_ms"] - start < seconds * 1000]


def draw_trace(c: Canvas, x: float, y: float, w: float, h: float, seconds: float) -> int:
    peaks = [(x + 10 + (at / (seconds * 1000)) * (w - 20), 0.55 + 0.45 * min(1, txs / 60))
             for at, txs in pulse_times(seconds)]
    base, sigma = y + h * 0.78, 1.3
    xs = [x + 6 + i * 0.5 for i in range(int((w - 12) * 2) + 1)]
    ys = [base - sum(a * h * 0.6 * math.exp(-((px - p) ** 2) / (2 * sigma ** 2)) for p, a in peaks) for px in xs]
    c.ax.plot(xs, ys, color=ACCENT, lw=1.6 * PT_PER_PX * 1.4, zorder=4, solid_joinstyle="round",
              solid_capstyle="round")
    return len(peaks)


def hero(f: Fonts) -> Path:
    c = Canvas(880, 400, f)
    d7 = load("devnet_n7_regions/summary.json")
    c.text(40, 46, "Pulsar", 17, INK, "medium")
    c.text(c.w - 40, 46, "research prototype  ·  local only  ·  no token", 14, SOFT, "text", ha="right")
    size, y = 92, 212
    left, right = "Every", "is a block."
    lw_, rw_ = c.measure(left, size, "display"), c.measure(right, size, "display")
    gap = 0.2 * size
    strip_x, strip_w = 40 + lw_ + gap, c.w - 80 - lw_ - rw_ - 2 * gap
    c.text(40, y, left, size, INK, "display")
    c.text(c.w - 40, y, right, size, INK, "display", ha="right")
    sh = 0.62 * size
    c.rect(strip_x, y - sh - 2, strip_w, sh, GROUND_2, radius=12, z=2)
    seconds = 3.0
    n = draw_trace(c, strip_x, y - sh - 2, strip_w, sh, seconds)
    c.text(40, 296, "A research blockchain secured by useful GPU work (matrix multiplication).", 23, INK)
    c.text(40, 330, "Rust and Metal, run on one laptop. No testnet, no mainnet, no real funds or keys.", 16, SOFT)
    c.text(40, 368, f"Each pulse is one of the {n} blocks that node 0 of the seven-node devnet finalized in "
           f"{seconds:.0f} s, at the time it finalized. Median finality {d7['finality_ms']['p50']} ms.",
           12.5, FAINT, "text")
    return c.save("hero.png")


# ----------------------------------------------------------------------------- claim cards


@dataclass(frozen=True)
class Card:
    label: str
    figure: str
    unit: str
    claim: str
    files: str
    limit: bool


def cards_data() -> list[Card]:
    d7 = load("devnet_n7_regions/summary.json")
    cons = load("attack_consensus.json")["rows"]
    at_or_below = [r for r in cons if r["attacker_gravity_share"] <= 1 / 3]
    if any(r["safety_violations"] for r in at_or_below):
        raise SystemExit("attack_consensus.json: a run at or below 1/3 broke safety; rewrite the card")
    final = next(a for a in load("m0_attacks_n4096.json")["attacks"] if "Pulsar design" in a.get("layout", ""))
    fin = d7["finality_ms"]
    return [
        Card("MEASURED", str(fin["p50"]), "ms",
             f"Median finality on a seven-process devnet with emulated five-region latency, "
             f"{fin['count']:,} block finalizations (p99 {fin['p99']} ms).",
             "docs/results/devnet_n7_regions/summary.json", False),
        Card("SIMULATED", "0", "safety violations",
             f"In {len(at_or_below)} attack runs at or below a third of gravity, equivocating or silent, "
             "with or without network control. Equivocators were slashed.",
             "docs/results/attack_consensus.json", False),
        Card("CONJECTURE", f"{final['mac_ratio_attack_over_honest']:.3f}×", "honest work",
             "Cheapest attack we found on the final layout (measured). Slice-ticket security still rests "
             "on an unproven hardness assumption, with no reduction to a known one.",
             "docs/m0-verdict.md · research/hardness.md", True),
        Card("STUB", "1", "shared attester key",
             "The jury's zero-knowledge seal proof is a stub: one devnet-wide trusted key checks the "
             "private witness and signs instead. It models a sound proof; it is not one.",
             "crates/pulsar-node/src/jury.rs · params.rs", True),
    ]


def draw_card(c: Canvas, x: float, y: float, w: float, h: float, card: Card) -> None:
    c.rect(x, y, w, h, GROUND_2, radius=12, edge=BROKE if card.limit else EDGE, lw=1.2 if card.limit else 1)
    c.pill(x + 22, y + 20, card.label, LABEL[card.label])
    if card.limit:
        c.text(x + w - 22, y + 36, "LIMIT", 11, BROKE, "medium", ha="right")
    c.text(x + 22, y + 104, card.figure, 58, INK, "display")
    c.text(x + 30 + c.measure(card.figure, 58, "display"), y + 104, card.unit, 16, SOFT, "text")
    c.paragraph(x + 22, y + 138, card.claim, 14.5, w - 44, INK, "text", leading=1.42)
    c.text(x + 22, y + h - 20, card.files, 11, FAINT, "mono")


def cards(f: Fonts) -> Path:
    c = Canvas(880, 640, f)
    c.text(36, 54, "What is proven and what is not", 25, INK, "head")
    c.text(36, 82, "Each card carries the whitepaper's label for its claim. The two outlined cards are the "
           "limits that matter most.", 14, SOFT, "text")
    w, h, gap = (c.w - 72 - 16) / 2, 252, 16
    for i, card in enumerate(cards_data()):
        draw_card(c, 36 + (i % 2) * (w + gap), 108 + (i // 2) * (h + gap), w, h, card)
    return c.save("claims.png")


# ----------------------------------------------------------------------------- architecture


@dataclass(frozen=True)
class Stage:
    name: str
    where: str
    what: str
    number: str
    stub: bool = False


def stages() -> list[Stage]:
    v = {c["kind"]: c for c in load("bench_verify.json")["cases"] if c["params"] == "design"}
    d7 = load("devnet_n7_regions/summary.json")
    gpu = load("m0_gpu_n4096.json")
    p = gpu["params"]
    return [
        Stage("GPU work", "pulsar-metal", f"Mines a noisy multiply (A+E)(B+F). Each {p['t']}×{p['t']} "
              f"slice of a {p['r']}-deep chunk is folded and hashed.",
              f"+{gpu['min_of_samples']['overhead_mine_vs_gemm'] * 100:.1f}% vs plain GEMM"),
        Stage("Slice ticket", "pulsar-core", "A slice whose hash falls below the target. A job's ticket "
              "carries its inputs; one mined on beacon inputs does not.",
              f"{v['committed']['ticket_bytes']:,} B  or  {v['fallback']['ticket_bytes']} B"),
        Stage("Verify", "pulsar-core", "Every node checks the claimed fold's hash, the openings, "
              "regenerates the noise and recomputes one slice.",
              f"p50 {us(v['committed']['verify_us']['p50'])} µs, one core"),
        Stage("Consensus", "pulsar-node", "Gravity-weighted Simplex BFT: notarized after 2 hops, "
              "final after 3. BLS aggregate certificates.", f"finality p50 {d7['finality_ms']['p50']} ms"),
        Stage("Dark jury", "pulsar-node · jury", "Secret VRF seats seal each checkpoint. One vote is one "
              "point on a committed line; two unmask and slash.", "seal proof: stub", stub=True),
    ]


def arrow(c: Canvas, x0: float, x1: float, y: float, color: str = SOFT) -> None:
    c.line([x0, x1 - 6], [y, y], color, lw=1.4)
    c.ax.add_patch(PathPatch(MplPath([(x1 - 7, y - 4.5), (x1, y), (x1 - 7, y + 4.5), (x1 - 7, y - 4.5)]),
                             fc=color, ec="none", zorder=3))


def diagram(f: Fonts) -> Path:
    c = Canvas(880, 480, f)
    n = load("m0_gpu_n4096.json")["params"]["n"]
    header(c, "How a block gets made and checked",
           f"Five stages, as the crates implement them. Numbers are measured: stages 1–3 at the design "
           f"size, n = {n:,}; stage 4 on the seven-node devnet.", None)
    xs, w, gap, top, h = 36.0, 146.0, 15.5, 128.0, 246.0
    for i, s in enumerate(stages()):
        x = xs + i * (w + gap)
        c.rect(x, top, w, h, GROUND_2, radius=10, edge=BROKE if s.stub else EDGE, lw=1.1, dashed=s.stub)
        c.text(x + 14, top + 26, f"{i + 1}", 13, ACCENT, "medium")
        c.text(x + 14, top + 52, s.name, 19, INK, "head")
        c.text(x + 14, top + 72, s.where, 10, FAINT, "mono")
        c.paragraph(x + 14, top + 98, s.what, 12.5, w - 26, SOFT, "text", leading=1.4)
        c.rect(x + 8, top + h - 40, w - 16, 28, GROUND_3, radius=6, z=2)
        c.text(x + w / 2, top + h - 21, s.number, 11, BROKE if s.stub else ACCENT, "medium", ha="center")
        if i < 4:
            arrow(c, x + w + 2, x + w + gap - 2, top + 46)
    band_y = top + h + 20
    slow_x1 = xs + 3 * w + 2 * gap
    fast_x0 = slow_x1 + gap
    c.rect(xs, band_y, slow_x1 - xs, 4, BEFORE, radius=2)
    c.rect(fast_x0, band_y, c.w - 36 - fast_x0, 4, HELD, radius=2)
    c.text(xs, band_y + 26, "Slow clock (orbit): accepted tickets grant gravity, unvested reward that "
           "vests linearly.", 12.5, SOFT, "text")
    c.text(xs, band_y + 46, "Tickets mined up to orbit k−1 decide the committee of orbit k+2.", 12.5, SOFT)
    c.text(fast_x0, band_y + 26, "Fast clock (spin): gravity", 12.5, SOFT, "text")
    c.text(fast_x0, band_y + 46, "weights every vote and seat.", 12.5, SOFT, "text")
    return c.save("architecture.png")


# ----------------------------------------------------------------------------- charts


def chart_verify(f: Fonts) -> Path:
    cases = [x for x in load("bench_verify.json")["cases"] if x["params"] == "design"]
    names = {"committed": "Job ticket (inputs opened)", "fallback": "Mined on beacon inputs",
             "correction": "Job's correction layer"}
    n, samples = cases[0]["n"], cases[0]["samples"]
    worst = max(x["verify_us"]["p99"] for x in cases)
    if worst >= TARGET_VERIFY_US:
        raise SystemExit("bench_verify.json: a p99 is over the target; rewrite the chart title")
    c = Canvas(880, 400, f)
    header(c, f"Every ticket kind verifies in under {TARGET_VERIFY_US // 1000} ms on one CPU core",
           f"Design size n = {n:,}, {samples:,} tickets per row, one M3 core. Bar: p50; thin line: p50 to p99. "
           f"Slowest p99: {us(worst)} µs.", "MEASURED")
    top, row, label_w = 150, 58, 214
    x0, x1 = 36 + label_w, 600
    scale = (x1 - x0) / TARGET_VERIFY_US
    c.text(x0, top - 14, "verify time, µs", 12, FAINT)
    c.text(640, top - 14, "ticket size", 12, FAINT)
    for i, x in enumerate(cases):
        y, v = top + i * row, x["verify_us"]
        c.text(36, y + 21, names[x["kind"]], 15, INK)
        c.rect(x0, y + 4, v["p50"] * scale, 24, HELD, radius=3)
        c.line([x0 + v["p50"] * scale, x0 + v["p99"] * scale], [y + 16, y + 16], SOFT, lw=1.5)
        c.line([x0 + v["p99"] * scale] * 2, [y + 10, y + 22], SOFT, lw=1.5)
        c.text(x0 + v["p99"] * scale + 10, y + 21, f"{us(v['p50'])} µs", 14, INK, "medium")
        c.text(640, y + 21, f"{x['ticket_bytes']:,} B", 15, INK, "medium")
    c.line([x0, x0], [top - 4, top + 3 * row - 14], FAINT, lw=1)
    tx = x0 + TARGET_VERIFY_US * scale
    c.line([tx, tx], [top - 4, top + 3 * row - 14], SOFT, lw=1.2, dashed=True)
    c.text(tx, top + 3 * row + 4, f"{TARGET_VERIFY_US // 1000} ms target", 12, SOFT, ha="center")
    for t in (0, 250, 500, 750):
        c.text(x0 + t * scale, top + 3 * row + 4, str(t), 11.5, FAINT, ha="center")
    footer(c, "docs/results/bench_verify.json")
    return c.save("verify.png")


def chart_finality(f: Fonts) -> Path:
    d = load("devnet_n7_regions/summary.json")
    rows = [("Notarized", "notarize_ms"), ("Final", "finality_ms"),
            ("Transaction, submit to final", "tx_latency_ms"), ("Dark-final (jury seal)", "dark_finality_ms")]
    c = Canvas(880, 420, f)
    fin = d["finality_ms"]
    header(c, f"Blocks finalize in {fin['p50']} ms at the median on the seven-process devnet",
           f"{d['nodes_reporting']} node processes on one machine, five emulated regions + 10 ms jitter, GPU "
           f"mining, {d['height_disagreements']} height disagreements. Dot: p50; bar: p50 to p99; tick: max.",
           "MEASURED")
    top, row, x0, x1 = 160, 50, 270, 710
    scale = (x1 - x0) / 600
    for i, (name, key) in enumerate(rows):
        y, s = top + i * row, d[key]
        c.text(36, y + 5, name, 15, INK)
        c.text(36, y + 22, f"n = {s['count']:,}  ·  p99 {s['p99']}  ·  max {s['max']}", 11.5, FAINT)
        c.rect(x0 + s["p50"] * scale, y - 6, (s["p99"] - s["p50"]) * scale, 12, HELD if key == "finality_ms"
               else BEFORE, radius=3)
        c.line([x0 + s["max"] * scale] * 2, [y - 9, y + 9], SOFT, lw=1.4)
        c.ax.add_patch(plt.Circle((x0 + s["p50"] * scale, y), 6.5, fc=INK, ec=GROUND, lw=1.4, zorder=5))
        c.text(x0 + s["p50"] * scale, y - 14, f"{s['p50']}", 12.5, INK, "medium", ha="center")
    tx = x0 + TARGET_FINALITY_MS * scale
    bottom = top + 4 * row - 20
    c.line([tx, tx], [top - 30, bottom], SOFT, lw=1.2, dashed=True)
    c.text(tx + 6, top - 26, f"{TARGET_FINALITY_MS} ms finality target", 12, SOFT)
    c.line([x0, x1], [bottom, bottom], EDGE, lw=1)
    for t in range(0, 601, 100):
        c.text(x0 + t * scale, bottom + 18, f"{t}", 11.5, FAINT, ha="center")
    c.text(x1, bottom + 36, "milliseconds", 11.5, FAINT, ha="right")
    footer(c, "docs/results/devnet_n7_regions/summary.json")
    return c.save("finality.png")


def chart_vote_check(f: Fonts) -> Path:
    ab = load("ab_vote_check.json")
    old, new = ab["old_summary"], ab["new_summary"]
    runs = {side: [r for r in ab["runs"] if r["run"].startswith(side)] for side in ("old", "new")}
    c = Canvas(880, 380, f)
    header(c, f"Optimistic vote checks cut node CPU from {old['core_share_mean']:.2f} to "
              f"{new['core_share_mean']:.2f} of a core",
           f"Interleaved A/B, {ab['nodes']}-node devnets, {ab['duration_s']} s each, {len(runs['old'])} runs per "
           "side on a quiet machine. Bar: mean of runs; dots: each run.", "MEASURED")
    panels = [("State-machine CPU per node, cores", "state_machine_core_share_mean", "core_share_mean", 0.6,
               lambda v: f"{v:.2f}"),
              ("Finality p99, ms", None, "finality_p99_mean", 600, lambda v: f"{v:.0f}")]
    for p, (title, run_key, sum_key, vmax, fmt) in enumerate(panels):
        px = 36 + p * 422
        c.text(px, 152, title, 14, INK, "medium")
        for i, (side, summ, color, name) in enumerate([("old", old, BEFORE, "before"), ("new", new, HELD, "after")]):
            y = 176 + i * 62
            bw = 300 * summ[sum_key] / vmax
            c.text(px, y + 22, name, 13, SOFT)
            c.rect(px + 58, y + 6, bw, 26, color, radius=3)
            vals = [r[run_key] if run_key else r["finality_ms"]["p99"] for r in runs[side]]
            for v in vals:
                c.ax.add_patch(plt.Circle((px + 58 + 300 * v / vmax, y + 19), 4.2, fc=INK, ec=GROUND, lw=1.2,
                                          zorder=5))
            end = px + 58 + 300 * max([summ[sum_key], *vals]) / vmax
            c.text(end + 12, y + 24, fmt(summ[sum_key]), 14, INK, "medium")
        c.line([px + 58, px + 58], [172, 300], FAINT, lw=1)
    c.text(36, 330, f"Before: {ab['old']}, one-by-one vote checks. After: votes tallied first, a quorum "
           "checked as one BLS aggregate.", 12.5, SOFT)
    footer(c, "docs/results/ab_vote_check.json")
    return c.save("vote-check.png")


def attack_short(a: dict) -> str:
    name = a["attack"].split(": ", 1)[1]
    layout = a.get("layout", "")
    return {"linear-sketch fold": "Linear fold sketch",
            "zero-input low-rank (pure mining)": f"Zero input · {layout.split(' (')[0]}",
            "sparse outer noise factor, B = 0": "Sparse outer noise factor",
            "reuse work across seeds": "Reuse work after the seed changes",
            "both inputs zero (pure mining), final layout": "Both inputs zero · final layout"}[name]


def chart_hardness(f: Fonts) -> Path:
    data = load("m0_attacks_n4096.json")
    attacks = data["attacks"]
    final = next(a for a in attacks if "Pulsar design" in a.get("layout", ""))
    c = Canvas(880, 610, f)
    header(c, f"Final layout: the cheapest attack found costs {final['mac_ratio_attack_over_honest']:.3f}× "
              "honest work",
           f"Multiply-adds an attack needs over the honest count, n = {data['n']:,}, t = {data['t']}, "
           f"r = {data['r']}. Every attack recomputed the same slices exactly. Earlier layouts broke "
           "and were fixed. Holding against these attacks is not a proof.", "MEASURED")
    top, row, x0, x1, vmax = 182, 40, 290, 680, 2.0
    scale = (x1 - x0) / vmax
    for i, a in enumerate(attacks):
        y = top + i * row
        mac = a.get("mac_ratio_attack_over_honest", a.get("best_known_mac_ratio"))
        verdict = a["verdict"].split(":")[0].split(" ")[0].lower()
        broke = verdict == "broken"
        c.text(36, y + 18, attack_short(a), 14, INK if a is final else SOFT, "medium" if a is final else "text")
        c.rect(x0, y + 5, max(mac * scale, 2), 20, BROKE if broke else HELD, radius=3)
        c.text(x0 + mac * scale + 9, y + 20, f"{mac:.4f}×", 12.5, INK, "medium")
        c.text(c.w - 36, y + 20, verdict, 12.5, BROKE if broke else ACCENT, "medium", ha="right")
    bottom = top + len(attacks) * row + 4
    hx = x0 + 1.0 * scale
    c.line([hx, hx], [top - 18, bottom], SOFT, lw=1.2, dashed=True)
    c.text(hx, top - 24, "honest work = 1×", 12, SOFT, ha="center")
    c.line([x0, x0], [top - 4, bottom], FAINT, lw=1)
    for t in (0, 0.5, 1.0, 1.5, 2.0):
        c.text(x0 + t * scale, bottom + 18, f"{t:g}×", 11.5, FAINT, ha="center")
    c.text(36, bottom + 50, "Below 1× an attack is cheaper than honest mining. Bar colour and the right-hand "
           "word are the verdict in the result file.", 12.5, SOFT)
    footer(c, "docs/results/m0_attacks_n4096.json")
    return c.save("hardness-attacks.png")


def chart_consensus(f: Fonts) -> Path:
    data = load("attack_consensus.json")
    rows = [r for r in data["rows"] if r["duration_ms"] == data["setup"]["duration_ms"]]
    broke = [r for r in rows if r["safety_violations"]]
    if any(r["attacker_gravity_share"] <= 1 / 3 or r["network_adversary"] == "none" for r in broke):
        raise SystemExit("attack_consensus.json: safety broke at or below 1/3 or without network control; "
                         "rewrite the chart text")
    s = data["setup"]
    c = Canvas(880, 500, f)
    header(c, "No simulated attack with a third of gravity or less broke consensus safety",
           f"{s['attacker_validators']} attackers against {s['honest_validators']} honest validators, "
           f"{s['latency']}, {s['duration_ms'] // 1000} s each. Bar: honest chain height vs the all-honest "
           "baseline. Safety broke only beyond a third, with network control.", "SIMULATED")
    panels = [("Equivocate", "equivocate", "none"), ("Stay silent", "silent", "none"),
              ("Equivocate + 2 s cross-half delay", "equivocate", "delays")]
    pw, top, ph = 256, 186, 170
    for p, (title, attack, net) in enumerate(panels):
        px = 36 + p * (pw + 20)
        sel = sorted((r for r in rows if r["attack"] == attack and r["network_adversary"].startswith(net)),
                     key=lambda r: r["attacker_gravity_share"])
        c.text(px, top - 14, title, 14.5, INK, "medium")
        base = top + ph
        c.line([px, px + pw], [base, base], EDGE, lw=1)
        bw = 40
        for i, r in enumerate(sel):
            bx = px + 12 + i * (pw - 24 - bw) / 3
            v = r["liveness_vs_baseline"]
            bad = r["safety_violations"] > 0
            c.rect(bx, base - max(v * (ph - 30), 1.5), bw, max(v * (ph - 30), 1.5), BROKE if bad else HELD, radius=3)
            c.text(bx + bw / 2, base - v * (ph - 30) - 8, pct(v), 12.5, INK, "medium", ha="center")
            c.text(bx + bw / 2, base + 18, pct(r["attacker_gravity_share"]), 12.5, SOFT, ha="center")
            c.text(bx + bw / 2, base + 38, "safe" if not bad else f"{r['safety_violations']} unsafe", 11.5,
                   ACCENT if not bad else BROKE, "medium", ha="center")
            if r["attack"] == "equivocate":
                c.text(bx + bw / 2, base + 56, f"{r['attackers_slashed']}/{s['attacker_validators']} slashed",
                       10.5, FAINT, ha="center")
        tx = px + 12 + 2.5 * (pw - 24 - bw) / 3 + bw / 2
        c.line([tx, tx], [top + 2, base + 4], SOFT, lw=1, dashed=True)
        c.text(tx, top - 4, "1/3", 11.5, SOFT, ha="center")
    c.text(36, top + ph + 84, "Attacker share of gravity under each bar. Honest validators slashed in every "
           f"run: {sum(r['honest_slashed'] for r in data['rows'])}.", 12.5, SOFT)
    footer(c, "docs/results/attack_consensus.json")
    return c.save("attacks-consensus.png")


def chart_jury(f: Fonts) -> Path:
    data = load("attack_jury.json")
    mc = data["lottery_monte_carlo"]
    fakes = sum(r["fake_block_certified"] for r in data["rows"])
    if fakes:
        raise SystemExit("attack_jury.json: a fake checkpoint was certified; rewrite the chart title")
    c = Canvas(880, 430, f)
    header(c, "A withholding juror coalition never certified a fake checkpoint, but at a small jury it "
              "stalls sealing",
           f"Share of checkpoints honest jurors can seal on their own, at {mc['lambda']:g} expected seats per "
           f"checkpoint and a quorum of {mc['quorum_seats']}. Bar: {mc['rows'][0]['draws']:,} random beacons "
           "per share (real VRF); white line: Poisson analysis.", "SIMULATED")
    top, ph, pw = 196, 150, 520
    base = top + ph
    c.line([36, 36 + pw], [base, base], EDGE, lw=1)
    for i, r in enumerate(mc["rows"]):
        bx, bw = 56 + i * 128, 64
        v, a = r["honest_reach_quorum_measured"], r["analytic"]
        c.rect(bx, base - v * ph, bw, v * ph, HELD, radius=3)
        c.line([bx - 6, bx + bw + 6], [base - a * ph] * 2, INK, lw=2)
        c.text(bx + bw / 2, base - max(v, a) * ph - 10, f"{v:.3f}", 13, INK, "medium", ha="center")
        c.text(bx + bw / 2, base + 20, f"{pct(r['attacker_gravity_share'])} attacker", 12.5, SOFT, ha="center")
    rx = 36 + pw + 40
    c.text(rx, top + 6, "Fake checkpoints certified", 14, INK, "medium")
    c.text(rx, top + 74, f"{fakes}", 58, INK, "display")
    c.paragraph(rx, top + 104, f"across {len(data['rows'])} full-node runs, "
                f"{sum(r['checkpoints_observed'] for r in data['rows']):,} checkpoints observed.",
                13.5, 240, SOFT)
    footer(c, "docs/results/attack_jury.json")
    return c.save("attacks-jury.png")


FIGURES: list[Callable[[Fonts], Path]] = [hero, cards, diagram, chart_verify, chart_finality, chart_vote_check,
                                          chart_hardness, chart_consensus, chart_jury]


def main() -> None:
    fonts = make_fonts()
    for draw in FIGURES:
        print(draw(fonts).relative_to(ROOT))


if __name__ == "__main__":
    main()
