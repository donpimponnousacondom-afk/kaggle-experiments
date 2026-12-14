"""Make self-contained SVGs plus high-resolution PNGs from the public tables."""

from html import escape

import cairosvg

from .analysis import ROOT, compare, gain, rows, summary, warm_patch

OUT = ROOT / "figures"
BG, PANEL, LINE = "#0e1726", "#162439", "#2a3a50"
WHITE, MUTED, GRAY = "#f4f8ff", "#b2c2d7", "#586b84"
MINT, ICE, AMBER, CORAL = "#51e3be", "#8db3ff", "#ffd080", "#fd9086"
W = 1160


class Chart:
    def __init__(self, height, index, topic, title, caption, desc):
        self.h = height
        self.s = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" aria-labelledby="heading detail">',
            f'<title id="heading">{escape(title)}</title><desc id="detail">{escape(desc)}</desc>',
        ]
        self.box(0, 0, W, height, BG, 20)
        for i, h in enumerate([8, 15, 23, 17]):
            self.box(46 + 8 * i, 55 - h, 5, h, MINT, 2)
        self.text(92, 53, f"QWEN4    /    {topic.upper()}", 17, MINT, bold=True, spacing=1.5)
        self.text(
            1110,
            53,
            f"2 × TESLA T4     /     {index:02}",
            17,
            MUTED,
            side="end",
            bold=True,
            spacing=1.3,
        )
        self.text(46, 111, title, 40, bold=True)
        self.text(48, 151, caption, 22, MUTED)
        self.line(48, 181, 1112, 181)

    def box(self, x, y, width, h, color, r=0):
        self.s.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{h:.2f}" rx="{r}" fill="{color}"/>'
        )

    def line(self, x, y, x2, y2, color=LINE, w=1.5):
        self.s.append(
            f'<path d="M{x:.2f} {y:.2f} L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{w}" stroke-linecap="round"/>'
        )

    def dot(self, x, y, r, color):
        self.s.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')

    def text(self, x, y, t, n=21, c=WHITE, *, bold=False, side="start", spacing=0):
        self.s.append(
            f'<text x="{x:.2f}" y="{y:.2f}" font-family="DejaVu Sans, sans-serif" font-size="{n}" font-weight="{700 if bold else 400}" letter-spacing="{spacing}" text-anchor="{side}" fill="{c}">{escape(str(t))}</text>'
        )

    def legend(self, x, y, label, color):
        self.dot(x + 7, y - 7, 7, color)
        self.text(x + 26, y, label, 19, MUTED)

    def foot(self, *lines):
        y = self.h - 28 - len(lines) * 30
        self.line(48, y - 9, 1112, y - 9)
        for i, t in enumerate(lines):
            self.text(48, y + 24 + i * 30, t, 19, MUTED)

    def save(self, name):
        svg = "\n".join([*self.s, "</svg>", ""])
        (OUT / f"{name}.svg").write_text(svg, encoding="utf-8")
        cairosvg.svg2png(bytestring=svg.encode(), write_to=str(OUT / f"{name}.png"), scale=1.6)
        print(name)


def q6_pairs():
    p = compare(rows("speed-steps"), ["ram-q6"])
    s = p.summary()
    c = Chart(
        828,
        1,
        "Matched prompts",
        "Same six outputs, faster decoding",
        f"Q6 · DFlash2 · {s['tokens_per_arm']:,} generated tokens per setting · 57,344 slots",
        "Six pairs with equal response hashes. Faster host memory access coincided with higher GPU clocks.",
    )
    c.legend(48, 221, "On demand", ICE)
    c.legend(246, 221, "In host RAM", MINT)
    c.text(1112, 221, "Decode tokens per second", 19, MUTED, side="end")

    def x(t):
        return 312 + (t - 35) * 13.2

    for v in (35, 45, 55, 65, 75, 85):
        c.line(x(v), 271, x(v), 610)
        c.text(x(v), 258, str(v), 17, MUTED, side="middle")
    c.text(1112, 258, "GAIN", 16, MUTED, side="end", bold=True, spacing=1.2)
    for i, (a, b) in enumerate(zip(p.before, p.after, strict=True)):
        y = 301 + 56 * i
        name = a["problem"].replace("module-", "Python · ")
        c.text(48, y + 7, name, 21, WHITE, bold=True)
        v, w = float(a["tps"]), float(b["tps"])
        c.line(x(v), y, x(w), y, GRAY, 5)
        c.dot(x(v), y, 9, ICE)
        c.dot(x(w), y, 9, MINT)
        c.text(x(v) - 17, y + 7, f"{v:.1f}", 21, ICE, side="end", bold=True)
        c.text(x(w) + 17, y + 7, f"{w:.1f}", 21, MINT, bold=True)
        c.text(1112, y + 7, f"{gain(v, w):+.1f}%", 21, WHITE, side="end")
    c.box(39, 626, 1082, 87, PANEL, 15)
    c.text(66, 679, "All six, pooled", 23, bold=True)
    c.text(361, 681, f"{s['base_tps']:.2f}", 34, ICE, bold=True)
    c.text(517, 681, "→", 34, MUTED)
    c.text(595, 681, f"{s['candidate_tps']:.2f} t/s", 34, MINT, bold=True)
    c.text(1093, 681, f"{s['gain_pct']:+.1f}%", 34, MINT, side="end", bold=True)
    c.foot(
        f"Mean GPU clocks rose from {s['base_mhz']:,.0f} to {s['candidate_mhz']:,.0f} MHz. Startup and prompt processing are excluded.",
        "The hashes include reasoning and visible text. The six fixed-length replies were ungraded.",
    )
    c.save("q6-pairs")


def speed():
    d = summary()["comparisons"]
    entries = [
        ("q6_ram", "Q6 · RAM load", "6 pairs · same text", MINT),
        ("q6_relaxed", "Q6 · relaxed sampling", "6 pairs · changed text", AMBER),
        ("q6_four_experts", "Q6 · 4 experts + relaxed", "4 pairs · reasoning only", CORAL),
        ("iq3_standard", "IQ3 · depth 2 on GPU 1", "30 pairs · 6 prompts × 5", MINT),
        ("iq3_small_table", "IQ3 · smaller lookup", "6 pairs · IQ4_NL table", AMBER),
        ("iq3_four_experts", "IQ3 · 4 experts + relaxed", "4 pairs · reasoning only", CORAL),
    ]
    c = Chart(
        928,
        2,
        "Speed experiments",
        "Each change has its own baseline",
        "Decode tokens per second · bar lengths share a zero baseline",
        "Six independent comparisons. Different prompts and settings prevent compounding gains.",
    )
    c.legend(48, 222, "Baseline", ICE)
    c.legend(238, 222, "Standard target", MINT)
    c.legend(504, 222, "Sampler or table changed", AMBER)
    c.legend(860, 222, "Routing changed", CORAL)
    for v in range(0, 121, 30):
        x = 425 + v * 4.05
        c.line(x, 269, x, 791)
        c.text(x, 258, v, 17, MUTED, side="middle")
    c.text(1112, 259, "GAIN", 16, MUTED, side="end", bold=True, spacing=1.2)
    for i, (key, name, detail, color) in enumerate(entries):
        y = 304 + 86 * i + (18 if i >= 3 else 0)
        s = d[key]
        c.text(48, y - 1, name, 22, bold=True)
        c.text(48, y + 26, detail, 18, MUTED)
        for yy, v, tint in [(y - 12, s["base_tps"], ICE), (y + 14, s["candidate_tps"], color)]:
            c.box(425, yy - 8, v * 4.05, 16, tint, 4)
            c.text(436 + v * 4.05, yy + 7, f"{v:.2f}", 19, tint, bold=True)
        c.text(1112, y + 8, f"{s['gain_pct']:+.1f}%", 22, color, side="end", bold=True)
    c.line(48, 529, 1112, 529)
    c.foot(
        "Only the Q6 RAM comparison reproduced the same text on every pair. GPU clocks varied.",
        "Both 4-expert variants also changed sampling. The IQ3 variant used a smaller lookup table.",
        "Fixed-length outputs measure speed. They do not measure solved problems.",
    )
    c.save("speed-comparisons")


def long_context():
    q6 = [
        row
        for row in rows("q6-context")
        if row["setup"] == "DFlash2" and row["passed"] == "True"
    ]
    iq3 = [
        row
        for row in rows("context-turns")
        if row["turn"] == "long"
        and row["source"] == "windows"
        and row["prompt_tokens"] in {"254026", "500016"}
        and row["passed"] == "True"
    ]
    subset = [
        (
            "Q6",
            int(r["input_tokens"]),
            int(r["context"]),
            r["cache"],
            float(r["first_s"]),
            float(r["decode_tps"]),
        )
        for r in q6
    ]
    subset += [
        (
            "IQ3",
            int(r["prompt_tokens"]),
            int(r["context"]),
            r["cache_k"],
            float(r["first_token_s"]),
            float(r["decode_tps"]),
        )
        for r in iq3
    ]
    assert len(subset) == 4
    attempts = rows("wide-attempts")
    ram = [r for r in attempts if r["policy"] == "RAM"]
    oom = sum(r["outcome"] == "CUDA out of memory" for r in ram)
    c = Chart(
        753,
        3,
        "Long context",
        "A larger prompt takes longer to read",
        "Selected retrieval passes · separate on-demand profiles · one sequence",
        "Input lengths are measured in tokens. The biggest IQ3 prompt took over twelve minutes to first token.",
    )
    for x, label, end in [
        (48, "PROFILE", False),
        (284, "INPUT", True),
        (447, "SLOTS", True),
        (512, "TIME TO FIRST TOKEN", False),
        (1111, "DECODE", True),
    ]:
        c.text(x, 224, label, 17, MUTED, bold=True, side="end" if end else "start", spacing=1)
    for i, (target, tokens, slots, kv, first, rate_) in enumerate(subset):
        y = 281 + 74 * i
        tint = MINT if target == "Q6" else ICE
        c.text(48, y, target, 22, tint, bold=True)
        c.text(48, y + 25, f"{kv.upper()} KV", 16, MUTED)
        c.text(284, y + 8, f"{tokens:,}", 24, side="end", bold=True)
        c.text(447, y + 8, f"{slots:,}", 21, MUTED, side="end")
        c.box(512, y - 10, 296, 22, LINE, 5)
        c.box(512, y - 10, 296 * first / 750, 22, tint, 5)
        c.text(921, y + 8, f"{first:.1f} s", 20, tint, side="end", bold=True)
        c.text(1111, y + 8, f"{rate_:.2f} t/s", 22, side="end", bold=True)
    c.box(38, 558, 1084, 76, PANEL, 15)
    c.text(64, 605, "Q6 in RAM · 114,688 slots · Q8_0 KV", 23, bold=True)
    c.text(
        1091, 605, f"{oom}/{len(ram)} failed with CUDA OOM", 23, CORAL, side="end", bold=True
    )
    c.foot(
        "Each row passed a key-retrieval test. A single pass cannot establish long-session stability.",
        "At 114,688 slots, a later on-demand Q6 sweep also lost 4 of 8 attempts. Causes varied.",
    )
    c.save("context")


def coding():
    results = rows("coding-runs")
    c = Chart(
        792,
        4,
        "Earlier quality study",
        "How many programs passed the tests?",
        "LiveCodeBench v6 · same 20 problems in each row · one attempt per problem",
        "Plain Q6 solved 15 of 20. This earlier sample did not include Q6 RAM or the anchor optimization.",
    )
    c.legend(49, 223, "Passed", MINT)
    c.legend(235, 223, "Failed tests", GRAY)
    c.legend(460, 223, "Hit output cap", AMBER)
    c.text(1110, 223, "SOLVED", 16, MUTED, side="end", bold=True, spacing=1.1)
    for i, r in enumerate(results):
        y = 284 + i * 62
        p = int(r["passed"])
        n = int(r["attempts"])
        capped = int(r["hit_output_cap"])
        name = r["label"].replace("DFlash2 ", "IQ3 · DFlash2 ")
        c.text(48, y + 6, name, 21, WHITE, bold=True)
        for j in range(n):
            col = MINT if j < p else AMBER if j >= n - capped else GRAY
            c.box(378 + j * 30, y - 16, 23, 30, col, 5)
        c.text(1112, y + 8, f"{p} / {n}", 24, WHITE, side="end", bold=True)
    c.foot(
        "Each square counts one problem. Blocks are grouped by outcome. Budgets varied by run.",
        "With twice the output allowance, tuned DFlash2 solved 2 of its 5 capped cases, reaching 14/20.",
        "The Q6 plain row had no speculative draft. The recommended RAM profile was tested separately.",
    )
    c.save("coding")


def anchor():
    p = warm_patch()
    c = Chart(
        702,
        5,
        "llama.cpp patch",
        "One less projection in the draft model",
        "Isolated latency and server throughput · two different measurements",
        "At depth three one draft block took 8.6 percent less time. Overall throughput rose by about 1.1 percent.",
    )
    for i, (title, unit, values, direction, cap) in enumerate(
        [
            (
                "Draft time per block",
                "ms",
                (p["base_draft_ms"], p["patched_draft_ms"]),
                "Lower is better",
                7,
            ),
            (
                "Warm server decode",
                "t/s",
                (p["warm_base_tps"], p["warm_patched_tps"]),
                "Higher is better",
                80,
            ),
        ]
    ):
        y = 226 + i * 180
        pct = p["draft_time_change_pct"] if i == 0 else p["warm_change_pct"]
        c.text(48, y, title, 24, WHITE, bold=True)
        c.text(48, y + 35, direction, 19, MUTED)
        c.text(48, y + 94, f"{pct:+.1f}%", 41, MINT, bold=True)
        for j, (label, v, tint) in enumerate(
            zip(("Base", "Patch"), values, (ICE, MINT), strict=True)
        ):
            yy = y + 9 + j * 53
            c.text(443, yy + 7, label, 20, MUTED, side="end")
            width = v / cap * 475
            c.box(466, yy - 13, 475, 26, LINE, 5)
            c.box(466, yy - 13, width, 26, tint, 5)
            digits = 3 if not i else 2
            c.text(1113, yy + 7, f"{v:.{digits}f} {unit}", 23, tint, bold=True, side="end")
        if not i:
            c.line(48, 354, 1112, 354)
    c.foot(
        "Each build contributed 160 isolated timings at depth 3. The server comparison uses 12 prompts.",
        "All 12 outputs matched. Only the last two warm passes were compared. More repeats are needed.",
        "This separate IQ3 experiment used the full draft vocabulary. The notebook leaves this patch off.",
    )
    c.save("anchor")


def fidelity():
    s = rows("bf16-agreement")
    q6 = {r["kind"]: r for r in s if r["profile"].startswith("control-q6-")}
    iq = {r["kind"]: r for r in s if r["profile"].startswith("control-iq3_")}
    c = Chart(
        825,
        6,
        "Reference check",
        "How often did the next token match BF16?",
        "Fixed continuations · 417 conversations · 205,459 assistant tokens",
        "Q6 agreed more often than IQ3 in all six categories. Agreement is different from task accuracy.",
    )
    c.legend(48, 221, "IQ3", ICE)
    c.legend(170, 221, "Q6", MINT)
    c.text(453, 222, "POSITIONS", 17, MUTED, side="end", bold=True, spacing=1.1)
    c.text(900, 222, "IQ3", 17, ICE, side="end", bold=True)
    c.text(1110, 222, "Q6", 17, MINT, side="end", bold=True)
    for i, (kind, label) in enumerate(
        [
            ("code", "Code"),
            ("reason", "Reasoning"),
            ("tools", "Tools"),
            ("long", "Long context"),
            ("chat", "Chat"),
            ("multilingual", "Multilingual"),
            ("all", "All positions"),
        ]
    ):
        y = 270 + i * 64 + (22 if i == 6 else 0)
        if i == 6:
            c.box(36, y - 37, 1088, 77, PANEL, 13)
        c.text(49, y + 7, label, 22, WHITE, bold=True)
        a, b = iq[kind], q6[kind]
        assert a["positions"] == b["positions"]
        c.text(453, y + 7, f"{int(a['positions']):,}", 21, MUTED, side="end")
        for j, (r, color, end) in enumerate([(a, ICE, 900), (b, MINT, 1110)]):
            v = float(r["top1_pct"])
            x = 510 + 18 * (v - 85)
            if j == 0:
                c.line(510, y, 780, y, LINE, 2)
                c.line(x, y, 510 + 18 * (float(b["top1_pct"]) - 85), y, GRAY, 5)
            c.dot(x, y, 8, color)
            c.text(end, y + 7, f"{v:.2f}%", 22, color, side="end", bold=True)
    for t in (85, 90, 95, 100):
        c.text(510 + (t - 85) * 18, 222, f"{t}%", 16, MUTED, side="middle")
    c.foot(
        "Both quantized targets saw the same recorded inputs. The dots show first-choice token agreement.",
        "This measures the target alone. It cannot tell us whether two complete programs pass the same tests.",
    )
    c.save("fidelity")


def startup():
    times = [r for r in rows("loads") if r["run"] == "ram-q6"]
    staged = float(times[0]["stage_s_once"])
    initial, direct, repeat = [float(r["load_s"]) for r in times]
    q6 = compare(rows("speed-steps"), ["ram-q6"])
    duration = [sum(float(x["seconds"]) for x in group) for group in (q6.before, q6.after)]
    c = Chart(
        746,
        7,
        "Startup vs generation",
        "Before the first answer",
        "Q6 · three server launches in the same session · 50.95 GB staged once",
        "On-demand launch times varied. Loading in RAM took about 216 seconds. Decode time was measured separately.",
    )

    def row(y, label, v, color):
        c.text(48, y + 8, label, 21, WHITE, bold=True)
        c.box(419, y - 13, 545, 26, LINE, 6)
        c.box(419, y - 13, v * 545 / 280, 26, color, 6)
        c.text(1112, y + 7, f"{v:.1f} s", 22, color, side="end", bold=True)

    c.text(48, 225, "SETUP   /   FROM MOUNTED WEIGHTS", 17, MUTED, spacing=1.2, bold=True)
    row(270, "Copy and hash both shards", staged, AMBER)
    row(332, "On demand · first launch", initial, ICE)
    row(394, "In host RAM", direct, MINT)
    row(456, "On demand · second launch", repeat, ICE)
    c.line(48, 496, 1112, 496)
    c.text(48, 536, "DECODE   /   8,960 TOKENS PER SETTING", 17, MUTED, spacing=1.2, bold=True)
    row(582, "On demand", duration[0], ICE)
    row(633, "In host RAM", duration[1], MINT)
    c.foot(
        "A cold build and Internet downloads take additional time. No two session starts are guaranteed to match."
    )
    c.save("startup")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    q6_pairs()
    speed()
    long_context()
    coding()
    anchor()
    fidelity()
    startup()
