"""Generate the GHOST pipeline map page (docs/site/pipeline/index.html)."""
import math
import sys
from html import escape

OUT = sys.argv[1]


# ------------------------------------------------------------------ svg helpers
def box(x, y, w, h, title, lines=(), cls="box"):
    out = [f'<g class="{cls}"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3"/>',
           f'<text class="t" x="{x + 12}" y="{y + 22}">{escape(title)}</text>']
    for i, ln in enumerate(lines):
        out.append(f'<text class="s" x="{x + 12}" y="{y + 40 + 15 * i}">{escape(ln)}</text>')
    out.append("</g>")
    return "".join(out)


def path(points, cls="flow", label=None, lx=None, ly=None, anchor="start"):
    d = "M" + " L".join(f"{x},{y}" for x, y in points)
    mk = "ah-loop" if "loop" in cls else "ah-flow"
    s = f'<path class="{cls}" d="{d}" marker-end="url(#{mk})"/>'
    if label:
        s += f'<text class="lbl" x="{lx}" y="{ly}" text-anchor="{anchor}">{escape(label)}</text>'
    return s


DEFS = ('<defs>'
        '<marker id="ah-flow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path class="mk-flow" d="M0,0 L10,5 L0,10 z"/></marker>'
        '<marker id="ah-loop" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path class="mk-loop" d="M0,0 L10,5 L0,10 z"/></marker></defs>')


def svg(w, h, label, body):
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}" '
            f'xmlns="http://www.w3.org/2000/svg">{DEFS}{body}</svg>')



# ------------------------------------------------------------------ figure 0: what "the policy" is
def fig_policy():
    b = []
    b.append('<rect class="zone in" x="16" y="40" width="380" height="330" rx="4"/>')
    b.append('<text class="zt" x="30" y="30">Judged policy: one folder + our code</text>')
    b.append('<rect class="zone out" x="470" y="40" width="340" height="330" rx="4"/>')
    b.append('<text class="zt" x="484" y="30">Stays at home: makes the folder</text>')
    b.append(box(36, 60, 340, 52, "Our code (rc.policy)", ["grounding, painting, batching, safety"]))
    b.append(box(36, 124, 340, 52, "Main model weights", ["SmolVLA or pi0.5: picks the joint moves"], "box model"))
    b.append(box(36, 188, 340, 52, "SAM 3 weights", ["finds target, destination, robot"], "box model"))
    b.append(box(36, 252, 340, 52, "Small heads (optional)", ["phase head, residual correction"], "box model"))
    b.append(box(36, 316, 340, 40, "config.json", []))
    for i, (t, ls) in enumerate([("Simulator + adapter", ["true poses, masks"]),
                                 ("Scripted expert", ["needs true poses: the judge never sends them"]),
                                 ("Data factory + painter", ["demos and painted views"]),
                                 ("Training + overnight loop", ["turns demos into weights"]),
                                 ("Forecaster", ["picks which folder goes to the real arm"])]):
        b.append(box(490, 56 + i * 62, 300, 52, t, ls, "box src"))
    b.append(path([(470, 205), (396, 205)], "flow", "weights", 404, 197))
    b.append(path([(16, 392), (130, 392)], "flow"))
    b.append('<text class="lbl" x="16" y="410">request: 4 images, words, goal image, joints</text>')
    b.append(path([(260, 392), (396, 392)], "flow"))
    b.append('<text class="lbl" x="268" y="410">reply: joint moves</text>')
    return svg(830, 420, "The judged policy is one folder of weights (main model, SAM 3, small heads, settings) plus our code; "
               "the simulator, scripted expert, data factory, training, overnight loop and forecaster stay at home and "
               "produce that folder", "".join(b))


# ------------------------------------------------------------------ figure 1: end to end
def fig_end_to_end():
    S, W = 40, 300            # spine column x, width
    R, RW = 440, 340          # right column
    H = 64
    b = []
    rows = {"in": 20, "adapt": 130, "expert": 240, "factory": 350, "data": 460, "train": 570, "pack": 680,
            "eval": 790, "fore": 900, "out": 1010}
    b.append(box(S, rows["in"], W, H, "Official simulator", ["tasks · 4 cameras · goal image · 20 Hz"], "box src"))
    b.append(box(R, rows["in"], RW, H, "Tele-op dataset", ["provided demos; mixed into training"], "box src"))
    b.append(box(S, rows["adapt"], W, H, "Engine adapter", ["true poses, masks, stage from MuJoCo"]))
    b.append(box(S, rows["expert"], W, H, "Scripted expert", ["inverse kinematics to true poses"]))
    b.append(box(R, rows["expert"], RW, H, "Coding agents", ["write experts for newly revealed tasks"], "box model"))
    b.append(box(S, rows["factory"], W, H, "Data factory", ["randomised scenes · noise · slips · parallel"]))
    b.append(box(R, rows["factory"], RW, H, "GHOST painter", ["SAM 3, or sim masks + SAM 3-like noise"], "box model"))
    b.append(box(S, rows["data"], W, H, "Datasets", ["demos + corrections, on the store"]))
    b.append(box(S, rows["train"], W, H, "Training (GB10 · Modal)", ["SmolVLA / π0.5 / ACT", "painted views, no raw wrist camera"], "box model tall"))
    b.append(box(S, rows["pack"], W, H, "Package", ["weights: model + SAM 3 + settings"]))
    b.append(box(R, rows["pack"], RW, H, "Correction round", ["best model drives; expert labels", "every state and recovers failures"], "box loopbox"))
    b.append(box(S, rows["eval"], W, H, "Practice eval", ["held-out seeds, painted like training"]))
    b.append(box(S, rows["fore"], W, H, "Reality-gap forecaster", ["perturbed sims → 80% lower bound"]))
    b.append(box(S, rows["out"], 140, H, "Sim submission", ["best sim score"], "box out"))
    b.append(box(S + 160, rows["out"], 140, H, "Real-arm model", ["best lower bound"], "box out"))
    cx = S + W / 2
    for a, c, lab in (("in", "adapt", "reset · step · render"), ("adapt", "expert", "true poses"),
                      ("expert", "factory", "joint moves"), ("data", "train", "frames + actions"),
                      ("train", "pack", "checkpoint"), ("pack", "eval", "weights"), ("eval", "fore", "candidates")):
        b.append(path([(cx, rows[a] + H), (cx, rows[c])], "flow", lab, cx + 8, (rows[a] + H + rows[c]) / 2 + 4))
    # factory -> painter -> datasets
    b.append(path([(S + W, rows["factory"] + 22), (R, rows["factory"] + 22)], "flow", "raw frames", S + W + 12, rows["factory"] + 16))
    b.append(path([(R + RW / 2, rows["factory"] + H), (R + RW / 2, rows["data"] + 22), (S + W, rows["data"] + 22)],
                  "flow", "painted views", R + RW / 2 + 8, rows["data"] + 8))
    # coding agents -> expert
    b.append(path([(R, rows["expert"] + 32), (S + W, rows["expert"] + 32)], "flow", "new tasks", S + W + 14, rows["expert"] + 26))
    # tele-op -> datasets (far right rail)
    b.append(path([(R + RW, rows["in"] + 32), (800, rows["in"] + 32), (800, rows["data"] + 50), (S + W, rows["data"] + 50)],
                  "flow", "co-train", 792, rows["data"] + 44, "end"))
    # forecaster -> outputs
    b.append(path([(S + 70, rows["fore"] + H), (S + 70, rows["out"])], "flow"))
    b.append(path([(S + 230, rows["fore"] + H), (S + 230, rows["out"])], "flow"))
    # loops: eval -> correction round (best model), round -> datasets
    b.append(path([(S + W, rows["eval"] + 32), (R + RW / 2, rows["eval"] + 32), (R + RW / 2, rows["pack"] + H)],
                  "loop", "keep the best model", S + W + 12, rows["eval"] + 26))
    b.append(path([(R + 60, rows["pack"]), (R + 60, rows["data"] + 40), (S + W, rows["data"] + 40)],
                  "loop", "corrections", R + 68, rows["train"] + 30))
    # eval -> factory: weak tasks get more demos (left rail)
    b.append(path([(S, rows["eval"] + 32), (27, rows["eval"] + 32), (27, rows["factory"] + 32), (S, rows["factory"] + 32)], "loop"))
    b.append(f'<text class="lbl" x="13" y="{rows["data"] + 150}" transform="rotate(-90 13 {rows["data"] + 150})" text-anchor="middle">weak tasks get more demos</text>')
    return svg(820, 1090, "End-to-end GHOST pipeline: official simulator through adapter, expert, data factory and painter to "
               "datasets, training, packaging, evaluation and forecasting, with feedback loops for corrections and demo allocation",
               "".join(b))


# ------------------------------------------------------------------ figure 2: one /act request
def fig_request():
    w, h = 172, 92
    xs = [16, 222, 428, 634]
    y1, y2 = 36, 214
    b = []
    row1 = [("1 Request", ["4 camera images", "instruction, goal image", "joint readings, step"]),
            ("2 Seen this step?", ["retries must get the", "identical answer"]),
            ("3 Ground", ["SAM 3 text prompts +", "goal-image diff, every", "camera; track between"]),
            ("4 Paint", ["dim background, outline", "target + destination,", "draw ghost; wrist unused"])]
    row2 = [("8 Reply", ["1–16 joint moves", "+ gripper, ≤ 0.05 rad"]),
            ("7 Safety", ["wait for the grip,", "clip, workspace bounds"]),
            ("6 Batch length", ["long in free space,", "short near contact;", "blend with last plan"]),
            ("5 Model", ["painted views + joints", "+ grounded words", "→ next actions"])]
    for x, (t, ls) in zip(xs, row1):
        b.append(box(x, y1, w, h, t, ls, "box model" if t.startswith(("3", "4")) else "box"))
    for x, (t, ls) in zip(xs, row2):
        b.append(box(x, y2, w, h, t, ls, "box model" if t.startswith("5") else ("box out" if t.startswith("8") else "box")))
    for i in range(3):
        b.append(path([(xs[i] + w, y1 + 46), (xs[i + 1], y1 + 46)], "flow"))
    b.append(path([(xs[3] + w / 2, y1 + h), (xs[3] + w / 2, y2)], "flow", "painted views", xs[3] + w / 2 + 8, y1 + h + 46))
    for i in (3, 2, 1):
        b.append(path([(xs[i], y2 + 46), (xs[i - 1] + w, y2 + 46)], "flow"))
    b.append(path([(xs[1] + 40, y1 + h), (xs[0] + w - 30, y2)], "loop", "retry: same answer", xs[0] + w - 4, y1 + h + 40))
    b.append(f'<text class="lbl" x="{xs[2]}" y="{y1 + h + 22}">full pass: step 0 + gripper events</text>')
    return svg(822, 330, "One request to the judged policy: request, memo check, grounding, painting, model, batch length, "
               "safety, reply", "".join(b))


# ------------------------------------------------------------------ figure 3: overnight loop
def fig_overnight():
    cx, cy, r = 290, 215, 158
    names = [("Data", ["fresh demos,", "weak tasks first"]), ("Correction round", ["tasks the model", "already solves ≥ 30%"]),
             ("Merge", ["one dataset;", "old merge deleted"]), ("Train", ["challenger from", "the champion"]),
             ("Evaluate", ["fixed held-out", "seeds"]), ("Promote?", ["only if its lower", "bound is higher"])]
    angles = [270, 330, 30, 90, 150, 210]
    w, h = 150, 66
    pts = [(cx + r * math.cos(math.radians(a)), cy + r * math.sin(math.radians(a))) for a in angles]
    b = []
    for (x, y), (t, ls) in zip(pts, names):
        b.append(box(round(x - w / 2), round(y - h / 2), w, h, t, ls, "box loopbox" if t.startswith("Correction") else "box"))
    for i in range(6):
        (x1, y1), (x2, y2) = pts[i], pts[(i + 1) % 6]
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        ux, uy = dx / L, dy / L
        s1, s2 = 52, 56
        b.append(path([(round(x1 + ux * s1), round(y1 + uy * s1)), (round(x2 - ux * s2), round(y2 - uy * s2))], "loop"))
    b.append(box(cx - 70, cy - 30, 140, 60, "Champion", ["always ready to submit"], "box out"))
    gx = 560
    b.append(box(gx, 40, 250, 66, "Supervisor", ["restarts a crashed step after", "60 s; resumes from state.json"]))
    b.append(box(gx, 132, 250, 66, "Stop rules", ["deadline · STOP file · disk floor;", "never starts a cycle it can't finish"]))
    b.append(box(gx, 224, 250, 66, "Live report", ["portal doc overnight-<name>,", "readable from a phone"], "box out"))
    b.append(box(gx, 316, 250, 66, "Housekeeping", ["keeps the last 3 models", "+ the champion"]))
    b.append(f'<text class="lbl" x="{gx}" y="28">around the loop</text>')
    return svg(830, 410, "Overnight self-improvement loop: data, correction round, merge, train, evaluate, promote, around a "
               "champion model, with a supervisor, stop rules, live report and housekeeping", "".join(b))


# ------------------------------------------------------------------ figure 4: team + infrastructure
def fig_team():
    b = []
    b.append(box(20, 30, 200, 80, "People + agents", ["Claude Code, Codex, Cursor", "read AGENTS.md first"]))
    b.append(box(315, 30, 200, 80, "Team portal", ["runs, evals, forecasts,", "docs, job queue"], "box out"))
    b.append(box(610, 30, 200, 80, "Workers", ["GB10 on site, Modal GPUs,", "laptops"], "box model"))
    b.append(box(20, 190, 200, 80, "GitHub", ["code, pinned message board"]))
    b.append(box(610, 190, 200, 80, "Data store", ["datasets, checkpoints, logs"]))
    b.append(path([(220, 58), (315, 58)], "flow", "CLI", 252, 50))
    b.append(path([(315, 86), (220, 86)], "flow", "reports", 240, 102))
    b.append(path([(610, 58), (515, 58)], "flow", "results", 532, 50))
    b.append(path([(515, 86), (610, 86)], "flow", "jobs", 548, 102))
    b.append(path([(710, 110), (710, 190)], "flow", "write", 718, 154))
    b.append(path([(120, 110), (120, 190)], "flow", "push, posts", 128, 154))
    return svg(830, 290, "Team information flow: people and agents use the portal through a command line; workers claim jobs "
               "and write to the data store; code and the message board live on GitHub", "".join(b))


# ------------------------------------------------------------------ strategy table
CHIP = {"measured": "Measured", "built": "Built", "testing": "Testing tonight", "new": "New candidate",
        "dropped": "Parked", "plan": "Planned"}
STRATS = [
    ("What the policy sees", [
        ("GHOST painting", "Real and simulated views look alike once painted", "measured", "7/20 painted vs 0/20 raw, same 199 demos"),
        ("SAM 3 grounding in every camera", "Finds the target even when the arm hides it overhead", "measured", "3/10 live vs 4/10 with exact masks"),
        ("Ghost drawn from the instruction", "Works when no goal image arrives", "built", "half the training views use it"),
        ("Drop the raw wrist camera", "The one unpainted view, so the biggest render-vs-real gap", "built", "default on a prior; in sim no difference beyond run-to-run spread (none 37, 9, 6, 0 of 60; raw 16, 6)"),
        ("Paint the wrist view too", "Keeps the grasp close-up without the raw render", "dropped", "no gain: 3 and 11 of 60 vs 6 and 0 without a wrist on the same data"),
    ]),
    ("Training data and training", [
        ("Volume first", "More demos fixed the approach", "measured", "1/20 → 7/20 going from 60 to 199 demos"),
        ("Several training seeds per recipe", "Six runs of one recipe: one at 37/60, five at 0–11/60", "plan", "≥ 3 seeds, pick on one set of layouts, confirm on another"),
        ("Score every checkpoint, pick by success", "Loss keeps falling while success swings 2–3× between checkpoints", "measured", "one run: 37, 15, 12, 30, 20 of 60 at 3k, 4k, 5k, 6k, 9k steps; the other 9, 8, 13, 25, 11"),
        ("Domain randomisation", "Lighting, textures, cameras, friction, latency, gripper speed", "built", "camera preset: suggestive, within noise"),
        ("Image augmentation", "Colour jitter and ±5° / ±5% shifts", "dropped", "no gain: 5/20 clean, flat under camera and lighting changes"),
        ("Camera dropout (10%)", "A missing or frozen real camera looks familiar", "dropped", "too weak: 1/20 with a camera removed (0/20 without)"),
        ("Train on the real cell's exact cameras", "A missing camera drops any model to 0/20", "plan", "ask which cameras the real final has"),
        ("Joint-reading noise", "Real velocity readings are noisy", "built", "noise verified; not measured on its own"),
        ("Disturbed demos and slips", "Teaches recovery and regrasping", "built", ""),
        ("Correction rounds", "States the model itself drives into, labelled by the expert", "built", "only after the model reaches the object"),
        ("Co-train with the tele-op set", "RL-Co: +20% real success on π0.5", "new", "mix it into every training run"),
    ]),
    ("At inference", [
        ("Wait for the grip", "The real 2F-140 closes slowly", "built", ""),
        ("Search when the target is lost", "Re-ground after 4, 8, 16, 32 steps", "built", ""),
        ("Blend consecutive plans", "Smooth motion on hardware", "built", ""),
        ("Re-plan every 4 or 2 steps", "More closed-loop", "measured", "5/20 and 4/20 vs 7/20: not adopted"),
        ("Object-centric residual correction", "Paper: 42% → 76% real with an RL-trained residual", "dropped", "our supervised shortcut: 0/20; needs RL"),
    ]),
    ("Choosing the real-arm model", [
        ("Reality-gap forecaster", "Pick by worst plausible score, not best sim score", "measured", "run end to end"),
        ("Separate real-arm checkpoint", "The organisers allow it", "plan", ""),
    ]),
    ("Parked: could come back on Saturday", [
        ("Colour-segmenter fallback", "0/20 in MockCell, 1/20 even trained on it", "dropped", "back if SAM 3 cannot run and the official objects are flat-coloured"),
        ("Reverse-video SAM fine-tuning", "Sim gives exact masks already", "dropped", "back if the tele-op set is real footage, or SAM 3 misses official objects"),
        ("Instruction parsing by a language model", "No internet in the container", "dropped", "back as a small local model if hidden tasks use words SAM 3 cannot ground"),
        ("Scripted find-and-move (Plan B)", "Masks + calibration + inverse kinematics, no learning", "measured", "46/50 on 5 cup tasks (sim masks); 10/15 with SAM 3 (place 1/5); needs the rules to allow it and real-cell calibration"),
        ("FLUX 3 Action backbone", "7B, gated licence", "dropped", "back if size limit, licence and GB10 speed allow"),
    ]),
]


def table():
    out = ['<table class="strat"><thead><tr><th scope="col">Strategy</th><th scope="col">Why</th>'
           '<th scope="col">Status</th><th scope="col">Evidence</th></tr></thead><tbody>']
    for group, rows in STRATS:
        out.append(f'<tr class="grp"><th colspan="4" scope="rowgroup">{escape(group)}</th></tr>')
        for name, why, st, ev in rows:
            out.append(f'<tr><td>{escape(name)}</td><td>{escape(why)}</td>'
                       f'<td><span class="chip {st}">{CHIP[st]}</span></td><td class="ev">{escape(ev)}</td></tr>')
    out.append("</tbody></table>")
    return "".join(out)


PAPERS = [
    ("Object-Centric Residual RL for Zero-Shot Sim-to-Real VLA Enhancement", "https://arxiv.org/abs/2606.18953",
     "A small residual policy, trained only in simulation on object poses instead of pixels, corrects a frozen VLA. "
     "Real-robot success rose from 42% to 76% with no real data. For us: object poses from SAM 3 masks plus camera "
     "calibration feed a residual on top of SmolVLA or π0.5. It is the DICE-RL idea made safe for the real arm."),
    ("RL-Co: reinforcement-learning sim–real co-training for VLAs", "https://arxiv.org/abs/2602.12628",
     "Warm-start on mixed sim and real data, then RL in simulation with a real-data anchor: +20% real success on π0.5. "
     "For us: mix the provided tele-op set into every training run as the anchor."),
    ("InfiNoVA: novel-view augmentation for viewpoint-invariant policies", "https://arxiv.org/abs/2609.27734",
     "Training on synthesised camera views lifted success under random cameras from 7.5% to 40.5%. Camera pose is our "
     "measured weak spot; our affine augmentation and camera randomisation are the cheap version."),
    ("ARRO: masking task-irrelevant regions with open-vocabulary segmentation", "https://arxiv.org/abs/2505.08627",
     "Improved robustness of Octo, OpenVLA and π0 to scene changes. Independent support for GHOST's painting."),
    ("FLUX 3 Action (LeRobot)", "https://huggingface.co/black-forest-labs/flux-3-action-base",
     "A base model the organisers rehearsed with today; already in our LeRobot install. Compare it with SmolVLA "
     "and π0.5 on Saturday."),
]


def papers():
    return "".join(f'<li><a href="{u}" rel="noopener">{escape(t)}</a><p>{escape(d)}</p></li>' for t, u, d in PAPERS)


CSS = """
:root{
  /* layout: one reading column; figures scroll sideways inside their own frame on phones */
  --bg:#f3f5f8; --panel:#ffffff; --ink:#152130; --muted:#566478; --line:#c3ccd8;
  --flow:#0a7f99; --loop:#a5317f; --model:#9a6200; --out:#1f6f4a;
  --chip-m:#dff1e7; --chip-b:#e2ebf8; --chip-t:#fbefd9; --chip-n:#efe4f6; --chip-d:#e8ebef; --chip-p:#e6eef2;
  --chip-mi:#185c3b; --chip-bi:#24467a; --chip-ti:#7a4b00; --chip-ni:#5d2a7a; --chip-di:#4d5868; --chip-pi:#2d5566;
  --sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif; --mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#0d131a; --panel:#141c26; --ink:#e4ebf3; --muted:#97a5b6; --line:#2c3949;
  --flow:#45c3dc; --loop:#e46cc4; --model:#e2a640; --out:#5fcf98;
  --chip-m:#163a29; --chip-b:#1a2b45; --chip-t:#3e2f12; --chip-n:#33213f; --chip-d:#232b35; --chip-p:#1c3039;
  --chip-mi:#8fe0b5; --chip-bi:#a9c4f0; --chip-ti:#f2cd8a; --chip-ni:#dcb3f2; --chip-di:#b3bfcd; --chip-pi:#9ccbdc;
  color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#0d131a; --panel:#141c26; --ink:#e4ebf3; --muted:#97a5b6; --line:#2c3949;
  --flow:#45c3dc; --loop:#e46cc4; --model:#e2a640; --out:#5fcf98;
  --chip-m:#163a29; --chip-b:#1a2b45; --chip-t:#3e2f12; --chip-n:#33213f; --chip-d:#232b35; --chip-p:#1c3039;
  --chip-mi:#8fe0b5; --chip-bi:#a9c4f0; --chip-ti:#f2cd8a; --chip-ni:#dcb3f2; --chip-di:#b3bfcd; --chip-pi:#9ccbdc;
  color-scheme:dark}
body{background:var(--bg);color:var(--ink);font:15px/1.55 var(--sans)}
.wrap{max-width:900px;margin:0 auto;padding-block:40px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
header .kick{font:500 12px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
h1{font:600 34px/1.15 var(--sans);margin:.3em 0 .4em;text-wrap:balance}
h2{font:600 21px/1.25 var(--sans);margin:2.4em 0 .5em;text-wrap:balance}
p{max-width:68ch;margin:.5em 0}
.lede{color:var(--muted);font-size:16px}
figure{margin:18px 0 0;background:var(--panel);border:1px solid var(--line);border-radius:4px}
.frame{overflow-x:auto;padding:14px 10px 4px}
figure svg{display:block;width:100%;min-width:640px;height:auto}
figcaption{border-top:1px solid var(--line);padding:10px 14px;color:var(--muted);font-size:13.5px;max-width:none}
.key{display:flex;flex-wrap:wrap;gap:8px 20px;font:12px var(--mono);color:var(--muted);margin-top:12px}
.key span{display:inline-flex;align-items:center;gap:7px}
.key i{display:inline-block;width:26px;height:0;border-top:2px solid var(--flow)}
.key i.l{border-top:2px dashed var(--loop)} .key i.m{width:14px;height:10px;border:1.5px solid var(--model);border-radius:2px}
.key i.o{width:14px;height:10px;border:1.8px solid var(--out);border-radius:2px}
.box rect{fill:var(--panel);stroke:var(--line);stroke-width:1.3}
.box.model rect{stroke:var(--model);stroke-width:1.6}
.box.out rect{stroke:var(--out);stroke-width:1.8}
.box.loopbox rect{stroke:var(--loop);stroke-width:1.6;stroke-dasharray:5 3}
.box.src rect{fill:var(--bg)}
.box .t{fill:var(--ink);font:600 13px var(--sans)}
.zone{fill:none;stroke-width:1.4}.zone.in{stroke:var(--out)}.zone.out{stroke:var(--line);stroke-dasharray:4 3}
.zt{fill:var(--ink);font:600 13px var(--sans)}
.box .s{fill:var(--muted);font:11.5px var(--sans)}
.flow{stroke:var(--flow);stroke-width:1.6;fill:none}
.loop{stroke:var(--loop);stroke-width:1.6;fill:none;stroke-dasharray:6 4}
.mk-flow{fill:var(--flow)} .mk-loop{fill:var(--loop)}
.lbl{fill:var(--muted);font:11px var(--mono)}
.tablewrap{overflow-x:auto;margin-top:14px;border:1px solid var(--line);border-radius:4px;background:var(--panel)}
table.strat{border-collapse:collapse;width:100%;min-width:640px;font-size:13.5px}
.strat th,.strat td{text-align:left;vertical-align:top;padding:8px 12px;border-bottom:1px solid var(--line)}
.strat thead th{font:500 11.5px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
.strat tr.grp th{font:600 13px var(--sans);background:var(--bg);color:var(--ink)}
.strat td.ev{color:var(--muted);font-variant-numeric:tabular-nums}
.chip{display:inline-block;font:500 11.5px var(--mono);padding:2px 8px;border-radius:3px;white-space:nowrap}
.chip.measured{background:var(--chip-m);color:var(--chip-mi)} .chip.built{background:var(--chip-b);color:var(--chip-bi)}
.chip.testing{background:var(--chip-t);color:var(--chip-ti)} .chip.new{background:var(--chip-n);color:var(--chip-ni)}
.chip.dropped{background:var(--chip-d);color:var(--chip-di)} .chip.plan{background:var(--chip-p);color:var(--chip-pi)}
ol.papers{padding-left:1.2em;display:grid;gap:14px;margin-top:14px}
ol.papers a{color:var(--flow);font-weight:600;text-decoration-thickness:1px}
ol.papers a:focus-visible{outline:2px solid var(--flow);outline-offset:2px}
ol.papers p{color:var(--muted);margin:.2em 0 0;font-size:14px}
footer{margin-top:48px;color:var(--muted);font:12px var(--mono)}
@media (max-width:520px){h1{font-size:27px}}
"""


def page():
    return f"""<title>GHOST Pipeline Map</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap">
<style>{CSS}</style>
<div class="wrap">
<header>
<div class="kick">Reality Check · London · 28–29 Nov 2026</div>
<h1>GHOST pipeline map</h1>
<p class="lede">How data, models and decisions move through our entry, from the official simulator to the model that runs on the real UR12e arm. Solid lines carry data forward; dashed lines are the loops that feed results back in.</p>
<div class="key"><span><i></i>data / model flow</span><span><i class="l"></i>feedback loop</span><span><i class="m"></i>a model does this step</span><span><i class="o"></i>a result we keep</span></div>
</header>

<h2>0. What "the policy" is</h2>
<p>"Policy" means two things. In the judge's sense it is the whole program they run: our code plus one folder of weights, answering requests offline. That program is itself a small pipeline, and every model it needs (the main model, SAM 3, small heads) ships inside the folder. In machine-learning talk, "the policy" often means just the main model that picks joint moves. Everything else in this map stays at home and exists to produce that folder.</p>
<figure><div class="frame">{fig_policy()}</div>
<figcaption>What decides what goes into the folder: no internet at run time, a 60-second budget per episode (SAM 3 is the slowest part), the size limit on the weights repo (still to ask), the licences of gated models (SAM 3, the PaliGemma tokenizer, FLUX 3), and the rules on scripted parts. The scripted expert can never go in: it reads true object positions from the simulator, which the judge does not send.</figcaption></figure>

<h2>1. End to end</h2>
<p>The scripted expert, reading true object poses from the simulator, makes unlimited clean demos. The painter turns every frame into the GHOST view. Training turns demos into a policy, and two loops feed results back: the best model's own mistakes come back as expert-labelled corrections, and tasks it does badly get more fresh demos.</p>
<figure><div class="frame">{fig_end_to_end()}</div>
<figcaption>Two different checkpoints leave the pipeline: the one with the best simulator score goes to the leaderboard, and the one with the best worst-case forecast goes to the real arm.</figcaption></figure>

<h2>2. Inside one request to the policy</h2>
<p>The judge sends a request 20 times a second, or less often when we reply with a batch of moves. Everything below runs offline inside the organisers' container.</p>
<figure><div class="frame">{fig_request()}</div>
<figcaption>SAM 3 runs fully only at step 0, on gripper events and every 40 steps, or sooner when the target is lost; between those it tracks masks in about 15 ms. The model never sees the raw scene from the three outside cameras, only the painted version.</figcaption></figure>

<h2>3. The overnight loop</h2>
<p>Started on the GB10 before the venue closes, it keeps improving the model for 8–10 hours without anyone awake.</p>
<figure><div class="frame">{fig_overnight()}</div>
<figcaption>A new model replaces the champion only when its 80% lower bound on held-out seeds is higher, so a bad cycle can't make things worse. Correction rounds wait until a task is solved at least 30% of the time; in rehearsal, rounds on a model that never reached the object achieved nothing.</figcaption></figure>

<h2>4. Who talks to what</h2>
<figure><div class="frame">{fig_team()}</div>
<figcaption>Every portal function works from the command line, so any teammate's coding agent can post results, queue a training job or read the live overnight report. The GPU machine pulls work; nothing connects into it.</figcaption></figure>

<h2>5. Strategies and where each one acts</h2>
<p>The rule for anything aimed at the real arm: it either widens what the model sees in training, so simulated scenes stay inside it, or it only switches on when something goes wrong. Rehearsal numbers are cup lift with a small ACT model on a laptop, out of unseen layouts.</p>
<div class="tablewrap">{table()}</div>

<h2>6. New from recent papers</h2>
<ol class="papers">{papers()}</ol>

<footer>Updated Fri 27 Nov, 02:00, after the night's experiments. Rehearsal numbers come from our stand-in simulator; they test the pipeline, not the final model.</footer>
</div>
"""


open(OUT, "w").write(page())
print("wrote", OUT)
