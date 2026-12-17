import os
import sys
from html import escape
from urllib.parse import quote

import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from backend.inference import EmotionModel, egyptian_test_score, read_audio

BUNDLE = os.environ.get("EMOTION_BUNDLE", "models/emotion_bundle")
model = EmotionModel(BUNDLE, use_text=os.environ.get("USE_TEXT") == "1")

if model.config["has_category"]:
    names = {"neutral": "Neutral", "low": "Low energy", "angry": "Angry", "happy": "Happy", "surprised": "Surprised"}
else:
    names = {"low": "Low", "neutral": "Neutral", "high": "High"}

# The backend flags angry windows (high arousal for an arousal-only model); these are highlighted.
FLAG_TITLE = "Angry moments" if model.config["has_category"] else "High-arousal moments"
FLAG_NONE = "No angry moment found in this recording." if model.config["has_category"] else "No high-arousal moment found in this recording."

MAX_SEC = 300
UNREADABLE = "This file could not be read. Use wav, mp3 or m4a up to 5 minutes."
TOO_LONG = "This recording is longer than 5 minutes. Trim it and try again."

HEAD = (
    '<link rel="preconnect" href="https://fonts.googleapis.com">'
    '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
    '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;700&family=Noto+Naskh+Arabic:wght@400;500&display=swap">'
    f"<style>{open(os.path.join(HERE, 'style.css'), encoding='utf-8').read()}</style>"
)

HEADER = (
    '<header class="top"><h1>Egyptian emotion timeline</h1><span class="tag">Prototype</span>'
    "<p>Drop a call recording or record one. We show how the emotion moves over time.</p></header>"
)

EMPTY = '<section class="box tape empty"><p>Add a recording to see the timeline.</p></section>'

READY = '<section class="box tape empty"><p>Press Analyse recording to see the timeline.</p></section>'

ICONS = (
    '<svg class="i-play" viewBox="0 0 16 16" aria-hidden="true"><path d="M5 3.2v9.6L13 8z"/></svg>'
    '<svg class="i-pause" viewBox="0 0 16 16" aria-hidden="true"><path d="M4 3h3v10H4zM9 3h3v10H9z"/></svg>'
)



best = egyptian_test_score(BUNDLE)
if best is None:
    FOOTER = '<p class="foot">Research prototype. Test scores are in the README.</p>'
else:
    FOOTER = (f'<p class="foot">Research prototype. {escape(best['system'])} reaches {best['five_uar']:.2f} five-class UAR '
              'on the locked Egyptian test set (chance 0.20). The test labels come from emotion2vec+, not from people, '
              'and the set holds a single angry clip, so angry moments are often missed.</p>')

JS = """
() => {
  const audio = () => document.querySelector("audio.call");
  const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
  const seek = (t) => {
    const a = audio();
    if (!a || !a.getAttribute("src")) return;
    a.currentTime = Math.max(0, t);
    a.play();
  };
  document.addEventListener("click", (e) => {
    const a = audio();
    const jump = e.target.closest("[data-seek]");
    const track = e.target.closest(".player .track");
    if (jump) seek(Number(jump.dataset.seek));
    else if (track) {
      const r = track.getBoundingClientRect();
      seek(((e.clientX - r.left) / r.width) * Number(track.dataset.duration));
    } else if (e.target.closest(".player .play") && a) a.paused ? a.play() : a.pause();
  });
  document.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 5, ArrowLeft: -5 }[e.key];
    const a = audio();
    if (!step || !a || !e.target.closest || !e.target.closest(".player .track")) return;
    a.currentTime = Math.max(0, a.currentTime + step);
    e.preventDefault();
  });
  setInterval(() => {
    const a = audio();
    const player = document.querySelector(".player");
    if (!a || !player) return;
    const t = a.currentTime;
    const track = player.querySelector(".track");
    const total = Number(track.dataset.duration) || 0;
    player.querySelector(".fill").style.width = `${total ? Math.min(100, (t / total) * 100) : 0}%`;
    player.querySelector(".time").textContent = `${clock(t)} / ${clock(total)}`;
    track.setAttribute("aria-valuenow", Math.round(t));
    track.setAttribute("aria-valuetext", clock(t));
    const play = player.querySelector(".play");
    play.classList.toggle("playing", !a.paused);
    play.setAttribute("aria-label", a.paused ? "Play" : "Pause");
    const strip = document.querySelector(".strip");
    if (strip) {
      const d = Number(strip.dataset.duration);
      const x = `${Math.min(100, (t / d) * 100)}%`;
      strip.classList.toggle("dense", strip.clientWidth / d < 22);
      for (const el of strip.querySelectorAll(".playhead, .playhead *")) {
        el.setAttribute(el.tagName === "circle" ? "cx" : "x1", x);
        if (el.tagName !== "circle") el.setAttribute("x2", x);
      }
      strip.querySelector(".playhead").classList.toggle("on", t > 0);
    }
    for (const b of document.querySelectorAll(".moments button")) {
      b.classList.toggle("current", t > 0 && t >= Number(b.dataset.seek) && t < Number(b.dataset.end));
    }
  }, 100);
}
"""

PLOT = 128
TOP = 14
BASE = TOP + PLOT


def clock(s):
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def pct(t, duration):
    return f"{t / duration * 100:.3f}%"


def bar(r, duration):
    x = min(r["start"], duration)
    w = max(0.0, min(0.92, duration - x))
    h = max(r["confidence"] * PLOT, 34 if r["flag"] else 6)
    name = names[r["emotion"]]
    tip = f"{name}, {clock(r['start'])} to {clock(min(r['end'], duration))}, {r['confidence']:.0%}"
    letter = f'<text x="{pct(x + w / 2, duration)}" y="{BASE - h + 25:.1f}">{name[0]}</text>' if r["flag"] else ""
    return (
        f'<g class="bar {r["emotion"]}{" flag" if r["flag"] else ""}" data-seek="{r["start"]:.2f}" style="--c: var(--e-{r["emotion"]})">'
        f'<title>{escape(tip)}</title><rect x="{pct(x, duration)}" y="{BASE - h:.1f}" width="{pct(w, duration)}" '
        f'height="{h:.1f}" rx="3"/>{letter}</g>'
    )


def axis(duration):
    step = next((s for s in (1, 2, 5, 10, 15, 30, 60, 120) if duration / s <= 7), 300)
    minor = step / 2 if step % 2 == 0 else step
    marks, t = [], 0.0
    while t <= duration:
        marks.append(f'<line class="mark" x1="{pct(t, duration)}" x2="{pct(t, duration)}" y1="{BASE + 4}" y2="{BASE + 9}"/>')
        if t % step == 0 and t / duration <= 0.9:
            marks.append(f'<text class="tick" x="{pct(t, duration)}" dx="2" y="{BASE + 24}">{clock(t)}</text>')
        t += minor
    return "".join(marks)


def tape(rows, duration):
    legend = "".join(f'<li><i style="--c: var(--e-{e})"></i>{names[e]}</li>' for e in model.labels)
    return (
        '<section class="box tape"><div class="head"><h2>Emotion over time</h2><p class="hint">Click a bar to jump there</p></div>'
        f'<svg class="strip" width="100%" height="{BASE + 32}" data-duration="{duration:.3f}" role="group" aria-label="Emotion over time">'
        f'{"".join(bar(r, duration) for r in rows)}{axis(duration)}'
        f'<g class="playhead"><line x1="0%" x2="0%" y1="{TOP - 8}" y2="{BASE + 10}"/><circle cx="0%" cy="{TOP - 8}" r="5"/></g></svg>'
        f'<ul class="legend" aria-label="Colours">{legend}</ul></section>'
    )


def whole(clip):
    label = clip["label"]
    probs = sorted(clip["probabilities"].items(), key=lambda kv: -kv[1])
    items = "".join(
        f'<li><span>{names[e]}</span><span class="track"><span style="width: {p * 100:.1f}%; --c: var(--e-{e})"></span></span>'
        f'<span class="pct">{p:.0%}</span></li>'
        for e, p in probs
    )
    return (
        f'<section class="box whole"><h2>Whole clip</h2><p class="verdict" style="--c: var(--e-{label})"><strong>{names[label]}</strong> '
        f'<span>{clip["confidence"]:.0%} confidence</span></p><ul class="probs">{items}</ul>'
        f'<p class="note">Averaged over the whole recording ({clip["seconds_scored"]:.0f} s) in {model.config["max_sec"]} s windows.</p></section>'
    )


def strongest(rows, duration):
    found = []
    for r in rows:
        if not r["flag"]:
            continue
        end = min(r["end"], duration)
        if found and found[-1]["emotion"] == r["emotion"] and r["start"] <= found[-1]["end"]:
            found[-1]["end"] = end
            found[-1]["peak"] = max(found[-1]["peak"], r["confidence"])
        else:
            found.append({"start": r["start"], "end": end, "emotion": r["emotion"], "peak": r["confidence"]})
    if not found:
        return f'<section class="box"><h2>{FLAG_TITLE}</h2><p class="note">{FLAG_NONE}</p></section>'
    items = "".join(
        f'<li><button type="button" data-seek="{m["start"]:.2f}" data-end="{m["end"]:.2f}" aria-label="Play from {clock(m["start"])}">'
        f'<i class="dot" style="--c: var(--e-{m["emotion"]})"></i><span class="when">{clock(m["start"])} to {clock(m["end"])}</span>'
        f'<span>{names[m["emotion"]]}</span><span class="pct">{m["peak"]:.0%}</span></button></li>'
        for m in sorted(found, key=lambda m: -m["peak"])[:6]
    )
    return f'<section class="box"><h2>{FLAG_TITLE}</h2><ol class="moments">{items}</ol></section>'


def transcript(clip):
    if not model.use_text:
        body = '<p class="note">Transcript is off. Start the demo with USE_TEXT=1 to see it.</p>'
    elif clip["transcript"].strip():
        body = f'<p class="arabic" dir="rtl" lang="ar">{escape(clip["transcript"].strip())}</p>'
    else:
        body = '<p class="note">No speech was recognised in this recording.</p>'
    return f'<section class="box"><h2>Transcript</h2>{body}</section>'


def player(path=None, duration=0.0):
    src = f' src="gradio_api/file={quote(path)}"' if path else ""
    off = "" if path else " disabled"
    return (
        f'<div class="player"><button type="button" class="play" aria-label="Play"{off}>{ICONS}</button>'
        f'<div class="track" role="slider" tabindex="0" aria-label="Playback position" aria-valuemin="0" '
        f'aria-valuemax="{duration:.0f}" aria-valuenow="0" data-duration="{duration:.3f}"><span class="fill"></span></div>'
        f'<span class="time">0:00 / {clock(duration)}</span><audio class="call"{src} preload="metadata"></audio></div>'
    )


def check(path):
    if not path:
        raise gr.Error("Add a recording first. Upload a file or use the microphone.")
    try:
        duration = len(read_audio(path, 16000)) / 16000
    except Exception:
        duration = None
    if not duration:
        raise gr.Error(UNREADABLE)
    if duration > MAX_SEC:
        raise gr.Error(TOO_LONG)
    return duration


def load(path):
    return path, player(path, check(path)), READY, gr.Row(visible=False)


def analyse(path):
    duration = check(path)
    rows = model.timeline(path)
    clip = model.predict_clip(path)
    return tape(rows, duration), gr.Row(visible=True), whole(clip), strongest(rows, duration), transcript(clip)


def html(value=""):
    return gr.HTML(value, js_on_load=None, apply_default_css=False)


with gr.Blocks(title="Egyptian emotion timeline") as demo:
    html(HEADER)
    path = gr.State(None)
    with gr.Row(elem_classes="intake"):
        with gr.Row(elem_classes="deck"):
            player_view = gr.HTML(player(), js_on_load=None, apply_default_css=False, scale=1, min_width=0)
            upload = gr.UploadButton("Upload", file_types=["audio"], size="sm", scale=0, min_width=0, elem_classes="source on")
            record = gr.Button("Microphone", size="sm", scale=0, min_width=0, elem_classes="source")
        run = gr.Button("Analyse recording", variant="primary", scale=0, min_width=200)
    mic = gr.Audio(sources=["microphone"], type="filepath", label="Microphone", visible=False, elem_classes="mic")
    tape_view = html(EMPTY)
    with gr.Row(visible=False, equal_height=True, elem_classes="details") as details:
        with gr.Column(scale=4, elem_classes="left"):
            whole_view = html()
        with gr.Column(scale=5):
            moments_view = html()
            transcript_view = html()
    html(FOOTER)
    loaded = [path, player_view, tape_view, details]
    upload.upload(load, upload, loaded, show_progress="hidden")
    record.click(lambda: gr.Audio(value=None, visible=True), None, mic)
    mic.stop_recording(load, mic, loaded, show_progress="hidden").success(lambda: gr.Audio(visible=False), None, mic)
    outputs = [tape_view, details, whole_view, moments_view, transcript_view]
    done = run.click(lambda: gr.Button("Analysing", interactive=False), None, run, queue=False).then(analyse, path, outputs, show_progress="hidden")
    done.success(lambda: gr.Button("Analyse recording", interactive=True), None, run, queue=False)
    done.failure(lambda: gr.Button("Analyse recording", interactive=True), None, run, queue=False)

if __name__ == "__main__":
    demo.launch(
        share=os.environ.get("SHARE") == "1",
        theme=gr.themes.Base(),
        head=HEAD,
        js=JS,
        footer_links=[],
    )
