import json
import os
import shutil
import subprocess

import librosa
import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2Config, Wav2Vec2Model


class UnreadableAudio(ValueError):
    """The file is not audio, or is in a format that cannot be decoded here."""


def read_audio(path, sr=16000, max_sec=None):
    """Mono float32 audio at `sr`. Reads at most `max_sec` seconds when it is given.

    libsndfile (through librosa) reads wav, flac, ogg, opus and mp3. librosa 1.0 dropped its
    audioread fallback, so m4a, aac, mp4 and webm (what browsers record from the microphone)
    are decoded with ffmpeg instead. Raises UnreadableAudio when the file is not audio.
    """
    try:
        y, _ = librosa.load(path, sr=sr, duration=max_sec)
        return y
    except Exception as e:
        first = e
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise UnreadableAudio("This audio format needs ffmpeg, which is not installed. Use wav, mp3, ogg or flac.") from first
    cut = ["-t", str(max_sec)] if max_sec else []
    out = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", path, *cut, "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
        capture_output=True,
        timeout=120,
    )
    y = np.frombuffer(out.stdout, np.float32)
    if out.returncode != 0 or not len(y):
        raise UnreadableAudio("This file could not be read as audio. Use wav, mp3, m4a, ogg or webm.") from first
    return y.copy()


class P1(nn.Module):
    def __init__(self, encoder_config, layer_weights=False):
        super().__init__()
        self.enc = Wav2Vec2Model(Wav2Vec2Config.from_pretrained(encoder_config))
        h = self.enc.config.hidden_size
        self.layer_weights = nn.Parameter(torch.zeros(self.enc.config.num_hidden_layers + 1)) if layer_weights else None
        self.arousal = nn.Linear(h, 3)
        self.category = nn.Linear(h + 3, 3)

    def forward(self, x, mask):
        out = self.enc(x, attention_mask=mask.long(), output_hidden_states=self.layer_weights is not None)
        if self.layer_weights is None:
            h = out.last_hidden_state
        else:
            hs = torch.stack(out.hidden_states)
            h = (self.layer_weights.softmax(0).to(hs.dtype)[:, None, None, None] * hs).sum(0)
        frames = mask.sum(1)
        for k, s in zip(self.enc.config.conv_kernel, self.enc.config.conv_stride):
            frames = torch.div(frames - k, s, rounding_mode="floor") + 1
        keep = (torch.arange(h.shape[1], device=h.device)[None, :] < frames[:, None]).unsqueeze(-1).to(h.dtype)
        z = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        a = self.arousal(z)
        c = self.category(torch.cat([z, a.softmax(-1)], 1))
        return a, c


class EmotionModel:
    def __init__(self, bundle="models/emotion_bundle", device=None, use_text=False):
        self.bundle = bundle
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.config = json.load(open(os.path.join(bundle, "config.json")))
        self.sr = self.config["sample_rate"]
        self.window = self.sr * self.config["max_sec"]
        self.labels = self.config["five"] if self.config["has_category"] else self.config["arousal"]
        self.weight = self.config["text_weight"]
        self.net = P1(os.path.join(bundle, "encoder_config"), self.config.get("layer_weights", False))
        state = torch.load(os.path.join(bundle, "model.pt"), map_location="cpu")
        state = {k.removeprefix("module."): v.float() if v.is_floating_point() else v for k, v in state.items()}
        expected = self.net.state_dict()
        # masked_spec_embed only exists when SpecAugment was on; it is unused at inference.
        for k in [k for k in state if k.endswith("masked_spec_embed") and k not in expected]:
            state.pop(k)
        for k in [k for k in expected if k.endswith("masked_spec_embed") and k not in state]:
            state[k] = expected[k]
        missing = sorted(set(expected) - set(state))
        unexpected = sorted(set(state) - set(expected))
        if missing or unexpected:
            raise RuntimeError(
                f"model.pt does not match {bundle}/config.json and encoder_config/. "
                f"Missing weights: {missing[:5]}{' ...' if len(missing) > 5 else ''}. "
                f"Unexpected weights: {unexpected[:5]}{' ...' if len(unexpected) > 5 else ''}. "
                "Check that layer_weights in config.json matches the notebook that wrote the bundle."
            )
        self.net.load_state_dict(state)
        self.net.to(self.device).eval()
        self.use_text = use_text and self.config["has_category"]
        self.asr = None
        self.sentiment = None

    def fix(self, y):
        y = y[: self.window]
        return np.pad(y, (0, self.window - len(y))).astype(np.float32), max(len(y), 1600)

    def load_audio(self, path, max_sec=None):
        """Read a recording; ValueError when it is longer than `max_sec`.

        Decoding stops one second past the limit, so a small file holding hours of audio cannot fill the memory.
        """
        y = read_audio(path, self.sr, max_sec + 1 if max_sec else None)
        if max_sec and len(y) > max_sec * self.sr:
            raise ValueError(f"The recording is too long; the limit is {max_sec} s.")
        return y

    def probs(self, pieces, batch=16):
        """Arousal and category probabilities for (wave, length) pieces.

        Pieces are batched by length and padded only to the longest piece in the batch.
        Padding is masked, so this gives the same result as padding to max_sec, faster.
        """
        if not pieces:
            return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.float32)
        order = np.argsort([n for _, n in pieces], kind="stable")
        out_a = np.zeros((len(pieces), 3), np.float32)
        out_c = np.zeros((len(pieces), 3), np.float32)
        with torch.inference_mode():
            for i in range(0, len(order), batch):
                idx = order[i : i + batch]
                lengths = np.array([pieces[j][1] for j in idx])
                width = int(lengths.max())
                x = np.zeros((len(idx), width), dtype=np.float32)
                for row, j in enumerate(idx):
                    w, n = pieces[j]
                    v = np.asarray(w[:n], dtype=np.float32)
                    v = np.pad(v, (0, n - len(v)))
                    x[row, :n] = (v - v.mean()) / (v.std() + 1e-7)
                mask = np.arange(width)[None, :] < lengths[:, None]
                a, c = self.net(torch.tensor(x, device=self.device), torch.tensor(mask, device=self.device))
                out_a[idx] = a.float().softmax(-1).cpu().numpy()
                out_c[idx] = c.float().softmax(-1).cpu().numpy()
        return out_a, out_c

    def five(self, pa, pc):
        return np.column_stack([pa[:, 1], pa[:, 0], pa[:, 2:3] * pc])

    def text_prior(self, y):
        if self.asr is None:
            from transformers import pipeline

            dev = 0 if self.device == "cuda" else -1
            dtype = torch.float16 if self.device == "cuda" else torch.float32
            asr_model = os.environ.get("ASR_MODEL", "openai/whisper-small")
            self.asr = pipeline("automatic-speech-recognition", model=asr_model, dtype=dtype, device=dev)
            self.sentiment = pipeline("text-classification", model=self.config["text_model"], top_k=None, device=dev)
        text = self.asr({"raw": y, "sampling_rate": self.sr}, generate_kwargs={"language": "arabic", "task": "transcribe"})["text"]
        if not text.strip():
            return text, np.zeros(3)
        out = self.sentiment(text)
        if isinstance(out[0], list):
            out = out[0]
        scores = {d["label"].lower(): d["score"] for d in out}
        return text, np.array([scores.get("negative", 0.0), scores.get("positive", 0.0), 0.0])

    def windows(self, y):
        """Cut a recording into max_sec windows with 50% overlap, so long recordings are scored in full."""
        if len(y) <= self.window:
            return [self.fix(y)]
        hop = self.window // 2
        starts = list(range(0, len(y) - self.window + 1, hop))
        if starts[-1] + self.window < len(y):
            starts.append(len(y) - self.window)
        return [self.fix(y[s : s + self.window]) for s in starts]

    def predict_clip(self, path, y=None, max_sec=None):
        y = self.load_audio(path, max_sec) if y is None else y
        pa, pc = self.probs(self.windows(y))
        pa, pc = pa.mean(0, keepdims=True), pc.mean(0, keepdims=True)
        text = ""
        if self.use_text:
            text, prior = self.text_prior(y)
            pc = pc + self.weight * prior
            pc = pc / pc.sum(1, keepdims=True)
        if self.config["has_category"]:
            p = self.five(pa, pc)[0]
        else:
            p = pa[0]
        return {
            "label": self.labels[int(p.argmax())],
            "confidence": float(p.max()),
            "probabilities": {name: float(v) for name, v in zip(self.labels, p)},
            "transcript": text,
            "seconds_scored": round(len(y) / self.sr, 2),
        }

    def timeline(self, path, win=2, hop=1, y=None, max_sec=None):
        y = self.load_audio(path, max_sec) if y is None else y
        starts = list(range(0, max(1, len(y) - win * self.sr + 1), hop * self.sr))
        chunks = [self.fix(y[s : s + win * self.sr]) for s in starts]
        pa, pc = self.probs(chunks)
        p = self.five(pa, pc) if self.config["has_category"] else pa
        rows = [
            {
                "start": s / self.sr,
                "end": s / self.sr + win,
                "emotion": self.labels[int(row.argmax())],
                "confidence": float(row.max()),
                "probabilities": {name: float(v) for name, v in zip(self.labels, row)},
            }
            for s, row in zip(starts, p)
        ]
        # Angry windows are the alert. An arousal-only model has no angry class, so it flags
        # high arousal instead. The other emotions are highlighted by merge_highlights.
        target = "angry" if "angry" in self.labels else "high"
        for r in rows:
            r["flag"] = r["emotion"] == target
        return rows

    def analyse(self, path, max_sec=None):
        """Whole-clip result, 2 s timeline and flagged moments, reading the audio once."""
        y = self.load_audio(path, max_sec)
        duration = len(y) / self.sr
        if duration < 0.1:
            raise ValueError("The recording is empty or too short to score.")
        rows = self.timeline(path, y=y)
        for r in rows:
            r["end"] = min(r["end"], duration)
        return {
            "duration": round(duration, 2),
            "clip": self.predict_clip(path, y=y),
            "timeline": rows,
            "flag_label": "angry" if "angry" in self.labels else "high",
            "moments": merge_moments(rows),
            "highlights": merge_highlights(rows),
        }

    def info(self):
        """What the demo shows about the loaded model."""
        c = self.config
        score = egyptian_test_score(self.bundle)
        return {
            "labels": self.labels,
            "backbone": c.get("backbone", "facebook/wav2vec2-xls-r-300m"),
            "extra_data": c.get("extra_data", []),
            "trained_on_egyptian": bool(c.get("trained_on_egyptian", False)),
            "text_branch": self.use_text,
            "device": self.device,
            "test": score,
        }


def merge_moments(rows):
    """Join overlapping flagged windows into moments: [{start, end, peak}] in seconds."""
    moments = []
    for r in rows:
        if not r.get("flag"):
            continue
        if moments and r["start"] <= moments[-1]["end"]:
            moments[-1]["end"] = max(moments[-1]["end"], r["end"])
            moments[-1]["peak"] = max(moments[-1]["peak"], r["confidence"])
        else:
            moments.append({"start": r["start"], "end": r["end"], "peak": r["confidence"]})
    return moments


# Below this confidence a window is too unsure to point the supervisor at. A fixed choice, not tuned.
HIGHLIGHT_FROM = 0.5


def merge_highlights(rows, threshold=HIGHLIGHT_FROM):
    """The other emotional stretches (not neutral, not flagged): [{start, end, peak, emotion}]."""
    found = []
    for r in rows:
        if r.get("flag") or r["emotion"] == "neutral" or r["confidence"] < threshold:
            continue
        last = found[-1] if found else None
        if last and r["emotion"] == last["emotion"] and r["start"] <= last["end"]:
            last["end"] = max(last["end"], r["end"])
            last["peak"] = max(last["peak"], r["confidence"])
            continue
        if last:
            last["end"] = min(last["end"], r["start"])  # neighbouring windows overlap; emotions should not
        found.append({"start": r["start"], "end": r["end"], "peak": r["confidence"], "emotion": r["emotion"]})
    return found


def egyptian_test_score(bundle):
    """Five-class UAR of the saved model on the Egyptian test set, from results.csv in the bundle, or None."""
    import pandas as pd

    try:
        df = pd.read_csv(os.path.join(bundle, "results.csv"))
    except (OSError, ValueError):
        return None
    df.columns = [c.lower() for c in df.columns]
    if not {"system", "split", "five_uar"} <= set(df.columns):
        return None
    ours = df[(df.split == "test_egypt") & ~df.system.astype(str).str.match(r"B\d") & df.five_uar.notna()]
    single = ours[ours.system.str.contains("single", case=False)]
    ours = single if len(single) else ours  # the bundle saves one model, not the seed ensemble
    if ours.empty:
        return None
    best = ours.loc[ours.five_uar.idxmax()]
    ci = best.get("five_ci")
    ci = [float(x) for x in ci.split(" to ")] if isinstance(ci, str) and " to " in ci else None
    return {"system": str(best.system), "five_uar": float(best.five_uar), "ci": ci, "chance": 0.2}
