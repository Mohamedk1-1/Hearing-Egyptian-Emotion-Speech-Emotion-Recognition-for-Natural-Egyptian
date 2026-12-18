"""Turn raw Egyptian Arabic recordings into the dataset the training notebooks read.

Three steps, the first two re-runnable:

    python scripts/prepare_dataset.py clips --raw recordings --out data/egyptian --collector ali \
        --annotators ali khaled hatem mazen
    python scripts/prepare_dataset.py finalize --out data/egyptian
    python scripts/prepare_dataset.py lock --out data/egyptian      # end of week 6, once

Labelling can happen in the CSV sheet or in Label Studio, as the proposal plans.
`clips` also writes `label_studio/config.xml` (the labelling interface) and
`label_studio/tasks.json` (one task per clip). After labelling, export the project
as JSON and run

    python scripts/prepare_dataset.py import-ls --export project.json --out data/egyptian \
        --users 1=ali 2=khaled 3=hatem 4=mazen

which copies every annotator's choice into their `label_<name>` column of the sheet.

`clips` converts every recording to 16 kHz mono WAV, keeps recordings of up to
6 s whole and cuts longer ones at pauses into clips of 1-4 s (the same rules as
notebooks/prepare_egyptian_data.ipynb). It assigns each speaker, or each source
recording, to train / dev / test and saves that assignment so later runs keep it.

Labels follow the proposal: every dev and test clip is labelled by three people,
nobody labels the clips they collected, the majority vote decides, clips with no
majority are dropped, and Fleiss' kappa is reported. So dev and test clips always
go to `annotation_sheet.csv`. With --annotators the sheet has one column per member
(`label_ali`, ...) and the collector's own cell is filled with "-"; votes in it are
ignored. Train clips may keep a label from a labels CSV (--labels, columns
`file,label`) or a label word in the file or folder name (`angry/clip3.m4a`);
--trust-file-labels extends that to dev and test, which breaks the protocol.
Machine labels (columns starting with `label_auto`, e.g. from emotion2vec+) count
only for train clips and never for kappa: they come from the B2 baseline.

`lock` freezes the test set: it writes `test_lock.json` with a SHA-256 of every
test clip and its label. `finalize` refuses to change a locked test set, and the
training notebooks check the lock before scoring the test set.

Upload the output folder (egyptian.csv + clips/) as one Kaggle dataset and add
it to the training notebook; it finds egyptian.csv on its own.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from collections import Counter

import numpy as np
import pandas as pd

SR = 16000
MIN_SEC = 1.0
MAX_CLIP_SEC = 4
WHOLE_FILE_SEC = 6
PAUSE_SEC = 0.4
FIVE = ["neutral", "low", "angry", "happy", "surprised"]
SPLITS = ["train", "dev", "test"]
CHANNELS = ["phone", "mic", "laptop", "headset", "studio", "call"]
EXTENSIONS = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".opus", ".aac", ".wma", ".webm", ".amr", ".3gp", ".mp4"}

SYNONYMS = {
    "neutral": "neutral", "calm": "neutral", "normal": "neutral", "neu": "neutral", "محايد": "neutral", "عادي": "neutral",
    "low": "low", "sad": "low", "sadness": "low", "tired": "low", "bored": "low", "sleepy": "low", "حزين": "low", "تعبان": "low", "زهقان": "low",
    "angry": "angry", "anger": "angry", "ang": "angry", "mad": "angry", "غاضب": "angry", "متعصب": "angry", "زعلان": "angry",
    "happy": "happy", "happiness": "happy", "joy": "happy", "hap": "happy", "excited": "happy", "سعيد": "happy", "فرحان": "happy", "مبسوط": "happy",
    "surprised": "surprised", "surprise": "surprised", "sur": "surprised", "shocked": "surprised", "متفاجئ": "surprised", "مندهش": "surprised", "مستغرب": "surprised",
}


def normalise_label(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return SYNONYMS.get(str(value).strip().lower())


def tokens(text):
    return [t for t in re.split(r"[\s_\-.()\[\]]+", text.lower()) if t]


def slug(text):
    s = re.sub(r"[^\w]+", "-", text, flags=re.UNICODE).strip("-").lower()
    return s or "x"


# ---------------------------------------------------------------- audio

def load_audio(path):
    """Mono float32 at 16 kHz. Tries soundfile, then ffmpeg (m4a, opus, aac, amr...)."""
    try:
        import soundfile as sf

        y, sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if sr != SR:
            import librosa

            y = librosa.resample(y, orig_sr=sr, target_sr=SR)
        return y.astype(np.float32)
    except Exception:
        pass
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
        out = subprocess.run(cmd, capture_output=True)
        if out.returncode == 0 and out.stdout:
            return np.frombuffer(out.stdout, dtype=np.float32).copy()
    import librosa

    y, _ = librosa.load(path, sr=SR, mono=True)
    return y.astype(np.float32)


def write_wav(path, y):
    from scipy.io import wavfile

    wavfile.write(path, SR, (np.clip(y, -1, 1) * 32767).astype(np.int16))


def pause_runs(y):
    frame, hop = int(0.025 * SR), int(0.010 * SR)
    if len(y) <= frame:
        return [(0, len(y))]
    sq = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    starts = np.arange(0, len(y) - frame, hop)
    rms = np.sqrt((sq[starts + frame] - sq[starts]) / frame)
    floor, top = np.percentile(rms, 10), np.percentile(rms, 95)
    voiced = rms > floor + 0.15 * (top - floor)
    edges = np.diff(np.concatenate([[0], voiced.astype(int), [0]]))
    begin, end = np.where(edges == 1)[0], np.where(edges == -1)[0]
    runs = []
    for b, e in zip(begin, end):
        if runs and b - runs[-1][1] < PAUSE_SEC / 0.010:
            runs[-1][1] = e
        else:
            runs.append([b, e])
    pad = int(0.15 * SR)
    return [(max(0, r[0] * hop - pad), min(len(y), r[1] * hop + frame + pad)) for r in runs]


def pieces(y):
    if len(y) <= WHOLE_FILE_SEC * SR:
        return [y] if len(y) >= MIN_SEC * SR else []
    out = []
    for a, b in pause_runs(y):
        seg = y[a:b]
        if len(seg) < MIN_SEC * SR:
            continue
        n = math.ceil(len(seg) / (MAX_CLIP_SEC * SR))
        size = math.ceil(len(seg) / n)
        out += [p for p in (seg[i * size:(i + 1) * size] for i in range(n)) if len(p) >= MIN_SEC * SR]
    return out


# ---------------------------------------------------------------- metadata

def find_files(raw):
    """Audio files under raw, skipping byte-identical copies (e.g. the same voice note in two folders)."""
    out, seen = [], {}
    for root, dirs, names in os.walk(raw):
        dirs.sort()
        for n in sorted(names):
            if os.path.splitext(n)[1].lower() not in EXTENSIONS or n.startswith("."):
                continue
            path = os.path.join(root, n)
            digest = hashlib.md5(open(path, "rb").read()).hexdigest()
            if digest in seen:
                print(f"  - skipped {os.path.relpath(path, raw)}: same file as {os.path.relpath(seen[digest], raw)}")
                continue
            seen[digest] = path
            out.append(path)
    return sorted(out)


def describe(path, raw, args, label_table, speaker_table):
    rel = os.path.relpath(path, raw)
    stem = os.path.splitext(os.path.basename(path))[0]
    parts = tokens(stem)
    folders = [f for f in os.path.dirname(rel).split(os.sep) if f]

    label, label_from = None, ""
    for key in (rel.replace(os.sep, "/"), os.path.basename(path), stem):
        if key in label_table:
            label, label_from = label_table[key], "labels csv"
            break
    if label is None:
        found = {normalise_label(t) for t in parts + [t for f in folders for t in tokens(f)] + folders} - {None}
        if len(found) == 1:
            label, label_from = found.pop(), "name"
        elif len(found) > 1:
            print(f"  ! {rel}: more than one label word in its name {sorted(found)}, leaving it for the annotators")

    first = parts[0] if parts else ""
    speaker = args.speaker or (first if first and normalise_label(first) is None and not first.isdigit() else "speaker1")
    info = speaker_table.get(speaker, {})
    gender = args.gender or info.get("gender") or next((p[0] for p in parts[1:] if p in ["m", "f", "male", "female"]), None)
    channel = args.channel or info.get("channel") or next((p for p in parts[1:] if p in CHANNELS), None)
    source = info.get("source") or ("youtube" if "youtube" in rel.lower() else args.source)
    collector = getattr(args, "collector", None) or info.get("collector")
    return {"file": path, "rel": rel, "recording": slug(os.path.splitext(rel)[0]), "speaker": slug(speaker),
            "gender": gender, "channel": channel, "source": source, "collector": slug(collector) if collector else None,
            "file_label": label, "label_from": label_from}


def read_label_table(path):
    if not path:
        return {}
    t = pd.read_csv(path, dtype=str)
    t.columns = [c.strip().lower() for c in t.columns]
    if not {"file", "label"} <= set(t.columns):
        sys.exit(f"{path} needs the columns file and label")
    out = {}
    for f, l in zip(t.file, t.label):
        lab = normalise_label(l)
        if lab is None and isinstance(l, str) and l.strip():
            print(f"  ! labels csv: '{l}' for {f} is not one of {FIVE} or a known synonym, ignored")
        if lab:
            f = str(f).strip().replace("\\", "/")
            out[f] = lab
            out[os.path.basename(f)] = lab
            out[os.path.splitext(os.path.basename(f))[0]] = lab
    return out


def read_speaker_table(raw):
    p = os.path.join(raw, "speakers.csv")
    if not os.path.exists(p):
        return {}
    t = pd.read_csv(p, dtype=str).fillna("")
    return {slug(r["speaker"]): {k: v for k, v in r.items() if v} for _, r in t.iterrows()}


# ---------------------------------------------------------------- splits

def assign(groups, fractions, saved, seed, strata):
    """groups: list of ids; strata: id -> stratum. Keeps ids already in saved."""
    split = {g: saved[g] for g in groups if g in saved}
    rng = np.random.default_rng(seed)
    order = list(groups)
    rng.shuffle(order)
    by_stratum = {}
    for g in order:
        by_stratum.setdefault(strata.get(g, "all"), []).append(g)
    for _, members in sorted(by_stratum.items()):
        counts = Counter(split[g] for g in members if g in split)
        for g in members:
            if g in split:
                continue
            need = {s: fractions[s] * len(members) - counts[s] for s in SPLITS}
            pick = max(need, key=lambda s: (need[s], s == "test"))
            split[g] = pick
            counts[pick] += 1
    return split


def run_clips(args):
    raw, out = args.raw, args.out
    files = find_files(raw)
    if not files:
        sys.exit(f"no audio files found under {raw}")
    os.makedirs(out, exist_ok=True)

    labels = read_label_table(args.labels)
    speakers = read_speaker_table(raw)
    meta = pd.DataFrame([describe(f, raw, args, labels, speakers) for f in files])
    print(f"{len(meta)} recordings from {meta.speaker.nunique()} speaker(s)")
    print("labels found:", meta.file_label.fillna("none").value_counts().to_dict())

    n_spk = meta.speaker.nunique()
    split_by = args.split_by if args.split_by != "auto" else ("speaker" if n_spk >= 3 else "recording")
    if split_by == "recording":
        print(f"splitting by recording, not by speaker ({n_spk} speaker(s)): test results will NOT be speaker-independent")
    total = sum(args.fractions)
    fractions = dict(zip(SPLITS, (f / total for f in args.fractions)))

    split_file = os.path.join(out, f"{split_by}_splits.csv")
    saved = pd.read_csv(split_file, dtype=str).set_index("group").split.to_dict() if os.path.exists(split_file) else {}
    if split_by == "speaker":
        first = meta.groupby("speaker").first()
        strata = first.gender.fillna("unknown").to_dict()
        split = assign(sorted(meta.speaker.unique()), fractions, saved, args.seed, strata)
        meta["group"] = meta.speaker
    else:
        strata = meta.set_index("recording").file_label.fillna("unlabelled").to_dict()
        split = assign(sorted(meta.recording), fractions, saved, args.seed, strata)
        meta["group"] = meta.recording
    meta["split"] = meta.group.map(split)
    pd.DataFrame(sorted(split.items()), columns=["group", "split"]).to_csv(split_file, index=False)
    print("saved", split_file, "- keep it, it keeps the split fixed on later runs")

    clip_dir = os.path.join(out, "clips")
    rows, skipped = [], []
    for r in meta.itertuples():
        try:
            y = load_audio(r.file)
        except Exception as e:
            skipped.append((r.rel, f"unreadable: {e}"))
            continue
        segs = pieces(y)
        if not segs:
            skipped.append((r.rel, f"no speech of at least {MIN_SEC} s"))
            continue
        os.makedirs(os.path.join(clip_dir, r.speaker), exist_ok=True)
        for j, seg in enumerate(segs):
            rel = f"clips/{r.speaker}/{r.recording}_{j:03d}.wav"
            write_wav(os.path.join(out, rel), seg)
            rows.append({"path": rel, "recording": r.rel, "group": r.group, "speaker": r.speaker, "split": r.split,
                         "source": r.source, "gender": r.gender, "channel": r.channel, "collector": r.collector,
                         "seconds": round(len(seg) / SR, 2), "file_label": r.file_label, "name_label": r.file_label})
    for rel, why in skipped:
        print(f"  ! skipped {rel}: {why}")
    clips = pd.DataFrame(rows)
    if clips.empty:
        sys.exit("no clips were written")
    if not args.trust_file_labels:
        # Dev and test labels must come from three annotators, not from how the file was named.
        held = clips.split.isin(["dev", "test"]) & clips.file_label.notna()
        clips.loc[held, "file_label"] = None
        if held.any():
            print(f"{int(held.sum())} dev/test clips had a label in their name; they go to the annotators instead")
    keep = set(clips.path)
    for root, _, names in os.walk(clip_dir):
        for n in names:
            p = os.path.relpath(os.path.join(root, n), out).replace(os.sep, "/")
            if p not in keep:
                os.remove(os.path.join(root, n))
    clips.to_csv(os.path.join(out, "clips.csv"), index=False)

    print(f"\n{len(clips)} clips, {clips.seconds.sum() / 60:.1f} minutes")
    print(clips.groupby("split").agg(clips=("path", "size"), recordings=("recording", "nunique"), minutes=("seconds", lambda s: round(s.sum() / 60, 1))))

    todo = clips[clips.file_label.isna()]
    sheet_path = os.path.join(out, "annotation_sheet.csv")
    if len(todo):
        if os.path.exists(sheet_path):
            old = pd.read_csv(sheet_path, dtype=str)
            old = old[old.path.isin(todo.path)]
            new = todo[~todo.path.isin(old.path)].sample(frac=1, random_state=args.seed)
            sheet = pd.concat([old, blank_sheet(new, args.annotators)], ignore_index=True)
            print(f"kept {len(old)} rows of the existing annotation sheet and added {len(new)} new clips")
        else:
            sheet = blank_sheet(todo.sample(frac=1, random_state=args.seed), args.annotators)
        sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")
        write_label_studio(out, sheet, args.ls_prefix)
        print(f"\n{len(todo)} clips have no label: saved {sheet_path} and {os.path.join(out, 'label_studio')}/ (tasks.json, config.xml).")
        if args.annotators:
            print("Each member fills their own label_<name> column with one of", FIVE, "(cells with '-' are their own clips), then run: finalize")
        else:
            print("Three people fill label_1, label_2, label_3 with one of", FIVE, "then run: finalize")
    else:
        print("\nevery clip has a label from its recording")
        run_finalize(argparse.Namespace(out=out, sheet=None, min_votes=2, raters=3))


OWN_CLIP = "-"


def blank_sheet(df, annotators=None):
    """Annotation rows in random order. With annotators, one column each and "-" where they collected the clip."""
    s = df[["path", "recording", "seconds"]].copy().reset_index(drop=True)
    collector = df["collector"].reset_index(drop=True) if "collector" in df else pd.Series([None] * len(df))
    s["collector"] = collector
    names = [slug(a) for a in annotators] if annotators else ["1", "2", "3"]
    for name in names:
        s[f"label_{name}"] = np.where(collector == name, OWN_CLIP, "")
    s["note"] = ""
    return s


# ---------------------------------------------------------------- Label Studio

LS_CONFIG = """<View>
  <Header value="Listen to the whole clip, then pick the emotion you hear (see the annotation guidelines)."/>
  <Audio name="audio" value="$audio"/>
  <Choices name="emotion" toName="audio" choice="single-radio" required="true" showInline="true">
""" + "".join(f'    <Choice value="{f}"/>\n' for f in FIVE) + """  </Choices>
  <TextArea name="note" toName="audio" placeholder="optional note" maxSubmissions="1"/>
</View>
"""


def write_label_studio(out, sheet, prefix):
    """Label Studio project files: the labelling interface and one task per sheet row.

    Serve the output folder with Label Studio's local file storage (LOCAL_FILES_SERVING_ENABLED=true and
    LOCAL_FILES_DOCUMENT_ROOT set to the folder above it), or change --ls-prefix to wherever the clips are hosted.
    """
    folder = os.path.join(out, "label_studio")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "config.xml"), "w", encoding="utf-8") as f:
        f.write(LS_CONFIG)
    root = os.path.basename(os.path.abspath(out))
    tasks = [{"data": {"audio": f"{prefix}{root}/{r['path']}", "path": r["path"],
                       "collector": r.get("collector") if isinstance(r.get("collector"), str) else ""}}
             for r in sheet.to_dict("records")]
    with open(os.path.join(folder, "tasks.json"), "w", encoding="utf-8") as f:
        json.dump(tasks, f, ensure_ascii=False, indent=1)


def ls_user(completed_by, users):
    """Annotator name for a Label Studio annotation: --users maps ids or emails, else the email's first part."""
    if isinstance(completed_by, dict):
        key_id, email = str(completed_by.get("id", "")), str(completed_by.get("email", ""))
    else:
        key_id, email = str(completed_by), ""
    for key in [key_id, email, email.split("@")[0]]:
        if key and key in users:
            return users[key]
    return slug(email.split("@")[0]) if email else f"user{key_id}"


def run_import_ls(args):
    """Copy the choices of a Label Studio JSON export into the annotation sheet, one column per annotator."""
    sheet_path = args.sheet or os.path.join(args.out, "annotation_sheet.csv")
    if not os.path.exists(sheet_path):
        sys.exit(f"{sheet_path} not found, run the clips step first")
    sheet = pd.read_csv(sheet_path, dtype=str, keep_default_na=False)
    users = {}
    for pair in args.users or []:
        key, _, name = pair.partition("=")
        if not name:
            sys.exit(f"--users takes id=name pairs, got {pair!r}")
        users[key.strip()] = slug(name)
    tasks = json.load(open(args.export, encoding="utf-8"))
    row_of = {p: i for i, p in enumerate(sheet.path)}
    added, unknown, skipped = Counter(), 0, 0
    for task in tasks:
        path = (task.get("data") or {}).get("path")
        if path not in row_of:
            unknown += 1
            continue
        for ann in task.get("annotations", []):
            if ann.get("was_cancelled"):
                skipped += 1
                continue
            choice = None
            for res in ann.get("result", []):
                if res.get("from_name") == "emotion" and res.get("value", {}).get("choices"):
                    choice = normalise_label(res["value"]["choices"][0])
            if choice is None:
                skipped += 1
                continue
            col = "label_" + ls_user(ann.get("completed_by"), users)
            if col not in sheet:
                sheet[col] = ""
            sheet.loc[row_of[path], col] = choice
            added[col] += 1
    sheet.to_csv(sheet_path, index=False, encoding="utf-8-sig")
    print("labels imported per annotator:", dict(added))
    if unknown:
        print(f"  ! {unknown} tasks are not in {sheet_path} and were ignored")
    if skipped:
        print(f"  ! {skipped} annotations were cancelled or had no emotion and were ignored")
    print("next: finalize")


# ---------------------------------------------------------------- finalize

def majority(votes, min_votes):
    votes = [v for v in votes if v]
    if len(votes) < min_votes:
        return None
    top, n = Counter(votes).most_common(1)[0]
    return top if n > len(votes) / 2 else None


def votes_for(row, cols, split):
    """Valid votes of one sheet row: machine labels count only for train, nobody votes on their own clip."""
    out = []
    for c in cols:
        v = row[c]
        if c.startswith("label_auto") and split != "train":
            continue
        if row.get("collector") and c == f"label_{row['collector']}":
            continue
        if isinstance(v, str) and v:
            out.append(v)
    return out


def fleiss(table):
    n = table.sum(1)[0]
    p_i = ((table ** 2).sum(1) - n) / (n * (n - 1))
    p_j = table.sum(0) / table.sum()
    pe = (p_j ** 2).sum()
    return float("nan") if pe == 1 else (p_i.mean() - pe) / (1 - pe)


def run_finalize(args):
    out = args.out
    clips_path = os.path.join(out, "clips.csv")
    if not os.path.exists(clips_path):
        sys.exit(f"{clips_path} not found, run the clips step first")
    clips = pd.read_csv(clips_path, dtype={"speaker": str, "group": str, "collector": str})
    clips["label"] = clips.file_label.map(normalise_label)
    stats = {"from_recording": int(clips.label.notna().sum())}
    raters = getattr(args, "raters", 3)

    sheet_path = args.sheet or os.path.join(out, "annotation_sheet.csv")
    if clips.label.isna().any():
        if not os.path.exists(sheet_path):
            sys.exit(f"{int(clips.label.isna().sum())} clips need labels but {sheet_path} does not exist")
        done = pd.read_csv(sheet_path, dtype=str)
        cols = [c for c in done.columns if c.startswith("label_")]
        if "collector" not in done:
            done["collector"] = done.path.map(clips.set_index("path").get("collector", pd.Series(dtype=str)))
        done["collector"] = done.collector.fillna("").str.strip().str.lower()
        done["split"] = done.path.map(clips.set_index("path").split)
        own = 0
        for c in cols:
            raw = done[c].fillna("").str.strip()
            mine = (done.collector != "") & (c == "label_" + done.collector) & (raw != "") & (raw != OWN_CLIP)
            own += int(mine.sum())
            done[c] = raw.map(normalise_label)
            bad = sorted(set(raw[(raw != "") & (raw != OWN_CLIP) & done[c].isna()]))
            if bad:
                print(f"  ! {c}: not a known label, ignored: {bad}")
        if own:
            print(f"  ! {own} votes were on the voter's own clips and are ignored")
        human = [c for c in cols if not c.startswith("label_auto")]
        if len(human) < len(cols):
            print(f"  machine labels {sorted(set(cols) - set(human))} count only for train clips and never for kappa")
        print({c: int(done[c].notna().sum()) for c in cols}, "of", len(done), "clips labelled by each column")
        rows = done.to_dict("records")
        done["label"] = [majority(votes_for(r, cols, r["split"]), args.min_votes) for r in rows]
        human_votes = [votes_for(r, human, r["split"]) for r in rows]
        full = [v for v in human_votes if len(v) == raters]
        if len(full) > 1:
            table = np.array([[v.count(f) for f in FIVE] for v in full])
            k = fleiss(table)
            stats["fleiss_kappa"] = round(float(k), 3)
            stats["kappa_clips"] = len(full)
            print(f"Fleiss kappa: {k:.3f} on {len(full)} clips with {raters} human labels")
        voted = done.set_index("path").label
        clips["label"] = clips.label.fillna(clips.path.map(voted))
        dropped = clips[clips.label.isna()]
        dropped.merge(done.drop(columns=["label", "recording", "seconds", "split", "collector"], errors="ignore"), on="path", how="left").to_csv(os.path.join(out, "dropped_clips.csv"), index=False)
        stats["from_vote"] = int(clips.path.isin(voted.dropna().index).sum())
        print("clips with a majority label:", stats["from_vote"], "| no majority or not labelled yet:", len(dropped))

    final = clips.dropna(subset=["label"]).copy()
    leaked = final.groupby("group").split.nunique()
    if (leaked > 1).any():
        sys.exit(f"groups in more than one split: {leaked[leaked > 1].index.tolist()}")

    # The notebooks treat `speaker` as the grouping key and refuse a speaker in two splits.
    # When splitting by recording, the group is the recording; the real speaker is kept in real_speaker.
    final["real_speaker"] = final.speaker
    final["speaker"] = final.group
    cols = ["path", "label", "source", "speaker", "split", "gender", "channel", "real_speaker", "recording", "seconds"]
    if os.path.exists(os.path.join(out, LOCK_FILE)):
        ok, why = check_lock(out, final[cols])
        if not ok:
            sys.exit(f"the test set is locked ({LOCK_FILE}) and this run would change it: {why}. "
                     "Labels of a locked test set must not change; dev and train can.")
    final[cols].to_csv(os.path.join(out, "egyptian.csv"), index=False)

    print(f"\nsaved {os.path.join(out, 'egyptian.csv')}: {len(final)} clips, {final.seconds.sum() / 60:.1f} minutes")
    table = pd.crosstab(final.split, final.label).reindex(index=SPLITS, columns=FIVE, fill_value=0)
    print(table)
    missing = [(s, l) for s in SPLITS for l in FIVE if table.loc[s, l] == 0]
    if missing:
        print("  ! splits with no clips of an emotion:", missing)
    stats.update({"clips": len(final), "minutes": round(final.seconds.sum() / 60, 2), "per_split": table.to_dict(orient="index")})
    json.dump(stats, open(os.path.join(out, "summary.json"), "w"), indent=2)
    print("next: upload", out, "(egyptian.csv + clips/) as one Kaggle dataset and add it to the training notebook")


# ---------------------------------------------------------------- lock

LOCK_FILE = "test_lock.json"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lock_entries(out, table):
    test = table[table.split.astype(str) == "test"]
    entries = [{"path": str(r.path), "label": str(r.label), "speaker": str(r.speaker), "sha256": sha256(os.path.join(out, str(r.path)))}
               for r in test.itertuples()]
    return sorted(entries, key=lambda e: e["path"])


def digest(entries):
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def check_lock(out, table=None):
    """(ok, reason): does the test split of egyptian.csv (or table) match test_lock.json, audio included?"""
    lock = json.load(open(os.path.join(out, LOCK_FILE), encoding="utf-8"))
    if table is None:
        table = pd.read_csv(os.path.join(out, "egyptian.csv"), dtype={"speaker": str})
    now = {e["path"]: e for e in lock_entries(out, table)}
    then = {e["path"]: e for e in lock["entries"]}
    if set(now) != set(then):
        return False, f"{len(set(then) - set(now))} locked clips missing, {len(set(now) - set(then))} new test clips"
    changed = [p for p in then if now[p] != then[p]]
    if changed:
        return False, f"{len(changed)} test clips changed label, speaker or audio, e.g. {changed[0]}"
    return True, f"{len(then)} test clips match the lock from {lock['locked_at']}"


def run_lock(args):
    out = args.out
    path = os.path.join(out, LOCK_FILE)
    if args.check:
        if not os.path.exists(path):
            sys.exit(f"no {path}: the test set is not locked yet")
        ok, why = check_lock(out)
        print(("OK: " if ok else "CHANGED: ") + why)
        sys.exit(0 if ok else 1)
    if os.path.exists(path) and not args.force:
        sys.exit(f"{path} already exists. The test set is locked once (end of week 6); use --check to verify it.")
    table = pd.read_csv(os.path.join(out, "egyptian.csv"), dtype={"speaker": str})
    entries = lock_entries(out, table)
    if not entries:
        sys.exit("egyptian.csv has no test clips to lock")
    import datetime

    lock = {"locked_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "clips": len(entries),
            "speakers": len({e["speaker"] for e in entries}), "labels": dict(Counter(e["label"] for e in entries)),
            "digest": digest(entries), "entries": entries}
    json.dump(lock, open(path, "w", encoding="utf-8"), indent=1)
    print(f"locked {len(entries)} test clips from {lock['speakers']} speakers: {path} (digest {lock['digest'][:12]})")
    print("Upload it with egyptian.csv; the notebooks refuse a test set that does not match it.")


# ---------------------------------------------------------------- release

def run_release(args):
    """What can be published: labels, links, timestamps and the test lock. No audio, names or file names."""
    out, to = args.out, args.to
    path = os.path.join(out, "egyptian.csv")
    if not os.path.exists(path):
        sys.exit(f"{path} not found, run finalize first")
    table = pd.read_csv(path, dtype={"speaker": str, "real_speaker": str})
    who = table.real_speaker.fillna(table.speaker).astype(str)
    alias = {name: f"S{i:02d}" for i, name in enumerate(sorted(who.unique()), 1)}
    hashes = {str(p): sha256(os.path.join(out, str(p))) for p in table.path}
    release = pd.DataFrame({"sha256": [hashes[str(p)] for p in table.path], "split": table.split, "label": table.label,
                            "speaker": who.map(alias), "gender": table.gender, "channel": table.channel,
                            "source": table.source, "seconds": table.seconds})
    if args.links:
        links = pd.read_csv(args.links, dtype=str).set_index("path")
        missing = {"link", "start", "end"} - set(links.columns)
        if missing:
            sys.exit(f"{args.links} is missing columns: {sorted(missing)}")
        for col in ["link", "start", "end"]:
            release[col] = table.path.map(links[col]).values

    summary = os.path.join(out, "summary.json")
    kappa = json.load(open(summary)).get("fleiss_kappa") if os.path.exists(summary) else None
    if kappa is None:
        print("  ! no agreement score in summary.json: check that people, not a model, gave these labels")

    os.makedirs(to, exist_ok=True)
    release.sort_values(["split", "speaker", "sha256"]).to_csv(os.path.join(to, "labels.csv"), index=False)
    lock_path = os.path.join(out, LOCK_FILE)
    if os.path.exists(lock_path):
        ok, why = check_lock(out)
        if not ok:
            sys.exit(f"not releasing: the test set no longer matches the lock ({why})")
        lock = json.load(open(lock_path, encoding="utf-8"))
        public = {k: lock[k] for k in ["locked_at", "clips", "speakers", "labels"]}
        public["entries"] = sorted(({"sha256": e["sha256"], "label": e["label"],
                                     "speaker": alias[str(who[table.path == e["path"]].iloc[0])]} for e in lock["entries"]),
                                   key=lambda e: e["sha256"])
        json.dump(public, open(os.path.join(to, LOCK_FILE), "w", encoding="utf-8"), indent=1)
    else:
        print("  ! the test set is not locked, so there is no lock file to release")
    print(f"wrote {len(release)} labels to {to}. Read them, then commit that folder.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("clips", help="convert and cut recordings, assign splits, write the annotation sheet")
    c.add_argument("--raw", default="recordings", help="folder with the raw recordings (searched recursively)")
    c.add_argument("--out", default="data/egyptian", help="output folder")
    c.add_argument("--labels", help="CSV with columns file,label (file name or path relative to --raw)")
    c.add_argument("--speaker", help="use this speaker id for every file (e.g. all recordings are one person)")
    c.add_argument("--gender", choices=["m", "f"], help="gender for every file")
    c.add_argument("--channel", help="recording channel for every file, e.g. phone")
    c.add_argument("--source", default="volunteer", help="value of the source column (default volunteer)")
    c.add_argument("--split-by", choices=["auto", "speaker", "recording"], default="auto",
                   help="auto: by speaker when there are 3 or more speakers, otherwise by recording")
    c.add_argument("--fractions", type=float, nargs=3, default=[6, 6, 12], metavar=("TRAIN", "DEV", "TEST"),
                   help="relative split sizes (default 6 6 12, as in the project plan)")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--collector", help="team member who collected these recordings (or a collector column in speakers.csv)")
    c.add_argument("--annotators", nargs="+", help="team members who label, one sheet column each, e.g. ali khaled hatem mazen")
    c.add_argument("--ls-prefix", default="/data/local-files/?d=",
                   help="URL prefix for the audio in label_studio/tasks.json (default: Label Studio local file storage)")
    c.add_argument("--trust-file-labels", action="store_true",
                   help="keep labels from file names for dev and test too (not three annotators, so not the proposal's protocol)")
    f = sub.add_parser("finalize", help="majority-vote the annotation sheet and write egyptian.csv")
    f.add_argument("--out", default="data/egyptian")
    f.add_argument("--sheet", help="filled annotation sheet (default OUT/annotation_sheet.csv)")
    f.add_argument("--min-votes", type=int, default=2, help="labels needed before a clip gets a majority label")
    f.add_argument("--raters", type=int, default=3, help="human labels per clip used for Fleiss' kappa")
    i = sub.add_parser("import-ls", help="copy a Label Studio JSON export into the annotation sheet")
    i.add_argument("--export", required=True, help="Label Studio export in JSON format")
    i.add_argument("--out", default="data/egyptian")
    i.add_argument("--sheet", help="annotation sheet to fill (default OUT/annotation_sheet.csv)")
    i.add_argument("--users", nargs="+", help="Label Studio user id or email = annotator name, e.g. 1=ali 2=khaled")
    k = sub.add_parser("lock", help="freeze the test set: write test_lock.json with a hash of every test clip and label")
    k.add_argument("--out", default="data/egyptian")
    k.add_argument("--check", action="store_true", help="only verify egyptian.csv and the clips against the lock")
    k.add_argument("--force", action="store_true", help="overwrite an existing lock (only with the whole team's agreement)")
    r = sub.add_parser("release", help="write the publishable labels and test lock (no audio or names)")
    r.add_argument("--out", default="data/egyptian")
    r.add_argument("--to", default="release", help="folder to write (commit it)")
    r.add_argument("--links", help="CSV with columns path,link,start,end for clips cut from online videos")
    args = p.parse_args(argv)
    {"release": run_release, "clips": run_clips, "finalize": run_finalize, "lock": run_lock, "import-ls": run_import_ls}[args.cmd](args)


if __name__ == "__main__":
    main()
