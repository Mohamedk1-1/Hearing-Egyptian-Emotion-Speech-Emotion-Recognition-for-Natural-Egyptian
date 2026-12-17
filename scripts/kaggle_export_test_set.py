# Paste this into a new cell at the end of a training notebook (egyptian_emotion_recognition.ipynb,
# Speech_Notebook_V1.ipynb or better_metrics_without_custom_data.ipynb), once `df` exists with its
# train / dev / test split. Run it after the emotion2vec+ cell to also export the B2 predictions
# (`e2v_scores`), which the repository's evaluation needs for the success test.
#
# It copies the held-out test clips (the same split used for results.csv), the locked Egyptian test
# set included, into /kaggle/working/test_export.zip. Download that zip and pass it to
#     python scripts/build_test_data.py --kaggle test_export.zip
import os, shutil
import numpy as np, pandas as pd, soundfile as sf, librosa

EXPORT = "/kaggle/working/test_export"
FOREIGN_CAP = 0  # ESD / RAVDESS test clips to keep (stratified). 0 keeps the image focused on Arabic and the run under 5 minutes

shutil.rmtree(EXPORT, ignore_errors=True)
os.makedirs(f"{EXPORT}/clips", exist_ok=True)
FIVE = ["neutral", "low", "angry", "happy", "surprised"]
E2V = ["angry", "disgusted", "fearful", "happy", "neutral", "other", "sad", "surprised", "unknown"]
idx5 = [E2V.index(e) for e in ["neutral", "sad", "angry", "happy", "surprised"]]


def b2_label(i, task):
    """B2 (emotion2vec+ zero shot) for clip i of df, in the task's label set, as the notebooks score it."""
    if "e2v_scores" not in globals() or not np.asarray(e2v_scores[i]).any():
        return None
    s = np.asarray(e2v_scores[i], dtype=float)
    s = s[idx5] if len(s) == len(E2V) else s
    five = FIVE[int(s.argmax())]
    if task == "five":
        return five
    if task == "arousal":
        return {"neutral": "neutral", "low": "low"}.get(five, "high")
    return ["angry", "happy", "surprised"][int(s[2:].argmax())]


test = df[df.split == "test"].copy()
parts = []
for source, part in test.groupby("source"):
    if source == "baved":
        part = part.assign(task="arousal", label=part.arousal)
    elif source == "anad":
        part = part.assign(task="category", label=part.category)
    elif source in ("esd", "ravdess"):
        if not FOREIGN_CAP:
            continue
        part = part.assign(task="five", label=part.five)
        if len(part) > FOREIGN_CAP:
            share = FOREIGN_CAP / len(part)
            part = pd.concat([g.sample(max(1, round(len(g) * share)), random_state=0) for _, g in part.groupby("label")])
    elif source == "egyptian":
        part = part.assign(task="five", label=part.five)
    else:
        continue
    parts.append(part)
test = pd.concat(parts)
rows = []
for k, (i, r) in enumerate(test.iterrows()):
    y, _ = librosa.load(r.path, sr=16000, mono=True)
    name = f"clips/{r.source}_{k:05d}_{os.path.basename(r.path)[:-4]}.wav"
    sf.write(f"{EXPORT}/{name}", y.astype(np.float32), 16000, subtype="PCM_16")
    row = {"path": name, "source": r.source, "task": r.task, "label": r.label, "speaker": r.group, "recording": r.group, "b2": b2_label(i, r.task)}
    if r.source == "egyptian":
        row.update(gender=r.get("gender"), channel=r.get("channel"), origin=r.get("origin"))
    rows.append(row)
pd.DataFrame(rows).to_csv(f"{EXPORT}/test.csv", index=False)
print(pd.crosstab([test.source, test.task], test.label))
shutil.make_archive("/kaggle/working/test_export", "zip", EXPORT)
print("download /kaggle/working/test_export.zip,", round(os.path.getsize("/kaggle/working/test_export.zip") / 1e6), "MB")
