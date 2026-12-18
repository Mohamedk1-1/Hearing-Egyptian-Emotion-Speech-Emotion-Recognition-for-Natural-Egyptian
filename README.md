<!-- ======================= HEADER BANNER ======================= -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:CE1126,50:1a1a1a,100:C09300&height=220&section=header&text=Hearing%20Egyptian%20Emotion&fontSize=48&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Speech%20Emotion%20Recognition%20for%20Natural%20Egyptian%20Arabic&descAlignY=58&descSize=18" alt="Hearing Egyptian Emotion banner"/>
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1000&color=C09300&center=true&vCenter=true&width=700&lines=%F0%9F%8E%A7+Natural+speech%2C+not+acted+clips;%F0%9F%87%AA%F0%9F%87%AC+Built+for+the+Egyptian+dialect;%F0%9F%93%9E+Tuned+for+real+call-centre+audio;%F0%9F%A7%A0+Acoustics+%2B+meaning%2C+fused" alt="Typing SVG"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/🤗%20Hugging%20Face-FFD21E?style=for-the-badge&logoColor=black"/>
  <img src="https://img.shields.io/badge/Whisper-large--v3-412991?style=for-the-badge&logo=openai&logoColor=white"/>
  <img src="https://img.shields.io/badge/Kaggle-T4%20%7C%20P100-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Task-Speech%20Emotion%20Recognition-8A2BE2?style=flat-square"/>
  <img src="https://img.shields.io/badge/Language-Egyptian%20Arabic-CE1126?style=flat-square"/>
  <img src="https://img.shields.io/badge/Metric-UAR-00C853?style=flat-square"/>
  <img src="https://img.shields.io/badge/Status-In%20Progress-FF9800?style=flat-square"/>
  <img src="https://img.shields.io/badge/Course-Project-1E88E5?style=flat-square"/>
</p>

<p align="center">
  <a href="#-the-problem">Problem</a> •
  <a href="#-what-makes-this-different">Approach</a> •
  <a href="#-system-architecture">Architecture</a> •
  <a href="#-datasets">Data</a> •
  <a href="#-baselines--models">Models</a> •
  <a href="#-evaluation">Evaluation</a> •
  <a href="#-results">Results</a> •
  <a href="#-getting-started">Getting Started</a> •
  <a href="#-submission-image-evaluate-the-saved-model">Submission image</a> •
  <a href="#-run-with-docker">Docker</a> •
  <a href="#-team">Team</a>
</p>

---

## 🎯 Overview

Given a short clip of **Egyptian Arabic speech**, the system predicts the speaker's emotional state from five classes:

<p align="center">
  <img src="https://img.shields.io/badge/😐%20Neutral-9E9E9E?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/😔%20Low%20Energy%20(tired%20%2F%20sad)-3F51B5?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/😠%20Angry-D32F2F?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/😄%20Happy-FBC02D?style=for-the-badge&logoColor=black"/>
  <img src="https://img.shields.io/badge/😲%20Surprised-00ACC1?style=for-the-badge"/>
</p>

> [!NOTE]
> **The demo:** a web app (Flutter) on top of the FastAPI backend. Drop a call recording or speak into the microphone: it shows the overall emotion, a second-by-second emotion timeline you can click to play, every emotional moment (angry ones in red, first), and a review list when you add several calls. English or Arabic. Start it with `docker compose up --build` and open http://localhost:8000.

---

## 📞 The Problem

A quality supervisor in an Egyptian customer-service call centre is responsible for **thousands of calls a day**, mostly in Egyptian Arabic over phone lines. She can only listen to a small random sample, so:

- 🔴 most calls where a customer becomes **angry or distressed** are never reviewed
- 🔴 agents receive **no feedback** on those calls
- 🟢 a tool that **flags emotional moments** lets her review the calls that matter instead of random ones

### Where existing work falls short

| | Existing work | Gap for our use case |
|:--:|:--|:--|
| 🧠 | **emotion2vec / emotion2vec+** (Ma et al., 2024) | Trained mostly on English and Chinese, not evaluated on Arabic dialects |
| 📻 | **ANAD** (Klaylat et al., 2018) | 1-second units from only 8 calls, random splits, so callers overlap between train and test |
| 🎭 | **EYASE** / **EAED** | Acted TV drama, few actors, EAED not freely downloadable |
| 📚 | **2025 systematic review** (PeerJ CS) | 24 Arabic datasets: mostly acted, few emotions, little spontaneous or dialectal speech |

> [!IMPORTANT]
> We found **no open, natural, speaker-independent Egyptian test set**. Building one is a core contribution of this project.

---

## ✨ What Makes This Different

<table>
<tr>
<td width="50%" valign="top">

### 🔒 1. Locked natural test set
Unseen Egyptian speakers and YouTube channels, labelled and then **frozen**. No hyperparameter, threshold or model choice is tuned on it.

</td>
<td width="50%" valign="top">

### 🪜 2. Two-stage label design
**Arousal first, then category.** This lets ANAD and BAVED, which have incompatible label sets, be trained together.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🔀 3. Acoustic + text fusion
A Whisper transcript is scored by **MARBERT**, an Arabic dialect model fine-tuned for sentiment, to separate *angry* from *happy*, the two classes that sound most alike. **So far it has not helped:** the Egyptian dev set gave it a weight of 0, so the shipped model uses the sound alone (see [Results](#-results)).

</td>
<td width="50%" valign="top">

### 📡 4. Telephone augmentation
Channel and noise augmentation that simulates **real call-centre audio**.

</td>
</tr>
</table>

---

## 🏗 System Architecture

```mermaid
flowchart LR
    A([🎙️ Audio clip<br/>Egyptian Arabic]):::input --> B[📡 Telephone + noise<br/>augmentation, training only]:::aug
    B --> C[🧠 XLS-R encoder<br/>300M, or Arabic XLS-R-53 in P3]:::acoustic
    C --> D{Stage 1<br/>Arousal head}:::stage
    D --> E{Stage 2<br/>Category head}:::stage

    A --> F[📝 Whisper<br/>transcription]:::text
    F --> G[🔤 MARBERT<br/>dialect sentiment]:::text

    E --> H((🔀 Late fusion<br/>weight tuned on dev)):::fusion
    G --> H
    H --> I([🎯 Emotion over time<br/>+ highlighted segments]):::output

    classDef input fill:#CE1126,stroke:#7f0a17,color:#fff,stroke-width:2px
    classDef aug fill:#FF9800,stroke:#b36b00,color:#fff
    classDef acoustic fill:#1E88E5,stroke:#0d47a1,color:#fff
    classDef stage fill:#3949AB,stroke:#1a237e,color:#fff
    classDef text fill:#8E24AA,stroke:#4a148c,color:#fff
    classDef fusion fill:#C09300,stroke:#7a5d00,color:#fff,stroke-width:2px
    classDef output fill:#00C853,stroke:#00701f,color:#fff,stroke-width:2px
```

---

## 📊 Datasets

| Dataset | Content | Size | Use |
|:--|:--|:--|:--:|
| 🟦 **ANAD** | Calls to Arabic talk shows: happy, angry, surprised; 18 listeners | 1,384 × 1 s units ≈ 0.4 h, 8 calls | ![](https://img.shields.io/badge/Train%20%2F%20Dev-1E88E5?style=flat-square) |
| 🟪 **BAVED** | 7 Arabic words at 3 emotion levels | 1,935 clips, 61 speakers ≈ 0.8 h | ![](https://img.shields.io/badge/Train%20%2F%20Dev-1E88E5?style=flat-square) |
| ⬜ **ESD** | Acted English and Mandarin, 20 speakers, neutral / angry / happy / sad / surprise | subsampled per speaker and class | ![](https://img.shields.io/badge/Train%20%2F%20Dev%20(P3%20only)-9E9E9E?style=flat-square) |
| ⬜ **RAVDESS** | Acted English, 24 actors | 1,440 speech clips, mapped to the 5 classes | ![](https://img.shields.io/badge/Train%20%2F%20Dev%20(P3%20only)-9E9E9E?style=flat-square) |
| 🟥 **Egyptian YouTube** *(ours)* | Call-ins, podcasts, street interviews | ~500 clips of 1–6 s ≈ 0.6 h | ![](https://img.shields.io/badge/Test%20400%20%7C%20Dev%20100-D32F2F?style=flat-square) |
| 🟨 **Volunteer recordings** *(ours)* | Adult Egyptian speakers, gender-balanced, phone + quiet room | planned: 24 speakers, ~8 min each ≈ 3 h raw<br/>**collected so far: 248 clips, 19 speakers ≈ 11 min** | ![](https://img.shields.io/badge/Test%2012%20%7C%20Dev%206%20%7C%20Train%206%20spk-D32F2F?style=flat-square) |

> [!WARNING]
> **Where the Egyptian data stands.** The YouTube set is **not collected yet**. The volunteer set is **partly collected**: 248 clips (about 11 minutes) from 19 speakers, which the P3 runs use for training, dev and test. These clips are **labelled by emotion2vec+ (machine labels), not yet by the three annotators**, so every Egyptian number in [Results](#-results) must be read with that in mind.

<details>
<summary><b>🧾 Collection, consent & labelling (click to expand)</b></summary>

<br/>

- **Prompts draw out real emotion, not acting.** Examples: *"Tell us about a time customer service let you down"* and *"Describe the best news you ever got."*
- **Consent:** written Arabic consent form; recordings stay on a private team drive; only an anonymous ID, age range and gender are stored; volunteers may withdraw at any time. **No minors are recorded.**
- **Preparing recordings:** `scripts/prepare_dataset.py` does the steps below from the command line and can be re-run as recordings arrive. Every **dev and test** clip goes to the annotators. Only **train** clips may keep a label from their folder or file name (`angry/take1.m4a`) or a `file,label` CSV (`--trust-file-labels` extends that to dev and test, which breaks the protocol). With fewer than 3 speakers it splits by recording instead of by speaker, and says so.

  ```bash
  python scripts/prepare_dataset.py clips --raw recordings --out data/egyptian --speaker friend1 --gender m \
      --collector ali --annotators ali khaled hatem mazen
  python scripts/prepare_dataset.py import-ls --export project.json --out data/egyptian --users 1=ali 2=khaled 3=hatem 4=mazen  # if labelled in Label Studio
  python scripts/prepare_dataset.py finalize --out data/egyptian   # after the annotators fill the sheet
  python scripts/prepare_dataset.py lock --out data/egyptian       # once, end of week 6: freezes the test set
  python scripts/prepare_dataset.py lock --out data/egyptian --check
  ```

  Upload `data/egyptian` (`egyptian.csv` + `clips/`) as one Kaggle dataset and add it to the training notebook.
- **Clips:** `notebooks/prepare_egyptian_data.ipynb` keeps recordings of up to 6 s whole and cuts longer ones at pauses into clips of 1–4 s.
- **Labelling:** in **Label Studio** or in a CSV sheet. The script (or the notebook) writes `annotation_sheet.csv` in random order with one column per member (`label_ali`, `label_khaled`, ...), plus `label_studio/config.xml` and `label_studio/tasks.json` to create the Label Studio project; `import-ls` copies a Label Studio JSON export back into the sheet. Each clip is labelled by the **three members who did not collect it**: the collector's cell holds `-` and a vote there is ignored. Majority vote decides the label, clips with no majority are dropped, and **Fleiss' κ** is reported on the clips with three human labels. Machine labels (columns starting with `label_auto`, e.g. from emotion2vec+) count only for train clips and never for κ, because emotion2vec+ is the B2 baseline. The result is `egyptian.csv`, which the training notebook reads.
- **Test lock:** `lock` writes `test_lock.json` with a SHA-256 of every test clip and its label. `finalize` refuses to change a locked test set, and both training notebooks check the lock before scoring the Egyptian test set. They never carve a test set out of dev.
- **Splits:** ANAD has only 8 calls, so it is used with **leave-one-call-out**: 8 folds pick the number of epochs and give the category numbers, then the final model trains on all 8 calls (`ANAD_LOCO = True` in all three training notebooks; `False` restores the old fixed split by call, and in the P3 notebooks saves the 8 extra trainings). BAVED is split by *speaker* (≈ 64 / 16 / 20 train / dev / test). Egyptian speakers and YouTube channels are assigned to one split each, balanced by gender, and the split is saved to `speaker_splits.csv` so it stays fixed. Egyptian test speakers and channels appear **nowhere else**.
- **Release:** for YouTube data we release **only labels, links and timestamps**. Volunteer audio is released anonymised only if all participants agree. `python scripts/prepare_dataset.py release` writes `release/labels.csv` (with `--links links.csv` for the links and timestamps) and a copy of the test lock, with no audio, names or file names. **Nothing is published yet.**

</details>

---

## 🧪 Baselines & Models

| ID | System | Role |
|:--:|:--|:--|
| ![](https://img.shields.io/badge/B0-9E9E9E?style=flat-square) | Majority class | Lower bound |
| ![](https://img.shields.io/badge/B1-795548?style=flat-square) | eGeMAPS (openSMILE) + SVM | Classical Arabic SER method |
| ![](https://img.shields.io/badge/B2-FF9800?style=flat-square) | emotion2vec+ large, zero-shot, mapped to 5 classes | **Main pretrained baseline** |
| ![](https://img.shields.io/badge/B3-FBC02D?style=flat-square) | emotion2vec features + linear classifier on ANAD + BAVED | Value of Arabic data alone |
| ![](https://img.shields.io/badge/P1-1E88E5?style=flat-square) | XLS-R 300M fine-tuned, two-stage heads, telephone augmentation | **Proposed acoustic model** |
| ![](https://img.shields.io/badge/P2-00C853?style=flat-square) | P1 + Whisper large-v3 → MARBERT sentiment text branch, late fusion | **Full proposed system** |
| ![](https://img.shields.io/badge/P3-00897B?style=flat-square) | Arabic XLS-R-53 with weighted layer pooling, trained on ANAD + BAVED + ESD + RAVDESS + the Egyptian volunteer clips, balanced sampling (Egyptian 35% of each batch), 2-seed ensemble + text fusion | **Stronger acoustic model; the one shipped in the demo** |

P3 is trained in `notebooks/Speech_Notebook_V1.ipynb`. `notebooks/better_metrics_without_custom_data.ipynb` is the same recipe **without** the Egyptian clips; it has not been run with leave-one-call-out yet, so it has no reported results.

**Pretrained checkpoints** (Hugging Face IDs):

| Part | Checkpoint | Used in |
|:--|:--|:--|
| Acoustic encoder | `facebook/wav2vec2-xls-r-300m` | P1, P2 (`egyptian_emotion_recognition.ipynb`) |
| Acoustic encoder | `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` | P3 (`Speech_Notebook_V1.ipynb`, `better_metrics_without_custom_data.ipynb`) |
| Pretrained baseline | `iic/emotion2vec_plus_large` | B2, B3 |
| Speech recognition | `openai/whisper-large-v3` in training, `openai/whisper-small` by default in the demo (`ASR_MODEL`) | P2, P3, demo with `USE_TEXT=1` |
| Text sentiment | `Ammar-alhaj-ali/arabic-MARBERT-sentiment` (MARBERT fine-tuned for Arabic sentiment) in the notebooks; bundles trained before this change name `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment` in their `config.json`, and the backend uses whichever the bundle names | P2, P3 |

The trained bundle (`config.json`, `model.pt`, `encoder_config/`) is what `backend/inference.py` loads. Two bundle folders are in the repository:

| Folder | What it holds |
|:--|:--|
| `models/emotion_bundle/` | **The shipped P3 model** from the 17 December 2026 run: Arabic XLS-R-53, seed 0 (the better of the two seeds on dev), 6 epochs, ANAD by leave-one-call-out, text weight 0. `model.pt` (≈ 630 MB, half precision) is stored with **Git LFS**: run `git lfs pull` after cloning, otherwise it is only a small pointer file. Also `results.csv`, `training_history.csv`, `loco_history.csv` (the 8 ANAD folds) and `training_curves.png`. |
| `models/emotion_bundle_V2/` | The **earlier P3 run** (11 December 2026, before leave-one-call-out and the test lock): `config.json`, `results.csv`, `training_history.csv` and `training_curves.png` only, **no weights**. Kept for comparison. |

**How P1 and P2 are tuned.** P1 is tuned on ANAD and BAVED only: epochs come from leave-one-call-out on ANAD and BAVED dev arousal UAR, never from Egyptian data. The Egyptian dev set tunes exactly one parameter, the P2 fusion weight, chosen from 11 values between 0 and 1 by **leave-one-speaker-out** over the dev speakers: each fold picks the best weight on the other speakers and the final weight is the median pick, so no single speaker decides it. `USE_P2 = False` applies the scope rule (drop P2).

> [!TIP]
> **Ablation:** B2 → P1 shows what Arabic fine-tuning adds. P1 → P2 shows what the *meaning of the words* adds on top.

---

## 📏 Evaluation

<table>
<tr>
<td width="33%" align="center">

### 🎯 Primary
**Unweighted Average Recall (UAR)** over 5 classes on the Egyptian test set

</td>
<td width="33%" align="center">

### 📐 Secondary
Macro-F1 · Angry recall · Arousal UAR · Confusion matrix · Results by subset: telephone or not, YouTube or volunteer, gender

</td>
<td width="33%" align="center">

### 🏆 Success
At least **5 UAR points** over **emotion2vec+** (B2) on the Egyptian test set, with **non-overlapping 95% bootstrap intervals** (1,000 resamples over speakers)

</td>
</tr>
</table>

> [!NOTE]
> **Why UAR?** Most speech is neutral, so plain accuracy rewards a model that always predicts *neutral*. UAR weights every class equally, which matches the user's need: **missing an angry call matters as much as the common class.**

### 📈 Results

Results from the Kaggle runs of 17 December 2026, which follow the proposal's protocol: ANAD scored by leave-one-call-out over its 8 calls, 95% intervals from 1,000 bootstrap resamples over speakers (calls for ANAD), the fusion weight picked from 11 values by leave-one-speaker-out, and the Egyptian test set checked against `test_lock.json` before scoring.

- P1 and P2 come from [`egyptian-emotion-p1-p2-proposal`](https://www.kaggle.com/code/alimohab/egyptian-emotion-p1-p2-proposal) (`notebooks/egyptian_emotion_recognition.ipynb`).
- P3 comes from [`egyptian-emotion-p3-proposal`](https://www.kaggle.com/code/alimohab/egyptian-emotion-p3-proposal) (`notebooks/Speech_Notebook_V1.ipynb`).

Both Kaggle notebooks are private for now, so the links work only for the account that ran them. The P3 numbers are also saved in the repository, in `models/emotion_bundle/results.csv`. The P1/P2 run left no files in the repository: `egyptian_emotion_recognition.ipynb` is committed without outputs. `Speech_Notebook_V1.ipynb` is committed without outputs too: the ones it held came from the earlier 11 December run (see [Earlier P3 run](#earlier-p3-run-11-december-2026)).

> [!WARNING]
> **The Egyptian labels are machine labels.** The 248 Egyptian clips were labelled by emotion2vec+, which is also B2. B2 therefore scores 1.0 on the Egyptian test set, and the success test against B2 is reported but **does not count**. Both notebooks print this warning. The Egyptian test set holds 143 clips from 7 speakers, with only 1 angry clip.

| System | BAVED arousal UAR, test (95% CI) | ANAD category UAR, leave-one-call-out (95% CI) | Egyptian 5-class UAR, test (95% CI) |
|:--|:--:|:--:|:--:|
| B0 majority | 0.333 (0.333 to 0.500) | 0.139 (0.000 to 0.500) | 0.200 (0.000 to 0.200) |
| B1 eGeMAPS SVM | 0.475 (0.101 to 0.668) | 0.058 (0.022 to 0.198) | 0.207 (0.175 to 0.468) |
| B2 emotion2vec+ zero shot | 0.716 (0.417 to 0.835) | 0.320 (0.049 to 0.492) | 1.000 ² |
| B3 emotion2vec+ linear | 0.510 (0.153 to 0.616) | 0.137 (0.041 to 0.181) | 0.342 (0.329 to 0.592) |
| **P1 XLS-R two stage** | **0.763 (0.413 to 0.933)** | 0.095 (0.030 to 0.325) | 0.200 (0.149 to 0.453) |
| **P2 acoustics + text** | 0.763 (0.413 to 0.933) | 0.095 (0.030 to 0.325) | 0.200 (0.149 to 0.453) |
| **P3 Arabic XLS-R + ESD/RAVDESS, 2-seed ensemble + text** | 0.708 (0.479 to 0.820) | 0.101 (0.046 to 0.227) | **0.398 (0.345 to 0.614)** |

<sub>² B2 made the Egyptian labels, so this number only shows that the labels are B2's. B3 in the P3 notebook is trained on the Egyptian train split, whose labels also come from emotion2vec+, so it scores 0.963 there. The table shows B3 from the P1/P2 notebook (0.342), which is trained on BAVED and ANAD only.</sub>

**Success test** (the proposal's rule: at least +0.05 five-class UAR over B2 on the Egyptian test set, with non-overlapping 95% intervals):

| System | UAR (95% CI) | B2 UAR (95% CI) | Gain | Paired 95% CI of the gain | Success |
|:--|:--:|:--:|:--:|:--:|:--:|
| P2 acoustics + text | 0.200 (0.149 to 0.453) | 1.000 (1.000 to 1.000) ² | −0.800 | −0.851 to −0.547 | ❌ |
| P3 + text | 0.398 (0.345 to 0.614) | 1.000 (1.000 to 1.000) ² | −0.602 | −0.655 to −0.386 | ❌ |

Not valid either way, because B2 made the labels. The test can only be decided after people label the test clips.

P3 trains on ESD and RAVDESS too. On held-out ESD and RAVDESS speakers it reaches **0.787 five-class UAR (0.729 to 0.850)**, against 0.939 for B2.

#### P3 in full (17 December 2026 run, `models/emotion_bundle/results.csv`)

The demo ships the **single model** (seed 0). The ensemble averages seeds 0 and 1. "P3 + text" equals the ensemble because the text weight is 0. UAR with 95% intervals over speakers (calls for ANAD).

| Test set and metric | P3 single (demo) | P3 ensemble / + text | B2 emotion2vec+ zero shot | B3 emotion2vec+ linear |
|:--|:--:|:--:|:--:|:--:|
| **Egyptian test**, 5-class UAR | 0.389 (0.312 to 0.614) | **0.398 (0.345 to 0.614)** | 1.000 ² | 0.963 (0.908 to 0.991) ² |
| Egyptian test, macro-F1 | 0.405 | 0.415 | 1.000 ² | 0.959 ² |
| Egyptian test, arousal UAR | 0.575 (0.428 to 0.647) | 0.588 (0.486 to 0.631) | 1.000 ² | 0.940 (0.908 to 0.986) ² |
| Egyptian test, category UAR | 0.395 | 0.404 | 1.000 ² | 1.000 ² |
| Egyptian test, angry recall (1 clip) | 0.000 | 0.000 | 1.000 ² | 1.000 ² |
| Egyptian test, surprised recall | 0.286 | 0.286 | 1.000 ² | 1.000 ² |
| Egyptian dev, 5-class UAR | 0.396 (0.333 to 0.526) | 0.411 (0.333 to 0.556) | 1.000 ² | 1.000 ² |
| **BAVED test**, arousal UAR | 0.722 (0.479 to 0.813) | 0.708 (0.479 to 0.820) | 0.716 (0.417 to 0.835) | 0.706 (0.430 to 0.794) |
| **ANAD** category UAR, leave-one-call-out | 0.101 (0.046 to 0.227) | 0.101 (0.046 to 0.227) | 0.320 (0.049 to 0.492) | 0.351 (0.024 to 0.507) |
| **ESD + RAVDESS test**, 5-class UAR | 0.776 (0.699 to 0.838) | 0.787 (0.729 to 0.850) | 0.939 (0.849 to 0.992) | 0.939 (0.847 to 0.993) |
| ESD + RAVDESS test, arousal UAR | 0.863 (0.762 to 0.934) | 0.864 (0.770 to 0.945) | 0.968 (0.924 to 0.996) | 0.969 (0.924 to 0.997) |
| ESD + RAVDESS test, category UAR | 0.805 (0.713 to 0.895) | 0.826 (0.740 to 0.902) | 0.949 (0.862 to 0.996) | 0.945 (0.860 to 0.994) |
| ESD + RAVDESS test, angry recall | 0.839 | 0.796 | 0.996 | 0.989 |
| Open dev sets (no Egyptian clips), 5-class UAR | 0.704 (0.612 to 0.797) | 0.705 (0.606 to 0.808) | 0.990 (0.964 to 0.998) | 0.990 (0.968 to 0.997) |

<sub>The ensemble row for ANAD is the single model: leave-one-call-out trains one seed per fold (`LOCO_SEED = 0`). The epoch count (6) was picked on the open dev sets and the 8 ANAD folds, never on Egyptian data.</sub>

#### Earlier P3 run (11 December 2026)

The first P3 run (`models/emotion_bundle_V2/`) came **before** the protocol fixes. ANAD was split by call (test calls v1, v4, v6), there was no locked Egyptian test split, so 39 clips were moved from dev to test, and the text branch used `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment`. Its numbers are **not comparable** with the tables above, because the test sets differ.

| Test set and metric | P3 single | P3 ensemble / + text | B2 | B3 |
|:--|:--:|:--:|:--:|:--:|
| Egyptian test (39 clips), 5-class UAR | 0.279 (0.217 to 0.411) | 0.309 (0.234 to 0.473) | 1.000 ² | 0.943 (0.848 to 1.000) ² |
| BAVED test, arousal UAR | 0.649 (0.532 to 0.755) | 0.659 (0.541 to 0.765) | 0.716 (0.636 to 0.797) | 0.706 (0.629 to 0.786) |
| ANAD test calls, category UAR | 0.000 | 0.000 | 0.344 (0.318 to 0.368) | 0.311 (0.281 to 0.335) |
| ESD + RAVDESS test, 5-class UAR | 0.765 (0.742 to 0.787) | 0.786 (0.765 to 0.807) | 0.939 (0.928 to 0.951) | 0.937 (0.924 to 0.949) |

On the ANAD test calls that model labelled all 150 angry clips *surprised* and all 68 happy clips *surprised*. This is what led to scoring ANAD by leave-one-call-out.

**What the numbers say**

- **P3 is the best system on Egyptian speech.** It reaches 0.398 five-class UAR, twice P1/P2 (0.200, the same as always guessing the majority class) and above B3 (0.342).
- **P1 is the best on BAVED arousal.** It scores 0.763 against 0.716 for B2, but the intervals overlap heavily, so the gain is not established.
- **The 2-seed ensemble helps a little.** It moves Egyptian test UAR from 0.389 to 0.398 and ESD + RAVDESS from 0.776 to 0.787. On BAVED arousal the single model is slightly better (0.722 against 0.708). All of these differences are well inside the intervals.
- **The text branch adds nothing.** Leave-one-speaker-out picked a fusion weight of 0 in both notebooks, so P2 equals P1 and "P3 + text" equals P3. Two gentler ways of using the text (P2b, a weight below 0.5, and P2c, text only when the sound is unsure) are written in `egyptian_emotion_recognition.ipynb` but **have no results yet**.
- **B2 is still far ahead on acted English and Mandarin speech.** On ESD + RAVDESS it scores 0.939 against 0.787 for P3, so emotion2vec+ remains a strong baseline where its training data fits.
- **ANAD category is not learned.** Every trained model scores below the majority baseline under leave-one-call-out (P1 0.095, P3 0.101), and only B2 (0.320) does better. ANAD has 8 calls and each call carries mostly one emotion, so the models learn the call rather than the emotion.
- **Main errors on Egyptian speech.** P1 calls 31 of the 66 neutral test clips happy and 24 of the 29 low clips neutral.

### 🔍 Failure analysis (shipped model, from the numbers on record)

| What fails | Evidence | Likely reason (not tested) |
|:--|:--|:--|
| Angry Egyptian speech | The only angry test clip is missed (recall 0 of 1) | One clip says little either way; the Egyptian train split is also small |
| Surprised Egyptian speech | Recall 0.286 | Few examples, and mostly from acted or talk-show audio |
| New dialect and natural speech | 0.389 on Egyptian test against 0.704 on the open dev sets and 0.776 on held-out ESD + RAVDESS | Training is mostly acted, non-Egyptian or single-word audio |
| Telling category apart on ANAD | 0.101, below the majority class | 8 calls, each mostly one emotion, so the model learns the call |
| Arousal on Egyptian speech | 0.575, against 0.863 on ESD + RAVDESS | Same gap as above, one level up |

**Not measured yet:** results by gender, by telephone or microphone and by source, and the Egyptian confusion matrix of the shipped model. `python -m evaluation` prints all of them (and saves `subsets.csv` and `confusion_*.png`) as soon as `test_data/` is built from the Kaggle export (see [Submission image](#-submission-image-evaluate-the-saved-model)).

### 🧭 Honest status

- **No system beats B2 on the proposal's success test.** The test is not valid until people label the Egyptian test clips, because B2 made the current labels.
- **The text branch has been tested.** It received a fusion weight of 0 on Egyptian dev data.
- **Category numbers are weak.** ANAD category UAR is below chance for the trained models. The Egyptian test set has only 1 angry clip, and P3 misses it (angry recall 0), so angry recall on Egyptian speech cannot be measured yet.
- **The Egyptian data is small.** It is 248 clips (about 11 minutes) from 19 speakers, against the planned ~500 YouTube clips and 24 volunteers.

### 🗺 Remaining work

- [ ] Label the Egyptian test clips with three annotators and report Fleiss' κ (`scripts/prepare_dataset.py`, Label Studio). Then rerun the success test.
- [x] Freeze `speaker_splits.csv` and lock the Egyptian test set (`test_lock.json`, 143 clips, 7 speakers, machine labels). Lock it again after the human labels (`lock --force`).
- [ ] Publish the labels and the lock: `python scripts/prepare_dataset.py release`, then commit `release/`.
- [ ] Build `test_data/` from the Kaggle export, run the evaluation and report the breakdowns and confusion matrices.
- [x] Score ANAD category by leave-one-call-out.
- [x] Test the text branch and tune the fusion weight by leave-one-speaker-out (picked weight 0).
- [ ] Close the arousal and category gap to B2: try an emotion2vec+ backbone fine-tuned on our data.
- [ ] Record more angry Egyptian speech: the test set has a single angry clip.
- [x] Get the P3 bundle loading in the Docker demo.
- [ ] Collect the Egyptian YouTube set and the rest of the volunteer recordings.
- [ ] Run `better_metrics_without_custom_data.ipynb` with leave-one-call-out, to show what P3 gets without any Egyptian data.
- [ ] Test microphone recording in the web app end to end (see `TODO.md`).
- [ ] Move shared code out of the notebooks into `src/` and `configs/`.

---

## 📦 Submission image (evaluate the saved model)

The submitted Docker image holds the code, the trained weights (`models/emotion_bundle/`) and the test clips (`test_data/`). Its default command trains nothing: it loads the saved model, scores it on the test data on CPU, and prints

1. **metrics** for every test set: UAR with a 95% bootstrap CI over speakers, macro-F1, angry recall, accuracy and chance level, results by subset (telephone or not, YouTube or volunteer, gender), the **success test** (the proposal's rule against B2, when `test.csv` has B2 predictions) and whether the Egyptian test set matches the lock, plus the results logged on Kaggle during training for reference;
2. **training curves** from `training_history.csv` (loss and dev UAR per epoch, drawn in the terminal and saved as `training_curves.png`);
3. **error analysis**: confusion matrices, recall per class, the most common and most confident mistakes, and accuracy by clip length, gender and speaker.

```bash
docker pull <dockerhub-user>/dsai456-2627-<team>:final
docker run --rm <dockerhub-user>/dsai456-2627-<team>:final

# keep the plots and CSVs (metrics.csv, predictions.csv, training_curves.png, confusion_*.png)
docker run --rm -v "${PWD}/outputs:/app/outputs" <dockerhub-user>/dsai456-2627-<team>:final
```

The run takes about 3 minutes on a 4-core laptop. Library versions are pinned in `requirements.txt` and seeds are fixed, so the numbers are the same on every machine. Each test set is capped at 250 clips (a fixed, stratified sample) to stay under 5 minutes; set `-e MAX_PER_SET=0` to score every clip. The text branch (Whisper) is not part of this run because it is too slow on CPU.

The same image also runs the demo, the API and the tests:

```bash
docker run --rm -p 8000:8000 <image> uvicorn backend.api:app --host 0.0.0.0 --port 8000   # demo on http://localhost:8000, API docs at /docs
docker run --rm -p 7860:7860 <image> python demo/app.py                                   # older Gradio demo on http://localhost:7860
docker run --rm <image> pytest -q                                                         # tests
```

<details>
<summary><b>Building the image</b></summary>

<br/>

1. Run `git lfs pull` (or unzip a bundle from a training notebook) so that `models/emotion_bundle/model.pt` is the real weights file and not a small LFS pointer.
2. Collect the test clips into `test_data/`: at the end of the training notebook on Kaggle, paste `scripts/kaggle_export_test_set.py` into a new cell and run it. It exports the held-out test clips, the locked Egyptian test set included, with the B2 (emotion2vec+) prediction of every clip. Download `test_export.zip` and run

   ```bash
   python scripts/build_test_data.py --kaggle test_export.zip
   ```

   Without a Kaggle export, `--egyptian data/egyptian` takes the Egyptian **test** split from a local folder and checks it against `test_lock.json` (no B2 predictions, so no success test). With `ANAD_LOCO = True` there is no ANAD test split: the ANAD numbers come from leave-one-call-out in `results.csv`.

3. Build, check and push (`<dockerhub-user>` is your Docker Hub account and `<team>` your course team number):

   ```bash
   docker build -t <dockerhub-user>/dsai456-2627-<team>:final .
   docker run --rm <dockerhub-user>/dsai456-2627-<team>:final
   docker login
   docker push <dockerhub-user>/dsai456-2627-<team>:final
   ```

`test_data/test.csv` has the columns `path, source, task, label` (and optionally `speaker, recording, gender, channel, origin, b2`). `task` is `five`, `arousal` or `category`, and says which label set `label` comes from.

</details>

---

## 🚀 Getting Started

Training runs on Kaggle, and each training notebook ends by writing `emotion_bundle.zip`:

| Notebook | Trains | Notes |
|:--|:--|:--|
| `notebooks/egyptian_emotion_recognition.ipynb` | B0–B3, P1, P2 | XLS-R 300M; trains on ANAD, BAVED and the Egyptian train split |
| `notebooks/egyptian_emotion_recognition_Hatem_version.ipynb` | B0–B3, P1 | The same notebook cut after P1 training (no P2, no test scoring, no export) |
| `notebooks/Speech_Notebook_V1.ipynb` | P3, B2, B3 | Arabic XLS-R-53; ANAD, BAVED, ESD, RAVDESS and the Egyptian clips. **Produced the shipped bundle** (about 8.5 h on a T4 with leave-one-call-out) |
| `notebooks/better_metrics_without_custom_data.ipynb` | P3, B2, B3 | P3 without the Egyptian clips; not run with leave-one-call-out yet |
| `notebooks/prepare_egyptian_data.ipynb` | | Cuts the volunteer recordings into clips and builds the annotation sheet (a copy also sits at the repository root) |

The steps below run the trained model locally on CPU. To skip the Python setup, use [Docker](#-run-with-docker) instead.

```bash
# 1. Clone
git clone https://github.com/Mohamedk1-1/Hearing-Egyptian-Emotion-Speech-Emotion-Recognition-for-Natural-Egyptian.git
cd Hearing-Egyptian-Emotion-Speech-Emotion-Recognition-for-Natural-Egyptian

# 2. Create a virtual environment and install
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Get the model weights: the shipped P3 bundle is in the repository through Git LFS
git lfs install
git lfs pull                       # models/emotion_bundle/model.pt, about 630 MB
#    or, for a bundle you trained yourself, unzip it so that models/emotion_bundle/config.json exists
python -c "import zipfile; zipfile.ZipFile('emotion_bundle.zip').extractall('models/emotion_bundle')"

# 4. Demo and API (http://127.0.0.1:8000, API docs at /docs).
#    The web app is served from frontend/build/web; build it once first (see "Web app" below).
uvicorn backend.api:app

# 4b. Or the older Gradio demo (http://127.0.0.1:7860)
python demo/app.py

# 5. Tests (skipped if the bundle is missing)
pytest
```

If your unzip tool creates an extra folder (`models/emotion_bundle/emotion_bundle/`), move its contents up one level. Set `EMOTION_BUNDLE` to load the bundle from another folder, and `USE_TEXT=1` to turn on the Whisper + sentiment branch. It uses `openai/whisper-small` by default so it runs on a CPU; set `ASR_MODEL=openai/whisper-large-v3` to use the model from training (best on a GPU).

#### 🖥 Web app (Flutter)

The demo is a Flutter web app in `frontend/`. The Docker image builds it for you. To build it yourself, install [Flutter](https://docs.flutter.dev/get-started/install) 3.50 or newer, then:

```bash
cd frontend
flutter pub get
flutter build web --release --no-web-resources-cdn   # writes frontend/build/web, which uvicorn serves at /
flutter test                                         # parsing and formatting tests
```

`--no-web-resources-cdn` bundles the Flutter engine and the Roboto font, so the English page works without internet. **The Arabic interface still needs internet:** the app ships no Arabic font, so the browser downloads one from Google Fonts, and offline the Arabic text shows as empty boxes. While you change the app, `flutter run -d chrome --dart-define=API_URL=http://127.0.0.1:8000` talks to a running backend (CORS is open). The app uses three endpoints: `GET /info` (model name, test score), `POST /analyse` (one call returns the overall result, the timeline, the angry moments and the other emotional moments) and the static files.

### 🌍 Free public page (GitHub Pages)

The demo can be published as a free page at `https://mohamedk1-1.github.io/Hearing-Egyptian-Emotion-Speech-Emotion-Recognition-for-Natural-Egyptian/`. GitHub Pages cannot run Python, so in this version the model runs **inside the visitor's browser** and the audio never leaves their device.

- **Turn it on once:** in the repository settings, open *Pages* and set *Source* to *GitHub Actions*. Every push to `main` that touches the app or the model then publishes it (`.github/workflows/pages.yml`).
- **The model:** `scripts/export_web_model.py` converts `model.pt` to ONNX with 8-bit weights. The browser downloads it (about 330 MB) before the first analysis and keeps it for later visits.
- **Differences from the Docker demo:** the 8-bit model's probabilities differ slightly from the original's, analysis is slower, there is no transcript, and phones may not have enough memory. Report scores from the original model, not from this page.

### ☁️ Host the server version

`Dockerfile.deploy` builds the web app and API only, for a host that runs containers. It leaves out the test clips, because they include volunteer recordings, so **publish this image rather than the submission image**. It listens on the port in `PORT` (8000 by default) and builds from a fresh clone after `git lfs pull`:

```bash
docker build -f Dockerfile.deploy -t egyptian-emotion-web .
docker run --rm -p 8000:8000 egyptian-emotion-web
```

### 🐳 Run with Docker

Docker is the easiest way to try the demo. You don't need to set up Python or Flutter, and the steps are the same on Windows, macOS and Linux. The image contains the code, its dependencies and the trained model, so it runs with nothing mounted. The demo builds from a fresh clone (after `git lfs pull`). The test clips are not in the repository: they are only needed for the evaluation and the submitted image (see [Submission image](#-submission-image-evaluate-the-saved-model)).

#### ✅ Prerequisites

- **Docker Desktop** (Windows / macOS) or **Docker Engine with the Compose plugin** (Linux). Check it is installed with `docker compose version`, and make sure Docker is running before you start.
- **The model weights:** either [Git LFS](https://git-lfs.com) to fetch the shipped `models/emotion_bundle/model.pt`, or an `emotion_bundle.zip` written by a training notebook.
- **Memory:** Docker needs a few GB of RAM for the demo, and more if you turn on the transcript (see [Troubleshooting](#-troubleshooting) on Windows).

#### ▶️ Quick start

**1. Clone the repository**

```bash
git clone https://github.com/Mohamedk1-1/Hearing-Egyptian-Emotion-Speech-Emotion-Recognition-for-Natural-Egyptian.git
cd Hearing-Egyptian-Emotion-Speech-Emotion-Recognition-for-Natural-Egyptian
```

**2. Put the model bundle in `models/emotion_bundle/`**

The shipped P3 bundle is already in the repository; only its weights come through Git LFS:

```bash
git lfs install
git lfs pull
```

To use a bundle you trained yourself instead, unzip it over that folder:

```bash
unzip emotion_bundle.zip -d models/emotion_bundle                        # macOS / Linux
Expand-Archive emotion_bundle.zip -DestinationPath models/emotion_bundle  # Windows PowerShell
```

When it's done, the folder should look like this. If the unzip created an extra `models/emotion_bundle/emotion_bundle/` folder, move its contents up one level.

```text
models/emotion_bundle/
 ┣ config.json
 ┣ model.pt
 ┗ encoder_config/
```

**3. Build the image and start the demo**

```bash
docker compose up --build
```

The first build downloads Flutter, Python, PyTorch (CPU) and the other dependencies, so it takes several minutes. After that, `docker compose up` starts in seconds. Code in `backend/`, `demo/` and `frontend/` is copied into the image, so add `--build` again after changing it.

**4. Open the demo**

Wait until the log prints `Uvicorn running on http://0.0.0.0:8000`, then open **http://localhost:8000**. Drop a recording on the page, choose a file, or record with the microphone; the analysis starts by itself. A 30-second recording takes about 15 seconds on a laptop CPU.

- **Overall emotion** for the whole recording, with its confidence. Below 50% it says *Uncertain*.
- **Angry moments:** the card turns red when there is one, and says when the first starts and how long they last in total.
- **Emotional moments:** angry ones first, then stretches that sound low, happy or surprised (confidence 50% or more), each with a play button.
- **Emotion over time:** one bar per second, coloured by emotion, with the bar height showing confidence. Hover for the details, click to play from there. A band underneath marks the emotional moments.
- **Whole recording** probabilities, the **emotion mix**, and a table of every 2 s segment.
- **Several calls:** add them together; they are analysed one by one and listed with the most angry time first. **Export CSV** saves the results.
- **العربية / English** switches the language.

The model chip at the top right opens the model details and its score on the Egyptian test set. Microphone recording needs `localhost` or HTTPS, because browsers only allow the microphone on secure pages.

**5. Stop it**

Press `Ctrl+C` in the terminal, then remove the container:

```bash
docker compose down
```

#### ⚙️ Options

Compose reads these environment variables. Set them when you start the container:

| Variable | Default | What it does |
|:--|:--|:--|
| `USE_TEXT` | `0` | `1` turns on the text branch: a Whisper transcript plus Arabic sentiment, fused with the acoustic model |
| `ASR_MODEL` | `openai/whisper-small` | The Whisper model used for the transcript when `USE_TEXT=1` |
| `SHARE` | `0` | Gradio demo only: `1` prints a temporary public `https://….gradio.live` link |
| `HF_HUB_OFFLINE` | `0` | `1` uses only the models already saved in `hf-cache/` and never contacts Hugging Face |

```bash
# bash / macOS / Linux
USE_TEXT=1 docker compose up
```

```powershell
# Windows PowerShell (these stay set for the rest of the terminal session)
$env:USE_TEXT="1"; docker compose up
Remove-Item Env:USE_TEXT    # go back to the default
```

Alternatively, put the values in a `.env` file next to `docker-compose.yml` (for example `USE_TEXT=1` on one line and `ASR_MODEL=openai/whisper-large-v3-turbo` on the next). Compose reads that file automatically.

#### 🔌 The API

The same server that hosts the web app is the API, so `docker compose up` starts both. The interactive docs are at **http://localhost:8000/docs**. Recordings may be up to 5 minutes and 60 MB; each one is written to a temporary file while it is scored and deleted right after.

| Endpoint | Input | Output |
|:--|:--|:--|
| `GET /health` | | labels and whether the text branch is on |
| `GET /info` | | backbone, training data, device and the Egyptian test score from `results.csv` |
| `POST /analyse` | audio file | everything the web app shows: overall result, 2 s timeline with probabilities, angry moments (`moments`) and other emotional moments (`highlights`) as time ranges |
| `POST /predict` | audio file | label, confidence, probabilities, transcript (averaged over the whole recording in 4 s windows) |
| `POST /timeline` | audio file | 2 s windows with emotion, confidence and a flag on the angry ones |

A file that is not audio gets `415`, one that is too long `400`, and one that is too large `413`.

```bash
curl http://localhost:8000/health
curl -F "file=@clip.wav" http://localhost:8000/analyse
curl -F "file=@clip.wav" http://localhost:8000/predict
```

The older Gradio demo is still in `demo/app.py`. Each container loads its own copy of the model, so start it on its own: `docker compose --profile gradio up gradio`, then open http://localhost:7860.

#### 📦 Without compose

```bash
docker build -t egyptian-emotion .

# Web app and API on http://localhost:8000
docker run --rm -p 8000:8000 -v "${PWD}/hf-cache:/app/.cache/huggingface" egyptian-emotion uvicorn backend.api:app --host 0.0.0.0 --port 8000

# Older Gradio demo on http://localhost:7860
docker run --rm -p 7860:7860 -v "${PWD}/hf-cache:/app/.cache/huggingface" egyptian-emotion python demo/app.py
```

These commands work in both bash and PowerShell. Add `-e USE_TEXT=1` to set the options from the table above.

#### 📝 Transcript (text branch)

The image runs on CPU. To show the transcript, turn on the text branch with `USE_TEXT=1`. Whisper and the Arabic sentiment model are downloaded the first time you analyse a recording. They are a few GB, so that first analysis is slow. They are kept in the `hf-cache/` folder in the project, so they survive rebuilds and are stored on your own disk rather than inside Docker.

The transcript uses `openai/whisper-small` by default, so it fits in Docker's memory on a laptop. Set `ASR_MODEL` to use another Whisper model, for example `openai/whisper-large-v3-turbo`, or `openai/whisper-large-v3` (the one used in training, which needs about 6 GB of RAM on its own on CPU).

**Offline use.** To download the models once and then run the container without internet, fill `hf-cache/` from your own Python environment, then turn on offline mode (PowerShell shown):

```powershell
$env:HF_HOME="$PWD\hf-cache"
python -c "import json; from huggingface_hub import snapshot_download as d; c=json.load(open('models/emotion_bundle/config.json')); [print(d(m)) for m in ['openai/whisper-small', c['text_model']]]"
Remove-Item Env:HF_HOME
$env:USE_TEXT="1"; $env:HF_HUB_OFFLINE="1"; docker compose up
```

**GPU.** For a GPU build, pass a CUDA wheel index such as `--build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126` to `docker build` and run with `--gpus all`.

#### 🛠 Troubleshooting

<details>
<summary><b>Show common problems and fixes</b></summary>

<br/>

| Problem | Fix |
|:--|:--|
| `FileNotFoundError: ... models/emotion_bundle/config.json` | The bundle is missing or in the wrong place. Check that `models/emotion_bundle/config.json` exists (step 2). |
| `port is already allocated` | Something else is using port 8000 (or 7860 for Gradio). Stop it, or change the left-hand port in `docker-compose.yml`, for example `"8001:8000"`. |
| Container stops with `Cannot allocate memory` | Docker has too little RAM. On Windows, see below. |
| `Read-only file system` during a download or `docker compose down` | Docker Desktop's disk is full. See below. |
| The page at `localhost:8000` doesn't load | Wait until the log prints `Uvicorn running`. Loading the model takes a little while. |
| The page says "Model server offline" | The page loaded but the API did not answer. Check the container log; click the chip to try again. |
| "The microphone is not available" | Allow the microphone in the browser. Browsers only allow it on `localhost` or HTTPS, not on a LAN address such as `http://192.168.…`. |

**Memory on Windows.** Docker Desktop runs inside WSL 2, which may give containers only a few GB of RAM. Raise the limit in `%UserProfile%\.wslconfig`:

```ini
[wsl2]
memory=8GB
```

Then run `wsl --shutdown` and restart Docker Desktop. Running the Gradio demo next to the main one needs roughly twice the memory.

**Read-only Docker disk.** This usually means C: is nearly full. Check the free space and how much Docker is using:

```powershell
Get-PSDrive C
docker system df
```

Free some space on C: (`docker system prune` removes old images and build cache), then restart Docker:

```powershell
docker compose down
wsl --shutdown
# start Docker Desktop again, then
docker compose up --build
```

If Docker still says read-only, open Docker Desktop's Troubleshoot menu (the bug icon) and choose "Clean / Purge data". This resets Docker's disk, so the next `docker compose up --build` rebuilds the image from scratch. Your models and the `hf-cache/` folder are kept, because they are stored in the project folder.

</details>

### 📁 Project Structure

```text
📦 Hearing-Egyptian-Emotion
 ┣ 📂 backend/            # inference.py (EmotionModel), api.py (FastAPI, also serves the web app)
 ┣ 📂 frontend/           # Flutter web app: the demo (lib/, web/, test/)
 ┣ 📂 demo/               # app.py + style.css (older Gradio UI over the backend)
 ┣ 📂 notebooks/          # prepare_egyptian_data, egyptian_emotion_recognition (P1/P2) + _Hatem_version, Speech_Notebook_V1 (P3), better_metrics_without_custom_data
 ┣ 📂 evaluation/         # python -m evaluation (Docker default), metrics.py, protocol.py (paired bootstrap, LOSO weight, LOCO folds), text_plots.py (terminal charts)
 ┣ 📂 scripts/            # prepare_dataset.py (clips, labelling, test lock), build_test_data.py, kaggle_export_test_set.py, export_web_model.py (model for GitHub Pages)
 ┣ 📂 models/             # emotion_bundle/ (shipped P3, model.pt in Git LFS), emotion_bundle_V2/ (earlier run, results only)
 ┣ 📂 data/               # local data only (not committed)
 ┣ 📂 hf-cache/           # Hugging Face models downloaded by Docker (not committed)
 ┣ 📂 tests/              # pytest: protocol, evaluation, data preparation, inference, audio reading, angry-moment merging
 ┣ 📜 Dockerfile          # builds the web app, then the CPU image for evaluation, API and demo
 ┣ 📜 Dockerfile.deploy   # web app and API only, without the test clips, for public hosting
 ┣ 📜 docker-compose.yml  # demo (web app + API), plus evaluate and Gradio profiles
 ┣ 📜 requirements.txt
 ┣ 📜 TODO.md             # known issues not fixed yet
 ┗ 📜 README.md
```

**Planned:** `configs/` for per-system experiment configs (B0–B3, P1, P2), and `src/{acoustic,text,fusion,evaluation}/` for shared code moved out of the notebooks.

---

## 💻 Compute

| Resource | Details |
|:--|:--|
| 🟦 **Kaggle** | NVIDIA T4 / P100, 30 GPU h per member per week (≈ 120 h for the team) |
| 🟧 **Google Colab** | Backup |
| ⚡ **Training** | < 5 h of audio, so one XLS-R 300M run takes well under 1 h on a T4 |
| 🟨 **Demo** | Laptop CPU, or the visitor's browser on GitHub Pages |

<details>
<summary><b>⚠️ Risks & fallbacks (click to expand)</b></summary>

<br/>

| Risk | Fallback |
|:--|:--|
| 🔴 Kaggle ANAD copy has features only, no audio | Use the original Mendeley audio, or train Stage 2 on Egyptian dev and volunteer data |
| 🔴 **Too little training data** (~1.2 h open audio) | Freeze most of XLS-R and train small heads; add dev-speaker recordings; request EAED |
| 🟠 Low annotator agreement | Merge to 3 arousal classes plus an angry flag; report both versions |
| 🟠 Collection takes too long | Lock a smaller test set (≥ 250 clips, 16 speakers) |
| 🟡 Kaggle quota limits | Colab, gradient accumulation, or the base-sized model |

</details>

---

## 👥 Team

<table align="center">
<tr>
<td align="center" width="25%">
<img src="https://img.shields.io/badge/🎨-Modelling%20%26%20Demo-8E24AA?style=for-the-badge"/><br/>
<b>Ali Mohab</b><br/>
<sub>Text branch, fusion (P2), demo web app</sub>
</td>
<td align="center" width="25%">
<img src="https://img.shields.io/badge/📏-Evaluation-00C853?style=for-the-badge"/><br/>
<b>Mohamed Khaled</b><br/>
<sub>Splits, baselines B0–B3, UAR & bootstrap, failure analysis</sub>
</td>
<td align="center" width="25%">
<img src="https://img.shields.io/badge/🧠-Acoustic%20Model-1E88E5?style=for-the-badge"/><br/>
<b>Mohamed Hatem</b><br/>
<sub>Fine-tuned XLS-R (P1), augmentation, training</sub>
</td>
<td align="center" width="25%">
<img src="https://img.shields.io/badge/🎙️-Data-CE1126?style=for-the-badge"/><br/>
<b>Mazen Ahmed</b><br/>
<sub>Data collection, consent, annotation, agreement analysis</sub>
</td>
</tr>
</table>

---

## 📚 References

<details>
<summary><b>Show references</b></summary>

<br/>

1. S. Klaylat, Z. Osman, L. Hamandi, R. Zantout. *Emotion recognition in Arabic speech.* Analog Integrated Circuits and Signal Processing, 2018. ANAD: doi:10.17632/xm232yxf7t.1
2. A. Aouf. *Basic Arabic Vocal Emotions Dataset (BAVED).* GitHub, 2019.
3. Z. Ma et al. *emotion2vec: Self-supervised pre-training for speech emotion representation.* Findings of ACL, 2024.
4. M. El Seknedy, S. Fawzi. *Emotion recognition system for Arabic speech: Case study Egyptian accent.* Nile University, 2022.
5. S. Safwat, M. Salem, N. Sharaf. *Egyptian Arabic Emotional Dataset (EAED).* IEEE DataPort, 2023. doi:10.21227/3w6s-ft91
6. *Arabic speech emotion recognition (2015–2024): A systematic review.* PeerJ Computer Science, 2025. doi:10.7717/peerj-cs.4021
7. A. Babu et al. *XLS-R: Self-supervised cross-lingual speech representation learning at scale.* Interspeech, 2022.
8. A. Radford et al. *Robust speech recognition via large-scale weak supervision.* ICML, 2023.
9. M. Abdul-Mageed, A. Elmadany, E. M. B. Nagoudi. *ARBERT & MARBERT: Deep bidirectional transformers for Arabic.* ACL, 2021. (MARBERT)

</details>

---

## ⚖️ Data & Ethics

- 🔐 Volunteer audio is collected with **written informed consent** and stored under anonymous IDs.
- 🚫 **No minors** are recorded.
- 🔗 Third-party YouTube audio is **not redistributed**. Only labels, links and timestamps are released.
- 📖 ANAD and BAVED are used for research with citation.

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:C09300,50:1a1a1a,100:CE1126&height=120&section=footer" alt="footer"/>
</p>

<p align="center">
  <b>⭐ If you find this project useful, consider giving it a star!</b>
</p>
