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
> **The demo:** upload a recording or speak into the microphone. The app plots the predicted emotion over time and highlights the most emotional segments.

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
A Whisper transcript scored by **CAMeLBERT-DA**, an Arabic dialect sentiment model, helps separate *angry* from *happy*, the two classes that sound most alike. Negative sentiment pushes towards *angry* and positive towards *happy*.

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
    F --> G[🔤 CAMeLBERT-DA<br/>dialect sentiment]:::text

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
| 🟨 **Volunteer recordings** *(ours)* | 24 adult Egyptian speakers, gender-balanced, phone + quiet room | ~8 min each ≈ 3 h raw | ![](https://img.shields.io/badge/Test%2012%20%7C%20Dev%206%20%7C%20Train%206%20spk-D32F2F?style=flat-square) |

> [!WARNING]
> The two Egyptian sets (YouTube and volunteers) are **planned and not collected yet**. Every result below comes from ANAD, BAVED, ESD and RAVDESS only.

<details>
<summary><b>🧾 Collection, consent & labelling (click to expand)</b></summary>

<br/>

- **Prompts draw out real emotion, not acting.** Examples: *"Tell us about a time customer service let you down"* and *"Describe the best news you ever got."*
- **Consent:** written Arabic consent form; recordings stay on a private team drive; only an anonymous ID, age range and gender are stored; volunteers may withdraw at any time. **No minors are recorded.**
- **Preparing recordings:** `scripts/prepare_dataset.py` does the steps below from the command line and can be re-run as recordings arrive. Labels can come from folder or file names (`angry/take1.m4a`), a `file,label` CSV, or the annotation sheet. With fewer than 3 speakers it splits by recording instead of by speaker, and says so.

  ```bash
  python scripts/prepare_dataset.py clips --raw recordings --out data/egyptian --speaker friend1 --gender m
  python scripts/prepare_dataset.py finalize --out data/egyptian   # only if clips still need annotators
  ```

  Upload `data/egyptian` (`egyptian.csv` + `clips/`) as one Kaggle dataset and add it to the training notebook.
- **Clips:** `notebooks/prepare_egyptian_data.ipynb` keeps recordings of up to 6 s whole and cuts longer ones at pauses into clips of 1–4 s.
- **Labelling:** the notebook writes `annotation_sheet.csv` in random order, and three annotators fill `label_1`, `label_2` and `label_3` following written guidelines. Majority vote decides the label, clips with no majority are dropped, and **Fleiss' κ** is reported. The result is `egyptian.csv`, which the training notebook reads.
- **Splits:** ANAD is split by *call*: for each emotion, the shortest call goes to test, the next to dev and the rest to train. BAVED is split by *speaker* (≈ 64 / 16 / 20 train / dev / test). Egyptian speakers and YouTube channels are assigned to one split each, balanced by gender, and the split is saved to `speaker_splits.csv` so it stays fixed. Egyptian test speakers and channels appear **nowhere else**.
- **Release:** for YouTube data we release **only labels, links and timestamps**. Volunteer audio is released anonymised only if all participants agree.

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
| ![](https://img.shields.io/badge/P2-00C853?style=flat-square) | P1 + Whisper large-v3 → CAMeLBERT-DA sentiment text branch, late fusion | **Full proposed system** |
| ![](https://img.shields.io/badge/P3-00897B?style=flat-square) | Arabic XLS-R-53 with weighted layer pooling, trained on ANAD + BAVED + ESD + RAVDESS, balanced sampling, 2-seed ensemble + text fusion | Stronger acoustic model without Egyptian data |

**Pretrained checkpoints** (Hugging Face IDs):

| Part | Checkpoint | Used in |
|:--|:--|:--|
| Acoustic encoder | `facebook/wav2vec2-xls-r-300m` | P1, P2 (`egyptian_emotion_recognition.ipynb`) |
| Acoustic encoder | `jonatasgrosman/wav2vec2-large-xlsr-53-arabic` | P3 (`better_metrics_without_custom_data.ipynb`) |
| Pretrained baseline | `iic/emotion2vec_plus_large` | B2, B3 |
| Speech recognition | `openai/whisper-large-v3` in training, `openai/whisper-small` by default in the demo (`ASR_MODEL`) | P2, P3, demo with `USE_TEXT=1` |
| Text sentiment | `CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment` | P2, P3 |

The trained bundle (`config.json`, `model.pt`, `encoder_config/`) is what `backend/inference.py` loads. It is not in the repository.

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
Macro-F1 · Angry recall · Arousal UAR · Confusion matrix · Breakdown by source and gender

</td>
<td width="33%" align="center">

### 🏆 Success
Beat **emotion2vec+** by **≥ 5 UAR points**, with non-overlapping **95% bootstrap CIs**

</td>
</tr>
</table>

> [!NOTE]
> **Why UAR?** Most speech is neutral, so plain accuracy rewards a model that always predicts *neutral*. UAR weights every class equally, which matches the user's need: **missing an angry call matters as much as the common class.**

### 📈 Results

Interim results from `models/emotion_bundle/results.csv`, trained on BAVED and ANAD only (no Egyptian data yet). Arousal UAR is measured on BAVED and category UAR on ANAD (angry / happy / surprised, split by call). The interim test is the held-out BAVED speakers plus ANAD calls V1, V4 and V6. ANAD dev has only two calls (V3 happy, V5 angry), so category UAR on dev covers two classes.

| System | Arousal UAR, dev (95% CI) | Arousal UAR, interim test (95% CI) | Category UAR, dev (95% CI) | Category UAR, interim test (95% CI) | Egyptian 5-class UAR |
|:--|:--:|:--:|:--:|:--:|:--:|
| B0 majority | 0.333 (0.333 to 0.333) | 0.333 (0.333 to 0.333) | 0.500 (0.500 to 0.500) | 0.333 (0.333 to 0.333) | ⏳ |
| B1 eGeMAPS SVM | 0.464 (0.432 to 0.495) | 0.475 (0.335 to 0.604) | 0.003 (0.000 to 0.009) | 0.114 (0.074 to 0.159) | ⏳ |
| B2 emotion2vec+ zero shot | 0.661 (0.628 to 0.692) | 0.716 (0.636 to 0.797) | 0.506 (0.488 to 0.523) | 0.344 (0.318 to 0.368) | ⏳ |
| B3 emotion2vec + linear | 0.414 (0.380 to 0.448) | 0.520 (0.451 to 0.593) | 0.018 (0.003 to 0.036) | 0.133 (0.081 to 0.188) | ⏳ |
| **P1 XLS-R two stage** | 0.598 (0.566 to 0.631) | 0.655 (0.531 to 0.775) | 0.512 (0.503 to 0.525) | 0.328 (0.316 to 0.333) | ⏳ |
| **P2 acoustics + text** | 0.598 (0.566 to 0.631) | 0.655 (0.531 to 0.775) | 0.515 (0.503 to 0.529) | 0.328 (0.317 to 0.333) | ⏳ |
| **P3 Arabic XLS-R + ESD/RAVDESS, 2-seed ensemble + text** | n/a ¹ | 0.657 (0.578 to 0.740) | n/a ¹ | 0.007 (0.000 to 0.020) | ⏳ |

<sub>⏳ = needs the Egyptian test set, which does not exist yet.</sub>

<sub>¹ P3 comes from `notebooks/better_metrics_without_custom_data.ipynb`. Its dev set also holds ESD and RAVDESS speakers, so its dev numbers are not comparable with the rows above. Its interim test uses the same BAVED speakers and ANAD calls as the rows above.</sub>

P3 adds ESD and RAVDESS (acted English and Mandarin) to training. On held-out ESD and RAVDESS speakers it reaches **0.812 five-class UAR (0.791 to 0.831)** with 0.90 surprised recall, so the five-class head works on unseen speakers. That gain does not carry over to Arabic yet: BAVED arousal is unchanged (0.657 vs 0.655 for P1, still below B2's 0.716), and the ANAD category test gets all three held-out calls wrong. The text branch did not change the test results.

### 🧭 Honest status

- The pipeline runs end to end, but **P1/P2 do not beat B2** (emotion2vec+ zero-shot) yet: arousal UAR on dev is 0.598 vs 0.661, and on the interim BAVED test 0.655 vs 0.716, with overlapping intervals.
- **Category numbers (angry / happy / surprised) are not meaningful yet.** ANAD labels are per call, so the head can learn the call instead of the emotion. The ANAD category test is effectively three data points (one call per emotion), which is why scores swing between 0 and 0.33.
- **The text branch** (Whisper + Arabic sentiment) is untested until Egyptian data exists.
- **The success target** is a 5-point UAR gain over B2 on the Egyptian test set with non-overlapping 95% CIs. That test set does not exist yet.

### 🗺 Remaining work

- [ ] Record the volunteers and cut the YouTube clips, then label them with three annotators and report Fleiss' κ (`prepare_egyptian_data.ipynb`).
- [ ] Freeze `speaker_splits.csv` and the Egyptian test set, then fill the *Egyptian 5-class UAR* column for every system, with bootstrap CIs, a breakdown by source and gender, and a failure analysis.
- [ ] Close the arousal gap to B2: try an emotion2vec+ backbone fine-tuned on our data.
- [ ] Replace the 3-call ANAD category test with leave-one-call-out evaluation, so the category numbers mean something.
- [ ] Test the text branch and tune the fusion weight on Egyptian dev data.
- [ ] Get the P3 bundle loading in the Docker demo, and make "Whole clip" summarise the whole recording instead of the first 4 s (see `TODO.md`).
- [ ] Move shared code out of the notebooks into `src/` and `configs/`.

---

## 📦 Submission image (evaluate the saved model)

The submitted Docker image holds the code, the trained weights (`models/emotion_bundle/`) and the test clips (`test_data/`). Its default command trains nothing: it loads the saved model, scores it on the test data on CPU, and prints

1. **metrics** for every test set: UAR with a 95% bootstrap CI, macro-F1, accuracy and chance level, plus the results logged on Kaggle during training for reference;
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
docker run --rm -p 7860:7860 <image> python demo/app.py                                   # demo on http://localhost:7860
docker run --rm -p 8000:8000 <image> uvicorn backend.api:app --host 0.0.0.0 --port 8000   # API on http://localhost:8000/docs
docker run --rm <image> pytest -q                                                         # tests
```

<details>
<summary><b>Building the image</b></summary>

<br/>

1. Unzip the bundle from the training notebook so that `models/emotion_bundle/model.pt` exists.
2. Collect the test clips into `test_data/`: on Kaggle, run the data cells of the training notebook and then `scripts/kaggle_export_test_set.py` in a new cell, download `test_export.zip`, and run

   ```bash
   python scripts/build_test_data.py --kaggle test_export.zip --egyptian data/egyptian
   ```

3. Build, check and push:

   ```bash
   docker build -t <dockerhub-user>/dsai456-2627-<team>:final .
   docker run --rm <dockerhub-user>/dsai456-2627-<team>:final
   docker login
   docker push <dockerhub-user>/dsai456-2627-<team>:final
   ```

`test_data/test.csv` has the columns `path, source, task, label` (and optionally `speaker, recording, gender`). `task` is `five`, `arousal` or `category`, and says which label set `label` comes from.

</details>

---

## 🚀 Getting Started

Training runs in `notebooks/egyptian_emotion_recognition.ipynb` on Kaggle and ends by writing `emotion_bundle.zip`. `notebooks/better_metrics_without_custom_data.ipynb` is a stronger version that also trains on ESD and RAVDESS and uses an Arabic XLS-R backbone; it writes the same bundle. The steps below run the trained model locally on CPU. To skip the Python setup, use [Docker](#-run-with-docker) instead.

```bash
# 1. Clone
git clone https://github.com/Mohamedk1-1/Hearing-Egyptian-Emotion-Speech-Emotion-Recognition-for-Natural-Egyptian-Arabic.git
cd Hearing-Egyptian-Emotion-Speech-Emotion-Recognition-for-Natural-Egyptian-Arabic

# 2. Create a virtual environment and install
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Unzip the model bundle so that models/emotion_bundle/config.json exists
python -c "import zipfile; zipfile.ZipFile('emotion_bundle.zip').extractall('models/emotion_bundle')"

# 4a. Demo (Gradio, http://127.0.0.1:7860)
python demo/app.py

# 4b. Or the API (http://127.0.0.1:8000/docs)
uvicorn backend.api:app

# 5. Tests (skipped if the bundle is missing)
pytest
```

If your unzip tool creates an extra folder (`models/emotion_bundle/emotion_bundle/`), move its contents up one level. Set `EMOTION_BUNDLE` to load the bundle from another folder, and `USE_TEXT=1` to turn on the Whisper + sentiment branch. It uses `openai/whisper-small` by default so it runs on a CPU; set `ASR_MODEL=openai/whisper-large-v3` to use the model from training (best on a GPU).

### 🐳 Run with Docker

Docker is the easiest way to try the demo. You don't need to set up Python, and the steps are the same on Windows, macOS and Linux. The image contains the code, its dependencies, the trained model and the test clips, so it runs with nothing mounted. Put the bundle in `models/emotion_bundle/` and the clips in `test_data/` before you build (see [Submission image](#-submission-image-evaluate-the-saved-model)).

#### ✅ Prerequisites

- **Docker Desktop** (Windows / macOS) or **Docker Engine with the Compose plugin** (Linux). Check it is installed with `docker compose version`, and make sure Docker is running before you start.
- **The model bundle** `emotion_bundle.zip`, which the training notebook writes at the end.
- **Memory:** Docker needs a few GB of RAM for the demo, and more if you turn on the transcript (see [Troubleshooting](#-troubleshooting) on Windows).

#### ▶️ Quick start

**1. Clone the repository**

```bash
git clone https://github.com/Mohamedk1-1/Hearing-Egyptian-Emotion-Speech-Emotion-Recognition-for-Natural-Egyptian-Arabic.git
cd Hearing-Egyptian-Emotion-Speech-Emotion-Recognition-for-Natural-Egyptian-Arabic
```

**2. Put the model bundle in `models/emotion_bundle/`**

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

The first build downloads Python, PyTorch (CPU) and the other dependencies, so it takes a few minutes. After that, `docker compose up` starts in seconds. Add `--build` again only after you change `requirements.txt` or the `Dockerfile`. Code in `backend/` and `demo/` is also copied into the image, so rebuild after changing it.

**4. Open the demo**

Wait until the log prints `Running on local URL`, then open **http://localhost:7860**. Upload a recording or use the microphone, then click **Analyse recording**.

> [!NOTE]
> By default compose sets `SHARE=1`, so Gradio also prints a temporary public `https://….gradio.live` link that you can send to other people. Anyone with that link can use the demo while it is running. To keep the demo on your own machine only, start it with `SHARE=0` (see **Options** below).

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
| `SHARE` | `1` | `1` creates a public Gradio link. `0` keeps the demo on localhost only (demo service only) |
| `HF_HUB_OFFLINE` | `0` | `1` uses only the models already saved in `hf-cache/` and never contacts Hugging Face |

```bash
# bash / macOS / Linux
USE_TEXT=1 SHARE=0 docker compose up
```

```powershell
# Windows PowerShell (these stay set for the rest of the terminal session)
$env:USE_TEXT="1"; $env:SHARE="0"; docker compose up
Remove-Item Env:USE_TEXT, Env:SHARE    # go back to the defaults
```

Alternatively, put the values in a `.env` file next to `docker-compose.yml` (for example `USE_TEXT=1` on one line and `SHARE=0` on the next). Compose reads that file automatically.

#### 🔌 Running the API

Each container loads its own copy of the model, so by default only the demo starts, to save memory. To start the FastAPI service:

```bash
docker compose build                                  # only needed once, if you haven't run the demo yet
docker compose run --rm --service-ports api           # API only
docker compose --profile api up                       # demo and API together (needs about twice the memory)
```

The interactive docs are at **http://localhost:8000/docs**.

| Endpoint | Input | Output |
|:--|:--|:--|
| `GET /health` | | labels and whether the text branch is on |
| `POST /predict` | audio file | label, confidence, probabilities, transcript (the emotion uses the first 4 s only) |
| `POST /timeline` | audio file | 2 s windows with emotion, confidence and a flag for the most emotional ones |

```bash
curl http://localhost:8000/health
curl -F "file=@clip.wav" http://localhost:8000/predict
curl -F "file=@clip.wav" http://localhost:8000/timeline
```

#### 📦 Without compose

```bash
docker build -t egyptian-emotion .

# Demo on http://localhost:7860
docker run --rm -p 7860:7860 -v "${PWD}/hf-cache:/app/.cache/huggingface" egyptian-emotion python demo/app.py

# API on http://localhost:8000/docs
docker run --rm -p 8000:8000 -v "${PWD}/hf-cache:/app/.cache/huggingface" egyptian-emotion uvicorn backend.api:app --host 0.0.0.0 --port 8000
```

These commands work in both bash and PowerShell. Add `-e USE_TEXT=1` or `-e SHARE=1` to set the options from the table above.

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
| `port is already allocated` | Something else is using port 7860 or 8000. Stop it, or change the left-hand port in `docker-compose.yml`, for example `"7861:7860"`. |
| Container stops with `Cannot allocate memory` | Docker has too little RAM. On Windows, see below. |
| `Read-only file system` during a download or `docker compose down` | Docker Desktop's disk is full. See below. |
| The page at `localhost:7860` doesn't load | Wait until the log prints `Running on local URL`. Loading the model takes a little while. |

**Memory on Windows.** Docker Desktop runs inside WSL 2, which may give containers only a few GB of RAM. Raise the limit in `%UserProfile%\.wslconfig`:

```ini
[wsl2]
memory=8GB
```

Then run `wsl --shutdown` and restart Docker Desktop. Running the demo and the API together needs roughly twice the memory of one.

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
 ┣ 📂 backend/            # inference.py (EmotionModel), api.py (FastAPI)
 ┣ 📂 demo/               # app.py + style.css (Gradio UI over the backend)
 ┣ 📂 notebooks/          # prepare_egyptian_data.ipynb, egyptian_emotion_recognition.ipynb, better_metrics_without_custom_data.ipynb
 ┣ 📂 models/             # emotion_bundle/ goes here (not committed)
 ┣ 📂 data/               # local data only (not committed)
 ┣ 📂 hf-cache/           # Hugging Face models downloaded by Docker (not committed)
 ┣ 📂 tests/              # test_inference.py
 ┣ 📜 Dockerfile          # CPU image for the API and the demo
 ┣ 📜 docker-compose.yml  # demo service, plus the API under the "api" profile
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
| 🟨 **Demo** | Laptop CPU or a free Hugging Face Space |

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
9. G. Inoue, B. Alhafni, N. Baimukan, H. Bouamor, N. Habash. *The interplay of variant, size, and task type in Arabic pre-trained language models.* WANLP, 2021. (CAMeLBERT)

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
