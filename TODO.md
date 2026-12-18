# TODO

Found while setting up the bundle. Not done in that task.

## Notebook
- With `ANAD_LOCO = True` the P3 notebooks train 8 extra models. `Speech_Notebook_V1.ipynb` fits in one Kaggle GPU session (about 8.5 hours on 17 December 2026, against about 3 hours for `egyptian_emotion_recognition.ipynb`). `better_metrics_without_custom_data.ipynb` has not been run with it.

## Backend and demo
- Done: the demo is now a Flutter web app (`frontend/`) served by the FastAPI backend on port 8000. Gradio stays as a fallback. Recording was tested end to end with a simulated microphone (record, webm upload, ffmpeg, analysis). A real microphone and the browser permission prompt were not tested: try them on a laptop before the presentation.
- Fixed: the Docker demo now loads the P3 bundle. A clean build on 17 December 2026 started `demo/app.py` and predicted on an Egyptian test clip; the earlier failure was most likely a stale cached layer.
- The text branch (`USE_TEXT=1`) runs in Docker with `openai/whisper-small` by default. Leave-one-speaker-out on the Egyptian dev set gave it a fusion weight of 0 in both Kaggle runs, so the saved bundles ignore it. That dev set is labelled by emotion2vec+, not by people.
- `notebooks/better_metrics_without_custom_data.ipynb` expects ESD files named like `0011_000123.wav` under emotion-named folders. The Kaggle copy's layout has not been checked.
