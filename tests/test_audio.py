import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from backend.inference import UnreadableAudio, read_audio

SR = 16000


@pytest.fixture
def wav(tmp_path):
    t = np.arange(2 * SR) / SR
    y = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    path = tmp_path / "tone.wav"
    sf.write(path, y, SR)
    return path


def test_reads_wav(wav):
    y = read_audio(str(wav), SR)
    assert y.dtype == np.float32 and abs(len(y) - 2 * SR) <= 1


def test_text_file_is_unreadable(tmp_path):
    path = tmp_path / "notes.wav"
    path.write_text("not audio at all")
    with pytest.raises(UnreadableAudio):
        read_audio(str(path), SR)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg is not installed")
@pytest.mark.parametrize("ext, codec", [("webm", "libopus"), ("m4a", "aac"), ("mp4", "aac")])
def test_browser_formats_go_through_ffmpeg(wav, ext, codec):
    """Browsers record webm (Chrome, Firefox) or mp4 (Safari); phones share m4a. libsndfile reads none of them."""
    out = wav.with_suffix("." + ext)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", codec, str(out)], check=True)
    y = read_audio(str(out), SR)
    assert abs(len(y) - 2 * SR) < SR * 0.1
    assert np.abs(y).max() > 0.1
