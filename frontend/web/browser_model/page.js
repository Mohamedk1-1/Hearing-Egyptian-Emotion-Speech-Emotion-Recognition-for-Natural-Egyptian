// The page's side of the browser model. lib/local_model.dart calls window.emotionModel.
import '../coi.js';

/** A problem with the recording itself, so trying the same file again cannot help. */
class BadRecording extends Error {}

const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
const waiting = new Map();
let next = 0;

worker.onmessage = ({ data }) => {
  const call = waiting.get(data.id);
  if (!call) return;
  if (data.stage) return call.progress?.(data.stage, data.value);
  waiting.delete(data.id);
  data.error ? call.reject(new Error(data.error)) : call.resolve(JSON.stringify(data.result));
};
worker.onerror = (e) => {
  for (const call of waiting.values()) call.reject(new Error(e.message || 'The model stopped working in this browser.'));
  waiting.clear();
};

function ask(message, progress, transfer = []) {
  return new Promise((resolve, reject) => {
    const id = next++;
    waiting.set(id, { resolve, reject, progress });
    worker.postMessage({ ...message, id }, transfer);
  });
}

/** Any audio the browser can play, as mono 16 kHz samples. */
async function decode(bytes, maxSeconds) {
  let audio;
  try {
    // An OfflineAudioContext resamples to its own rate while it decodes.
    audio = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(bytes.slice().buffer);
  } catch {
    throw new BadRecording('This file could not be read as audio. Use wav, mp3, m4a, ogg or webm.');
  }
  if (audio.duration > maxSeconds) throw new BadRecording(`The recording is too long; the limit is ${maxSeconds} s.`);
  if (audio.duration < 0.1) throw new BadRecording('The recording is empty or too short to score.');
  const mono = new Float32Array(audio.length);
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const channel = audio.getChannelData(c);
    for (let i = 0; i < mono.length; i++) mono[i] += channel[i] / audio.numberOfChannels;
  }
  return mono;
}

window.emotionModel = {
  info: () => ask({ type: 'info' }),
  async analyse(bytes, progress) {
    try {
      if (bytes.length > 60 * 1024 * 1024) throw new BadRecording('The file is larger than 60 MB.');
      const { max_seconds } = JSON.parse(await this.info());
      const samples = await decode(bytes, max_seconds);
      return await ask({ type: 'analyse', samples }, progress, [samples.buffer]);
    } catch (e) {
      return JSON.stringify({ detail: e.message, retryable: !(e instanceof BadRecording) });
    }
  },
};
