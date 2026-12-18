import 'dart:async';
import 'dart:js_interop';

import 'package:flutter/foundation.dart';
import 'package:web/web.dart' as web;

import 'api.dart';

const acceptedAudio = 'audio/*,.wav,.mp3,.m4a,.ogg,.oga,.opus,.webm,.flac,.aac,.mp4';

Future<AudioInput> _read(web.File file) async {
  final buffer = await file.arrayBuffer().toDart;
  return AudioInput(file.name, buffer.toDart.asUint8List(), file.type);
}

/// The files of a FileList. Taken out at once: a drop's list is emptied when its event handler returns.
List<web.File> _files(web.FileList? list) => [for (var i = 0; i < (list?.length ?? 0); i++) list!.item(i)!];

Future<List<AudioInput>> _readAll(List<web.File> files) async => [for (final f in files) await _read(f)];

/// Opens the browser's file picker. Empty when the user cancels.
Future<List<AudioInput>> pickAudios() {
  final done = Completer<List<AudioInput>>();
  final input = web.document.createElement('input') as web.HTMLInputElement
    ..type = 'file'
    ..multiple = true
    ..accept = acceptedAudio;
  input.addEventListener(
    'change',
    ((web.Event _) async {
      final audios = await _readAll(_files(input.files));
      if (!done.isCompleted) done.complete(audios);
    }).toJS,
  );
  input.addEventListener(
    'cancel',
    ((web.Event _) {
      if (!done.isCompleted) done.complete(const []);
    }).toJS,
  );
  input.click();
  return done.future;
}

/// Saves [text] as a file in the browser's downloads.
void downloadText(String filename, String text, {String mime = 'text/csv;charset=utf-8'}) {
  final url = web.URL.createObjectURL(web.Blob([text.toJS].toJS, web.BlobPropertyBag(type: mime)));
  (web.document.createElement('a') as web.HTMLAnchorElement)
    ..href = url
    ..download = filename
    ..click();
  web.URL.revokeObjectURL(url);
}

/// The interface language chosen last time.
bool savedArabic() => web.window.localStorage.getItem('language') == 'ar';

void saveArabic(bool arabic) {
  web.window.localStorage.setItem('language', arabic ? 'ar' : 'en');
  web.document.documentElement?.setAttribute('lang', arabic ? 'ar' : 'en');
}

/// Lets the user drop files anywhere on the page.
class DropTarget {
  DropTarget({required this.onHover, required this.onDrop}) {
    _over = ((web.Event e) {
      e.preventDefault();
      onHover(true);
    }).toJS;
    _leave = ((web.Event e) {
      final related = (e as web.DragEvent).relatedTarget;
      if (related == null) onHover(false);
    }).toJS;
    _drop = ((web.Event e) async {
      e.preventDefault();
      onHover(false);
      final files = _files((e as web.DragEvent).dataTransfer?.files);
      if (files.isNotEmpty) onDrop(await _readAll(files));
    }).toJS;
    web.document.addEventListener('dragover', _over);
    web.document.addEventListener('dragleave', _leave);
    web.document.addEventListener('drop', _drop);
  }

  final void Function(bool) onHover;
  final void Function(List<AudioInput>) onDrop;
  late final JSFunction _over;
  late final JSFunction _leave;
  late final JSFunction _drop;

  void dispose() {
    web.document.removeEventListener('dragover', _over);
    web.document.removeEventListener('dragleave', _leave);
    web.document.removeEventListener('drop', _drop);
  }
}

/// Microphone recording with MediaRecorder.
class Recorder {
  web.MediaRecorder? _recorder;
  web.MediaStream? _stream;
  final _chunks = <web.Blob>[];

  bool get active => _recorder != null;

  Future<void> start() async {
    final devices = web.window.navigator.mediaDevices;
    final stream = await devices.getUserMedia(web.MediaStreamConstraints(audio: true.toJS)).toDart;
    _chunks.clear();
    final recorder = web.MediaRecorder(stream);
    recorder.addEventListener(
      'dataavailable',
      ((web.Event e) {
        final data = (e as web.BlobEvent).data;
        if (data.size > 0) _chunks.add(data);
      }).toJS,
    );
    recorder.start();
    _stream = stream;
    _recorder = recorder;
  }

  /// Stops and returns the recording, or null when [keep] is false.
  Future<AudioInput?> stop({bool keep = true}) async {
    final recorder = _recorder;
    if (recorder == null) return null;
    final stopped = Completer<void>();
    recorder.addEventListener('stop', ((web.Event _) => stopped.complete()).toJS);
    recorder.stop();
    await stopped.future;
    for (final track in _stream!.getTracks().toDart) {
      track.stop();
    }
    _recorder = null;
    _stream = null;
    if (!keep || _chunks.isEmpty) return null;
    final mime = recorder.mimeType.isEmpty ? 'audio/webm' : recorder.mimeType;
    final blob = web.Blob(_chunks.toJS, web.BlobPropertyBag(type: mime));
    final buffer = await blob.arrayBuffer().toDart;
    final ext = mime.contains('ogg') ? 'ogg' : (mime.contains('mp4') ? 'm4a' : 'webm');
    return AudioInput('recording.$ext', buffer.toDart.asUint8List(), mime);
  }
}

/// Plays the chosen audio and reports where playback is.
class Player {
  Player() {
    _el.addEventListener('play', ((web.Event _) => _setPlaying(true)).toJS);
    _el.addEventListener('pause', ((web.Event _) => _setPlaying(false)).toJS);
    _el.addEventListener('ended', ((web.Event _) => _setPlaying(false)).toJS);
    _el.addEventListener('timeupdate', ((web.Event _) => position.value = _el.currentTime.toDouble()).toJS);
  }

  final web.HTMLAudioElement _el = web.document.createElement('audio') as web.HTMLAudioElement;
  final position = ValueNotifier<double>(0);
  final playing = ValueNotifier<bool>(false);
  String? _url;
  Timer? _tick;

  void load(Uint8List bytes, String mime) {
    pause();
    if (_url != null) web.URL.revokeObjectURL(_url!);
    final blob = web.Blob([bytes.toJS].toJS, web.BlobPropertyBag(type: mime.isEmpty ? 'audio/wav' : mime));
    _url = web.URL.createObjectURL(blob);
    _el.src = _url!;
    position.value = 0;
  }

  void _setPlaying(bool on) {
    playing.value = on;
    _tick?.cancel();
    // timeupdate fires only about 4 times a second; poll for a smooth playhead.
    if (on) _tick = Timer.periodic(const Duration(milliseconds: 40), (_) => position.value = _el.currentTime.toDouble());
  }

  void toggle() => playing.value ? pause() : play();

  void play() {
    if (_url != null) _el.play();
  }

  void pause() => _el.pause();

  void seek(double seconds, {bool andPlay = true}) {
    if (_url == null) return;
    _el.currentTime = seconds;
    position.value = seconds;
    if (andPlay) play();
  }

  void dispose() {
    pause();
    _tick?.cancel();
    if (_url != null) web.URL.revokeObjectURL(_url!);
  }
}
