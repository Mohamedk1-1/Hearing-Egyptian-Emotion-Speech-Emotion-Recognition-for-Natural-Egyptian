import 'dart:convert';
import 'dart:typed_data';

import 'package:http/http.dart' as http;

import 'local_model_stub.dart' if (dart.library.js_interop) 'local_model.dart';

/// Where the API lives. The built app is served by the API itself, so by default it calls its own origin.
/// For `flutter run`, pass --dart-define=API_URL=http://localhost:8000
const _apiOverride = String.fromEnvironment('API_URL');

/// True in the GitHub Pages build (--dart-define=BACKEND=browser): the model runs in the visitor's browser, with no server.
const browserModel = String.fromEnvironment('BACKEND') == 'browser';

Uri apiUri(String path) {
  if (_apiOverride.isNotEmpty) return Uri.parse(_apiOverride).resolve(path);
  final base = Uri.base;
  return Uri(scheme: base.scheme, host: base.host, port: base.port, path: path);
}

class ApiException implements Exception {
  ApiException(this.message, {this.retryable = false, this.unreachable = false});
  final String message;

  /// True when no answer came back at all.
  final bool unreachable;

  /// True when trying the same file again may work (server down, timeout or 5xx).
  final bool retryable;
  @override
  String toString() => message;
}

/// An audio file chosen, dropped or recorded in the browser.
class AudioInput {
  AudioInput(this.name, this.bytes, this.mime);
  final String name;
  final Uint8List bytes;
  final String mime;

  String get sizeLabel {
    final kb = bytes.length / 1024;
    return kb < 1024 ? '${kb.round()} KB' : '${(kb / 1024).toStringAsFixed(1)} MB';
  }
}

class Segment {
  Segment.fromJson(Map<String, dynamic> j)
    : start = (j['start'] as num).toDouble(),
      end = (j['end'] as num).toDouble(),
      emotion = j['emotion'] as String,
      confidence = (j['confidence'] as num).toDouble(),
      flag = j['flag'] as bool? ?? false,
      probabilities = _probs(j['probabilities']);

  final double start;
  final double end;
  final String emotion;
  final double confidence;
  final bool flag;
  final Map<String, double> probabilities;
}

class Moment {
  Moment.fromJson(Map<String, dynamic> j)
    : start = (j['start'] as num).toDouble(),
      end = (j['end'] as num).toDouble(),
      peak = (j['peak'] as num).toDouble();

  final double start;
  final double end;
  final double peak;
}

/// Below this confidence the interface says it is not sure instead of naming one emotion.
const uncertainBelow = 0.5;

/// A stretch with an emotion other than neutral and the flagged one.
class Highlight {
  Highlight.fromJson(Map<String, dynamic> j)
    : start = (j['start'] as num).toDouble(),
      end = (j['end'] as num).toDouble(),
      peak = (j['peak'] as num).toDouble(),
      emotion = j['emotion'] as String;

  final double start;
  final double end;
  final double peak;
  final String emotion;
}

class Analysis {
  Analysis.fromJson(Map<String, dynamic> j)
    : duration = (j['duration'] as num).toDouble(),
      label = (j['clip'] as Map)['label'] as String,
      confidence = ((j['clip'] as Map)['confidence'] as num).toDouble(),
      probabilities = _probs((j['clip'] as Map)['probabilities']),
      transcript = ((j['clip'] as Map)['transcript'] as String?) ?? '',
      timeline = [for (final s in j['timeline'] as List) Segment.fromJson(s as Map<String, dynamic>)],
      moments = [for (final m in j['moments'] as List) Moment.fromJson(m as Map<String, dynamic>)],
      highlights = [for (final h in j['highlights'] as List? ?? const []) Highlight.fromJson(h as Map<String, dynamic>)],
      flagLabel = j['flag_label'] as String? ?? 'angry';

  final double duration;
  final String label;
  final double confidence;
  final Map<String, double> probabilities;
  final String transcript;
  final List<Segment> timeline;
  final List<Moment> moments;
  final List<Highlight> highlights;
  final String flagLabel;

  bool get uncertain => confidence < uncertainBelow;

  /// Share of the timeline windows that each emotion wins, in label order.
  Map<String, double> get mix {
    final counts = <String, int>{};
    for (final s in timeline) {
      counts[s.emotion] = (counts[s.emotion] ?? 0) + 1;
    }
    final total = timeline.isEmpty ? 1 : timeline.length;
    return {for (final label in probabilities.keys) label: (counts[label] ?? 0) / total};
  }
}

class TestScore {
  TestScore.fromJson(Map<String, dynamic> j)
    : system = j['system'] as String,
      uar = (j['five_uar'] as num).toDouble(),
      ci = (j['ci'] as List?)?.map((x) => (x as num).toDouble()).toList(),
      chance = (j['chance'] as num?)?.toDouble() ?? 0.2;

  final String system;
  final double uar;
  final List<double>? ci;
  final double chance;
}

class ModelInfo {
  ModelInfo.fromJson(Map<String, dynamic> j)
    : labels = [for (final l in j['labels'] as List) l as String],
      backbone = j['backbone'] as String? ?? '',
      extraData = [for (final d in (j['extra_data'] as List? ?? const [])) d as String],
      trainedOnEgyptian = j['trained_on_egyptian'] as bool? ?? false,
      textBranch = j['text_branch'] as bool? ?? false,
      device = j['device'] as String? ?? 'cpu',
      downloadMb = (j['download_mb'] as num?)?.toInt(),
      maxSeconds = (j['max_seconds'] as num?)?.toInt() ?? 300,
      test = j['test'] == null ? null : TestScore.fromJson(j['test'] as Map<String, dynamic>);

  final List<String> labels;
  final String backbone;
  final List<String> extraData;
  final bool trainedOnEgyptian;
  final bool textBranch;
  final String device;

  /// Size of the model the browser downloads before its first analysis; null when a server runs it.
  final int? downloadMb;
  final int maxSeconds;
  final TestScore? test;

  String get shortName => test?.system.split(' ').first ?? 'Model';
  String get deviceLabel => device.startsWith('cuda') ? 'GPU' : (device == 'browser' ? 'Browser' : device.toUpperCase());
}

Map<String, double> _probs(Object? raw) =>
    raw is Map ? {for (final e in raw.entries) e.key as String: (e.value as num).toDouble()} : const {};

String _detail(http.Response r) {
  try {
    final body = jsonDecode(r.body);
    if (body is Map && body['detail'] is String) return body['detail'] as String;
  } catch (_) {}
  return 'The server answered ${r.statusCode}.';
}

Future<ModelInfo> fetchInfo() async {
  if (browserModel) return ModelInfo.fromJson(jsonDecode(await localInfo()) as Map<String, dynamic>);
  final r = await http.get(apiUri('/info'));
  if (r.statusCode != 200) throw ApiException(_detail(r));
  return ModelInfo.fromJson(jsonDecode(r.body) as Map<String, dynamic>);
}

/// [onProgress] is called only by the browser model, with the stage (download, start, analyse) and how far it is, 0 to 1.
Future<Analysis> analyse(AudioInput audio, {void Function(String stage, double value)? onProgress}) async {
  if (browserModel) {
    final reply = jsonDecode(await localAnalyse(audio.bytes, onProgress ?? (_, _) {})) as Map<String, dynamic>;
    if (reply['detail'] is String) throw ApiException(reply['detail'] as String, retryable: reply['retryable'] == true);
    return Analysis.fromJson(reply);
  }
  final request = http.MultipartRequest('POST', apiUri('/analyse'))
    ..files.add(http.MultipartFile.fromBytes('file', audio.bytes, filename: audio.name));
  final http.Response r;
  try {
    r = await http.Response.fromStream(await request.send());
  } catch (_) {
    throw ApiException('Could not reach the model server. Is it running?', retryable: true, unreachable: true);
  }
  if (r.statusCode != 200) throw ApiException(_detail(r), retryable: r.statusCode >= 500);
  return Analysis.fromJson(jsonDecode(utf8.decode(r.bodyBytes)) as Map<String, dynamic>);
}
