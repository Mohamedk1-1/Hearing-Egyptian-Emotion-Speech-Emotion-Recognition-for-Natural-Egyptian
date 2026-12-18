import 'dart:js_interop';
import 'dart:typed_data';

@JS('emotionModel')
external _Model get _model;

extension type _Model._(JSObject _) implements JSObject {
  external JSPromise<JSString> info();
  external JSPromise<JSString> analyse(JSUint8Array bytes, JSFunction progress);
}

Future<void>? _script;

/// Loads web/browser_model/page.js the first time it is needed, so the server version never fetches it.
Future<void> _ready() => _script ??= importModule(Uri.base.resolve('browser_model/page.js').toString().toJS).toDart;

Future<String> localInfo() async {
  await _ready();
  return (await _model.info().toDart).toDart;
}

/// Runs the model in this browser. Answers the same JSON as POST /analyse, or {detail, retryable}.
Future<String> localAnalyse(Uint8List bytes, void Function(String stage, double value) onProgress) async {
  await _ready();
  final progress = ((JSString stage, JSNumber value) => onProgress(stage.toDart, value.toDartDouble)).toJS;
  return (await _model.analyse(bytes.toJS, progress).toDart).toDart;
}
