import 'dart:typed_data';

/// Outside a browser (the unit tests) there is no browser model.
Future<String> localInfo() => throw UnsupportedError('The browser model needs a browser.');

Future<String> localAnalyse(Uint8List bytes, void Function(String stage, double value) onProgress) =>
    throw UnsupportedError('The browser model needs a browser.');
