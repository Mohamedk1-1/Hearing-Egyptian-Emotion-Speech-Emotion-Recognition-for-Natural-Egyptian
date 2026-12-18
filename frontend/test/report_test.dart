import 'package:flutter_test/flutter_test.dart';
import 'package:hearing_egyptian_emotion/api.dart';
import 'package:hearing_egyptian_emotion/report.dart';

Analysis call({
  double confidence = 0.8,
  List<Map<String, Object>> moments = const [],
  List<Map<String, Object>> highlights = const [],
}) => Analysis.fromJson({
  'duration': 20.0,
  'clip': {
    'label': 'neutral',
    'confidence': confidence,
    'probabilities': {'neutral': confidence},
  },
  'timeline': <Object>[],
  'moments': moments,
  'highlights': highlights,
});

void main() {
  test('low confidence is reported as uncertain', () {
    expect(call(confidence: 0.49).uncertain, isTrue);
    expect(call(confidence: 0.5).uncertain, isFalse);
  });

  test('the report lists the flagged time of each call', () {
    final a = call(
      moments: [
        {'start': 2, 'end': 5, 'peak': 0.9},
        {'start': 12, 'end': 18, 'peak': 0.7},
      ],
      highlights: [
        {'start': 6, 'end': 8, 'peak': 0.8, 'emotion': 'low'},
      ],
    );
    expect(angrySeconds(a), 9);
    final lines = reportCsv([('call 1.wav', a)]).trim().split('\r\n');
    expect(lines, hasLength(2));
    expect(lines[1], 'call 1.wav,20.00,neutral,0.800,no,angry,2,9.0,0:02-0:05; 0:12-0:18,low 0:06-0:08');
  });

  test('file names cannot break the columns or start a formula', () {
    expect(csvCell('a,b.wav'), '"a,b.wav"');
    expect(csvCell('say "hi".wav'), '"say ""hi"".wav"');
    expect(csvCell('=HYPERLINK(1).wav'), "'=HYPERLINK(1).wav");
  });
}
