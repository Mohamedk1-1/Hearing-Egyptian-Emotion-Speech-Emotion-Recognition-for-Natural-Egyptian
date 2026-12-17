import 'package:flutter_test/flutter_test.dart';
import 'package:hearing_egyptian_emotion/api.dart';
import 'package:hearing_egyptian_emotion/theme.dart';

Map<String, dynamic> reply() => {
  'duration': 3.0,
  'clip': {
    'label': 'neutral',
    'confidence': 0.6,
    'probabilities': {'neutral': 0.6, 'low': 0.1, 'angry': 0.2, 'happy': 0.05, 'surprised': 0.05},
    'transcript': '',
  },
  'timeline': [
    {
      'start': 0,
      'end': 2,
      'emotion': 'angry',
      'confidence': 0.7,
      'flag': true,
      'probabilities': {'angry': 0.7},
    },
    {'start': 1, 'end': 3, 'emotion': 'neutral', 'confidence': 0.8, 'flag': false},
  ],
  'flag_label': 'angry',
  'moments': [
    {'start': 0, 'end': 2, 'peak': 0.7},
  ],
};

void main() {
  test('the /analyse reply is parsed', () {
    final a = Analysis.fromJson(reply());
    expect(a.label, 'neutral');
    expect(a.timeline, hasLength(2));
    expect(a.timeline.first.flag, isTrue);
    expect(a.timeline.last.probabilities, isEmpty);
    expect(a.moments.single.peak, 0.7);
  });

  test('the emotion mix covers every label and sums to one', () {
    final mix = Analysis.fromJson(reply()).mix;
    expect(mix.keys, ['neutral', 'low', 'angry', 'happy', 'surprised']);
    expect(mix.values.reduce((a, b) => a + b), closeTo(1, 1e-9));
    expect(mix['angry'], 0.5);
  });

  test('clock and labels', () {
    expect(clock(75.4), '1:15');
    expect(clock(double.nan), '0:00');
    expect(Emotion.of('low').name, 'Low energy');
    expect(Emotion.of('other').name, 'Other');
  });
}
