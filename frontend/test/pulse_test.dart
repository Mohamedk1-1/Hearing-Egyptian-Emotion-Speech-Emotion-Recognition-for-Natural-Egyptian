import 'package:flutter_test/flutter_test.dart';
import 'package:hearing_egyptian_emotion/widgets/cards.dart';
import 'package:material_ui/material_ui.dart';

void main() {
  testWidgets('the recording pulse keeps one size while it animates', (tester) async {
    await tester.pumpWidget(
      const MaterialApp(
        home: Center(child: RecordingPulse(color: Colors.red)),
      ),
    );
    final sizes = <Size>{};
    for (var i = 0; i < 12; i++) {
      sizes.add(tester.getSize(find.byType(RecordingPulse)));
      await tester.pump(const Duration(milliseconds: 100));
    }
    expect(sizes, {const Size(96, 96)});
  });
}
