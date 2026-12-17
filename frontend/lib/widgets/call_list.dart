import 'package:material_ui/material_ui.dart';

import '../api.dart';
import '../report.dart';
import '../strings.dart';
import '../theme.dart';

/// One recording in the review list and where its analysis stands.
class Call {
  Call(this.audio);

  final AudioInput audio;
  Analysis? result;
  ApiException? error;
  bool running = false;

  bool get waiting => !running && result == null && error == null;
}

/// Review order: the calls with the most flagged time first, then those not analysed yet, as added.
List<Call> ordered(List<Call> calls) {
  final done = calls.where((c) => c.result != null).toList()
    ..sort((a, b) => angrySeconds(b.result!).compareTo(angrySeconds(a.result!)));
  return [...done, ...calls.where((c) => c.result == null)];
}

class CallList extends StatelessWidget {
  const CallList({super.key, required this.calls, required this.selected, required this.onSelect});

  final List<Call> calls;
  final Call selected;
  final void Function(Call) onSelect;

  @override
  Widget build(BuildContext context) {
    final analysed = calls.where((c) => c.result != null).length;
    return Panel(
      title: context.tr('Calls to review', 'المكالمات للمراجعة'),
      trailing: Text(
        context.tr(
          '$analysed of ${calls.length} analysed · most flagged first',
          'تم تحليل $analysed من ${calls.length} · الأكثر رصدًا أولًا',
        ),
        style: const TextStyle(color: Palette.muted, fontSize: 12),
      ),
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxHeight: 280),
        child: SingleChildScrollView(child: Column(children: [for (final c in ordered(calls)) _row(context, c)])),
      ),
    );
  }

  Widget _row(BuildContext context, Call c) {
    final on = c == selected;
    final r = c.result;
    final Widget state;
    if (r != null) {
      final flagged = r.moments.isNotEmpty;
      state = Text(
        flagged
            ? '${context.emotionName(r.flagLabel)} ${clock(angrySeconds(r))}'
            : (r.uncertain ? context.tr('Uncertain', 'غير مؤكد') : context.emotionName(r.label)),
        style: TextStyle(
          color: flagged ? Palette.danger : Palette.muted,
          fontSize: 13,
          fontWeight: flagged ? FontWeight.w700 : FontWeight.w500,
        ),
      );
    } else if (c.error != null) {
      state = Text(context.tr('Failed', 'فشل'), style: const TextStyle(color: Palette.danger, fontSize: 13));
    } else {
      state = Text(
        c.running ? context.tr('Analysing…', 'جارٍ التحليل…') : context.tr('Waiting', 'في الانتظار'),
        style: const TextStyle(color: Palette.faint, fontSize: 13),
      );
    }
    final flagged = r != null && r.moments.isNotEmpty;
    return Padding(
      padding: const EdgeInsets.only(bottom: 6),
      child: Material(
        color: on ? Palette.accent.withValues(alpha: 0.10) : Palette.surface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(10),
          side: BorderSide(color: on ? Palette.accent : Palette.border),
        ),
        child: InkWell(
          borderRadius: BorderRadius.circular(10),
          onTap: () => onSelect(c),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
            child: Row(
              children: [
                Icon(
                  c.error != null
                      ? Icons.error_outline_rounded
                      : flagged
                      ? Emotion.of(r.flagLabel).icon
                      : Icons.audio_file_rounded,
                  size: 18,
                  color: c.error != null || flagged ? Palette.danger : Palette.muted,
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Text(c.audio.name, overflow: TextOverflow.ellipsis, style: const TextStyle(fontWeight: FontWeight.w600)),
                ),
                const SizedBox(width: 12),
                state,
              ],
            ),
          ),
        ),
      ),
    );
  }
}
