import 'api.dart';
import 'theme.dart';

/// Total length of the flagged moments, the number a supervisor sorts calls by.
double angrySeconds(Analysis a) => a.moments.fold(0.0, (total, m) => total + m.end - m.start);

/// One CSV cell. Quoted when needed, and never starting a spreadsheet formula (file names are user input).
String csvCell(String value) {
  var v = value;
  if (v.startsWith(RegExp(r'[=+\-@\t\r]'))) v = "'$v";
  return v.contains(RegExp(r'[",\r\n]')) ? '"${v.replaceAll('"', '""')}"' : v;
}

/// One row per analysed call. The leading byte-order mark makes Excel read Arabic file names correctly.
String reportCsv(List<(String, Analysis)> calls) {
  final rows = [
    ['file', 'duration_seconds', 'overall_emotion', 'confidence', 'uncertain', 'flagged_emotion', 'flagged_moments', 'flagged_seconds', 'flagged_times', 'other_emotional_moments'],
    for (final (name, a) in calls)
      [
        name,
        a.duration.toStringAsFixed(2),
        a.label,
        a.confidence.toStringAsFixed(3),
        a.uncertain ? 'yes' : 'no',
        a.flagLabel,
        '${a.moments.length}',
        angrySeconds(a).toStringAsFixed(1),
        a.moments.map((m) => '${clock(m.start)}-${clock(m.end)}').join('; '),
        a.highlights.map((h) => '${h.emotion} ${clock(h.start)}-${clock(h.end)}').join('; '),
      ],
  ];
  return '\uFEFF${rows.map((r) => r.map(csvCell).join(',')).join('\r\n')}\r\n';
}
