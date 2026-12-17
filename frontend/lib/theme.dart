import 'package:material_ui/material_ui.dart';

/// Colours and text styles shared by every screen.
class Palette {
  static const background = Color(0xFF0A0E14);
  static const surface = Color(0xFF111722);
  static const surfaceHigh = Color(0xFF172030);
  static const border = Color(0xFF243044);
  static const text = Color(0xFFE7EBF3);
  static const muted = Color(0xFF8C98AC);
  static const faint = Color(0xFF5B677B);
  static const accent = Color(0xFF4F8CFF);
  static const ok = Color(0xFF34D399);
  static const danger = Color(0xFFF25C54);
}

/// How each model label is shown.
class Emotion {
  const Emotion(this.name, this.color, this.icon);
  final String name;
  final Color color;
  final IconData icon;

  static const _known = {
    'neutral': Emotion('Neutral', Color(0xFF9AA6B8), Icons.sentiment_neutral_rounded),
    'low': Emotion('Low energy', Color(0xFF7C8CF8), Icons.bedtime_rounded),
    'angry': Emotion('Angry', Palette.danger, Icons.local_fire_department_rounded),
    'happy': Emotion('Happy', Color(0xFFF7B731), Icons.sentiment_very_satisfied_rounded),
    'surprised': Emotion('Surprised', Color(0xFFE879F9), Icons.auto_awesome_rounded),
    'high': Emotion('High arousal', Palette.danger, Icons.bolt_rounded),
  };

  static Emotion of(String label) =>
      _known[label] ?? Emotion(label.isEmpty ? '?' : label[0].toUpperCase() + label.substring(1), Palette.accent, Icons.graphic_eq_rounded);
}

ThemeData buildTheme() {
  final base = ThemeData(
    useMaterial3: true,
    brightness: Brightness.dark,
    colorScheme: const ColorScheme.dark(
      primary: Palette.accent,
      secondary: Palette.accent,
      surface: Palette.surface,
      error: Palette.danger,
      onSurface: Palette.text,
    ),
    scaffoldBackgroundColor: Palette.background,
    fontFamily: 'Roboto',
  );
  return base.copyWith(
    textTheme: base.textTheme.apply(bodyColor: Palette.text, displayColor: Palette.text),
    dividerColor: Palette.border,
    tooltipTheme: const TooltipThemeData(
      decoration: BoxDecoration(color: Palette.surfaceHigh, borderRadius: BorderRadius.all(Radius.circular(8))),
      textStyle: TextStyle(color: Palette.text, fontSize: 12),
    ),
    filledButtonTheme: FilledButtonThemeData(
      style: FilledButton.styleFrom(
        padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 16),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
        textStyle: const TextStyle(fontWeight: FontWeight.w600, fontSize: 14),
      ),
    ),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: OutlinedButton.styleFrom(
        foregroundColor: Palette.text,
        side: const BorderSide(color: Palette.border),
        padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 16),
        shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(10)),
        textStyle: const TextStyle(fontWeight: FontWeight.w600, fontSize: 14),
      ),
    ),
  );
}

/// 75.4 -> "1:15"
String clock(double seconds) {
  if (seconds.isNaN || seconds.isInfinite || seconds < 0) seconds = 0;
  final s = seconds.round();
  return '${s ~/ 60}:${(s % 60).toString().padLeft(2, '0')}';
}

String percent(double x) => '${(x * 100).round()}%';

/// A rounded panel with an optional title row.
class Panel extends StatelessWidget {
  const Panel({super.key, this.title, this.trailing, required this.child, this.padding = const EdgeInsets.all(20), this.tint});

  final String? title;
  final Widget? trailing;
  final Widget child;
  final EdgeInsets padding;
  final Color? tint;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: padding,
      decoration: BoxDecoration(
        color: tint == null ? Palette.surface : Color.alphaBlend(tint!.withValues(alpha: 0.08), Palette.surface),
        borderRadius: BorderRadius.circular(16),
        border: Border.all(color: tint == null ? Palette.border : tint!.withValues(alpha: 0.45)),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          if (title != null) ...[
            Row(
              children: [
                Expanded(
                  child: Text(title!, style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w700)),
                ),
                ?trailing,
              ],
            ),
            const SizedBox(height: 16),
          ],
          child,
        ],
      ),
    );
  }
}
