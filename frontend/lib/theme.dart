import 'package:material_ui/material_ui.dart';

/// Colours and text styles shared by every screen.
class Palette {
  static const background = Color(0xFFF4F7F7);
  static const surface = Color(0xFFFFFFFF);
  static const surfaceHigh = Color(0xFFEAF0F1);
  static const border = Color(0xFFD8E2E4);
  static const text = Color(0xFF14262B);
  static const muted = Color(0xFF4F636A);
  static const faint = Color(0xFF66777D);
  static const accent = Color(0xFF0F766E);
  static const ok = Color(0xFF15803D);
  static const danger = Color(0xFFC62828);
}

/// How each model label is shown.
class Emotion {
  const Emotion(this.name, this.color, this.icon);
  final String name;
  final Color color;
  final IconData icon;

  static const _known = {
    'neutral': Emotion('Neutral', Color(0xFF64748B), Icons.sentiment_neutral_rounded),
    'low': Emotion('Low energy', Color(0xFF4F5BD5), Icons.bedtime_rounded),
    'angry': Emotion('Angry', Palette.danger, Icons.local_fire_department_rounded),
    'happy': Emotion('Happy', Color(0xFFB45309), Icons.sentiment_very_satisfied_rounded),
    'surprised': Emotion('Surprised', Color(0xFFA21CAF), Icons.auto_awesome_rounded),
    'high': Emotion('High arousal', Palette.danger, Icons.bolt_rounded),
  };

  static Emotion of(String label) =>
      _known[label] ?? Emotion(label.isEmpty ? '?' : label[0].toUpperCase() + label.substring(1), Palette.accent, Icons.graphic_eq_rounded);
}

ThemeData buildTheme() {
  final base = ThemeData(
    useMaterial3: true,
    brightness: Brightness.light,
    colorScheme: const ColorScheme.light(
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
            // Wraps, so a long legend or button moves under the title on a phone.
            SizedBox(
              width: double.infinity,
              child: Wrap(
                alignment: WrapAlignment.spaceBetween,
                crossAxisAlignment: WrapCrossAlignment.center,
                spacing: 16,
                runSpacing: 8,
                children: [
                  Text(title!, style: const TextStyle(fontSize: 15, fontWeight: FontWeight.w700)),
                  ?trailing,
                ],
              ),
            ),
            const SizedBox(height: 16),
          ],
          child,
        ],
      ),
    );
  }
}
