import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import '../api.dart';
import '../strings.dart';
import '../theme.dart';

/// One bar per second of audio: colour = winning emotion, height = its confidence.
/// Emotional moments sit under the bars as a band, flagged ones in red. Click to play from there.
class TimelineChart extends StatefulWidget {
  const TimelineChart({super.key, required this.analysis, required this.position, required this.onSeek});

  final Analysis analysis;
  final ValueNotifier<double> position;
  final void Function(double seconds) onSeek;

  @override
  State<TimelineChart> createState() => _TimelineChartState();
}

class _TimelineChartState extends State<TimelineChart> with SingleTickerProviderStateMixin {
  static const barsHeight = 190.0;
  static const bandGap = 10.0;
  static const bandHeight = 6.0;
  static const axisHeight = 24.0;

  late final AnimationController _grow = AnimationController(vsync: this, duration: const Duration(milliseconds: 700))..forward();
  int? _hover;

  @override
  void didUpdateWidget(TimelineChart old) {
    super.didUpdateWidget(old);
    if (old.analysis != widget.analysis) _grow.forward(from: 0);
  }

  @override
  void dispose() {
    _grow.dispose();
    super.dispose();
  }

  double get _duration => math.max(widget.analysis.duration, 0.1);

  int? _indexAt(double x, double width) {
    final t = x / width * _duration;
    final rows = widget.analysis.timeline;
    for (var i = rows.length - 1; i >= 0; i--) {
      if (t >= rows[i].start) return i;
    }
    return rows.isEmpty ? null : 0;
  }

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, box) {
        final width = box.maxWidth;
        final rows = widget.analysis.timeline;
        final hovered = _hover == null || _hover! >= rows.length ? null : rows[_hover!];
        return MouseRegion(
          cursor: SystemMouseCursors.click,
          onHover: (e) => setState(() => _hover = _indexAt(e.localPosition.dx, width)),
          onExit: (_) => setState(() => _hover = null),
          child: GestureDetector(
            onTapDown: (e) => widget.onSeek((e.localPosition.dx / width * _duration).clamp(0, _duration)),
            child: Stack(
              clipBehavior: Clip.none,
              children: [
                AnimatedBuilder(
                  animation: Listenable.merge([_grow, widget.position]),
                  builder: (context, _) => CustomPaint(
                    size: Size(width, barsHeight + bandGap + bandHeight + axisHeight),
                    painter: _TimelinePainter(
                      analysis: widget.analysis,
                      grow: Curves.easeOutCubic.transform(_grow.value),
                      position: widget.position.value,
                      hover: _hover,
                    ),
                  ),
                ),
                if (hovered != null) _tooltip(hovered, width),
              ],
            ),
          ),
        );
      },
    );
  }

  Widget _tooltip(Segment s, double width) {
    const w = 190.0;
    final x = (s.start / _duration * width).clamp(0.0, math.max(0.0, width - w)).toDouble();
    final e = Emotion.of(s.emotion);
    final top = s.probabilities.entries.toList()..sort((a, b) => b.value.compareTo(a.value));
    return Positioned(
      left: x,
      top: 0,
      child: IgnorePointer(
        child: Container(
          width: w,
          padding: const EdgeInsets.all(12),
          decoration: BoxDecoration(
            color: Palette.surfaceHigh,
            borderRadius: BorderRadius.circular(10),
            border: Border.all(color: Palette.border),
            boxShadow: const [BoxShadow(color: Color(0x26000000), blurRadius: 16, offset: Offset(0, 6))],
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              Text('${clock(s.start)} – ${clock(s.end)}', style: const TextStyle(color: Palette.muted, fontSize: 12)),
              const SizedBox(height: 4),
              Row(
                children: [
                  Icon(e.icon, color: e.color, size: 18),
                  const SizedBox(width: 6),
                  Text(
                    context.emotionName(s.emotion),
                    style: TextStyle(color: e.color, fontWeight: FontWeight.w700),
                  ),
                  const Spacer(),
                  Text(percent(s.confidence), style: const TextStyle(fontWeight: FontWeight.w700)),
                ],
              ),
              const SizedBox(height: 8),
              for (final p in top.skip(1).take(2))
                Padding(
                  padding: const EdgeInsets.only(top: 2),
                  child: Text('${context.emotionName(p.key)}  ${percent(p.value)}', style: const TextStyle(color: Palette.muted, fontSize: 12)),
                ),
              const SizedBox(height: 6),
              Text(context.tr('Click to play from here', 'اضغط للتشغيل من هنا'), style: const TextStyle(color: Palette.faint, fontSize: 11)),
            ],
          ),
        ),
      ),
    );
  }
}

class _TimelinePainter extends CustomPainter {
  _TimelinePainter({required this.analysis, required this.grow, required this.position, required this.hover});

  final Analysis analysis;
  final double grow;
  final double position;
  final int? hover;

  static const h = _TimelineChartState.barsHeight;

  @override
  void paint(Canvas canvas, Size size) {
    final duration = math.max(analysis.duration, 0.1);
    double x(double t) => t / duration * size.width;

    // Guides at 50% and 100% confidence.
    final guide = Paint()
      ..color = Palette.border.withValues(alpha: 0.6)
      ..strokeWidth = 1;
    for (final f in [0.5, 1.0]) {
      final y = h - f * h;
      for (var dx = 0.0; dx < size.width; dx += 8) {
        canvas.drawLine(Offset(dx, y), Offset(math.min(dx + 4, size.width), y), guide);
      }
    }
    canvas.drawLine(Offset(0, h), Offset(size.width, h), Paint()..color = Palette.border);

    final rows = analysis.timeline;
    // Each bar spans one hop (the gap between window starts), so the last one is as wide as the rest.
    final hop = rows.length > 1 ? rows[1].start - rows[0].start : (rows.isEmpty ? 1.0 : rows[0].end - rows[0].start);
    for (var i = 0; i < rows.length; i++) {
      final s = rows[i];
      final next = i + 1 < rows.length ? rows[i + 1].start : s.start + hop;
      final left = x(s.start);
      final right = x(math.min(next, duration));
      final gap = math.min(2.0, (right - left) * 0.2);
      final height = math.max(0.06, s.confidence) * h * grow;
      final color = Emotion.of(s.emotion).color;
      final rect = RRect.fromRectAndCorners(
        Rect.fromLTRB(left + gap / 2, h - height, math.max(left + gap / 2 + 1, right - gap / 2), h),
        topLeft: const Radius.circular(3),
        topRight: const Radius.circular(3),
      );
      final dim = hover != null && hover != i;
      canvas.drawRRect(rect, Paint()..color = color.withValues(alpha: dim ? 0.45 : 0.9));
      if (hover == i) {
        canvas.drawRRect(
          rect,
          Paint()
            ..color = Palette.text
            ..style = PaintingStyle.stroke
            ..strokeWidth = 1.5,
        );
      }
    }

    // Emotional moments, the flagged ones painted last so they stay on top.
    final bandTop = h + _TimelineChartState.bandGap;
    canvas.drawRRect(
      RRect.fromRectAndRadius(Rect.fromLTWH(0, bandTop, size.width, _TimelineChartState.bandHeight), const Radius.circular(3)),
      Paint()..color = Palette.surfaceHigh,
    );
    for (final m in analysis.highlights) {
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTRB(x(m.start), bandTop, math.max(x(m.start) + 3, x(m.end)), bandTop + _TimelineChartState.bandHeight),
          const Radius.circular(3),
        ),
        Paint()..color = Emotion.of(m.emotion).color,
      );
    }
    for (final m in analysis.moments) {
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTRB(x(m.start), bandTop, math.max(x(m.start) + 3, x(m.end)), bandTop + _TimelineChartState.bandHeight),
          const Radius.circular(3),
        ),
        Paint()..color = Palette.danger,
      );
    }

    // Time axis.
    final axisTop = bandTop + _TimelineChartState.bandHeight + 8;
    final step = _niceStep(duration, size.width);
    for (var t = 0.0; t <= duration + 1e-6; t += step) {
      final tp = TextPainter(
        text: TextSpan(
          text: clock(t),
          style: const TextStyle(color: Palette.faint, fontSize: 11),
        ),
        textDirection: TextDirection.ltr,
      )..layout();
      final dx = (x(t) - tp.width / 2).clamp(0.0, size.width - tp.width);
      tp.paint(canvas, Offset(dx, axisTop));
    }

    // Playhead.
    if (position > 0) {
      final px = x(math.min(position, duration));
      canvas.drawLine(
        Offset(px, 0),
        Offset(px, bandTop + _TimelineChartState.bandHeight),
        Paint()
          ..color = Palette.text
          ..strokeWidth = 2,
      );
      canvas.drawCircle(Offset(px, 0), 4, Paint()..color = Palette.text);
    }
  }

  static double _niceStep(double duration, double width) {
    final maxLabels = math.max(2, width ~/ 70);
    for (final s in [1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0]) {
      if (duration / s <= maxLabels) return s;
    }
    return 300;
  }

  @override
  bool shouldRepaint(_TimelinePainter old) =>
      old.grow != grow || old.position != position || old.hover != hover || old.analysis != analysis;
}
