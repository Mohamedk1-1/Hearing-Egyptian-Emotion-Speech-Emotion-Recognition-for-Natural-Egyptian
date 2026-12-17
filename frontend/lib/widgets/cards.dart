import 'package:material_ui/material_ui.dart';

import '../api.dart';
import '../theme.dart';

/// Lays children out in equal columns, or stacked on narrow screens.
class Columns extends StatelessWidget {
  const Columns({super.key, required this.children, this.minWidth = 260, this.gap = 16});

  final List<Widget> children;
  final double minWidth;
  final double gap;

  @override
  Widget build(BuildContext context) {
    return LayoutBuilder(
      builder: (context, box) {
        if (box.maxWidth < minWidth * children.length + gap * (children.length - 1)) {
          return Column(
            children: [
              for (var i = 0; i < children.length; i++) ...[if (i > 0) SizedBox(height: gap), children[i]],
            ],
          );
        }
        return IntrinsicHeight(
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              for (var i = 0; i < children.length; i++) ...[if (i > 0) SizedBox(width: gap), Expanded(child: children[i])],
            ],
          ),
        );
      },
    );
  }
}

class StatCard extends StatelessWidget {
  const StatCard({
    super.key,
    required this.label,
    required this.value,
    required this.caption,
    this.icon,
    this.color,
    this.tint,
    this.child,
  });

  final String label;
  final String value;
  final String caption;
  final IconData? icon;
  final Color? color;
  final Color? tint;
  final Widget? child;

  @override
  Widget build(BuildContext context) {
    return Panel(
      tint: tint,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            label.toUpperCase(),
            style: const TextStyle(color: Palette.muted, fontSize: 11, letterSpacing: 1.1, fontWeight: FontWeight.w600),
          ),
          const SizedBox(height: 14),
          Row(
            children: [
              if (icon != null) ...[
                Container(
                  padding: const EdgeInsets.all(8),
                  decoration: BoxDecoration(
                    color: (color ?? Palette.accent).withValues(alpha: 0.15),
                    borderRadius: BorderRadius.circular(10),
                  ),
                  child: Icon(icon, color: color ?? Palette.accent, size: 24),
                ),
                const SizedBox(width: 12),
              ],
              Flexible(
                child: Text(
                  value,
                  overflow: TextOverflow.ellipsis,
                  style: TextStyle(fontSize: 28, fontWeight: FontWeight.w800, color: color ?? Palette.text, height: 1.1),
                ),
              ),
            ],
          ),
          const SizedBox(height: 10),
          Text(caption, style: const TextStyle(color: Palette.muted, fontSize: 13)),
          if (child != null) ...[const SizedBox(height: 14), child!],
        ],
      ),
    );
  }
}

/// Share of the recording each emotion wins, as one stacked bar.
class MixBar extends StatelessWidget {
  const MixBar({super.key, required this.mix});

  final Map<String, double> mix;

  @override
  Widget build(BuildContext context) {
    final parts = mix.entries.where((e) => e.value > 0).toList()..sort((a, b) => b.value.compareTo(a.value));
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        ClipRRect(
          borderRadius: BorderRadius.circular(6),
          child: SizedBox(
            height: 12,
            child: Row(
              children: [
                for (final p in parts)
                  Expanded(
                    flex: (p.value * 1000).round().clamp(1, 1000),
                    child: Tooltip(
                      message: '${Emotion.of(p.key).name} ${percent(p.value)}',
                      child: Container(color: Emotion.of(p.key).color),
                    ),
                  ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 10),
        Wrap(
          spacing: 14,
          runSpacing: 6,
          children: [for (final p in parts) _Dot(color: Emotion.of(p.key).color, text: '${Emotion.of(p.key).name} ${percent(p.value)}')],
        ),
      ],
    );
  }
}

class _Dot extends StatelessWidget {
  const _Dot({required this.color, required this.text});
  final Color color;
  final String text;

  @override
  Widget build(BuildContext context) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: 9,
          height: 9,
          decoration: BoxDecoration(color: color, shape: BoxShape.circle),
        ),
        const SizedBox(width: 6),
        Text(text, style: const TextStyle(color: Palette.muted, fontSize: 12)),
      ],
    );
  }
}

class Legend extends StatelessWidget {
  const Legend({super.key, required this.labels});
  final List<String> labels;

  @override
  Widget build(BuildContext context) {
    return Wrap(
      spacing: 14,
      runSpacing: 6,
      children: [for (final l in labels) _Dot(color: Emotion.of(l).color, text: Emotion.of(l).name)],
    );
  }
}

/// Whole-recording probabilities, highest first.
class ProbabilityBars extends StatelessWidget {
  const ProbabilityBars({super.key, required this.probabilities});

  final Map<String, double> probabilities;

  @override
  Widget build(BuildContext context) {
    final rows = probabilities.entries.toList()..sort((a, b) => b.value.compareTo(a.value));
    return Column(
      children: [
        for (final r in rows)
          Padding(
            padding: const EdgeInsets.symmetric(vertical: 7),
            child: Row(
              children: [
                Icon(Emotion.of(r.key).icon, size: 18, color: Emotion.of(r.key).color),
                const SizedBox(width: 10),
                SizedBox(width: 92, child: Text(Emotion.of(r.key).name, style: const TextStyle(fontSize: 13))),
                Expanded(
                  child: TweenAnimationBuilder<double>(
                    tween: Tween(begin: 0, end: r.value),
                    duration: const Duration(milliseconds: 700),
                    curve: Curves.easeOutCubic,
                    builder: (context, v, _) => ClipRRect(
                      borderRadius: BorderRadius.circular(5),
                      child: LinearProgressIndicator(
                        value: v,
                        minHeight: 9,
                        backgroundColor: Palette.surfaceHigh,
                        valueColor: AlwaysStoppedAnimation(Emotion.of(r.key).color),
                      ),
                    ),
                  ),
                ),
                SizedBox(
                  width: 52,
                  child: Text(
                    percent(r.value),
                    textAlign: TextAlign.right,
                    style: const TextStyle(fontWeight: FontWeight.w600),
                  ),
                ),
              ],
            ),
          ),
      ],
    );
  }
}

/// The flagged (angry) moments with a play button each.
class MomentsList extends StatelessWidget {
  const MomentsList({super.key, required this.analysis, required this.onPlay});

  final Analysis analysis;
  final void Function(double start) onPlay;

  @override
  Widget build(BuildContext context) {
    final e = Emotion.of(analysis.flagLabel);
    if (analysis.moments.isEmpty) {
      return Row(
        children: [
          const Icon(Icons.check_circle_rounded, color: Palette.ok),
          const SizedBox(width: 10),
          Expanded(
            child: Text('No ${e.name.toLowerCase()} moment found in this recording.', style: const TextStyle(color: Palette.muted)),
          ),
        ],
      );
    }
    return Column(
      children: [
        for (final m in analysis.moments)
          Container(
            margin: const EdgeInsets.only(bottom: 8),
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
            decoration: BoxDecoration(
              color: Palette.danger.withValues(alpha: 0.08),
              borderRadius: BorderRadius.circular(10),
              border: Border.all(color: Palette.danger.withValues(alpha: 0.35)),
            ),
            child: Row(
              children: [
                Icon(e.icon, color: e.color, size: 20),
                const SizedBox(width: 10),
                Expanded(
                  child: Text(
                    '${clock(m.start)} – ${clock(m.end)}',
                    style: const TextStyle(fontWeight: FontWeight.w700, fontFeatures: [FontFeature.tabularFigures()]),
                  ),
                ),
                Text('peak ${percent(m.peak)}', style: const TextStyle(color: Palette.muted, fontSize: 13)),
                const SizedBox(width: 8),
                IconButton(
                  tooltip: 'Play this moment',
                  onPressed: () => onPlay(m.start),
                  icon: const Icon(Icons.play_arrow_rounded),
                  color: Palette.text,
                ),
              ],
            ),
          ),
      ],
    );
  }
}

/// Every 2 s window as a table row.
class SegmentsTable extends StatelessWidget {
  const SegmentsTable({super.key, required this.analysis, required this.onPlay});

  final Analysis analysis;
  final void Function(double start) onPlay;

  @override
  Widget build(BuildContext context) {
    const head = TextStyle(color: Palette.muted, fontSize: 12, fontWeight: FontWeight.w600);
    return Column(
      children: [
        const Padding(
          padding: EdgeInsets.symmetric(horizontal: 8, vertical: 6),
          child: Row(
            children: [
              SizedBox(width: 120, child: Text('TIME', style: head)),
              SizedBox(width: 150, child: Text('EMOTION', style: head)),
              Expanded(child: Text('CONFIDENCE', style: head)),
              SizedBox(width: 40),
            ],
          ),
        ),
        const Divider(height: 1),
        for (final s in analysis.timeline)
          InkWell(
            onTap: () => onPlay(s.start),
            borderRadius: BorderRadius.circular(8),
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 8, vertical: 7),
              child: Row(
                children: [
                  SizedBox(
                    width: 120,
                    child: Text(
                      '${clock(s.start)} – ${clock(s.end)}',
                      style: const TextStyle(fontSize: 13, fontFeatures: [FontFeature.tabularFigures()]),
                    ),
                  ),
                  SizedBox(width: 150, child: EmotionChip(label: s.emotion)),
                  Expanded(
                    child: Row(
                      children: [
                        Expanded(
                          child: ClipRRect(
                            borderRadius: BorderRadius.circular(4),
                            child: LinearProgressIndicator(
                              value: s.confidence,
                              minHeight: 6,
                              backgroundColor: Palette.surfaceHigh,
                              valueColor: AlwaysStoppedAnimation(Emotion.of(s.emotion).color),
                            ),
                          ),
                        ),
                        SizedBox(
                          width: 48,
                          child: Text(percent(s.confidence), textAlign: TextAlign.right, style: const TextStyle(fontSize: 13)),
                        ),
                      ],
                    ),
                  ),
                  const SizedBox(width: 40, child: Icon(Icons.play_arrow_rounded, size: 18, color: Palette.faint)),
                ],
              ),
            ),
          ),
      ],
    );
  }
}

class EmotionChip extends StatelessWidget {
  const EmotionChip({super.key, required this.label});
  final String label;

  @override
  Widget build(BuildContext context) {
    final e = Emotion.of(label);
    return Align(
      alignment: Alignment.centerLeft,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
        decoration: BoxDecoration(color: e.color.withValues(alpha: 0.14), borderRadius: BorderRadius.circular(20)),
        child: Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Icon(e.icon, size: 14, color: e.color),
            const SizedBox(width: 6),
            Text(
              e.name,
              style: TextStyle(color: e.color, fontSize: 12, fontWeight: FontWeight.w600),
            ),
          ],
        ),
      ),
    );
  }
}

/// The empty state: drop, choose or record.
class DropZone extends StatelessWidget {
  const DropZone({super.key, required this.dragging, required this.maxSeconds, required this.onPick, required this.onRecord});

  final bool dragging;
  final int maxSeconds;
  final VoidCallback onPick;
  final VoidCallback onRecord;

  @override
  Widget build(BuildContext context) {
    return AnimatedContainer(
      duration: const Duration(milliseconds: 180),
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 56),
      decoration: BoxDecoration(
        color: dragging ? Palette.accent.withValues(alpha: 0.10) : Palette.surface,
        borderRadius: BorderRadius.circular(20),
        border: Border.all(color: dragging ? Palette.accent : Palette.border, width: dragging ? 2 : 1),
      ),
      child: Column(
        children: [
          Container(
            padding: const EdgeInsets.all(18),
            decoration: BoxDecoration(color: Palette.accent.withValues(alpha: 0.12), shape: BoxShape.circle),
            child: Icon(dragging ? Icons.file_download_rounded : Icons.graphic_eq_rounded, size: 40, color: Palette.accent),
          ),
          const SizedBox(height: 20),
          Text(
            dragging ? 'Drop to analyse' : 'Drop a call recording here',
            textAlign: TextAlign.center,
            style: const TextStyle(fontSize: 22, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 8),
          Text(
            'We score every second of Egyptian Arabic speech and flag the angry moments.',
            textAlign: TextAlign.center,
            style: const TextStyle(color: Palette.muted, fontSize: 14),
          ),
          const SizedBox(height: 28),
          Wrap(
            alignment: WrapAlignment.center,
            spacing: 12,
            runSpacing: 12,
            children: [
              FilledButton.icon(onPressed: onPick, icon: const Icon(Icons.upload_file_rounded), label: const Text('Choose a file')),
              OutlinedButton.icon(onPressed: onRecord, icon: const Icon(Icons.mic_rounded), label: const Text('Record with microphone')),
            ],
          ),
          const SizedBox(height: 18),
          Text(
            'wav, mp3, m4a, ogg or webm · up to ${maxSeconds ~/ 60} minutes',
            style: const TextStyle(color: Palette.faint, fontSize: 12),
          ),
        ],
      ),
    );
  }
}

/// The pulsing microphone shown while recording.
class RecordingPulse extends StatefulWidget {
  const RecordingPulse({super.key, required this.color});
  final Color color;

  @override
  State<RecordingPulse> createState() => _RecordingPulseState();
}

class _RecordingPulseState extends State<RecordingPulse> with SingleTickerProviderStateMixin {
  late final _c = AnimationController(vsync: this, duration: const Duration(milliseconds: 1200))..repeat();

  @override
  void dispose() {
    _c.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return AnimatedBuilder(
      animation: _c,
      // A fixed box as large as the ring gets, so the pulse never changes the panel's height.
      builder: (context, _) => SizedBox.square(
        dimension: 96,
        child: Stack(
          alignment: Alignment.center,
          children: [
            Container(
              width: 56 + 40 * _c.value,
              height: 56 + 40 * _c.value,
              decoration: BoxDecoration(
                shape: BoxShape.circle,
                color: widget.color.withValues(alpha: 0.25 * (1 - _c.value)),
              ),
            ),
            Container(
              width: 56,
              height: 56,
              decoration: BoxDecoration(shape: BoxShape.circle, color: widget.color),
              child: const Icon(Icons.mic_rounded, color: Colors.white, size: 28),
            ),
          ],
        ),
      ),
    );
  }
}
