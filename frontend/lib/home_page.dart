import 'dart:async';

import 'package:material_ui/material_ui.dart';

import 'api.dart';
import 'browser.dart';
import 'theme.dart';
import 'widgets/cards.dart';
import 'widgets/timeline_chart.dart';

enum Phase { idle, recording, analysing, done, error }

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  final _player = Player();
  final _recorder = Recorder();
  late final DropTarget _drop;

  ModelInfo? _info;
  String? _infoError;
  Phase _phase = Phase.idle;
  AudioInput? _audio;
  Analysis? _result;
  String? _error;
  bool _retryable = true;
  bool _dragging = false;
  bool _showSegments = false;
  final _clock = Stopwatch();
  Timer? _ticker;

  @override
  void initState() {
    super.initState();
    _drop = DropTarget(
      onHover: (on) {
        if (_phase != Phase.recording && _phase != Phase.analysing && on != _dragging) setState(() => _dragging = on);
      },
      onDrop: (audio) {
        if (_phase != Phase.recording && _phase != Phase.analysing) _run(audio);
      },
    );
    _loadInfo();
  }

  @override
  void dispose() {
    _drop.dispose();
    _player.dispose();
    _ticker?.cancel();
    super.dispose();
  }

  Future<void> _loadInfo() async {
    try {
      final info = await fetchInfo();
      setState(() {
        _info = info;
        _infoError = null;
      });
    } catch (e) {
      setState(() => _infoError = e is ApiException ? e.message : 'Could not reach the model server.');
    }
  }

  void _startClock() {
    _clock
      ..reset()
      ..start();
    _ticker?.cancel();
    _ticker = Timer.periodic(const Duration(milliseconds: 250), (_) => setState(() {}));
  }

  void _stopClock() {
    _clock.stop();
    _ticker?.cancel();
  }

  Future<void> _pick() async {
    final audio = await pickAudio();
    if (audio != null) _run(audio);
  }

  Future<void> _record() async {
    try {
      await _recorder.start();
      setState(() {
        _phase = Phase.recording;
        _error = null;
      });
      _startClock();
    } catch (_) {
      setState(() {
        _phase = Phase.error;
        _retryable = false;
        _error = 'The microphone is not available. Allow microphone access in the browser and try again.';
      });
    }
  }

  Future<void> _stopRecording({required bool keep}) async {
    _stopClock();
    final audio = await _recorder.stop(keep: keep);
    if (audio == null) {
      setState(() => _phase = _result == null ? Phase.idle : Phase.done);
      return;
    }
    _run(audio);
  }

  Future<void> _run(AudioInput audio) async {
    _player.load(audio.bytes, audio.mime);
    setState(() {
      _audio = audio;
      _phase = Phase.analysing;
      _error = null;
      _dragging = false;
      _showSegments = false;
    });
    _startClock();
    try {
      final result = await analyse(audio);
      _stopClock();
      setState(() {
        _result = result;
        _phase = Phase.done;
      });
    } catch (e) {
      _stopClock();
      setState(() {
        _phase = Phase.error;
        _error = e is ApiException ? e.message : 'Something went wrong while analysing this file.';
        _retryable = e is! ApiException || e.retryable;
      });
    }
  }

  void _reset() {
    _player.pause();
    setState(() {
      _phase = Phase.idle;
      _audio = null;
      _result = null;
      _error = null;
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      body: SingleChildScrollView(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 1180),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(24, 20, 24, 40),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  _header(),
                  const SizedBox(height: 28),
                  AnimatedSwitcher(duration: const Duration(milliseconds: 250), child: _body()),
                  const SizedBox(height: 32),
                  _footer(),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }

  Widget _header() {
    final ready = _info != null;
    final status = ready
        ? '${_info!.shortName} · ${_info!.deviceLabel} · ready'
        : (_infoError != null ? 'Model server offline' : 'Connecting…');
    final color = ready ? Palette.ok : (_infoError != null ? Palette.danger : Palette.muted);
    return Row(
      children: [
        Container(
          padding: const EdgeInsets.all(10),
          decoration: BoxDecoration(
            gradient: const LinearGradient(colors: [Color(0xFF4F8CFF), Color(0xFF9B6BFF)]),
            borderRadius: BorderRadius.circular(12),
          ),
          child: const Icon(Icons.graphic_eq_rounded, color: Colors.white, size: 24),
        ),
        const SizedBox(width: 14),
        const Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text('Hearing Egyptian Emotion', style: TextStyle(fontSize: 20, fontWeight: FontWeight.w800)),
              SizedBox(height: 2),
              Text('Emotion timeline for Egyptian Arabic calls', style: TextStyle(color: Palette.muted, fontSize: 13)),
            ],
          ),
        ),
        InkWell(
          borderRadius: BorderRadius.circular(20),
          onTap: ready ? _showAbout : (_infoError != null ? _loadInfo : null),
          child: Container(
            padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 7),
            decoration: BoxDecoration(
              color: Palette.surface,
              borderRadius: BorderRadius.circular(20),
              border: Border.all(color: Palette.border),
            ),
            child: Row(
              mainAxisSize: MainAxisSize.min,
              children: [
                Container(
                  width: 8,
                  height: 8,
                  decoration: BoxDecoration(color: color, shape: BoxShape.circle),
                ),
                const SizedBox(width: 8),
                Text(status, style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600)),
                const SizedBox(width: 6),
                Icon(ready ? Icons.info_outline_rounded : Icons.refresh_rounded, size: 15, color: Palette.muted),
              ],
            ),
          ),
        ),
      ],
    );
  }

  Widget _body() {
    switch (_phase) {
      case Phase.idle:
        return DropZone(
          key: const ValueKey('idle'),
          dragging: _dragging,
          maxSeconds: _info?.maxSeconds ?? 300,
          onPick: _pick,
          onRecord: _record,
        );
      case Phase.recording:
        return _recordingPanel();
      case Phase.analysing:
        return _analysingPanel();
      case Phase.error:
        return _errorPanel();
      case Phase.done:
        return _results();
    }
  }

  Widget _recordingPanel() {
    return Panel(
      key: const ValueKey('recording'),
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 48),
      child: Center(
        child: Column(
          children: [
            RecordingPulse(color: Palette.danger),
            const SizedBox(height: 20),
            Text(
              clock(_clock.elapsedMilliseconds / 1000),
              style: const TextStyle(fontSize: 40, fontWeight: FontWeight.w800, fontFeatures: [FontFeature.tabularFigures()]),
            ),
            const SizedBox(height: 6),
            const Text('Recording… speak in Egyptian Arabic', style: TextStyle(color: Palette.muted)),
            const SizedBox(height: 28),
            Wrap(
              spacing: 12,
              runSpacing: 12,
              alignment: WrapAlignment.center,
              children: [
                FilledButton.icon(
                  style: FilledButton.styleFrom(backgroundColor: Palette.danger),
                  onPressed: () => _stopRecording(keep: true),
                  icon: const Icon(Icons.stop_rounded),
                  label: const Text('Stop and analyse'),
                ),
                OutlinedButton(onPressed: () => _stopRecording(keep: false), child: const Text('Cancel')),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _analysingPanel() {
    final secs = _clock.elapsedMilliseconds / 1000;
    return Panel(
      key: const ValueKey('analysing'),
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 48),
      child: Column(
        children: [
          const SizedBox(width: 44, height: 44, child: CircularProgressIndicator(strokeWidth: 3.5)),
          const SizedBox(height: 22),
          Text(
            'Analysing ${_audio?.name ?? 'the recording'}',
            textAlign: TextAlign.center,
            style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
          ),
          const SizedBox(height: 6),
          Text(
            '${_audio?.sizeLabel ?? ''} · ${secs.toStringAsFixed(0)} s · running on the ${_info?.deviceLabel ?? 'CPU'}',
            style: const TextStyle(color: Palette.muted),
          ),
          const SizedBox(height: 22),
          const SizedBox(width: 320, child: LinearProgressIndicator(minHeight: 4, borderRadius: BorderRadius.all(Radius.circular(2)))),
        ],
      ),
    );
  }

  Widget _errorPanel() {
    return Panel(
      key: const ValueKey('error'),
      tint: Palette.danger,
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 40),
      child: Center(
        child: Column(
          children: [
            const Icon(Icons.error_outline_rounded, color: Palette.danger, size: 40),
            const SizedBox(height: 14),
            Text(
              _error ?? 'Something went wrong.',
              textAlign: TextAlign.center,
              style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
            ),
            const SizedBox(height: 22),
            Wrap(
              spacing: 12,
              runSpacing: 12,
              alignment: WrapAlignment.center,
              children: [
                if (_audio != null && _retryable)
                  FilledButton.icon(
                    onPressed: () => _run(_audio!),
                    icon: const Icon(Icons.refresh_rounded),
                    label: const Text('Try again'),
                  ),
                OutlinedButton.icon(
                  onPressed: _reset,
                  icon: const Icon(Icons.upload_file_rounded),
                  label: const Text('Use another recording'),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _results() {
    final r = _result!;
    final top = Emotion.of(r.label);
    final flag = Emotion.of(r.flagLabel);
    final found = r.moments.length;
    return Column(
      key: ValueKey(r),
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        _fileBar(r),
        const SizedBox(height: 16),
        Columns(
          children: [
            StatCard(
              label: 'Overall emotion',
              value: top.name,
              caption: '${percent(r.confidence)} confidence over the whole recording',
              icon: top.icon,
              color: top.color,
            ),
            StatCard(
              label: '${flag.name} moments',
              value: found == 0 ? 'None' : '$found',
              caption: found == 0
                  ? 'Nothing to review in this recording'
                  : 'First at ${clock(r.moments.first.start)} · ${clock(r.moments.fold(0.0, (t, m) => t + m.end - m.start))} in total',
              icon: found == 0 ? Icons.verified_rounded : flag.icon,
              color: found == 0 ? Palette.ok : Palette.danger,
              tint: found == 0 ? null : Palette.danger,
            ),
            StatCard(
              label: 'Emotion mix',
              value: clock(r.duration),
              caption: '${r.timeline.length} segments of 2 s, one per second',
              icon: Icons.timelapse_rounded,
              child: MixBar(mix: r.mix),
            ),
          ],
        ),
        const SizedBox(height: 16),
        Panel(
          title: 'Emotion over time',
          trailing: Legend(labels: r.probabilities.keys.toList()),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              TimelineChart(analysis: r, position: _player.position, onSeek: _player.seek),
              const SizedBox(height: 6),
              Row(
                children: [
                  Container(
                    width: 14,
                    height: 6,
                    decoration: BoxDecoration(color: Palette.danger, borderRadius: BorderRadius.circular(3)),
                  ),
                  const SizedBox(width: 8),
                  Text('${flag.name} moments', style: const TextStyle(color: Palette.muted, fontSize: 12)),
                  const Spacer(),
                  const Text('Bar height = confidence', style: TextStyle(color: Palette.faint, fontSize: 12)),
                ],
              ),
            ],
          ),
        ),
        const SizedBox(height: 16),
        Columns(
          minWidth: 360,
          children: [
            Panel(
              title: 'Whole recording',
              child: ProbabilityBars(probabilities: r.probabilities),
            ),
            Panel(
              title: '${flag.name} moments',
              trailing: found == 0
                  ? null
                  : Text(
                      '$found found',
                      style: const TextStyle(color: Palette.danger, fontWeight: FontWeight.w700),
                    ),
              child: MomentsList(analysis: r, onPlay: _player.seek),
            ),
          ],
        ),
        if (r.transcript.isNotEmpty) ...[
          const SizedBox(height: 16),
          Panel(
            title: 'Transcript',
            child: Directionality(
              textDirection: TextDirection.rtl,
              child: Text(r.transcript, style: const TextStyle(fontSize: 16, height: 1.6)),
            ),
          ),
        ],
        const SizedBox(height: 16),
        Panel(
          title: 'All segments',
          trailing: TextButton.icon(
            onPressed: () => setState(() => _showSegments = !_showSegments),
            icon: Icon(_showSegments ? Icons.expand_less_rounded : Icons.expand_more_rounded),
            label: Text(_showSegments ? 'Hide' : 'Show ${r.timeline.length}'),
          ),
          child: _showSegments
              ? SegmentsTable(analysis: r, onPlay: _player.seek)
              : const Text(
                  'Each segment is 2 s long and starts one second after the previous one. Click a row to play it.',
                  style: TextStyle(color: Palette.muted, fontSize: 13),
                ),
        ),
      ],
    );
  }

  Widget _fileBar(Analysis r) {
    return Panel(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      child: Row(
        children: [
          ValueListenableBuilder<bool>(
            valueListenable: _player.playing,
            builder: (context, playing, _) => IconButton.filled(
              tooltip: playing ? 'Pause' : 'Play',
              onPressed: _player.toggle,
              icon: Icon(playing ? Icons.pause_rounded : Icons.play_arrow_rounded),
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  _audio?.name ?? 'Recording',
                  overflow: TextOverflow.ellipsis,
                  style: const TextStyle(fontWeight: FontWeight.w700),
                ),
                const SizedBox(height: 2),
                ValueListenableBuilder<double>(
                  valueListenable: _player.position,
                  builder: (context, pos, _) => Text(
                    '${clock(pos)} / ${clock(r.duration)} · ${_audio?.sizeLabel ?? ''}',
                    style: const TextStyle(color: Palette.muted, fontSize: 12, fontFeatures: [FontFeature.tabularFigures()]),
                  ),
                ),
              ],
            ),
          ),
          OutlinedButton.icon(onPressed: _pick, icon: const Icon(Icons.upload_file_rounded, size: 18), label: const Text('New file')),
          const SizedBox(width: 8),
          OutlinedButton.icon(onPressed: _record, icon: const Icon(Icons.mic_rounded, size: 18), label: const Text('Record')),
        ],
      ),
    );
  }

  Widget _footer() {
    final t = _info?.test;
    final score = t == null
        ? 'Scores on the Egyptian test set are in the README.'
        : '${t.system}: ${t.uar.toStringAsFixed(2)} five-class UAR on the locked Egyptian test set'
              '${t.ci == null ? '' : ' (95% CI ${t.ci![0].toStringAsFixed(2)}–${t.ci![1].toStringAsFixed(2)})'}'
              ', chance ${t.chance.toStringAsFixed(2)}.';
    return Text(
      'Research prototype · $score The test labels come from emotion2vec+, not from people, '
      'and the test set holds a single angry clip, so angry moments are often missed. Audio stays on this server and is not stored.',
      textAlign: TextAlign.center,
      style: const TextStyle(color: Palette.faint, fontSize: 12, height: 1.5),
    );
  }

  void _showAbout() {
    final i = _info!;
    final t = i.test;
    Widget row(String k, String v) => Padding(
      padding: const EdgeInsets.symmetric(vertical: 6),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SizedBox(
            width: 150,
            child: Text(k, style: const TextStyle(color: Palette.muted)),
          ),
          Expanded(
            child: Text(v, style: const TextStyle(fontWeight: FontWeight.w600)),
          ),
        ],
      ),
    );
    showDialog<void>(
      context: context,
      builder: (context) => AlertDialog(
        backgroundColor: Palette.surface,
        shape: RoundedRectangleBorder(
          borderRadius: BorderRadius.circular(16),
          side: const BorderSide(color: Palette.border),
        ),
        title: const Text('About the model'),
        content: SizedBox(
          width: 480,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              row('System', t?.system ?? i.shortName),
              row('Backbone', i.backbone),
              row('Labels', i.labels.map((l) => Emotion.of(l).name).join(', ')),
              row(
                'Trained on',
                ['ANAD', 'BAVED', ...i.extraData.map((d) => d.toUpperCase()), if (i.trainedOnEgyptian) 'Egyptian train split'].join(', '),
              ),
              if (t != null)
                row('Egyptian test UAR', '${t.uar.toStringAsFixed(3)}${t.ci == null ? '' : '  (95% CI ${t.ci![0]}–${t.ci![1]})'}'),
              row('Text branch', i.textBranch ? 'on (Whisper + MARBERT)' : 'off'),
              row('Runs on', i.deviceLabel),
              row('Longest recording', '${i.maxSeconds ~/ 60} minutes'),
            ],
          ),
        ),
        actions: [TextButton(onPressed: () => Navigator.pop(context), child: const Text('Close'))],
      ),
    );
  }
}
