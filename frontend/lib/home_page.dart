import 'dart:async';

import 'package:material_ui/material_ui.dart';

import 'api.dart';
import 'browser.dart';
import 'report.dart';
import 'strings.dart';
import 'theme.dart';
import 'widgets/call_list.dart';
import 'widgets/cards.dart';
import 'widgets/timeline_chart.dart';

/// Below this width the page is laid out for a phone.
const _phone = 600.0;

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
  ApiException? _infoError;
  final List<Call> _calls = [];
  Call? _selected;
  bool _analysing = false;
  bool _recording = false;
  bool _micFailed = false;
  bool _dragging = false;
  bool _showSegments = false;
  final _recordClock = Stopwatch();
  final _analyseClock = Stopwatch();

  /// Where the browser model is (see [analyse]); null when a server runs the model.
  (String, double)? _progress;
  late final Timer _ticker;

  @override
  void initState() {
    super.initState();
    _drop = DropTarget(
      onHover: (on) {
        if (!_recording && on != _dragging) setState(() => _dragging = on);
      },
      onDrop: (audios) {
        if (!_recording) _add(audios);
      },
    );
    // Redraws the running timers.
    _ticker = Timer.periodic(const Duration(milliseconds: 250), (_) {
      if (_recordClock.isRunning || _analyseClock.isRunning) setState(() {});
    });
    _loadInfo();
  }

  @override
  void dispose() {
    _drop.dispose();
    _player.dispose();
    _ticker.cancel();
    super.dispose();
  }

  Future<void> _loadInfo() async {
    try {
      final info = await fetchInfo();
      if (!mounted) return;
      setState(() {
        _info = info;
        _infoError = null;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _infoError = e is ApiException ? e : ApiException('Could not reach the model server.', unreachable: true));
    }
  }

  Future<void> _pick() async {
    final audios = await pickAudios();
    if (mounted) _add(audios);
  }

  /// Queues recordings. The first of the new ones is shown; the rest wait their turn.
  void _add(List<AudioInput> audios) {
    if (audios.isEmpty) return;
    final added = [for (final a in audios) Call(a)];
    setState(() {
      _calls.addAll(added);
      _micFailed = false;
      _dragging = false;
    });
    _select(added.first);
    _analyseNext();
  }

  void _select(Call call) {
    _player.load(call.audio.bytes, call.audio.mime);
    setState(() {
      _selected = call;
      _showSegments = false;
    });
  }

  /// Analyses the waiting calls one at a time, so a batch does not overload the server.
  Future<void> _analyseNext() async {
    if (_analysing) return;
    _analysing = true;
    while (mounted) {
      final waiting = _calls.where((c) => c.waiting);
      if (waiting.isEmpty) break;
      // The call on screen goes first.
      final call = _selected != null && _selected!.waiting ? _selected! : waiting.first;
      setState(() => call.running = true);
      _analyseClock
        ..reset()
        ..start();
      try {
        _progress = null;
        call.result = await analyse(call.audio, onProgress: (stage, value) => _progress = (stage, value));
      } catch (e) {
        call.error = e is ApiException ? e : ApiException('Something went wrong while analysing this file.', retryable: true);
      }
      _analyseClock.stop();
      call.running = false;
      if (mounted) setState(() {});
    }
    _analysing = false;
  }

  void _retry(Call call) {
    setState(() => call.error = null);
    _analyseNext();
  }

  Future<void> _record() async {
    try {
      await _recorder.start();
      _player.pause();
      setState(() {
        _recording = true;
        _micFailed = false;
      });
      _recordClock
        ..reset()
        ..start();
    } catch (_) {
      setState(() => _micFailed = true);
    }
  }

  Future<void> _stopRecording({required bool keep}) async {
    _recordClock.stop();
    final audio = await _recorder.stop(keep: keep);
    if (!mounted) return;
    setState(() => _recording = false);
    if (audio != null) _add([audio]);
  }

  /// Empties the list. A request already on its way finishes and its call is simply no longer shown.
  void _reset() {
    _player.pause();
    setState(() {
      _calls.clear();
      _selected = null;
      _micFailed = false;
    });
  }

  void _export() {
    final done = [
      for (final c in ordered(_calls))
        if (c.result != null) (c.audio.name, c.result!),
    ];
    if (done.isNotEmpty) downloadText('emotion-report.csv', reportCsv(done));
  }

  @override
  Widget build(BuildContext context) {
    final narrow = MediaQuery.sizeOf(context).width < _phone;
    return Scaffold(
      body: SingleChildScrollView(
        child: Center(
          child: ConstrainedBox(
            constraints: const BoxConstraints(maxWidth: 1180),
            child: Padding(
              padding: EdgeInsets.fromLTRB(narrow ? 12 : 24, narrow ? 14 : 20, narrow ? 12 : 24, 40),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  _header(narrow),
                  SizedBox(height: narrow ? 18 : 28),
                  if (_micFailed) ...[_micWarning(), const SizedBox(height: 16)],
                  ..._body(),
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

  Widget _header(bool narrow) {
    final ready = _info != null;
    final status = ready
        ? '${_info!.shortName} · ${_info!.deviceLabel} · ${context.tr('ready', 'جاهز')}'
        : (_infoError != null ? context.tr('Model server offline', 'خادم النموذج غير متصل') : context.tr('Connecting…', 'جارٍ الاتصال…'));
    final color = ready ? Palette.ok : (_infoError != null ? Palette.danger : Palette.muted);
    return Row(
      children: [
        Container(
          padding: EdgeInsets.all(narrow ? 8 : 10),
          decoration: BoxDecoration(color: Palette.accent, borderRadius: BorderRadius.circular(12)),
          child: Icon(Icons.graphic_eq_rounded, color: Colors.white, size: narrow ? 20 : 24),
        ),
        SizedBox(width: narrow ? 10 : 14),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                context.tr('Hearing Egyptian Emotion', 'سماع المشاعر المصرية'),
                style: TextStyle(fontSize: narrow ? 16 : 20, fontWeight: FontWeight.w800),
              ),
              if (!narrow) ...[
                const SizedBox(height: 2),
                Text(
                  context.tr('Emotion timeline for Egyptian Arabic calls', 'المسار الزمني للانفعالات في المكالمات المصرية'),
                  style: const TextStyle(color: Palette.muted, fontSize: 13),
                ),
              ],
            ],
          ),
        ),
        const SizedBox(width: 8),
        TextButton(
          onPressed: LanguageScope.maybeOf(context)?.toggle,
          // Each button is written in the language it switches to.
          child: Text(context.arabic ? 'English' : 'العربية', style: const TextStyle(fontWeight: FontWeight.w700)),
        ),
        const SizedBox(width: 6),
        Tooltip(
          message: status,
          child: InkWell(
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
                  if (!narrow) ...[
                    const SizedBox(width: 8),
                    Text(status, style: const TextStyle(fontSize: 12, fontWeight: FontWeight.w600)),
                  ],
                  const SizedBox(width: 6),
                  Icon(ready ? Icons.info_outline_rounded : Icons.refresh_rounded, size: 15, color: Palette.muted),
                ],
              ),
            ),
          ),
        ),
      ],
    );
  }

  List<Widget> _body() {
    if (_recording) return [_recordingPanel()];
    final call = _selected;
    if (call == null) {
      return [
        DropZone(dragging: _dragging, maxSeconds: _info?.maxSeconds ?? 300, onPick: _pick, onRecord: _record),
      ];
    }
    return [
      _toolbar(call),
      const SizedBox(height: 16),
      if (_calls.length > 1) ...[CallList(calls: _calls, selected: call, onSelect: _select), const SizedBox(height: 16)],
      if (call.result != null) _results(call.result!) else if (call.error != null) _errorPanel(call) else _waitingPanel(call),
    ];
  }

  Widget _micWarning() {
    return Panel(
      tint: Palette.danger,
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      child: Row(
        children: [
          const Icon(Icons.mic_off_rounded, color: Palette.danger),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              context.tr(
                'The microphone is not available. Allow microphone access in the browser and try again.',
                'الميكروفون غير متاح. اسمح للمتصفح باستخدام الميكروفون ثم حاول مرة أخرى.',
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _recordingPanel() {
    return Panel(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 48),
      child: SizedBox(
        width: double.infinity,
        child: Column(
          children: [
            const RecordingPulse(color: Palette.danger),
            const SizedBox(height: 20),
            Text(
              clock(_recordClock.elapsedMilliseconds / 1000),
              style: const TextStyle(fontSize: 40, fontWeight: FontWeight.w800, fontFeatures: [FontFeature.tabularFigures()]),
            ),
            const SizedBox(height: 6),
            Text(
              context.tr('Recording… speak in Egyptian Arabic', 'جارٍ التسجيل… تحدث بالعامية المصرية'),
              textAlign: TextAlign.center,
              style: const TextStyle(color: Palette.muted),
            ),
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
                  label: Text(context.tr('Stop and analyse', 'إيقاف وتحليل')),
                ),
                OutlinedButton(onPressed: () => _stopRecording(keep: false), child: Text(context.tr('Cancel', 'إلغاء'))),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _waitingPanel(Call call) {
    final secs = _analyseClock.elapsedMilliseconds / 1000;
    return Panel(
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 48),
      child: SizedBox(
        width: double.infinity,
        child: Column(
          children: [
            SizedBox(
              width: 44,
              height: 44,
              child: CircularProgressIndicator(strokeWidth: 3.5, value: call.running && (_progress?.$2 ?? 0) > 0 ? _progress!.$2 : null),
            ),
            const SizedBox(height: 22),
            Text(
              call.running
                  ? context.tr('Analysing ${call.audio.name}', 'جارٍ تحليل ${call.audio.name}')
                  : context.tr('${call.audio.name} is waiting its turn', '${call.audio.name} في قائمة الانتظار'),
              textAlign: TextAlign.center,
              style: const TextStyle(fontSize: 18, fontWeight: FontWeight.w700),
            ),
            if (call.running) ...[
              const SizedBox(height: 6),
              Text(
                '${call.audio.sizeLabel} · ${secs.toStringAsFixed(0)} s · ${_info?.deviceLabel ?? 'CPU'}',
                textDirection: TextDirection.ltr,
                style: const TextStyle(color: Palette.muted),
              ),
              if (_progress case (final stage, final value)) ...[
                const SizedBox(height: 6),
                Text(
                  switch (stage) {
                    'download' => context.tr(
                      'Downloading the model: ${percent(value)}. This happens once on this device.',
                      'جارٍ تنزيل النموذج: ${percent(value)}. يحدث هذا مرة واحدة على هذا الجهاز.',
                    ),
                    'start' => context.tr('Starting the model…', 'جارٍ تشغيل النموذج…'),
                    _ => context.tr('Listening: ${percent(value)}', 'جارٍ الاستماع: ${percent(value)}'),
                  },
                  textAlign: TextAlign.center,
                  style: const TextStyle(color: Palette.muted),
                ),
              ],
            ],
          ],
        ),
      ),
    );
  }

  Widget _errorPanel(Call call) {
    final error = call.error!;
    return Panel(
      tint: Palette.danger,
      padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 40),
      child: SizedBox(
        width: double.infinity,
        child: Column(
          children: [
            const Icon(Icons.error_outline_rounded, color: Palette.danger, size: 40),
            const SizedBox(height: 14),
            Text(
              error.unreachable
                  ? context.tr(error.message, 'تعذر الوصول إلى خادم النموذج. هل هو قيد التشغيل؟')
                  // Other messages come from the server, which answers in English.
                  : error.message,
              textAlign: TextAlign.center,
              style: const TextStyle(fontSize: 16, fontWeight: FontWeight.w600),
            ),
            if (error.retryable) ...[
              const SizedBox(height: 22),
              FilledButton.icon(
                onPressed: () => _retry(call),
                icon: const Icon(Icons.refresh_rounded),
                label: Text(context.tr('Try again', 'حاول مرة أخرى')),
              ),
            ],
          ],
        ),
      ),
    );
  }

  Widget _results(Analysis r) {
    final top = Emotion.of(r.label);
    final topName = context.emotionName(r.label);
    final flag = Emotion.of(r.flagLabel);
    final flagName = context.emotionName(r.flagLabel);
    final momentsTitle = context.tr('$flagName moments', 'لحظات الانفعال: $flagName');
    final found = r.moments.length;
    return Column(
      key: ValueKey(r),
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Columns(
          children: [
            StatCard(
              label: context.tr('Overall emotion', 'الانفعال العام'),
              value: r.uncertain ? context.tr('Uncertain', 'غير مؤكد') : topName,
              caption: r.uncertain
                  ? context.tr(
                      'Closest is ${topName.toLowerCase()} at ${percent(r.confidence)}. Listen before relying on it.',
                      'الأقرب: $topName بنسبة ${percent(r.confidence)}. استمع قبل الاعتماد على النتيجة.',
                    )
                  : context.tr('${percent(r.confidence)} confidence over the whole recording', 'ثقة ${percent(r.confidence)} على التسجيل كله'),
              icon: r.uncertain ? Icons.help_outline_rounded : top.icon,
              color: r.uncertain ? Palette.muted : top.color,
            ),
            StatCard(
              label: momentsTitle,
              value: found == 0 ? context.tr('None flagged', 'لم يُرصد') : '$found',
              caption: found == 0
                  ? context.tr('The model can miss them. This does not rule one out.', 'قد يفوّتها النموذج، لذا لا يعني ذلك عدم وجودها.')
                  : context.tr(
                      'First at ${clock(r.moments.first.start)} · ${clock(angrySeconds(r))} in total',
                      'الأولى عند ${clock(r.moments.first.start)} · المجموع ${clock(angrySeconds(r))}',
                    ),
              icon: found == 0 ? Icons.hearing_rounded : flag.icon,
              color: found == 0 ? Palette.muted : Palette.danger,
              tint: found == 0 ? null : Palette.danger,
            ),
            StatCard(
              label: context.tr('Emotion mix', 'توزيع الانفعالات'),
              value: clock(r.duration),
              caption: context.tr('${r.timeline.length} segments of 2 s, one per second', '${r.timeline.length} مقطعًا مدة كل منها ثانيتان'),
              icon: Icons.timelapse_rounded,
              child: MixBar(mix: r.mix),
            ),
          ],
        ),
        const SizedBox(height: 16),
        Panel(
          title: context.tr('Emotion over time', 'الانفعال عبر الوقت'),
          trailing: Legend(labels: r.probabilities.keys.toList()),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              // Time runs left to right in both languages, like the player.
              Directionality(
                textDirection: TextDirection.ltr,
                child: TimelineChart(analysis: r, position: _player.position, onSeek: _player.seek),
              ),
              const SizedBox(height: 6),
              Wrap(
                alignment: WrapAlignment.spaceBetween,
                spacing: 16,
                runSpacing: 6,
                children: [
                  Row(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Container(
                        width: 14,
                        height: 6,
                        decoration: BoxDecoration(color: Palette.danger, borderRadius: BorderRadius.circular(3)),
                      ),
                      const SizedBox(width: 8),
                      Text(
                        context.tr('Band: emotional moments, red = $flagName', 'الشريط: اللحظات الانفعالية، الأحمر = $flagName'),
                        style: const TextStyle(color: Palette.muted, fontSize: 12),
                      ),
                    ],
                  ),
                  Text(
                    context.tr('Bar height = confidence', 'ارتفاع العمود = الثقة'),
                    style: const TextStyle(color: Palette.faint, fontSize: 12),
                  ),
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
              title: context.tr('Whole recording', 'التسجيل كله'),
              child: ProbabilityBars(probabilities: r.probabilities),
            ),
            Panel(
              title: context.tr('Emotional moments', 'اللحظات الانفعالية'),
              trailing: found + r.highlights.length == 0
                  ? null
                  : Text(
                      context.tr('${found + r.highlights.length} found', 'العدد: ${found + r.highlights.length}'),
                      style: TextStyle(color: found == 0 ? Palette.muted : Palette.danger, fontWeight: FontWeight.w700),
                    ),
              child: MomentsList(analysis: r, onPlay: _player.seek),
            ),
          ],
        ),
        if (r.transcript.isNotEmpty) ...[
          const SizedBox(height: 16),
          Panel(
            title: context.tr('Transcript', 'النص المكتوب'),
            child: SizedBox(
              width: double.infinity,
              child: Text(r.transcript, textDirection: TextDirection.rtl, style: const TextStyle(fontSize: 16, height: 1.6)),
            ),
          ),
        ],
        const SizedBox(height: 16),
        Panel(
          title: context.tr('All segments', 'كل المقاطع'),
          trailing: TextButton.icon(
            onPressed: () => setState(() => _showSegments = !_showSegments),
            icon: Icon(_showSegments ? Icons.expand_less_rounded : Icons.expand_more_rounded),
            label: Text(_showSegments ? context.tr('Hide', 'إخفاء') : context.tr('Show ${r.timeline.length}', 'عرض ${r.timeline.length}')),
          ),
          child: _showSegments
              ? SegmentsTable(analysis: r, onPlay: _player.seek)
              : Text(
                  context.tr(
                    'Each segment is 2 s long and starts one second after the previous one. Click a row to play it.',
                    'مدة كل مقطع ثانيتان ويبدأ بعد ثانية من سابقه. اضغط على صف لتشغيله.',
                  ),
                  style: const TextStyle(color: Palette.muted, fontSize: 13),
                ),
        ),
      ],
    );
  }

  /// The recording on screen, with play, add, record, export and clear.
  Widget _toolbar(Call call) {
    final analysed = _calls.where((c) => c.result != null).length;
    final file = Row(
      children: [
        ValueListenableBuilder<bool>(
          valueListenable: _player.playing,
          builder: (context, playing, _) => IconButton.filled(
            tooltip: playing ? context.tr('Pause', 'إيقاف مؤقت') : context.tr('Play', 'تشغيل'),
            onPressed: _player.toggle,
            icon: Icon(playing ? Icons.pause_rounded : Icons.play_arrow_rounded),
          ),
        ),
        const SizedBox(width: 12),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(call.audio.name, overflow: TextOverflow.ellipsis, style: const TextStyle(fontWeight: FontWeight.w700)),
              const SizedBox(height: 2),
              ValueListenableBuilder<double>(
                valueListenable: _player.position,
                builder: (context, pos, _) => Text(
                  call.result == null ? call.audio.sizeLabel : '${clock(pos)} / ${clock(call.result!.duration)} · ${call.audio.sizeLabel}',
                  textDirection: TextDirection.ltr,
                  style: const TextStyle(color: Palette.muted, fontSize: 12, fontFeatures: [FontFeature.tabularFigures()]),
                ),
              ),
            ],
          ),
        ),
      ],
    );
    final actions = Wrap(
      spacing: 8,
      runSpacing: 8,
      children: [
        OutlinedButton.icon(
          onPressed: _pick,
          icon: const Icon(Icons.upload_file_rounded, size: 18),
          label: Text(context.tr('Add files', 'إضافة ملفات')),
        ),
        OutlinedButton.icon(onPressed: _record, icon: const Icon(Icons.mic_rounded, size: 18), label: Text(context.tr('Record', 'تسجيل'))),
        OutlinedButton.icon(
          onPressed: analysed == 0 ? null : _export,
          icon: const Icon(Icons.download_rounded, size: 18),
          label: Text(context.tr('Export CSV', 'تصدير CSV')),
        ),
        TextButton(onPressed: _reset, child: Text(context.tr('Clear', 'مسح'))),
      ],
    );
    return Panel(
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
      child: LayoutBuilder(
        builder: (context, box) => box.maxWidth < 720
            ? Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [file, const SizedBox(height: 12), actions])
            : Row(
                children: [
                  Expanded(child: file),
                  const SizedBox(width: 12),
                  actions,
                ],
              ),
      ),
    );
  }

  Widget _footer() {
    final t = _info?.test;
    final interval = t?.ci == null ? '' : ' (95% CI ${t!.ci![0].toStringAsFixed(2)}–${t.ci![1].toStringAsFixed(2)})';
    final score = t == null
        ? context.tr('Scores on the Egyptian test set are in the README.', 'نتائج الاختبار على البيانات المصرية في ملف README.')
        : context.tr(
            '${t.system}: ${t.uar.toStringAsFixed(2)} five-class UAR on the locked Egyptian test set$interval, chance ${t.chance.toStringAsFixed(2)}.',
            '${t.system}: متوسط الاستدعاء للفئات الخمس ${t.uar.toStringAsFixed(2)} على مجموعة الاختبار المصرية$interval، والتخمين العشوائي ${t.chance.toStringAsFixed(2)}.',
          );
    final caveat = context.tr(
      'The test labels come from emotion2vec+, not from people, and the test set holds a single angry clip, so angry moments are often missed.',
      'تسميات الاختبار مصدرها emotion2vec+ وليست من بشر، وتحتوي المجموعة على مقطع غضب واحد فقط، لذا كثيرًا ما تفوت النموذج لحظات الغضب.',
    );
    final mb = _info?.downloadMb;
    final privacy = browserModel
        ? context.tr(
            'The model runs in your browser, so audio never leaves this device.${mb == null ? '' : ' The first analysis downloads the model ($mb MB); a computer works better than a phone.'}',
            'يعمل النموذج داخل متصفحك، فلا يغادر الصوت هذا الجهاز.${mb == null ? '' : ' ينزّل أول تحليل النموذج ($mb ميجابايت)، ويُفضَّل استخدام الكمبيوتر.'}',
          )
        : context.tr('Audio stays on this server and is not stored.', 'يبقى الصوت على هذا الخادم ولا يُخزَّن.');
    return Text(
      '${context.tr('Research prototype', 'نموذج بحثي أولي')} · $score $caveat $privacy',
      textAlign: TextAlign.center,
      style: const TextStyle(color: Palette.faint, fontSize: 12, height: 1.5),
    );
  }

  void _showAbout() {
    final i = _info!;
    final t = i.test;
    showDialog<void>(
      context: context,
      builder: (context) {
        Widget row(String k, String v) => Padding(
          padding: const EdgeInsets.symmetric(vertical: 6),
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              SizedBox(
                width: 120,
                child: Text(k, style: const TextStyle(color: Palette.muted)),
              ),
              Expanded(
                child: Text(v, style: const TextStyle(fontWeight: FontWeight.w600)),
              ),
            ],
          ),
        );
        return AlertDialog(
          backgroundColor: Palette.surface,
          shape: RoundedRectangleBorder(
            borderRadius: BorderRadius.circular(16),
            side: const BorderSide(color: Palette.border),
          ),
          title: Text(context.tr('About the model', 'عن النموذج')),
          content: SizedBox(
            width: 480,
            child: SingleChildScrollView(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  row(context.tr('System', 'النظام'), t?.system ?? i.shortName),
                  row(context.tr('Backbone', 'النموذج الأساسي'), i.backbone),
                  row(context.tr('Labels', 'الفئات'), i.labels.map(context.emotionName).join(context.tr(', ', '، '))),
                  row(
                    context.tr('Trained on', 'بيانات التدريب'),
                    [
                      'ANAD',
                      'BAVED',
                      ...i.extraData.map((d) => d.toUpperCase()),
                      if (i.trainedOnEgyptian) context.tr('Egyptian train split', 'بيانات التدريب المصرية'),
                    ].join(context.tr(', ', '، ')),
                  ),
                  if (t != null)
                    row(
                      context.tr('Egyptian test UAR', 'نتيجة الاختبار'),
                      '${t.uar.toStringAsFixed(3)}${t.ci == null ? '' : '  (95% CI ${t.ci![0]}–${t.ci![1]})'}',
                    ),
                  row(
                    context.tr('Text branch', 'فرع النص'),
                    i.textBranch ? context.tr('on (Whisper + MARBERT)', 'مفعّل (Whisper + MARBERT)') : context.tr('off', 'متوقف'),
                  ),
                  row(context.tr('Runs on', 'يعمل على'), i.deviceLabel),
                  row(context.tr('Longest recording', 'أطول تسجيل'), context.tr('${i.maxSeconds ~/ 60} minutes', '${i.maxSeconds ~/ 60} دقائق')),
                ],
              ),
            ),
          ),
          actions: [TextButton(onPressed: () => Navigator.pop(context), child: Text(context.tr('Close', 'إغلاق')))],
        );
      },
    );
  }
}
