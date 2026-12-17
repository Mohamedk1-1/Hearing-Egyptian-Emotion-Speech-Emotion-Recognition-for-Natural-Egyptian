# Web app (Flutter)

The demo of Hearing Egyptian Emotion: drop or record Egyptian Arabic speech and see the emotion over time, with the angry moments flagged.

```bash
flutter pub get
flutter build web --release --no-web-resources-cdn   # build/web is served by backend/api.py at /
flutter test
flutter run -d chrome --dart-define=API_URL=http://127.0.0.1:8000   # during development
```

| File | What it holds |
|:--|:--|
| `lib/home_page.dart` | The page: upload, recording, progress, results and errors |
| `lib/api.dart` | Calls to `GET /info` and `POST /analyse`, and the reply types |
| `lib/browser.dart` | Browser APIs: file picker, drag and drop, microphone (MediaRecorder), audio playback |
| `lib/widgets/timeline_chart.dart` | The emotion timeline (hover for details, click to play) |
| `lib/widgets/cards.dart` | Stat cards, probability bars, angry moments, segments table, drop zone |
| `lib/theme.dart` | Colours, emotion names and icons, the dark theme |

The Roboto font in `fonts/` comes from the Flutter SDK (Apache License 2.0, see `fonts/LICENSE.txt`).
