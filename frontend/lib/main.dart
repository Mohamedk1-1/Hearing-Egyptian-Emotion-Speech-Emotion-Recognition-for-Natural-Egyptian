import 'package:material_ui/material_ui.dart';

import 'browser.dart';
import 'home_page.dart';
import 'strings.dart';
import 'theme.dart';

void main() => runApp(const EmotionApp());

class EmotionApp extends StatefulWidget {
  const EmotionApp({super.key});

  @override
  State<EmotionApp> createState() => _EmotionAppState();
}

class _EmotionAppState extends State<EmotionApp> {
  bool _arabic = savedArabic();

  void _toggleLanguage() {
    setState(() => _arabic = !_arabic);
    saveArabic(_arabic);
  }

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Hearing Egyptian Emotion',
      debugShowCheckedModeBanner: false,
      theme: buildTheme(),
      // Above the navigator, so dialogs follow the language and its direction too.
      builder: (context, child) => LanguageScope(
        arabic: _arabic,
        toggle: _toggleLanguage,
        child: Directionality(textDirection: _arabic ? TextDirection.rtl : TextDirection.ltr, child: child!),
      ),
      home: const HomePage(),
    );
  }
}
