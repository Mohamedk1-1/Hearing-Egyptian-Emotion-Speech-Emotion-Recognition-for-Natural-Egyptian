import 'package:material_ui/material_ui.dart';

import 'home_page.dart';
import 'theme.dart';

void main() => runApp(const EmotionApp());

class EmotionApp extends StatelessWidget {
  const EmotionApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(title: 'Hearing Egyptian Emotion', debugShowCheckedModeBanner: false, theme: buildTheme(), home: const HomePage());
  }
}
