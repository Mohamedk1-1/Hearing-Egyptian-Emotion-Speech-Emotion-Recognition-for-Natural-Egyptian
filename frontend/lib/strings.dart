import 'package:material_ui/material_ui.dart';

import 'theme.dart';

/// The interface language, shared with every widget below it.
class LanguageScope extends InheritedWidget {
  const LanguageScope({super.key, required this.arabic, required this.toggle, required super.child});

  final bool arabic;
  final VoidCallback toggle;

  static LanguageScope? maybeOf(BuildContext context) => context.dependOnInheritedWidgetOfExactType<LanguageScope>();

  @override
  bool updateShouldNotify(LanguageScope old) => old.arabic != arabic;
}

const _arabicEmotions = {
  'neutral': 'محايد',
  'low': 'طاقة منخفضة',
  'angry': 'غاضب',
  'happy': 'سعيد',
  'surprised': 'متفاجئ',
  'high': 'انفعال مرتفع',
};

extension Translate on BuildContext {
  bool get arabic => LanguageScope.maybeOf(this)?.arabic ?? false;

  /// The English or Arabic wording, whichever the interface is set to.
  String tr(String english, String arabicText) => arabic ? arabicText : english;

  String emotionName(String label) => arabic ? (_arabicEmotions[label] ?? Emotion.of(label).name) : Emotion.of(label).name;
}
