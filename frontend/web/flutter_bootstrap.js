// Flutter's default bootstrap also installs its deprecated service worker whenever it finds another one,
// and that removes coi.js. Loading without serviceWorkerSettings leaves coi.js alone.
{{flutter_js}}
{{flutter_build_config}}
_flutter.loader.load();
