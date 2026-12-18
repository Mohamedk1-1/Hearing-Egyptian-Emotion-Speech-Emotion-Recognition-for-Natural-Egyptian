// GitHub Pages cannot send the two headers that let a page use several CPU threads, so this service
// worker adds them. The same file is the page script (registers it) and the worker (adds the headers).
if (typeof window === 'undefined') {
  self.addEventListener('install', () => self.skipWaiting());
  self.addEventListener('activate', (e) => e.waitUntil(self.clients.claim()));
  self.addEventListener('fetch', (e) => {
    if (e.request.cache === 'only-if-cached' && e.request.mode !== 'same-origin') return;
    e.respondWith(
      fetch(e.request).then((r) => {
        if (r.status === 0) return r;
        const headers = new Headers(r.headers);
        headers.set('Cross-Origin-Opener-Policy', 'same-origin');
        headers.set('Cross-Origin-Embedder-Policy', 'require-corp');
        return new Response(r.body, { status: r.status, statusText: r.statusText, headers });
      }),
    );
  });
} else if (!window.crossOriginIsolated && window.isSecureContext && navigator.serviceWorker) {
  // Reload once when the worker takes over. If isolation still fails, the model runs on one thread.
  navigator.serviceWorker.register('coi.js').then(() => navigator.serviceWorker.ready).then(() => {
    if (sessionStorage.getItem('coi')) return;
    sessionStorage.setItem('coi', '1');
    location.reload();
  }).catch(() => {});
}
