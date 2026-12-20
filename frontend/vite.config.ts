import { loadEnv } from 'vite';
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import type { ServerResponse } from 'node:http';

// Dev proxy: in `npm run dev` the app calls same-origin `/api/...` (unless VITE_API_URL is set)
// and Vite forwards it to the backend. This avoids CORS and also works when the dev server is
// opened from another device (e.g. a phone on the same Wi-Fi via `npm run dev -- --host`).
export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const proxyTarget = env.VITE_PROXY_TARGET || 'http://localhost:8000';

  return {
    plugins: [react()],
    server: {
      port: 5173,
      proxy: {
        '/api': {
          target: proxyTarget,
          changeOrigin: true,
          configure: (proxy) => {
            // Without this Vite answers an unreachable backend with an empty 500.
            proxy.on('error', (_err, _req, res) => {
              const out = res as ServerResponse;
              if (out && typeof out.writeHead === 'function' && !out.headersSent) {
                out.writeHead(502, { 'Content-Type': 'application/json' });
                out.end(
                  JSON.stringify({
                    detail: `Backend is unavailable at ${proxyTarget}. Make sure the FastAPI server is running.`,
                  }),
                );
              }
            });
          },
        },
      },
    },
    test: {
      environment: 'jsdom',
      include: ['src/**/*.test.{ts,tsx}'],
      globals: true,
      setupFiles: './src/test/setup.ts',
      css: true,
    },
  };
});
