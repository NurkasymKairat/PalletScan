import { defineConfig } from '@playwright/test';

const backend = 'http://127.0.0.1:18000';
const baseURL = 'http://127.0.0.1:15173';

export default defineConfig({
  testDir: './e2e',
  use: { baseURL, channel: process.env.PW_CHANNEL, trace: 'off' },
  webServer: [
    {
      cwd: '../backend',
      command: 'python -m uvicorn app.main:app --host 127.0.0.1 --port 18000',
      url: backend + '/api/health',
      env: {
        PALLET_MODEL_PATH: 'models/__missing_e2e__.pt',
        PALLET_MOCK_MODE: 'stack_block',
        LLM_PROVIDER: 'none',
        OPENAI_API_KEY: '',
        ANTHROPIC_API_KEY: '',
      },
    },
    {
      command: 'npm run dev -- --host 127.0.0.1 --port 15173 --strictPort',
      url: baseURL,
      env: { VITE_PROXY_TARGET: backend, VITE_API_URL: '' },
    },
  ],
});
