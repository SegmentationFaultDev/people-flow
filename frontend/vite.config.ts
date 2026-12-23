import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

const BASE_PATH = '/video-analysis/';

export default defineConfig({
  base: BASE_PATH,
  plugins: [react()],
  build: {
    outDir: '../src/people_flow/web/app',
    emptyOutDir: true,
    license: { fileName: 'assets/licenses.md' },
  },
  server: {
    proxy: Object.fromEntries(
      ['health', 'analyze', 'results', 'fonts'].map((path) => [
        `${BASE_PATH}${path}`,
        'http://127.0.0.1:8000',
      ]),
    ),
  },
  test: {
    environment: 'jsdom',
    env: { BASE_URL: BASE_PATH },
    setupFiles: './src/test-setup.ts',
    clearMocks: true,
    restoreMocks: true,
  },
});
