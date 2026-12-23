import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  plugins: [react()],
  build: {
    outDir: '../src/people_flow/web/app',
    emptyOutDir: true,
    license: { fileName: 'assets/licenses.md' },
  },
  server: {
    proxy: Object.fromEntries(
      ['/health', '/example', '/analyze', '/results', '/fonts'].map((path) => [
        path,
        'http://127.0.0.1:8000',
      ]),
    ),
  },
  test: {
    environment: 'jsdom',
    setupFiles: './src/test-setup.ts',
    clearMocks: true,
    restoreMocks: true,
  },
});
