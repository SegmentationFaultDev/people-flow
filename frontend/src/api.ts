import type { Point } from './geometry';

export interface Health {
  yolox_ready: boolean;
}

export interface Analysis {
  counts: { entered: number; exited: number };
  occupancy: { current: number; maximum: number };
  duration_seconds: number;
  frames_processed: number;
  processing_seconds: number;
  truncated: boolean;
  files: Record<string, string>;
}

export const MAX_UPLOAD_BYTES = 128 * 1024 * 1024;
export const formatNumber = new Intl.NumberFormat('ru-RU', {
  maximumFractionDigits: 1,
}).format;

export async function getHealth(signal: AbortSignal): Promise<Health> {
  const response = await fetch('/health', { signal });
  if (!response.ok) throw new Error('Сервис недоступен.');
  return response.json();
}

export async function getExample(): Promise<Blob> {
  const response = await fetch('/example');
  if (!response.ok) throw new Error('Не удалось загрузить пример.');
  return response.blob();
}

export async function analyze(
  file: Blob,
  region: Point[],
  confidence: string,
): Promise<Analysis> {
  const data = new FormData();
  data.append('file', file, 'input.video');
  data.append('detector', 'yolox');
  data.append('region', JSON.stringify(region));
  data.append('confidence', confidence);
  const response = await fetch('/analyze', { method: 'POST', body: data });
  const result = await response.json();
  if (!response.ok) {
    throw new Error(
      typeof result.detail === 'string'
        ? result.detail
        : 'Проверьте параметры видео.',
    );
  }
  return result;
}

export function errorMessage(error: unknown): string {
  return error instanceof Error
    ? error.message
    : 'Не удалось выполнить запрос. Попробуйте ещё раз.';
}
