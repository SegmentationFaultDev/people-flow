import { useEffect, useRef, useState } from 'react';
import type { FormEvent, ReactElement } from 'react';
import {
  analyze,
  errorMessage,
  formatNumber,
  getExample,
  getHealth,
  MAX_UPLOAD_BYTES,
} from './api';
import type { Analysis } from './api';
import { defaultRegion, regionError } from './geometry';
import type { Point } from './geometry';
import { Icon } from './Icon';
import { Metrics } from './Results';
import { Settings } from './Settings';
import type { Source } from './Settings';
import { VideoPreview } from './VideoPreview';

type ServiceState = 'checking' | 'ready' | 'missing-model' | 'offline';
const SERVICE_LABELS: Record<ServiceState, string> = {
  checking: 'Проверка готовности',
  ready: 'Готов к анализу',
  'missing-model': 'Модель не загружена',
  offline: 'Нет соединения',
};

function useObjectUrl(blob: Blob | undefined): string | null {
  const [url, setUrl] = useState<string | null>(null);
  useEffect(() => {
    if (!blob) return;
    const next = URL.createObjectURL(blob);
    setUrl(next);
    return () => URL.revokeObjectURL(next);
  }, [blob]);
  return url;
}

export function App(): ReactElement {
  const [source, setSource] = useState<Source | null>(null);
  const sourceUrl = useObjectUrl(source?.file);
  const [region, setRegion] = useState<Point[]>(defaultRegion);
  const [drawing, setDrawing] = useState(false);
  const [confidence, setConfidence] = useState('0.35');
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Analysis | null>(null);
  const [service, setService] = useState<ServiceState>('checking');
  const [summary, setSummary] = useState('Видео ещё не обработано');
  const [status, setStatus] = useState(
    'Загрузите видео или выберите готовый пример.',
  );
  const [error, setError] = useState('');
  const videoRef = useRef<HTMLVideoElement>(null);
  const restorePosition = useRef<number | null>(null);
  const validationError = regionError(region);

  useEffect(() => {
    const controller = new AbortController();
    getHealth(controller.signal)
      .then((health) => {
        if (!controller.signal.aborted)
          setService(health.yolox_ready ? 'ready' : 'missing-model');
      })
      .catch(() => {
        if (controller.signal.aborted) return;
        setService('offline');
        setError(
          'Не удалось подключиться к сервису. Обновите страницу и попробуйте ещё раз.',
        );
      });
    return () => controller.abort();
  }, []);

  function clearResult(): void {
    if (result && videoRef.current)
      restorePosition.current = videoRef.current.currentTime;
    setResult(null);
    setSummary('Видео ещё не обработано');
    setError('');
  }

  function showSource(file: Blob, name: string): void {
    clearResult();
    restorePosition.current = null;
    setSource({ file, name });
    setStatus('Выделите область и запустите анализ.');
  }

  function changeRegion(next: Point[]): void {
    clearResult();
    setRegion(next);
    setStatus(
      'Область изменена. Запустите анализ заново, чтобы пересчитать людей.',
    );
  }

  async function loadExample(): Promise<void> {
    setBusy(true);
    setError('');
    setStatus('Загрузка примера…');
    try {
      showSource(await getExample(), 'Пример с переходом');
    } catch (error) {
      setError(errorMessage(error));
      setStatus('Не удалось загрузить пример.');
    } finally {
      setBusy(false);
    }
  }

  async function submit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    if (busy) return;
    if (!source) {
      setError('Сначала выберите видео.');
      return;
    }
    if (source.file.size > MAX_UPLOAD_BYTES) {
      setError('Видео должно быть не больше 128 МиБ.');
      return;
    }
    if (drawing || validationError) {
      setError('Завершите корректную область перед анализом.');
      return;
    }
    clearResult();
    setBusy(true);
    setSummary('Выполняется анализ');
    setStatus('Видео обрабатывается… Это может занять несколько минут.');
    try {
      const report = await analyze(source.file, region, confidence);
      restorePosition.current = null;
      setResult(report);
      setSummary(`${formatNumber(report.duration_seconds)} с видео`);
      setStatus(
        `Готово. Кадров обработано: ${formatNumber(report.frames_processed)}. Время анализа: ${formatNumber(report.processing_seconds)} с.`,
      );
    } catch (error) {
      setError(errorMessage(error));
      setSummary('Анализ не завершён');
      setStatus('Проверьте файл и попробуйте ещё раз.');
    } finally {
      setBusy(false);
    }
  }

  let serviceClass = 'badge';
  if (service === 'ready') serviceClass += ' badge-ready';
  if (service === 'missing-model' || service === 'offline')
    serviceClass += ' badge-warning';

  return (
    <>
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <span className="brand-icon">
              <Icon name="brand" />
            </span>
            People Flow
          </div>
          <a className="nav-link" href="#analysis" aria-current="page">
            Анализ видео
          </a>
          <span className="local-label">
            <Icon name="device" />
            На вашем устройстве
          </span>
        </div>
      </header>
      <main>
        <div className="page-heading">
          <div>
            <h1>Люди на видео</h1>
            <p className="intro">
              Загрузите видео и выделите область. Приложение посчитает людей
              внутри, входы и выходы.
            </p>
          </div>
          <span className={serviceClass}>
            <span className="dot" aria-hidden="true" />
            {SERVICE_LABELS[service]}
          </span>
        </div>
        <Metrics result={result} summary={summary} />
        <div className="workspace" id="analysis">
          <Settings
            source={source}
            busy={busy}
            drawing={drawing}
            vertexCount={region.length}
            regionError={validationError}
            confidence={confidence}
            modelMissing={service === 'missing-model'}
            onFile={(file) => showSource(file, file.name)}
            onExample={loadExample}
            onDraw={() => {
              changeRegion([]);
              setDrawing(true);
              videoRef.current?.pause();
            }}
            onRectangle={() => {
              changeRegion(defaultRegion());
              setDrawing(false);
            }}
            onFinish={() => setDrawing(false)}
            onUndo={() => changeRegion(region.slice(0, -1))}
            onConfidence={(value) => {
              clearResult();
              setConfidence(value);
              setStatus('Порог изменён. Запустите анализ заново.');
            }}
            onSubmit={submit}
          />
          <VideoPreview
            sourceUrl={sourceUrl}
            result={result}
            region={region}
            drawing={drawing}
            busy={busy}
            status={status}
            error={error}
            videoRef={videoRef}
            onRegionChange={changeRegion}
            onLoadedMetadata={() => {
              const video = videoRef.current;
              if (
                video &&
                restorePosition.current !== null &&
                Number.isFinite(video.duration)
              ) {
                video.currentTime = Math.min(
                  restorePosition.current,
                  video.duration,
                );
                restorePosition.current = null;
              }
            }}
          />
        </div>
      </main>
    </>
  );
}
