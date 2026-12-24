import { useEffect, useRef, useState } from 'react';
import type { FormEvent, ReactElement } from 'react';
import {
  analyze,
  errorMessage,
  formatNumber,
  getHealth,
  MAX_UPLOAD_BYTES,
} from './api';
import type { Analysis, Detector } from './api';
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
  const [detector, setDetector] = useState<Detector>('yolox-m');
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Analysis | null>(null);
  const [models, setModels] = useState({
    yolox: false,
    'yolox-m': false,
    ssdlite: false,
  });
  const [service, setService] = useState<ServiceState>('checking');
  const [summary, setSummary] = useState('Видео ещё не обработано');
  const [status, setStatus] = useState('Загрузите видео для анализа.');
  const [error, setError] = useState('');
  const videoRef = useRef<HTMLVideoElement>(null);
  const restorePosition = useRef<number | null>(null);
  const validationError = regionError(region);
  const displayedService =
    service === 'ready' && !models[detector] ? 'missing-model' : service;

  useEffect(() => {
    const controller = new AbortController();
    getHealth(controller.signal)
      .then((health) => {
        if (!controller.signal.aborted) {
          setModels({
            yolox: health.yolox_ready,
            'yolox-m': !!health.yolox_m_ready,
            ssdlite: !!health.ssdlite_ready,
          });
          setService('ready');
        }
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

  function showSource(file: File): void {
    clearResult();
    restorePosition.current = null;
    setSource({ file, name: file.name });
    setStatus('Выделите область и запустите анализ.');
  }

  function changeRegion(next: Point[]): void {
    clearResult();
    setRegion(next);
    setStatus(
      'Область изменена. Запустите анализ заново, чтобы пересчитать людей.',
    );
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
      const report = await analyze(source.file, region, confidence, detector);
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
  if (displayedService === 'ready') serviceClass += ' badge-ready';
  if (displayedService === 'missing-model' || displayedService === 'offline')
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
            {SERVICE_LABELS[displayedService]}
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
            detector={detector}
            modelMissing={displayedService === 'missing-model'}
            onFile={showSource}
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
            onDetector={(value) => {
              clearResult();
              setDetector(value);
              setStatus(
                source
                  ? 'Метод изменён. Запустите анализ заново.'
                  : 'Загрузите видео для анализа.',
              );
            }}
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
