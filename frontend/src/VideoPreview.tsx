import type { ReactElement, RefObject } from 'react';
import type { Analysis } from './api';
import type { Point } from './geometry';
import { Icon } from './Icon';
import { RegionEditor } from './RegionEditor';
import { Downloads } from './Results';

interface VideoPreviewProps {
  sourceUrl: string | null;
  result: Analysis | null;
  region: Point[];
  drawing: boolean;
  busy: boolean;
  status: string;
  error: string;
  videoRef: RefObject<HTMLVideoElement | null>;
  onRegionChange: (region: Point[]) => void;
  onLoadedMetadata: () => void;
}

export function VideoPreview(props: VideoPreviewProps): ReactElement {
  const { sourceUrl, result, busy } = props;
  let title = 'Предпросмотр видео';
  let badge = 'Видео не выбрано';
  if (sourceUrl) {
    title = 'Исходное видео';
    badge = 'Настройка области';
  }
  if (result) {
    title = 'Результат анализа';
    badge = 'Разметка готова';
  }
  return (
    <section className="panel" aria-labelledby="video-title">
      <div className="panel-heading">
        <h2 id="video-title">{title}</h2>
        <span className="badge">{badge}</span>
      </div>
      <div className="preview-body" aria-busy={busy}>
        <div className="stage">
          {sourceUrl ? (
            <>
              <video
                ref={props.videoRef}
                src={result?.files['annotated.webm'] ?? sourceUrl}
                controls
                playsInline
                onLoadedMetadata={props.onLoadedMetadata}
              />
              <RegionEditor
                region={props.region}
                drawing={props.drawing}
                busy={busy}
                showingResult={!!result}
                onChange={props.onRegionChange}
              />
            </>
          ) : (
            <div className="empty-state">
              <div className="empty-icon">
                <Icon name="video" />
              </div>
              <strong>Здесь появится ваше видео</strong>
              <p>
                Выберите файл или откройте готовый пример, чтобы выделить
                область подсчёта.
              </p>
            </div>
          )}
        </div>
        <div className="status-row">
          <span
            className={`dot status-dot${busy ? ' is-busy' : ''}`}
            aria-hidden="true"
          />
          <div role="status">{props.status}</div>
        </div>
        {props.error && (
          <p className="notice notice-error" role="alert">
            {props.error}
          </p>
        )}
        {result?.truncated && (
          <p className="notice notice-warning">
            Обработана только первая часть видео: достигнут лимит обработки.
          </p>
        )}
        {result && <Downloads result={result} />}
      </div>
    </section>
  );
}
