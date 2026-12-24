import { useRef } from 'react';
import type { FormEvent, ReactElement } from 'react';
import { formatNumber } from './api';
import type { Detector } from './api';
import { Icon } from './Icon';

const DETECTOR_LABELS: Record<Detector, string> = {
  yolox: 'YOLOX-s',
  'yolox-m': 'YOLOX-m',
  ssdlite: 'SSDLite',
};

const DETECTOR_HINTS: Record<Detector, string> = {
  yolox: 'Предобученная нейросеть YOLOX-s.',
  'yolox-m':
    'Более крупная нейросеть, дообученная на уличных пешеходах Penn-Fudan. На CPU работает медленнее.',
  ssdlite: 'Лёгкая нейросеть, дообученная на уличных пешеходах Penn-Fudan.',
};

export interface Source {
  file: Blob;
  name: string;
}

interface SettingsProps {
  source: Source | null;
  busy: boolean;
  drawing: boolean;
  vertexCount: number;
  regionError: string;
  confidence: string;
  detector: Detector;
  modelMissing: boolean;
  onFile: (file: File) => void;
  onDraw: () => void;
  onRectangle: () => void;
  onFinish: () => void;
  onUndo: () => void;
  onConfidence: (value: string) => void;
  onDetector: (value: Detector) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
}

export function Settings(props: SettingsProps): ReactElement {
  const fileInput = useRef<HTMLInputElement>(null);
  const { source, busy, drawing, vertexCount, regionError } = props;
  const showRegionError =
    source && regionError && !(drawing && vertexCount < 3);

  return (
    <form className="panel" onSubmit={props.onSubmit}>
      <div className="panel-heading">
        <h2>Параметры</h2>
        <button
          className="primary"
          type="submit"
          disabled={busy || drawing || !!regionError}
        >
          <Icon name="play" className="button-icon" />
          {busy ? 'Подождите…' : 'Посчитать людей'}
        </button>
      </div>
      <div className="settings">
        <input
          ref={fileInput}
          type="file"
          accept="video/*"
          aria-label="Видео для анализа"
          hidden
          disabled={busy}
          onChange={(event) => {
            const file = event.currentTarget.files?.[0];
            if (file) props.onFile(file);
            event.currentTarget.value = '';
          }}
        />
        <button
          className="upload"
          type="button"
          disabled={busy}
          onClick={() => fileInput.current?.click()}
        >
          <Icon name="upload" />
          <span className="file-name">{source?.name ?? 'Выберите видео'}</span>
          <span className="file-note">
            {source
              ? `${formatNumber(source.file.size / 1024 / 1024)} МиБ`
              : 'MP4, WebM и другие видеофайлы'}
          </span>
        </button>
        <p className="hint">
          Файл до 128 МиБ. Для подсчёта используйте видео с неподвижной камерой.
        </p>

        <div className="field">
          <div className="field-label">
            Область подсчёта <output>Вершин: {vertexCount}</output>
          </div>
          <div className="region-actions">
            {drawing ? (
              <>
                <button
                  className="secondary"
                  type="button"
                  disabled={busy || !!regionError}
                  onClick={props.onFinish}
                >
                  Готово
                </button>
                <button
                  className="secondary"
                  type="button"
                  disabled={busy || vertexCount === 0}
                  onClick={props.onUndo}
                >
                  Отменить точку
                </button>
              </>
            ) : (
              <>
                <button
                  className="secondary"
                  type="button"
                  disabled={busy || !source}
                  onClick={props.onDraw}
                >
                  Нарисовать
                </button>
                <button
                  className="secondary"
                  type="button"
                  disabled={busy || !source}
                  onClick={props.onRectangle}
                >
                  Прямоугольник
                </button>
              </>
            )}
          </div>
          <p className="hint">
            {drawing
              ? 'Отметьте на видео 3–32 вершины, затем нажмите «Готово».'
              : 'Нажмите «Нарисовать» и отметьте 3–32 вершины. Точки готовой области можно перетаскивать.'}
          </p>
          <p className="hint">
            Для точной настройки выберите вершину: стрелки перемещают её, Delete
            удаляет.
          </p>
          {showRegionError && (
            <p className="notice notice-error" role="alert">
              {regionError}
            </p>
          )}
        </div>
        <div className="field">
          <label className="field-label" htmlFor="detector">
            Метод обнаружения
          </label>
          <select
            id="detector"
            value={props.detector}
            disabled={busy}
            onChange={(event) =>
              props.onDetector(event.currentTarget.value as Detector)
            }
          >
            <option value="yolox-m">YOLOX-m (дообученный)</option>
            <option value="yolox">YOLOX-s (нейросеть)</option>
            <option value="ssdlite">SSDLite (дообученный)</option>
          </select>
          <p className="hint">{DETECTOR_HINTS[props.detector]}</p>
        </div>
        <div className="field">
          <label className="field-label" htmlFor="confidence">
            Порог детекции
          </label>
          <input
            id="confidence"
            type="number"
            min="0.05"
            max="0.95"
            step="0.05"
            value={props.confidence}
            required
            disabled={busy}
            onChange={(event) => props.onConfidence(event.currentTarget.value)}
          />
          <p className="hint">
            Нижнее значение оценки объекта, при котором он отмечается как
            человек.
          </p>
          <p className="hint">
            Если приложение пропускает людей, попробуйте уменьшить порог. Если
            принимает предметы или фон за людей – увеличьте. После изменения
            запустите анализ заново.
          </p>
        </div>
        {props.modelMissing && (
          <p className="notice notice-warning">
            {`Для ${DETECTOR_LABELS[props.detector]} сначала установите модель командой: uv run people-flow setup --detector ${props.detector}.`}
          </p>
        )}
      </div>
    </form>
  );
}
