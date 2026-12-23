import type { ReactElement } from 'react';
import { formatNumber } from './api';
import type { Analysis } from './api';
import { Icon } from './Icon';

interface MetricsProps {
  result: Analysis | null;
  summary: string;
}

export function Metrics({ result, summary }: MetricsProps): ReactElement {
  const metrics = [
    {
      color: 'green',
      icon: 'enter',
      title: 'Вошли в область',
      caption: 'Подтверждённые входы',
      value: result?.counts.entered,
    },
    {
      color: 'blue',
      icon: 'exit',
      title: 'Вышли из области',
      caption: 'Подтверждённые выходы',
      value: result?.counts.exited,
    },
    {
      color: 'amber',
      icon: 'people',
      title: 'Люди в области',
      caption: 'В последнем кадре',
      value: result?.occupancy.current,
    },
  ] as const;
  return (
    <section aria-labelledby="result-heading">
      <div className="section-heading">
        <h2 id="result-heading">Результат анализа</h2>
        <span className="badge">{summary}</span>
      </div>
      <div className="metrics">
        {metrics.map((metric) => (
          <article
            key={metric.icon}
            className={`metric metric-${metric.color}`}
          >
            <h3>
              <Icon name={metric.icon} />
              {metric.title}
            </h3>
            <div className="metric-body">
              <div className="metric-value">
                {metric.value === undefined ? '–' : formatNumber(metric.value)}
              </div>
              <p className="metric-caption">{metric.caption}</p>
            </div>
          </article>
        ))}
      </div>
    </section>
  );
}

const DOWNLOAD_LABELS: Record<string, string> = {
  'annotated.webm': 'Видео с разметкой',
  'report.json': 'Отчёт JSON',
  'events.csv': 'События CSV',
  'latency.csv': 'Время обработки CSV',
};

export function Downloads({ result }: { result: Analysis }): ReactElement {
  return (
    <div className="downloads">
      <h3>Скачать результаты</h3>
      <div className="download-links">
        {Object.entries(result.files).map(([name, url]) => (
          <a key={name} href={url} download={name}>
            {DOWNLOAD_LABELS[name] ?? name}
          </a>
        ))}
      </div>
      <p className="hint">
        Первое появление внутри области не считается входом. Потеря ID или
        исчезновение человека из кадра могут повлиять на счётчики.
      </p>
    </div>
  );
}
