import {
  act,
  fireEvent,
  render,
  screen,
  waitFor,
} from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { App } from './App';
import { defaultRegion } from './geometry';

const report = {
  counts: { entered: 7, exited: 3 },
  occupancy: { current: 4, maximum: 6 },
  duration_seconds: 12,
  frames_processed: 144,
  processing_seconds: 2.5,
  truncated: true,
  files: {
    'annotated.webm': '/video-analysis/results/job/annotated.webm',
    'report.json': '/video-analysis/results/job/report.json',
    'events.csv': '/video-analysis/results/job/events.csv',
    'latency.csv': '/video-analysis/results/job/latency.csv',
  },
};
let fetchMock: ReturnType<typeof vi.fn<typeof fetch>>;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

beforeEach(() => {
  fetchMock = vi.fn<typeof fetch>(async (url) => {
    if (url === '/video-analysis/health')
      return jsonResponse({ yolox_ready: true });
    if (url === '/video-analysis/analyze') return jsonResponse(report);
    throw new Error(`Unexpected request: ${url}`);
  });
  vi.stubGlobal('fetch', fetchMock);
});

async function uploadVideo(): Promise<void> {
  await userEvent.upload(
    screen.getByLabelText<HTMLInputElement>('Видео для анализа'),
    new File(['video'], 'video.mp4', { type: 'video/mp4' }),
  );
  await screen.findByRole('heading', { name: 'Исходное видео' });
}

function analyzeCalls(): [RequestInfo | URL, RequestInit?][] {
  return fetchMock.mock.calls.filter(
    ([url]) => url === '/video-analysis/analyze',
  );
}

describe('People Flow interface', () => {
  it('keeps the empty preview free of an area overlay and loads service health', async () => {
    const { container } = render(<App />);
    await screen.findByText('Готов к анализу');
    expect(container.querySelector('.region-editor')).toBeNull();
    expect(
      screen.getByRole<HTMLButtonElement>('button', { name: 'Нарисовать' })
        .disabled,
    ).toBe(true);
    await userEvent.click(
      screen.getByRole('button', { name: 'Посчитать людей' }),
    );
    expect(screen.getByRole('alert').textContent).toBe(
      'Сначала выберите видео.',
    );
    expect(analyzeCalls()).toHaveLength(0);
  });

  it('submits the selected video and area, displays results, and invalidates them on keyboard editing', async () => {
    const { container } = render(<App />);
    await uploadVideo();
    await userEvent.click(
      screen.getByRole('button', { name: 'Посчитать людей' }),
    );
    await screen.findByRole('link', { name: 'Отчёт JSON' });
    const [url, options] = analyzeCalls()[0];
    expect(url).toBe('/video-analysis/analyze');
    expect(options?.method).toBe('POST');
    const data = options?.body as FormData;
    expect(data.get('detector')).toBe('yolox');
    expect(data.get('confidence')).toBe('0.35');
    expect(JSON.parse(String(data.get('region')))).toEqual(defaultRegion());
    expect(data.get('file')).toBeInstanceOf(Blob);
    expect(data.has('max_frames')).toBe(false);
    expect(
      [...container.querySelectorAll('.metric-value')].map(
        (node) => node.textContent,
      ),
    ).toEqual(['7', '3', '4']);
    expect(screen.getByText(/Обработана только первая часть/)).toBeTruthy();
    const video = container.querySelector('video')!;
    expect(video.getAttribute('src')).toBe(report.files['annotated.webm']);
    video.currentTime = 3;
    Object.defineProperty(video, 'duration', { configurable: true, value: 12 });
    const vertex = screen.getByRole('button', { name: 'Вершина 1' });
    vertex.focus();
    await userEvent.keyboard('{ArrowRight}{ArrowRight}');
    expect(screen.queryByRole('link', { name: 'Отчёт JSON' })).toBeNull();
    expect(document.activeElement).toBe(vertex);
    expect(vertex.style.left).toBe('17%');
    expect(video.getAttribute('src')).toMatch(/^blob:/);
    fireEvent.loadedMetadata(video);
    expect(video.currentTime).toBe(3);
    expect(
      [...container.querySelectorAll('.metric-value')].map(
        (node) => node.textContent,
      ),
    ).toEqual(['–', '–', '–']);
    await userEvent.keyboard('{Delete}');
    expect(screen.getByText('Вершин: 3')).toBeTruthy();
    const remaining = screen.getByRole('button', { name: 'Вершина 1' });
    remaining.focus();
    await userEvent.keyboard('{Delete}');
    expect(screen.getByText('Вершин: 3')).toBeTruthy();
  });

  it('draws a concave area and prevents analysis until drawing is finished', async () => {
    const { container } = render(<App />);
    await uploadVideo();
    await userEvent.click(screen.getByRole('button', { name: 'Нарисовать' }));
    const editor = container.querySelector('.region-editor')!;
    vi.spyOn(editor, 'getBoundingClientRect').mockReturnValue({
      x: 0,
      y: 0,
      left: 0,
      top: 0,
      width: 100,
      height: 100,
      right: 100,
      bottom: 100,
      toJSON: () => ({}),
    });
    expect(
      screen.getByRole<HTMLButtonElement>('button', { name: 'Готово' })
        .disabled,
    ).toBe(true);
    for (const [clientX, clientY] of [
      [10, 10],
      [90, 10],
      [40, 40],
      [90, 90],
      [10, 90],
    ]) {
      fireEvent.pointerDown(editor, { clientX, clientY });
    }
    expect(screen.getByText('Вершин: 5')).toBeTruthy();
    expect(
      screen.getByRole<HTMLButtonElement>('button', { name: 'Посчитать людей' })
        .disabled,
    ).toBe(true);
    await userEvent.click(screen.getByRole('button', { name: 'Готово' }));
    expect(
      screen.getByRole<HTMLButtonElement>('button', { name: 'Посчитать людей' })
        .disabled,
    ).toBe(false);
    await userEvent.click(
      screen.getByRole('button', { name: 'Прямоугольник' }),
    );
    expect(screen.getByText('Вершин: 4')).toBeTruthy();
  });

  it('locks controls during analysis and recovers after an API error', async () => {
    let finish!: (response: Response) => void;
    const pending = new Promise<Response>((resolve) => {
      finish = resolve;
    });
    render(<App />);
    await uploadVideo();
    fetchMock.mockImplementationOnce(() => pending);
    await userEvent.click(
      screen.getByRole('button', { name: 'Посчитать людей' }),
    );
    expect(
      screen.getByRole<HTMLButtonElement>('button', { name: 'Подождите…' })
        .disabled,
    ).toBe(true);
    expect(
      screen.getByLabelText<HTMLInputElement>('Видео для анализа').disabled,
    ).toBe(true);
    expect(
      screen.getByRole<HTMLSelectElement>('combobox', {
        name: 'Метод обнаружения',
      }).disabled,
    ).toBe(true);
    await act(async () =>
      finish(jsonResponse({ detail: 'Видео не декодируется' }, 422)),
    );
    expect((await screen.findByRole('alert')).textContent).toBe(
      'Видео не декодируется',
    );
    expect(
      screen.getByRole<HTMLButtonElement>('button', { name: 'Посчитать людей' })
        .disabled,
    ).toBe(false);
    await userEvent.click(
      screen.getByRole('button', { name: 'Посчитать людей' }),
    );
    await screen.findByRole('link', { name: 'Отчёт JSON' });
  });

  it('uploads local files, clears stale results on confidence change, and revokes preview URLs', async () => {
    const { container, unmount } = render(<App />);
    const input = screen.getByLabelText<HTMLInputElement>('Видео для анализа');
    await userEvent.upload(
      input,
      new File(['first'], 'first.mp4', { type: 'video/mp4' }),
    );
    const firstUrl = container.querySelector('video')!.getAttribute('src');
    await userEvent.click(
      screen.getByRole('button', { name: 'Посчитать людей' }),
    );
    await screen.findByRole('link', { name: 'Отчёт JSON' });
    fireEvent.change(screen.getByLabelText('Порог детекции'), {
      target: { value: '0.5' },
    });
    expect(screen.queryByRole('link', { name: 'Отчёт JSON' })).toBeNull();
    await userEvent.upload(
      input,
      new File(['second'], 'second.mp4', { type: 'video/mp4' }),
    );
    await waitFor(() =>
      expect(URL.revokeObjectURL).toHaveBeenCalledWith(firstUrl),
    );
    const lastUrl = container.querySelector('video')!.getAttribute('src');
    unmount();
    expect(URL.revokeObjectURL).toHaveBeenCalledWith(lastUrl);
  });

  it('reports an unavailable service', async () => {
    fetchMock.mockRejectedValue(new Error('offline'));
    render(<App />);
    await screen.findByText('Нет соединения');
    expect(screen.getByRole('alert').textContent).toContain(
      'Не удалось подключиться',
    );
  });

  it('switches to HOG, clears the previous result and submits the selected detector', async () => {
    const { container } = render(<App />);
    await uploadVideo();
    await userEvent.click(
      screen.getByRole('button', { name: 'Посчитать людей' }),
    );
    await screen.findByRole('link', { name: 'Отчёт JSON' });
    const selector = screen.getByRole<HTMLSelectElement>('combobox', {
      name: 'Метод обнаружения',
    });
    expect(selector.value).toBe('yolox');
    await userEvent.selectOptions(selector, 'hog');
    expect(selector.value).toBe('hog');
    expect(screen.queryByRole('link', { name: 'Отчёт JSON' })).toBeNull();
    expect(
      [...container.querySelectorAll('.metric-value')].map(
        (node) => node.textContent,
      ),
    ).toEqual(['–', '–', '–']);
    expect(container.querySelector('video')!.getAttribute('src')).toMatch(
      /^blob:/,
    );
    await userEvent.click(
      screen.getByRole('button', { name: 'Посчитать людей' }),
    );
    await screen.findByRole('link', { name: 'Отчёт JSON' });
    const calls = analyzeCalls();
    expect(calls).toHaveLength(2);
    expect((calls[1][1]?.body as FormData).get('detector')).toBe('hog');
  });

  it('allows HOG analysis when YOLOX weights are missing and restores its warning on switching back', async () => {
    fetchMock.mockResolvedValueOnce(jsonResponse({ yolox_ready: false }));
    render(<App />);
    await screen.findByText('Модель не загружена');
    expect(
      screen.getByText(/Для YOLOX-s сначала установите модель/),
    ).toBeTruthy();
    const selector = screen.getByRole('combobox', {
      name: 'Метод обнаружения',
    });
    await userEvent.selectOptions(selector, 'hog');
    await screen.findByText('Готов к анализу');
    expect(
      screen.queryByText(/Для YOLOX-s сначала установите модель/),
    ).toBeNull();
    await uploadVideo();
    await userEvent.click(
      screen.getByRole('button', { name: 'Посчитать людей' }),
    );
    await screen.findByRole('link', { name: 'Отчёт JSON' });
    expect((analyzeCalls()[0][1]?.body as FormData).get('detector')).toBe(
      'hog',
    );
    await userEvent.selectOptions(selector, 'yolox');
    await screen.findByText('Модель не загружена');
    expect(screen.queryByRole('link', { name: 'Отчёт JSON' })).toBeNull();
    expect(
      screen.getByText(/Для YOLOX-s сначала установите модель/),
    ).toBeTruthy();
  });
  it('submits the fine-tuned detector and reports its own model availability', async () => {
    fetchMock.mockResolvedValueOnce(
      jsonResponse({ yolox_ready: false, ssdlite_ready: true }),
    );
    render(<App />);
    await screen.findByText('Модель не загружена');
    await userEvent.selectOptions(
      screen.getByRole('combobox', { name: 'Метод обнаружения' }),
      'ssdlite',
    );
    await screen.findByText('Готов к анализу');
    expect(
      screen.queryByText(/Для YOLOX-s сначала установите модель/),
    ).toBeNull();
    await uploadVideo();
    await userEvent.click(
      screen.getByRole('button', { name: 'Посчитать людей' }),
    );
    await screen.findByRole('link', { name: 'Отчёт JSON' });
    expect((analyzeCalls()[0][1]?.body as FormData).get('detector')).toBe(
      'ssdlite',
    );
  });

  it('shows the installation command for missing fine-tuned weights', async () => {
    render(<App />);
    await screen.findByText('Готов к анализу');
    await userEvent.selectOptions(
      screen.getByRole('combobox', { name: 'Метод обнаружения' }),
      'ssdlite',
    );
    await screen.findByText('Модель не загружена');
    expect(screen.getByText(/setup --detector ssdlite/)).toBeTruthy();
  });
});
