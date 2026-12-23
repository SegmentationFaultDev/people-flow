import { useRef } from 'react';
import type { KeyboardEvent, PointerEvent, ReactElement } from 'react';
import { clamp, MAX_VERTICES } from './geometry';
import type { Point } from './geometry';

interface RegionEditorProps {
  region: Point[];
  drawing: boolean;
  busy: boolean;
  showingResult: boolean;
  onChange: (region: Point[]) => void;
}

const MOVES: Record<string, Point> = {
  ArrowLeft: [-0.01, 0],
  ArrowRight: [0.01, 0],
  ArrowUp: [0, -0.01],
  ArrowDown: [0, 0.01],
};

export function RegionEditor({
  region,
  drawing,
  busy,
  showingResult,
  onChange,
}: RegionEditorProps): ReactElement {
  const editor = useRef<HTMLDivElement>(null);

  function pointAt(event: PointerEvent): Point {
    const bounds = editor.current!.getBoundingClientRect();
    return [
      clamp((event.clientX - bounds.left) / bounds.width),
      clamp((event.clientY - bounds.top) / bounds.height),
    ];
  }

  function moveVertex(index: number, point: Point): void {
    onChange(
      region.map((current, position) => (position === index ? point : current)),
    );
  }

  function handleKey(
    event: KeyboardEvent<HTMLButtonElement>,
    index: number,
  ): void {
    if (busy || drawing) return;
    const move = MOVES[event.key];
    if (move) {
      event.preventDefault();
      moveVertex(index, [
        clamp(region[index][0] + move[0]),
        clamp(region[index][1] + move[1]),
      ]);
    } else if (
      (event.key === 'Delete' || event.key === 'Backspace') &&
      region.length > 3
    ) {
      event.preventDefault();
      onChange(region.filter((_, position) => position !== index));
    }
  }

  return (
    <div
      ref={editor}
      className={`region-editor${drawing ? ' drawing' : ''}`}
      onPointerDown={(event) => {
        if (!drawing || busy || region.length >= MAX_VERTICES) return;
        event.preventDefault();
        onChange([...region, pointAt(event)]);
      }}
    >
      <svg
        viewBox="0 0 1000 1000"
        preserveAspectRatio="none"
        aria-hidden="true"
      >
        <polygon
          className="region-shape"
          points={region.map(([x, y]) => `${x * 1000},${y * 1000}`).join(' ')}
          visibility={showingResult ? 'hidden' : 'visible'}
        />
      </svg>
      {region.map(([x, y], index) => (
        <button
          key={index}
          type="button"
          className="vertex"
          aria-label={`Вершина ${index + 1}`}
          disabled={busy || drawing}
          style={{ left: `${x * 100}%`, top: `${y * 100}%` }}
          onPointerDown={(event) => {
            if (busy || drawing) return;
            event.stopPropagation();
            event.preventDefault();
            event.currentTarget.focus();
            event.currentTarget.setPointerCapture(event.pointerId);
          }}
          onPointerMove={(event) => {
            if (
              !busy &&
              !drawing &&
              event.currentTarget.hasPointerCapture(event.pointerId)
            )
              moveVertex(index, pointAt(event));
          }}
          onPointerUp={(event) => {
            if (event.currentTarget.hasPointerCapture(event.pointerId))
              event.currentTarget.releasePointerCapture(event.pointerId);
          }}
          onKeyDown={(event) => handleKey(event, index)}
        />
      ))}
    </div>
  );
}
