export type Point = [number, number];

export const MAX_VERTICES = 32;
const EPSILON = 1e-9;

export function defaultRegion(): Point[] {
  return [
    [0.15, 0.35],
    [0.85, 0.35],
    [0.85, 0.9],
    [0.15, 0.9],
  ];
}

export function clamp(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function cross(a: Point, b: Point, c: Point): number {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

function onSegment(a: Point, b: Point, point: Point): boolean {
  return (
    Math.abs(cross(a, b, point)) <= EPSILON &&
    point[0] >= Math.min(a[0], b[0]) - EPSILON &&
    point[0] <= Math.max(a[0], b[0]) + EPSILON &&
    point[1] >= Math.min(a[1], b[1]) - EPSILON &&
    point[1] <= Math.max(a[1], b[1]) + EPSILON
  );
}

function opposite(a: number, b: number): boolean {
  return (a > EPSILON && b < -EPSILON) || (a < -EPSILON && b > EPSILON);
}

function intersects(a: Point, b: Point, c: Point, d: Point): boolean {
  return (
    (opposite(cross(a, b, c), cross(a, b, d)) &&
      opposite(cross(c, d, a), cross(c, d, b))) ||
    onSegment(a, b, c) ||
    onSegment(a, b, d) ||
    onSegment(c, d, a) ||
    onSegment(c, d, b)
  );
}

export function regionError(region: Point[]): string {
  if (region.length < 3) return 'Отметьте не менее трёх вершин.';
  if (region.length > MAX_VERTICES)
    return `В области может быть не более ${MAX_VERTICES} вершин.`;
  if (
    region.some((point) =>
      point.some((value) => !Number.isFinite(value) || value < 0 || value > 1),
    )
  ) {
    return 'Вершины должны находиться внутри видео.';
  }
  for (let i = 0; i < region.length; i++) {
    for (let j = 0; j < i; j++) {
      if (
        Math.hypot(region[i][0] - region[j][0], region[i][1] - region[j][1]) <=
        EPSILON
      ) {
        return 'Вершины не должны совпадать.';
      }
    }
  }
  const area =
    Math.abs(
      region.reduce(
        (sum, point, index) =>
          sum + cross([0, 0], point, region[(index + 1) % region.length]),
        0,
      ),
    ) / 2;
  if (area <= EPSILON) return 'Область должна иметь ненулевую площадь.';
  for (let i = 0; i < region.length; i++) {
    for (let j = i + 1; j < region.length; j++) {
      if (j === i + 1 || (i === 0 && j === region.length - 1)) continue;
      if (
        intersects(
          region[i],
          region[(i + 1) % region.length],
          region[j],
          region[(j + 1) % region.length],
        )
      ) {
        return 'Стороны области не должны пересекаться или касаться друг друга.';
      }
    }
  }
  return '';
}
