import { describe, expect, it } from 'vitest';
import { defaultRegion, MAX_VERTICES, regionError } from './geometry';
import type { Point } from './geometry';

describe('region validation', () => {
  it('accepts a rectangle and a concave region in either winding', () => {
    const concave: Point[] = [
      [0.1, 0.1],
      [0.9, 0.1],
      [0.4, 0.4],
      [0.9, 0.9],
      [0.1, 0.9],
    ];
    expect(regionError(defaultRegion())).toBe('');
    expect(regionError(concave)).toBe('');
    expect(regionError([...concave].reverse())).toBe('');
  });

  it.each<{ name: string; points: Point[] }>([
    {
      name: 'too few vertices',
      points: [
        [0, 0],
        [1, 1],
      ],
    },
    {
      name: 'too many vertices',
      points: Array.from({ length: MAX_VERTICES + 1 }, () => [0, 0]),
    },
    {
      name: 'duplicate vertex',
      points: [
        [0, 0],
        [1, 0],
        [1, 1],
        [0, 0],
      ],
    },
    {
      name: 'zero area',
      points: [
        [0, 0],
        [0.5, 0.5],
        [1, 1],
      ],
    },
    {
      name: 'crossed edges',
      points: [
        [0, 0],
        [1, 0.8],
        [0, 1],
        [0.8, 0],
      ],
    },
    {
      name: 'touching nonadjacent edges',
      points: [
        [0, 0],
        [1, 0],
        [1, 1],
        [0.5, 0],
        [0, 1],
      ],
    },
    {
      name: 'outside coordinates',
      points: [
        [-0.1, 0],
        [1, 0],
        [1, 1],
      ],
    },
    {
      name: 'non-finite coordinates',
      points: [
        [NaN, 0],
        [1, 0],
        [1, 1],
      ],
    },
  ])('rejects $name', ({ points }) => {
    expect(regionError(points)).not.toBe('');
  });
});
