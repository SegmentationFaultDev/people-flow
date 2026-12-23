"""Validation of a simple polygon in normalized image coordinates."""

import math

MAX_VERTICES = 32
EPSILON = 1e-9


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p):
    return (
        abs(_cross(a, b, p)) <= EPSILON
        and min(a[0], b[0]) - EPSILON <= p[0] <= max(a[0], b[0]) + EPSILON
        and min(a[1], b[1]) - EPSILON <= p[1] <= max(a[1], b[1]) + EPSILON
    )


def _intersects(a, b, c, d):
    ab_c, ab_d = _cross(a, b, c), _cross(a, b, d)
    cd_a, cd_b = _cross(c, d, a), _cross(c, d, b)
    ab_opposite = (ab_c > EPSILON and ab_d < -EPSILON) or (ab_c < -EPSILON and ab_d > EPSILON)
    cd_opposite = (cd_a > EPSILON and cd_b < -EPSILON) or (cd_a < -EPSILON and cd_b > EPSILON)
    if ab_opposite and cd_opposite:
        return True
    return any(
        (_on_segment(a, b, c), _on_segment(a, b, d), _on_segment(c, d, a), _on_segment(c, d, b))
    )


def validate_region(value) -> tuple[tuple[float, float], ...]:
    if not isinstance(value, (list, tuple)) or not 3 <= len(value) <= MAX_VERTICES:
        raise ValueError("Region must contain 3–32 vertices")
    points = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("Each region vertex must contain x and y")
        if any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not 0 <= v <= 1
            for v in point
        ):
            raise ValueError("Region coordinates must be finite numbers between zero and one")
        points.append(tuple(float(v) for v in point))
    for i, point in enumerate(points):
        if any(math.dist(point, other) <= EPSILON for other in points[:i]):
            raise ValueError("Region vertices must be distinct")
    area = (
        abs(sum(_cross((0, 0), a, points[(i + 1) % len(points)]) for i, a in enumerate(points))) / 2
    )
    if area <= EPSILON:
        raise ValueError("Region must have a nonzero area")
    for i, a in enumerate(points):
        b = points[(i + 1) % len(points)]
        for j in range(i + 1, len(points)):
            if j == i + 1 or (i == 0 and j == len(points) - 1):
                continue
            if _intersects(a, b, points[j], points[(j + 1) % len(points)]):
                raise ValueError("Region edges must not intersect or touch")
    return tuple(points)
