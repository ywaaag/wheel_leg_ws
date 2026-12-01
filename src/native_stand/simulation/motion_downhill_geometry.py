"""Shared watertight stepped surface for the Isaac and MuJoCo backends."""

from native_stand.tasks.motion import downhill as d


def mesh_geometry(risers, *, runout_m=d.RUNOUT_M):
    """Watertight extrusion of the stepped profile, with no internal collision faces."""
    if risers not in d.RISERS:
        raise ValueError("Unsupported Motion downhill geometry")
    left, right, bottom = -d.WIDTH_M / 2, d.WIDTH_M / 2, -risers * d.RISE_M - 0.15
    y = [-d.APPROACH_M, *(i * d.TREAD_M for i in range(risers + 1))]
    y.append(y[-1] + runout_m)
    z = [-i * d.RISE_M for i in range(risers + 1)]
    z.append(z[-1])
    points, vertices, indices = [], {}, []

    def polygon(points_w, *, reverse=False):
        ids = []
        for xyz in points_w:
            if xyz not in vertices:
                vertices[xyz] = len(points)
                points.append(xyz)
            ids.append(vertices[xyz])
        for i in range(1, len(ids) - 1):
            a, b, c = ids[0], ids[i], ids[i + 1]
            indices.extend((a, c, b) if reverse else (a, b, c))

    for i, top in enumerate(z):
        start, end = y[i : i + 2]
        for h, reverse in ((top, False), (bottom, True)):
            polygon(
                [(left, start, h), (right, start, h), (right, end, h), (left, end, h)],
                reverse=reverse,
            )
        for x, reverse in ((left, True), (right, False)):
            side = [(x, start, bottom), (x, end, bottom)]
            if i < risers:
                side.append((x, end, z[i + 1]))
            side.extend(((x, end, top), (x, start, top)))
            polygon(side, reverse=reverse)
        if 0 < i <= risers:
            polygon(
                [
                    (left, start, z[i - 1]),
                    (right, start, z[i - 1]),
                    (right, start, top),
                    (left, start, top),
                ]
            )
    for fwd, top, reverse in ((y[0], z[0], True), (y[-1], z[-1], False)):
        polygon(
            [(left, fwd, top), (right, fwd, top), (right, fwd, bottom), (left, fwd, bottom)],
            reverse=reverse,
        )
    return points, indices
