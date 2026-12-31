"""Draw the experiment from its samples as a portable, script-free SVG."""

from itertools import groupby


def chart(trace):
    """Plot pre-step speed, target and steering on a shared time axis."""
    dt = trace[1].time_s - trace[0].time_s
    duration = trace[-1].time_s + dt
    x0, x1 = 104, 948
    left = lambda t: x0 + (x1 - x0) * t / duration
    speed = lambda v: 246 - (v - 60) * 2.4
    steer = lambda v: 351 - 92 * v
    paper, dim = "#f4f7f9", "#adc1cd"
    green, amber, blue = "#62ead4", "#ffbe76", "#91baff"
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 988 478" '
        'width="988" height="478" role="img" aria-labelledby="title desc">',
        '<title id="title">DriverLab simulated drive</title>',
        '<desc id="desc">Speed, target speed and steering over time. '
        'Amber shading marks unavailable minimap samples.</desc>',
        '<rect width="988" height="478" rx="14" fill="#101b26"/>',
        '<g font-family="Segoe UI, Helvetica, Arial, sans-serif">',
    ]

    def label(x, y, text, color=dim, size=15, weight=500, align="start"):
        svg.append(
            f'<text x="{x:.1f}" y="{y:.1f}" fill="{color}" text-anchor="{align}" '
            f'font-size="{size}" font-weight="{weight}">{text}</text>'
        )

    def line(x, y, x_end, y_end, color="#30404e", thickness=1):
        svg.append(
            f'<path d="M{x:.1f} {y:.1f} L{x_end:.1f} {y_end:.1f}" '
            f'stroke="{color}" stroke-width="{thickness}"/>'
        )

    def curve(project, color, dashed=False):
        points = " ".join(f"{left(r.time_s):.1f},{project(r):.1f}" for r in trace)
        dash = ' stroke-dasharray="6 5"' if dashed else ""
        svg.append(
            f'<polyline fill="none" points="{points}" stroke="{color}" '
            f'stroke-width="3" stroke-linejoin="round"{dash}/>'
        )

    label(34, 40, "DriverLab", paper, 25, 700)
    label(163, 39, "Synthetic road test", dim, 18)
    label(948, 39, f"{len(trace)} frames  /  {1/dt:.0f} Hz simulation", align="end")
    line(34, 61, 953, 61)
    label(34, 94, "SPEED   /   km/h", paper, 15, 700)
    label(861, 94, "Actual", green, 16, 600, "end")
    label(948, 94, "Target", dim, 16, 600, "end")
    label(34, 282, "STEERING   /   normalized", paper, 15, 700)
    for tick in range(0, int(duration) + 1):
        x = left(tick)
        line(x, 108, x, 232, "#233542")
        line(x, 296, x, 406, "#233542")
        label(x, 441, f"{tick} s", align="middle")
    for value in [80, 100, 120]:
        line(x0, speed(value), x1, speed(value))
        label(83, speed(value) + 5, value, align="end")
    for value, text in [(0.5, "R 0.5"), (0, "0"), (-0.5, "L 0.5")]:
        line(x0, steer(value), x1, steer(value))
        label(83, steer(value) + 5, text, align="end")
    for missing, group in groupby(trace, lambda r: r.map_conf == 0):
        if not missing:
            continue
        samples = list(group)
        begin = left(samples[0].time_s)
        end = left(samples[-1].time_s + dt)
        for y, h in [(108, 124), (296, 110)]:
            svg.append(
                f'<rect x="{begin:.1f}" y="{y}" width="{end-begin:.1f}" '
                f'height="{h}" fill="{amber}" opacity=".12"/>'
            )
            for x in (begin, end):
                line(x, y, x, y + h, amber)
        label((begin + end) / 2, 94, "Map hidden", amber, 15, 600, "middle")
    curve(lambda r: speed(r.target_kmh), dim, dashed=True)
    curve(lambda r: speed(r.speed_kmh), green)
    curve(lambda r: steer(r.steer), blue)
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"
