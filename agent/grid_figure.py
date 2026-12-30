"""Portable vector figure derived from the three published grids."""
def draw(table):
    navy, teal, orange, grey = "#122E46", "#007A76", "#AD4C13", "#486176"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="420" '
           'viewBox="0 0 1080 420" role="img" aria-labelledby="title desc">',
           '<title id="title">整数约束改变了采样点的分配</title>',
           '<desc id="desc">左图比较对照尺度的等弧长目标与实际索引。右图按去噪顺序比较对照尺度与中位数尺度。</desc>',
           '<rect width="1080" height="420" fill="white"/>',
           '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def text(x, y, label, size=16, fill=navy, bold=False, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{700 if bold else 400}" fill="{fill}">{label}</text>')

    def line(x1, y1, x2, y2, color="#DCE5E9", width=1):
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    text(28, 36, "A   理想位置与实际索引", 22, bold=True)
    text(28, 66, "对照尺度法，放大升序排列的第 0–90 号点", 16, grey)
    line(533, 23, 533, 395)
    x = lambda i: 64 + 4.8*i
    y = lambda t: 350 - 2.6*t
    for tick in (0, 30, 60, 90):
        line(64, y(tick), 496, y(tick))
        text(52, y(tick)+6, tick, 15, grey, anchor="end")
        text(x(tick), 374, tick, 15, grey, anchor="middle")
    text(28, 97, "训练索引", 15, grey)
    text(280, 404, "目标点编号（从小到大）", 16, grey, anchor="middle")
    for column, color in (("control", teal), ("control_target", orange)):
        points = " ".join(f"{x(i):.1f},{y(float(row[column])):.1f}" for i, row in enumerate(table[:91]))
        svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3.6"/>')
    line(x(50), y(50), x(50), y(float(table[50]["control_target"])), "#95A9B4", 2)
    for col, color, label in (("control", teal, "实际"), ("control_target", orange, "目标")):
        value = float(table[50][col])
        svg.append(f'<circle cx="{x(50)}" cy="{y(value):.1f}" r="5" fill="{color}"/>')
        dx = 12 if col == "control" else -96
        offset = 7 if col == "control" else -15
        text(x(50)+dx, round(y(value))+offset, f"{label} {value:.1f}", 17, color, True)

    text(562, 36, "B   两种尺度在同一位置选中相同索引吗？", 22, bold=True)
    text(562, 66, "逐基因尺度与单一中位数尺度，按反向更新顺序比较", 16, grey)
    for top, suffix, label in ((109, "_target", "分别就近取整"), (266, "", "再要求索引互异且递增")):
        same = [round(float(r["control"+suffix])) == round(float(r["median"+suffix]))
                for r in reversed(table)]
        text(562, top, label, 17, bold=True)
        text(1039, top, f"{sum(same)} / {len(same)} 相同", 18, teal, True, "end")
        for i, match in enumerate(same):
            left, row = 563 + i % 20 * 24, top + 12 + i // 20 * 19
            fill = teal if match else "#E1E7EB"
            svg.append(f'<rect x="{left}" y="{row}" width="20" height="15" rx="2" fill="{fill}"/>')
    text(562, 404, "每格一次更新，从左到右、从上到下。深色相同，浅色不同。", 15, grey)
    return "\n".join(svg + ["</g>", "</svg>", ""])
