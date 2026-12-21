"""Draw class geometry for both schedules using only the standard library."""
from pathlib import Path
from statistics import mean
from csv import DictReader

ROOT = Path(__file__).resolve().parents[1]
plans = [('余弦衰减', 'course_main_s5_runs.csv', '#126e84'), ('预热后恒定', 'constant.csv', '#bc5024')]
rows = []
for _, filename, _ in plans:
    with (ROOT / 'results' / filename).open(encoding='utf-8-sig') as f:
        rows.append(list(DictReader(f)))
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 370" width="1040" height="370" font-family="PingFang SC, sans-serif" font-size="18" fill="#15324a">']
for i, (key, label) in enumerate([('cdnv_labeled', '标注训练图'), ('cdnv_test', '测试图')]):
    origin = 520*i
    svg.append(f'<text x="{origin+12}" y="31" font-size="22" font-weight="bold">{label} · CDNV</text>')
    limit = max(float(r[key]) for run in rows for r in run)*1.05
    for j, group in enumerate(['Fixed25', 'Early', 'Late', 'Shuffled']):
        y = 81+71*j
        svg.append(f'<text x="{origin+12}" y="{y+6}">{group}</text>')
        for k, (_, _, color) in enumerate(plans):
            value = mean(float(r[key]) for r in rows[k] if r['group']==group)
            x = origin+108
            w = 305*value/limit
            b = y-20+24*k
            svg.append(f'<rect x="{x}" y="{b}" width="{w}" height="16" fill="{color}"/><text x="{x+w+8}" y="{b+15}">{value:.3f}</text>')
for k,(title,_,color) in enumerate(plans):
    x = 12+185*k
    svg.append(f'<rect x="{x}" y="339" width="24" height="15" fill="{color}"/><text x="{x+33}" y="354">{title}</text>')
svg.append('<text x="508" y="354">五个种子的均值 · 两图均从零起，横轴量程不同</text></svg>')
(ROOT / 'figures' / 'cdnv.svg').write_text('\n'.join(svg), encoding='utf-8')
