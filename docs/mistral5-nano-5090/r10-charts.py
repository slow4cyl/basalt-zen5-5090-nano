"""Draw the R10 figures with the Nano guide's Geist fonts and layout checks."""

import argparse
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
R9 = runpy.run_path(str(HERE / 'r9-charts.py'))
drawing = R9['drawing']
COPPER, SKY, PAPER, MUTED, HAIR = [R9[k] for k in ('COPPER', 'SKY', 'PAPER', 'MUTED', 'HAIR')]
COLORS = (SKY, COPPER)


class Figure(drawing['Page']):
    note = R9['Figure'].note
    finish = R9['Figure'].finish

    def __init__(self, phone, title, subtitle, index, height):
        super().__init__(HERE.parents[1], phone, height)
        x, y = self.pad, 55 if phone else 76
        for i, h in enumerate((19, 30, 24)):
            self.box(x+i*14, y-h, 10, h, COPPER if i == 1 else MUTED)
        label = 'NANO R10' if phone else 'MISTRAL 5 NANO    /    R10'
        self.text(x+55, y, f'{label}   /   {index:02}', 26 if phone else 32, COPPER, 610, mono=True)
        self.text(self.right, y, 'RTX 5090 · 600 W' if phone else 'EPYC 4585PX   /   RTX 5090   /   600 W',
                  26 if phone else 32, MUTED, 520, mono=True, align='right')
        self.text(x, 127 if phone else 179, title, 48 if phone else 76, PAPER, 645, limit=self.w-2*x)
        self.text(x, 176 if phone else 244, subtitle, 27 if phone else 38, MUTED, 470, limit=self.w-2*x)


def pair(fig, x, y, end, label, a, b, scale, decimals):
    phone = fig.phone
    fig.text(x, y, label, 30 if phone else 40, PAPER, 540)
    fig.text(end, y, f'{100*(b/a-1):+.1f}%', 28 if phone else 38, COPPER if b < a else MUTED,
             590, mono=True, align='right')
    start = x+(81 if phone else 119)
    width = end-start-(121 if phone else 173)
    for j, (arm, value, color) in enumerate(zip(('R9', 'R10'), (a, b), COLORS)):
        by = y+(45+42*j if phone else 61+56*j)
        fig.text(x, by, arm, 26 if phone else 34, color, 570)
        fig.box(start, by-(18 if phone else 24), width*value/scale, 16 if phone else 22, color)
        fig.text(end, by, f'{value:,.{decimals}f}', 27 if phone else 35, color, 580, mono=True, align='right')


def vision(phone, rows):
    fig = Figure(phone, 'Six new images' if phone else 'Time to first output on six new images',
                 'First output in ms   ·   Lower is better' if phone else
                 'Milliseconds to first streamed text or reasoning   ·   One request per image per build   ·   Lower is better',
                 1, 1410 if phone else 1115)
    assert len(rows) == 6
    for col, title in enumerate(('Desktop charts', 'Phone charts')):
        x = fig.pad if phone else fig.pad + 1060*col
        end = fig.right if phone else x+972
        y = 248+col*538 if phone else 347
        fig.text(x, y, title, 35 if phone else 48, PAPER, 650)
        fig.line(x, y+21, end, y+21, HAIR, 2)
        for i, label in enumerate(('Report reuse', 'Context length', 'Chat and prose')):
            row = rows[3*col+i]
            top = y+(74+150*i if phone else 95+206*i)
            pair(fig, x, top, end, label, row['r9_ms'], row['r10_ms'], 1200, 1)
    fig.note('All six waits combined fell from 6.869 s to 5.659 s. Both versions read the same six titles.',
             ['One request per image on each build.', 'Combined wait fell from 6.869 s to 5.659 s.'])
    return fig


def service(phone, stats):
    fig = Figure(phone, 'All 42 requests' if phone else 'Where the 42 requests spent time',
                 'Total seconds   ·   Lower is better' if phone else
                 'Seconds from sending each request to completion   ·   Sums by workload   ·   Lower is better',
                 2, 1310 if phone else 1080)
    groups = list(stats['r9']['wall_ms'])
    for j, (label, count) in enumerate(zip(groups, [6, 9, 11, 4, 12], strict=True)):
        a, b = (stats[s]['wall_ms'][label]/1000 for s in ('r9', 'r10'))
        if phone:
            pair(fig, fig.pad, 266+j*159, fig.right, f'{label}  ·  {count}', a, b, 8.5, 3)
        else:
            y = 367+130*j
            fig.text(fig.pad, y+29, f'{label}  ·  {count}', 40, PAPER, 550)
            for k, (arm, value, color) in enumerate(zip(('R9', 'R10'), (a, b), COLORS)):
                by = y+k*52
                fig.text(645, by, arm, 34, color, 570)
                fig.box(764, by-25, 925*value/8.5, 22, color)
                fig.text(1875, by, f'{value:.3f}', 35, color, 580, mono=True, align='right')
            fig.text(fig.right, y+29, f'{100*(b/a-1):+.1f}%', 35, COPPER if b < a else MUTED,
                     590, mono=True, align='right')
    fig.line(fig.pad, 1050 if phone else 944, fig.right, 1050 if phone else 944, HAIR, 2)
    for i, arm in enumerate(('r9', 'r10')):
        x = fig.pad + (342 if phone else 1060)*i
        seconds = stats[arm]['total_ms']/1000
        fig.text(x, 1119 if phone else 1015, f'{arm.upper()}   {seconds:.3f} s', 33 if phone else 50,
                 COLORS[i], 600, mono=True)
    if phone:
        fig.note('', ['Numbers beside labels count requests.', 'One run each, including warmup and', 'three expected errors per build.'])
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    rows, stats = runpy.run_path(str(HERE/'r10_data.py'))['load']()
    for phone in (False, True):
        for slug, fig in [('vision', vision(phone, rows)), ('service', service(phone, stats))]:
            fig.finish(HERE / 'images' / ('r10-' + slug + ('-phone' if phone else '-web') + '.png'), args.check)


if __name__ == '__main__':
    main()
