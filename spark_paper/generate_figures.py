from pathlib import Path
import argparse
import json
import math

ROOT = Path('/Users/varundaiya/ci1-external/spark_cpt')
OUT = Path(__file__).resolve().parent / 'figures'
LANGS = ['hi', 'bn', 'ta', 'te', 'kn', 'mr', 'gu']
NAMES = {'hi': 'Hindi', 'bn': 'Bengali', 'ta': 'Tamil', 'te': 'Telugu', 'kn': 'Kannada', 'mr': 'Marathi', 'gu': 'Gujarati'}
COLORS = {'hi': 'ciBlue', 'bn': 'ciGold', 'ta': 'ciGreen', 'te': 'ciPurple', 'kn': 'ciOrange', 'mr': 'ciTeal', 'gu': 'ciRose'}
RUNS = ['window1_cpt', 'window2_cpt', 'window3_cpt', 'restore3b', 'final_a1', 'final_a2', 'final_b1', 'final_b2']


def load(name):
    return json.loads(Path(name).read_text())


def events(run, data):
    return [json.loads(line) for line in (data / f'{run}.events.jsonl').read_text().splitlines()]


def fmt(value):
    return f'{value:.4f}'


def write(name, text):
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=ROOT / 'paper_data',
                        help='external directory containing archived CPT contracts and event logs')
    args = parser.parse_args()
    data = args.data_root.resolve()

    pipeline = r'''\begin{figure}[htbp]
\centering
\begin{tikzpicture}[stage/.style={draw=ciRule,rounded corners=1.5pt,fill=ciLight,text=ciNavy,align=center,minimum height=1.45cm,font=\small}, flow/.style={-{Stealth[length=2.2mm]},draw=ciBlue,thick}, note/.style={font=\scriptsize,text=ciSlate,align=center}]
\node[stage,text width=2.35cm] (a) at (0,0) {\textbf{Vocabulary}\\65,536 tokens};
\node[stage,text width=2.35cm] (b) at (3.2,0) {\textbf{Alignment}\\New rows};
\node[stage,text width=2.35cm] (c) at (6.4,0) {\textbf{Stable CPT}\\Balanced replay};
\node[stage,text width=2.35cm] (d) at (9.6,0) {\textbf{Cosine annealing}\\Quality consolidation};
\node[stage,text width=2.35cm] (e) at (12.8,0) {\textbf{Assistant SFT}\\Thinking + non-thinking};
\draw[flow] (a) -- (b);
\draw[flow] (b) -- (c);
\draw[flow] (c) -- (d);
\draw[flow] (d) -- (e);
\node[note] at (1.6,-1.15) {24.7--41.9\% fewer tokens};
\node[note] at (4.8,-1.15) {New vocabulary rows};
\node[note] at (8.0,-1.15) {50\% Indic / 50\% replay};
\node[note] at (11.2,-1.15) {Native-prose-rich mixture};
\end{tikzpicture}
\caption{Terminus 1.5B development pipeline. A compact multilingual vocabulary is aligned and adapted through continual pre-training. The assistant recipe uses shared weights for thinking and non-thinking modes. The archived CPT trajectory ends before the nominal annealing endpoint; the diagram is not a statement of completed 32K or agent evaluation.}
\label{fig:pipeline}
\end{figure}'''
    write('pipeline.tex', pipeline)

    stock = load(data.parent / 'eval/results_v4/bpb_stock.json')['groups']
    transplant = load(data.parent / 'eval/results_v5/bpb_transplanted.json')['groups']
    all_events = {run: events(run, data) for run in RUNS}

    final_tokens = max(row['tokens'] for rows in all_events.values() for row in rows if 'tokens' in row)
    anneal_start = 50e9
    alignment_end = 0.610912766
    warmup_end = alignment_end + 1.006632960
    panel_width = 13.8
    bpb_offset = 0.66
    bpb_width = 13.2

    def loss_x(tokens):
        return tokens / 60e9 * panel_width

    def bpb_x(tokens):
        return bpb_offset + tokens / 60e9 * bpb_width

    train_points = []
    for run in RUNS:
        rows = [r for r in all_events[run] if 'loss' in r]
        smoothed = []
        for i, row in enumerate(rows):
            window = rows[max(0, i - 19):i + 1]
            smoothed.append((row['tokens'] / 1e9, sum(x['loss'] for x in window) / len(window)))
        stride = max(1, len(smoothed) // 45)
        train_points.extend(smoothed[::stride])
    loss_coords = ' '.join(f'({fmt(loss_x(t))},{fmt((loss - 1.2) * 3.0)})' for t, loss in train_points)
    lr_points = []
    for i in range(241):
        t = 60e9 * i / 240
        if t < alignment_end * 1e9:
            scale = 0
        elif t <= warmup_end * 1e9:
            scale = (t - alignment_end * 1e9) / (warmup_end * 1e9 - alignment_end * 1e9)
        elif t <= anneal_start:
            scale = 1
        else:
            scale = 0.5 * (1 + math.cos(math.pi * (t - anneal_start) / 10e9))
        lr_points.append((loss_x(t), scale * 2.5))
    lr_coords = ' '.join(f'({fmt(x)},{fmt(y)})' for x, y in lr_points)

    parts = [r'''\begin{figure}[htbp]
\centering
\textbf{Panel A: Training loss and nominal learning-rate schedule}\par\vspace{2mm}
\begin{tikzpicture}[scale=0.82, every node/.style={transform shape}]
\fill[ciLight] (0,0) rectangle (0.1405,2.7);
\fill[ciGold!8] (11.5,0) rectangle (13.8,2.7);
\draw[->,draw=ciSlate] (0,0) -- (14.1,0);
\draw[->,draw=ciSlate] (0,0) -- (0,2.85) node[above,font=\scriptsize,text=ciSlate] {Loss};
\node[font=\scriptsize,text=ciSlate] at (6.9,-0.45) {Nominal 60B-schedule progress (\%)};
''']
    for pct in range(0, 101, 20):
        x = panel_width * pct / 100
        parts.append(f'\\draw[draw=ciRule] ({fmt(x)},0) -- ({fmt(x)},0.04) node[below=2pt,font=\\scriptsize,text=ciSlate] {{{pct}}};')
    for loss in [1.2, 1.4, 1.6, 1.8, 2.0]:
        y = (loss - 1.2) * 3
        parts.append(f'\\draw[draw=ciRule] (0,{fmt(y)}) -- (0.04,{fmt(y)}) node[left=2pt,font=\\scriptsize,text=ciSlate] {{{loss:.1f}}};')
    for frac in [0, 0.5, 1.0]:
        y = frac * 2.5
        parts.append(f'\\draw[draw=ciRule] (13.76,{fmt(y)}) -- (13.8,{fmt(y)}) node[right=2pt,font=\\scriptsize,text=ciSlate] {{{frac:.1f}}};')
    parts.append(r'''\draw[ciBlue,thick] plot coordinates {''')
    parts.append(loss_coords)
    parts.append(r'''};
\draw[ciGold,dashed,thick] plot coordinates {''')
    parts.append(lr_coords)
    parts.append(r'''};
\node[font=\scriptsize,text=ciBlue,anchor=west] at (0.45,2.15) {20-update mean training loss};
\node[font=\scriptsize,text=ciGold,anchor=west] at (9.0,2.15) {Learning-rate fraction};
\end{tikzpicture}
\par\vspace{4mm}
\textbf{Panel B: Native-script BPB recovery}\par\vspace{2mm}
\begin{tikzpicture}[scale=0.82, every node/.style={transform shape}]
\draw[->,draw=ciSlate] (0,0) -- (14.1,0);
\draw[->,draw=ciSlate] (0,0) -- (0,2.75) node[above,font=\scriptsize,text=ciSlate] {Bits per byte};
\node[font=\scriptsize,text=ciSlate] at (7.3,-0.45) {Nominal 60B-schedule progress (\%)};
''')
    for pct in range(0, 101, 20):
        x = bpb_offset + bpb_width * pct / 100
        parts.append(f'\\draw[draw=ciRule] ({fmt(x)},0) -- ({fmt(x)},0.04) node[below=2pt,font=\\scriptsize,text=ciSlate] {{{pct}}};')
    for bpb in [0.4, 0.6, 0.8, 1.0, 1.2]:
        y = (bpb - 0.3) * 2.4
        parts.append(f'\\draw[draw=ciRule] (0,{fmt(y)}) -- (0.04,{fmt(y)}) node[left=2pt,font=\\scriptsize,text=ciSlate] {{{bpb:.1f}}};')

    for lang in LANGS:
        points = []
        for run in RUNS:
            for row in all_events[run]:
                if row.get('event') == 'eval':
                    value = row['groups'][f'{lang}/native']['bits_per_byte']
                    points.append((row['tokens'], value))
        coords = ' '.join(f'({fmt(bpb_x(t))},{fmt((value - 0.3) * 2.4)})' for t, value in points)
        parts.append(f'\\draw[{COLORS[lang]},thick] plot coordinates {{{coords}}};')
        donor = stock[f'{lang}/native']['bits_per_byte']
        initial = transplant[f'{lang}/native']['bits_per_byte']
        parts.append(f'\\draw[{COLORS[lang]},fill=white] (0.22,{fmt((donor - 0.3) * 2.4)}) rectangle ++(0.11,0.11);')
        parts.append(f'\\fill[{COLORS[lang]}] (0.66,{fmt((initial - 0.3) * 2.4)}) circle (0.055);')

    english_points = []
    for run in RUNS:
        for row in all_events[run]:
            if row.get('event') == 'eval':
                english_points.append((row['tokens'], row['summary']['english']))
    english_coords = ' '.join(f'({fmt(bpb_x(t))},{fmt((value - 0.3) * 2.4)})' for t, value in english_points)
    parts.append(f'\\draw[ciNavy,dashed,thick] plot coordinates {{{english_coords}}};')
    for x, data, mark in [(0.22, stock, 'square'), (0.66, transplant, 'circle')]:
        value = sum(data[f'en/{domain}']['bits_per_byte'] for domain in ['code', 'math', 'web']) / 3
        if mark == 'square':
            parts.append(f'\\draw[ciNavy,fill=white] ({fmt(x)},{fmt((value - 0.3) * 2.4)}) rectangle ++(0.11,0.11);')
        else:
            parts.append(f'\\fill[ciNavy] ({fmt(x)},{fmt((value - 0.3) * 2.4)}) circle (0.055);')

    legend_left = '\\\\'.join(f'\\textcolor{{{COLORS[l]}}}{{\\rule{{0.22cm}}{{0.045cm}}}} {NAMES[l]}' for l in LANGS[:4])
    legend_right = '\\\\'.join(f'\\textcolor{{{COLORS[l]}}}{{\\rule{{0.22cm}}{{0.045cm}}}} {NAMES[l]}' for l in LANGS[4:])
    parts.append(f'\\node[align=left,font=\\scriptsize,text=ciNavy] at (9.2,2.35) {{{legend_left}}};')
    parts.append(f'\\node[align=left,font=\\scriptsize,text=ciNavy] at (11.8,2.35) {{{legend_right}\\\\\\textcolor{{ciNavy}}{{\\rule{{0.22cm}}{{0.045cm}}}} English mean}};')
    parts.append(r'''\node[align=left,font=\scriptsize,text=ciSlate] at (2.0,2.45) {$\square$ Spark \quad $\bullet$ initial};
\end{tikzpicture}
\caption{Archived CPT dynamics. (a) Training loss against the nominal 60B schedule and its learning-rate curve. (b) Held-out native-script BPB for each target language; English domain mean is dashed. Squares are donor values and circles are pre-alignment values. The last recorded point is 56.72B targets (94.5\% of the nominal horizon), not a completed anneal. Loss across source windows is descriptive and not a controlled ablation.}
\label{fig:dynamics}
\end{figure}''')
    write('dynamics.tex', '\n'.join(parts))

    parts = [r'''\begin{figure}[htbp]
\centering
\begin{tikzpicture}[scale=0.82, every node/.style={transform shape}]
\draw[->,draw=ciSlate] (0,0) -- (14.2,0);
\draw[->,draw=ciSlate] (0,0) -- (0,3.6) node[above left=1pt and -14pt,font=\scriptsize,text=ciSlate] {Bytes per token};
''']
    for v in [0, 2, 4, 6, 8, 10]:
        y = v * 0.32
        parts.append(f'\\draw[draw=ciRule] (0,{fmt(y)}) -- (0.04,{fmt(y)}) node[left=2pt,font=\\scriptsize,text=ciSlate] {{{v}}};')
    for i, lang in enumerate(LANGS):
        x = 1.0 + i * 1.9
        a = stock[f'{lang}/native']['bytes_per_token']
        b = transplant[f'{lang}/native']['bytes_per_token']
        reduction = 100 * (1 - a / b)
        parts.append(f'\\fill[ciRule] ({fmt(x - 0.65)},0) rectangle ++(0.55,{fmt(a * 0.32)});')
        parts.append(f'\\fill[ciBlue] ({fmt(x + 0.02)},0) rectangle ++(0.55,{fmt(b * 0.32)});')
        parts.append(f'\\node[font=\\scriptsize,text=ciNavy] at ({fmt(x - 0.15)},{fmt(b * 0.32 + 0.18)}) {{{reduction:.1f}\\%}};')
        parts.append(f'\\node[font=\\scriptsize,text=ciSlate] at ({fmt(x - 0.15)},-0.25) {{{NAMES[lang]}}};')
    parts.append(r'''\node[font=\scriptsize,text=ciNavy,align=left] at (10.3,3.35) {\textcolor{ciRule}{\rule{0.25cm}{0.12cm}} Source \quad \textcolor{ciBlue}{\rule{0.25cm}{0.12cm}} Terminus};
\end{tikzpicture}
\caption{Native-script tokenizer compression on identical held-out documents (100 per language). Longer bars are better: Terminus represents more UTF-8 bytes per token. Labels show token-count reduction.}
\label{fig:tokenizer}
\end{figure}''')
    write('tokenizer.tex', '\n'.join(parts))

    print('Generated pipeline, dynamics, and tokenizer figures')


if __name__ == '__main__':
    main()
