# -*- coding: utf-8 -*-


import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(
    os.path.abspath(__file__)), ".."))

LABELS = ["Favor", "Against", "Neutral", "Irrelevant"]



# Label handling and confusion matrices (pure Python)


def _to_index(label):
    if isinstance(label, int):
        return label
    s = str(label).strip()
    for i, name in enumerate(LABELS):
        if name.lower() == s.lower() or s.lower() == name.lower()[0]:
            return i
    raise ValueError("unknown label: %r" % (label,))


def majority_vote(runs):
    if not isinstance(runs, list):
        runs = [runs]
    if not runs:
        raise ValueError("empty predictions list")
    return max(set(runs), key=runs.count)


def load_pairs(path):
    
    pairs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            y = _to_index(d["label"])
            p = _to_index(majority_vote(d["predictions"]))
            pairs.append((y, p))
    return pairs


def confusion_matrix(pairs):
    m = [[0] * 4 for _ in range(4)]
    for y, p in pairs:
        m[y][p] += 1
    return m


def confusion_rates(matrix):
    
    n_row = sum(matrix[2]) or 1
    i_row = sum(matrix[3]) or 1
    return matrix[2][3] / n_row, matrix[3][2] / i_row



# Minimal vector-PDF writer (stdlib only)


def _esc(s):
    return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


class _PDF:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.ops = []
        self.ops.append("1 1 1 rg 0 0 %.2f %.2f re f" % (width, height))

    def rect(self, x, y, w, h, rgb):
        r, g, b = rgb
        self.ops.append("%.4f %.4f %.4f rg %.2f %.2f %.2f %.2f re f"
                        % (r, g, b, x, y, w, h))

    def text(self, x, y, s, size, bold=False, rgb=(0, 0, 0),
             centered=False, rotate90=False):
        font = "/F2" if bold else "/F1"
        if centered:
            x -= 0.50 * size * len(s) / 2.0
        if rotate90:
            self.ops.append("BT %s %.1f Tf 0 1 -1 0 %.2f %.2f Tm (%s) Tj ET"
                            % (font, size, x, y, _esc(s)))
        else:
            self.ops.append("BT %s %.1f Tf %.2f %.2f Td (%s) Tj ET"
                            % (font, size, x, y, _esc(s)))

    def save(self, path):
        content = "\n".join(self.ops).encode("latin-1")
        objects = []
        objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
        objects.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
        page = ("<< /Type /Page /Parent 2 0 R "
                "/MediaBox [0 0 %.0f %.0f] "
                "/Resources << /Font << /F1 4 0 R /F2 5 0 R >> >> "
                "/Contents 6 0 R >>" % (self.width, self.height))
        objects.append(page.encode("latin-1"))
        objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
                       b"/Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Type /Font /Subtype /Type1 "
                       b"/BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
        objects.append(b"<< /Length %d >>\nstream\n" % len(content)
                       + content + b"\nendstream")

        out = bytearray(b"%PDF-1.4\n")
        offsets = [0]
        for i, obj in enumerate(objects, start=1):
            offsets.append(len(out))
            out += ("%d 0 obj\n" % i).encode("latin-1") + obj + b"\nendobj\n"
        xref_pos = len(out)
        out += ("xref\n0 %d\n" % (len(objects) + 1)).encode("latin-1")
        out += b"0000000000 65535 f \n"
        for off in offsets[1:]:
            out += ("%010d 00000 n \n" % off).encode("latin-1")
        out += ("trailer\n<< /Size %d /Root 1 0 R >>\n"
                "startxref\n%d\n%%%%EOF\n"
                % (len(objects) + 1, xref_pos)).encode("latin-1")
        with open(path, "wb") as f:
            f.write(out)



# Figure layout


def _cell_rgb(t):
    
    return (1.0 - 0.88 * t, 1.0 - 0.56 * t, 1.0 - 0.22 * t)


def build_pdf(panels, path):
    
    W, H = 900.0, 470.0
    pdf = _PDF(W, H)
    panel = 340.0
    gap = 80.0
    margin = 60.0
    grid_top = H - 64.0
    grid_bottom = grid_top - panel
    positions = [margin, margin + panel + gap]

    for (title, matrix), x0 in zip(panels, positions):
        maxv = max(max(r) for r in matrix) or 1
        # title
        pdf.text(x0 + panel / 2.0, H - 30.0, title, 13,
                 bold=True, centered=True)
        # cells
        cell = panel / 4.0
        for i in range(4):
            for j in range(4):
                v = matrix[i][j]
                t = v / maxv
                cx = x0 + j * cell
                cy = grid_bottom + (3 - i) * cell
                pdf.rect(cx + 1.5, cy + 1.5, cell - 3.0, cell - 3.0,
                         _cell_rgb(t))
                txt_rgb = (1, 1, 1) if t > 0.45 else (0, 0, 0)
                pdf.text(cx + cell / 2.0, cy + cell / 2.0 - 4.0,
                         str(v), 11, bold=True, rgb=txt_rgb, centered=True)
        # column labels (predicted)
        for j, name in enumerate(LABELS):
            pdf.text(x0 + (j + 0.5) * cell, grid_bottom - 18.0, name, 9,
                     centered=True)
        pdf.text(x0 + panel / 2.0, grid_bottom - 40.0, "Predicted label",
                 10, bold=True, centered=True)
        # row labels (true), rotated along the left edge
        for i, name in enumerate(LABELS):
            cy = grid_bottom + (3 - i) * cell
            pdf.text(x0 - 14.0, cy + cell / 2.0, name, 9, rotate90=True,
                     centered=True)
        pdf.text(x0 - 26.0, grid_bottom + panel / 2.0, "True label",
                 10, bold=True, rotate90=True, centered=True)

    pdf.save(path)






def demo_pairs(seed, diag_prob, n_to_i_extra=0.0):
    
    rng = random.Random(seed)
    pairs = []
    for _ in range(1200):
        y = rng.randrange(4)
        if rng.random() < diag_prob:
            p = y
        elif y == 2 and rng.random() < n_to_i_extra:
            p = 3
        else:
            p = rng.choice([c for c in range(4) if c != y])
        pairs.append((y, p))
    return pairs




def _report(name, matrix):
    n_to_i, i_to_n = confusion_rates(matrix)
    total = sum(sum(r) for r in matrix)
    print("\n%s (n=%d, rows=true, cols=predicted):" % (name, total))
    print("        " + "".join("%12s" % l for l in LABELS))
    for i, row in enumerate(matrix):
        print("%12s" % LABELS[i] + "".join("%12d" % v for v in row))
    print("N -> I rate: %.2f%%" % (100 * n_to_i))
    print("I -> N rate: %.2f%%" % (100 * i_to_n))


def main():
    parser = argparse.ArgumentParser(
        description="Confusion-matrix heatmaps (paper Sec. VI-B).")
    parser.add_argument("--kirp", help="KIRP predictions JSONL")
    parser.add_argument("--base", help="baseline predictions JSONL")
    parser.add_argument("--kirp-name", default="KIRP")
    parser.add_argument("--base-name", default="DeepSeek-V4-RCoT")
    parser.add_argument("--output", default="confusion_heatmaps.pdf")
    parser.add_argument("--demo", action="store_true",
                        help="generate demonstration heatmaps from "
                             "synthetic data")
    args = parser.parse_args()

    if args.demo:
        pairs_k = demo_pairs(42, 0.86, n_to_i_extra=0.02)
        pairs_b = demo_pairs(43, 0.80, n_to_i_extra=0.07)
        out = args.output if args.output != "confusion_heatmaps.pdf" \
            else "confusion_heatmaps_demo.pdf"
    else:
        if not args.kirp or not args.base:
            parser.error("--kirp and --base are required (or use --demo)")
        pairs_k = load_pairs(args.kirp)
        pairs_b = load_pairs(args.base)
        out = args.output

    matrix_k = confusion_matrix(pairs_k)
    matrix_b = confusion_matrix(pairs_b)
    _report(args.kirp_name, matrix_k)
    _report(args.base_name, matrix_b)

    build_pdf([(args.kirp_name, matrix_k), (args.base_name, matrix_b)], out)
    print("\nFigure written to %s" % out)


if __name__ == "__main__":
    main()
