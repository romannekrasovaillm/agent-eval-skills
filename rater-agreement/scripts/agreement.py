#!/usr/bin/env python3
"""Метрики межоценочного согласия: Cohen's/weighted/Fleiss' kappa,
Krippendorff's alpha, ICC, percent agreement.

Вход: CSV (колонки = оценщики, строки = объекты; первая строка — заголовок)
или JSON вида {"raters": {"human": [...], "grm": [...]}}.
Пропуски: пустая ячейка / NA / null (допустимы только для alpha).

Зависимости: numpy.
"""
import argparse
import csv
import json
import math
import sys

import numpy as np

MISSING = {"", "na", "n/a", "none", "null", "nan"}


def load(path):
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)["raters"]
        names = list(data)
        cols = [data[n] for n in names]
        n = max(len(c) for c in cols)
        rows = [[str(c[i]) if i < len(c) and c[i] is not None else ""
                 for c in cols] for i in range(n)]
        return names, rows
    with open(path, encoding="utf-8") as f:
        rdr = list(csv.reader(f))
    return rdr[0], rdr[1:]


def clean(rows):
    """-> матрица объекты×оценщики со значениями str или None."""
    out = []
    for r in rows:
        out.append([None if str(v).strip().lower() in MISSING else str(v).strip()
                    for v in r])
    return out


def complete_pairs(mat):
    full = [r for r in mat if all(v is not None for v in r)]
    dropped = len(mat) - len(full)
    return full, dropped


def is_numeric(mat):
    try:
        for r in mat:
            for v in r:
                if v is not None:
                    float(v)
        return True
    except ValueError:
        return False


# ---------- метрики ----------

def percent_agreement(a, b):
    return sum(x == y for x, y in zip(a, b)) / len(a)


def cohen_kappa(a, b, weights=None):
    cats = sorted(set(a) | set(b), key=lambda x: (len(x), x))
    k = len(cats)
    idx = {c: i for i, c in enumerate(cats)}
    n = len(a)
    obs = np.zeros((k, k))
    for x, y in zip(a, b):
        obs[idx[x], idx[y]] += 1
    obs /= n
    pa = obs.sum(axis=1)
    pb = obs.sum(axis=0)
    exp = np.outer(pa, pb)
    if weights is None:
        w = np.eye(k)
    else:
        try:
            vals = np.array([float(c) for c in cats])
        except ValueError:
            vals = np.arange(k, dtype=float)
        d = np.abs(vals[:, None] - vals[None, :])
        rng = d.max() or 1.0
        w = 1 - (d / rng) ** (2 if weights == "quadratic" else 1)
    po = (w * obs).sum()
    pe = (w * exp).sum()
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def fleiss_kappa(mat):
    cats = sorted({v for r in mat for v in r}, key=lambda x: (len(x), x))
    idx = {c: i for i, c in enumerate(cats)}
    N, n = len(mat), len(mat[0])
    counts = np.zeros((N, len(cats)))
    for i, r in enumerate(mat):
        for v in r:
            counts[i, idx[v]] += 1
    p_i = (counts * (counts - 1)).sum(axis=1) / (n * (n - 1))
    Po = p_i.mean()
    pj = counts.sum(axis=0) / (N * n)
    Pe = (pj ** 2).sum()
    return (Po - Pe) / (1 - Pe) if Pe < 1 else 1.0


def krippendorff_alpha(mat, level="nominal"):
    """mat: объекты×оценщики, None допустим."""
    # собрать значения по юнитам (только юниты с >=2 оценками)
    units = [[v for v in r if v is not None] for r in mat]
    units = [u for u in units if len(u) >= 2]
    if not units:
        raise ValueError("Нет юнитов с >=2 оценками")
    all_vals = [v for u in units for v in u]
    if level in ("ordinal", "interval", "ratio"):
        try:
            conv = {v: float(v) for v in set(all_vals)}
        except ValueError:
            ranked = sorted(set(all_vals), key=lambda x: (len(x), x))
            conv = {v: float(i) for i, v in enumerate(ranked)}
    else:
        conv = None

    def delta2(a, b):
        if level == "nominal":
            return 0.0 if a == b else 1.0
        return (conv[a] - conv[b]) ** 2

    Do_num = Do_den = 0.0
    for u in units:
        m = len(u)
        s = sum(delta2(u[i], u[j]) for i in range(m) for j in range(m))
        Do_num += s / (m - 1)
        Do_den += m
    Do = Do_num / Do_den

    n_total = len(all_vals)
    De = sum(delta2(a, b) for a in all_vals for b in all_vals) / (
        n_total * (n_total - 1))
    if De == 0:
        return 1.0
    return 1 - Do / De


def icc(mat, icc_type="2,1"):
    """ICC(2,1) абсолютное согласие / ICC(3,1) консистентность (two-way)."""
    Y = np.array([[float(v) for v in r] for r in mat])
    n, k = Y.shape
    mean = Y.mean()
    row_m = Y.mean(axis=1)
    col_m = Y.mean(axis=0)
    SSR = k * ((row_m - mean) ** 2).sum()          # rows (subjects)
    SSC = n * ((col_m - mean) ** 2).sum()          # columns (raters)
    SST = ((Y - mean) ** 2).sum()
    SSE = SST - SSR - SSC
    MSR = SSR / (n - 1)
    MSC = SSC / (k - 1)
    MSE = SSE / ((n - 1) * (k - 1))
    if icc_type == "2,1":
        return (MSR - MSE) / (MSR + (k - 1) * MSE + k * (MSC - MSE) / n)
    if icc_type == "3,1":
        return (MSR - MSE) / (MSR + (k - 1) * MSE)
    raise ValueError("icc_type: 2,1 или 3,1")


# ---------- интерпретация ----------

def band(v):
    if v <= 0:
        return "не лучше случайного"
    for hi, name in [(0.20, "слабое"), (0.40, "умеренное"), (0.60, "среднее"),
                     (0.80, "хорошее"), (1.01, "почти полное")]:
        if v <= hi:
            return name


def category_balance(mat):
    from collections import Counter
    c = Counter(v for r in mat for v in r if v is not None)
    total = sum(c.values())
    return {k: round(v / total, 3) for k, v in c.most_common()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--metric", default="auto",
                    choices=["auto", "cohen", "weighted", "fleiss",
                             "alpha", "icc", "percent"])
    ap.add_argument("--weights", default="quadratic",
                    choices=["linear", "quadratic"])
    ap.add_argument("--level", default="nominal",
                    choices=["nominal", "ordinal", "interval", "ratio"])
    ap.add_argument("--icc-type", default="2,1", choices=["2,1", "3,1"])
    args = ap.parse_args()

    names, rows = load(args.path)
    mat = clean(rows)
    k_raters = len(names)
    metric = args.metric

    # автовыбор по decision tree
    if metric == "auto":
        full, _ = complete_pairs(mat)
        numeric = is_numeric(full)
        uniq = len({v for r in full for v in r})
        if numeric and uniq > 10:
            metric = "icc"
            why = f"числовая шкала, {uniq} уникальных значений > 10 → непрерывная → ICC"
        elif numeric:
            metric = "weighted" if k_raters == 2 else "alpha"
            args.level = "ordinal"
            why = (f"числовая шкала с {uniq} уровнями → порядковая; "
                   f"{k_raters} оценщика → "
                   + ("weighted Cohen's κ (квадратичные веса)" if k_raters == 2
                      else "Krippendorff's α (ordinal)"))
        else:
            metric = "cohen" if k_raters == 2 else "fleiss"
            why = (f"нечисловые категории → номинальная; {k_raters} оценщика → "
                   + ("Cohen's κ" if k_raters == 2 else "Fleiss' κ"))
        print(f"[auto] {why}\n")

    full, dropped = complete_pairs(mat)
    if dropped and metric != "alpha":
        print(f"Отброшено строк с пропусками: {dropped} "
              f"(пропуски поддерживает только --metric alpha)")

    if metric in ("cohen", "weighted", "percent") and k_raters != 2:
        sys.exit("Cohen's κ / percent — ровно для 2 оценщиков; "
                 "возьмите fleiss или alpha")

    if metric == "percent":
        a, b = [r[0] for r in full], [r[1] for r in full]
        v = percent_agreement(a, b)
        print(f"Percent agreement: {v:.3f}  (N={len(full)})")
        print("ВНИМАНИЕ: процент согласия обманывает при дисбалансе классов — "
              "считайте каппу.")
        return

    if metric == "cohen":
        a, b = [r[0] for r in full], [r[1] for r in full]
        v = cohen_kappa(a, b)
        label = "Cohen's Kappa"
    elif metric == "weighted":
        a, b = [r[0] for r in full], [r[1] for r in full]
        v = cohen_kappa(a, b, weights=args.weights)
        label = f"Weighted Cohen's Kappa ({args.weights})"
    elif metric == "fleiss":
        v = fleiss_kappa(full)
        label = "Fleiss' Kappa"
    elif metric == "alpha":
        v = krippendorff_alpha(mat, level=args.level)
        label = f"Krippendorff's Alpha ({args.level})"
    elif metric == "icc":
        v = icc(full, args.icc_type)
        label = f"ICC({args.icc_type})"

    N = len(full) if metric != "alpha" else len([r for r in mat
                                                 if sum(x is not None for x in r) >= 2])
    print(f"{label}: {v:.3f}  → {band(v)}  (N={N}, оценщиков: {k_raters})")

    # сопутствующая диагностика
    if metric != "icc":
        bal = category_balance(mat)
        print(f"Распределение категорий: {bal}")
        top = max(bal.values())
        if top > 0.8 and k_raters == 2 and metric in ("cohen", "weighted"):
            a, b = [r[0] for r in full], [r[1] for r in full]
            print(f"Дисбаланс (доминирует {top:.0%}) — kappa paradox возможен; "
                  f"percent agreement = {percent_agreement(a, b):.3f}")
    if N < 30:
        print(f"N={N} < 30 — доверительный интервал широкий, "
              f"интерпретируйте с осторожностью.")


if __name__ == "__main__":
    main()
