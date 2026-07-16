#!/usr/bin/env python3
"""Анализ трейсов LLM-системы: поведенческие сигналы агентности (A1-A6).

Вход: один или несколько JSONL-файлов, каждая строка — событие.
Минимальные поля события (лишние игнорируются, синонимы маппятся автоматически):
    run_id   — идентификатор прогона (session_id / trace_id)
    step     — порядковый номер шага (или timestamp для сортировки)
    type     — llm_call | tool_call | tool_result | final
    name     — имя инструмента (для tool_call/tool_result)
    status   — ok | error (опционально)

Использование:
    python analyze_trace.py trace1.jsonl [trace2.jsonl ...] [--json out.json]
"""
import argparse
import json
import statistics
import sys

SYNONYMS = {
    "run_id": ["run_id", "trace_id", "session_id", "conversation_id", "thread_id"],
    "step": ["step", "index", "seq", "timestamp", "ts", "start_time"],
    "type": ["type", "event", "kind", "span_kind", "role"],
    "name": ["name", "tool", "tool_name", "function", "span_name"],
    "status": ["status", "level", "error", "outcome"],
}

TYPE_MAP = {
    "llm": "llm_call", "llm_call": "llm_call", "chat": "llm_call",
    "completion": "llm_call", "assistant": "llm_call", "generation": "llm_call",
    "tool": "tool_call", "tool_call": "tool_call", "function_call": "tool_call",
    "action": "tool_call",
    "tool_result": "tool_result", "observation": "tool_result",
    "function_result": "tool_result", "tool_response": "tool_result",
    "final": "final", "final_answer": "final", "end": "final", "output": "final",
}


def norm(ev):
    out = {}
    low = {k.lower(): v for k, v in ev.items()}
    for field, keys in SYNONYMS.items():
        for k in keys:
            if k in low and low[k] is not None:
                out[field] = low[k]
                break
    t = str(out.get("type", "")).lower()
    out["type"] = TYPE_MAP.get(t, t)
    return out


def load(paths):
    runs = {}
    bad = 0
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = norm(json.loads(line))
                except json.JSONDecodeError:
                    bad += 1
                    continue
                rid = ev.get("run_id", p)  # нет run_id -> файл = один прогон
                runs.setdefault(rid, []).append(ev)
    for rid in runs:
        try:
            runs[rid].sort(key=lambda e: float(e.get("step", 0)))
        except (TypeError, ValueError):
            pass
    if bad:
        print(f"Пропущено нечитаемых строк: {bad}", file=sys.stderr)
    return runs


def analyze(runs):
    n_runs = len(runs)
    steps_per_run, tool_seqs, self_corrections = [], [], 0
    feedback_dependent = 0
    tool_calls_total = 0

    for rid, evs in runs.items():
        llm_calls = [e for e in evs if e["type"] == "llm_call"]
        tools = [e for e in evs if e["type"] == "tool_call"]
        steps_per_run.append(len(llm_calls) or len(evs))
        tool_seqs.append(tuple(str(e.get("name", "?")) for e in tools))
        tool_calls_total += len(tools)
        # self-correction: error -> дальше ещё есть tool_call/llm_call
        for i, e in enumerate(evs):
            if str(e.get("status", "")).lower() in ("error", "err", "failed"):
                if any(x["type"] in ("tool_call", "llm_call") for x in evs[i + 1:]):
                    self_corrections += 1
                    break
        # A4-сигнал: tool_result, за которым следует llm_call
        for i, e in enumerate(evs[:-1]):
            if e["type"] == "tool_result" and evs[i + 1]["type"] == "llm_call":
                feedback_dependent += 1
                break

    uniq_seqs = len(set(tool_seqs))
    var_steps = statistics.pstdev(steps_per_run) if len(steps_per_run) > 1 else 0.0

    signals = {
        "runs": n_runs,
        "steps_per_run": steps_per_run,
        "steps_stdev": round(var_steps, 2),
        "unique_tool_orderings": uniq_seqs,
        "tool_calls_total": tool_calls_total,
        "runs_with_feedback_loop": feedback_dependent,   # A4
        "runs_with_self_correction": self_corrections,   # A5/устойчивость
    }

    verdict_hints = []
    if n_runs < 3:
        verdict_hints.append(
            f"Прогонов {n_runs} < 3 — сигналы дисперсии НЕ информативны, "
            "критерии по трейсам помечай «Не определимо»")
    if tool_calls_total == 0:
        verdict_hints.append("Tool-вызовов нет — A2 по трейсам = «Нет»")
    else:
        if uniq_seqs > 1:
            verdict_hints.append(
                f"A2/A3: порядок инструментов различается между прогонами "
                f"({uniq_seqs} уникальных последовательностей) — сигнал агентности")
        elif n_runs >= 3:
            verdict_hints.append(
                "A3: порядок инструментов одинаков во всех прогонах — "
                "сигнал фиксированного пайплайна (проверить одинаковость входов!)")
    if var_steps > 0:
        verdict_hints.append(
            f"A1: число шагов варьируется (stdev={var_steps:.2f}) — "
            "сигнал цикла, управляемого моделью")
    elif n_runs >= 3:
        verdict_hints.append(
            "A1: число шагов константно — сигнал заранее заданного пайплайна")
    if feedback_dependent:
        verdict_hints.append(
            f"A4: в {feedback_dependent}/{n_runs} прогонах tool_result "
            "возвращается в LLM — замкнутая обратная связь")
    if self_corrections:
        verdict_hints.append(
            f"Self-correction после ошибок в {self_corrections}/{n_runs} прогонах")

    return signals, verdict_hints


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--json", dest="json_out")
    args = ap.parse_args()

    runs = load(args.paths)
    if not runs:
        print("Не удалось прочитать ни одного события", file=sys.stderr)
        return 1
    signals, hints = analyze(runs)

    print("=== Поведенческие сигналы ===")
    for k, v in signals.items():
        print(f"  {k}: {v}")
    print("\n=== Интерпретация (кандидаты, проверить вручную) ===")
    for h in hints:
        print(f"  - {h}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({"signals": signals, "hints": hints}, f,
                      ensure_ascii=False, indent=2)
        print(f"\nJSON: {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
