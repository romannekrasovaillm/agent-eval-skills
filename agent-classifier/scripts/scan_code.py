#!/usr/bin/env python3
"""Сканер кода: находит кандидатов-доказательств агентности (критерии A1-A6).

Выводит НЕ вердикт, а список находок с привязкой к файлам/строкам.
Каждую находку обязан проверить человек/модель чтением кода.

Использование:
    python scan_code.py <путь-к-репо-или-файлу> [--json out.json]
"""
import argparse
import json
import os
import re
import sys

# Паттерн -> (критерий, описание)
PATTERNS = [
    # A1: цикл автономии
    (r"while\s+(not\s+\w*done|True|.*max_(iter|step|turn))", "A1",
     "Цикл, потенциально управляемый выходом LLM"),
    (r"for\s+\w+\s+in\s+range\(.*max_(iter|step|turn)", "A1",
     "Ограниченный цикл итераций (проверить условие выхода)"),
    (r"finish_reason|stop_reason|is_final|should_continue", "A1",
     "Условие выхода из цикла по ответу модели"),
    # A2: динамический выбор действий
    (r"tool_calls?|tool_use|function_call", "A2",
     "Модель эмитит вызовы инструментов"),
    (r"(tools?|functions?|actions?)\s*\[\s*\w+(\.name|\[.name.\])\s*\]", "A2",
     "Dispatch инструмента по имени из ответа модели"),
    (r"getattr\(.*,\s*(tool_name|action|fn_name)", "A2",
     "Динамический dispatch через getattr"),
    # A3: динамический control flow
    (r"add_conditional_edges|route[_a-z]*\(|branch\(", "A3",
     "Условные рёбра/роутинг (проверить: по выводу модели или по коду?)"),
    # A4: обратная связь
    (r"tool_result|observation|append\(.*result", "A4",
     "Результаты инструментов возвращаются в контекст"),
    # A5: планирование
    (r"\bplan(ner|ning)?\b|subtask|decompos|todo_?list", "A5",
     "Планирование/декомпозиция"),
    # A6: состояние
    (r"scratchpad|agent_state|memory\b|checkpoint", "A6",
     "Состояние/память между шагами"),
    # Фреймворки (сами по себе НЕ доказательство — маркер для ручной проверки)
    (r"langgraph|AgentExecutor|create_react_agent|crewai|autogen|smolagents|"
     r"openai\.agents|swarm|semantic_kernel", "FW",
     "Агентный фреймворк (фреймворк != агент, проверить конфигурацию графа)"),
    # Анти-паттерны (свидетельства в пользу NOT-AGENT)
    (r"LLMChain|SequentialChain|\bpipe\(|\|\s*prompt\s*\|", "ANTI",
     "Фиксированный пайплайн / prompt chaining"),
    (r"\.create\(.*messages=.*\)\s*$", "ANTI",
     "Одиночный вызов completion (проверить: есть ли цикл вокруг)"),
]

CODE_EXT = {".py", ".js", ".ts", ".tsx", ".jsx", ".go", ".java", ".rb", ".rs", ".cs"}
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build",
             ".mypy_cache", ".pytest_cache", "vendor"}


def scan_file(path):
    findings = []
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            lines = f.readlines()
    except OSError:
        return findings
    for i, line in enumerate(lines, 1):
        if len(line) > 500:
            continue  # минифицированный код
        for pat, crit, desc in PATTERNS:
            if re.search(pat, line, re.IGNORECASE):
                findings.append({
                    "criterion": crit,
                    "file": path,
                    "line": i,
                    "snippet": line.strip()[:160],
                    "hint": desc,
                })
    return findings


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--json", dest="json_out")
    args = ap.parse_args()

    findings = []
    if os.path.isfile(args.path):
        findings = scan_file(args.path)
    else:
        for root, dirs, files in os.walk(args.path):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for fn in files:
                if os.path.splitext(fn)[1] in CODE_EXT:
                    findings.extend(scan_file(os.path.join(root, fn)))

    by_crit = {}
    for f in findings:
        by_crit.setdefault(f["criterion"], []).append(f)

    order = ["A1", "A2", "A3", "A4", "A5", "A6", "FW", "ANTI"]
    print(f"Найдено кандидатов: {len(findings)}\n")
    for crit in order:
        items = by_crit.get(crit, [])
        if not items:
            print(f"[{crit}] — кандидатов не найдено (пометить «Не определимо» "
                  f"либо «Нет», если код изучен полностью)")
            continue
        print(f"[{crit}] {items[0]['hint']} — {len(items)} наход(ок):")
        for it in items[:15]:
            print(f"    {it['file']}:{it['line']}  {it['snippet']}")
        if len(items) > 15:
            print(f"    ... и ещё {len(items) - 15}")
        print()

    print("ВНИМАНИЕ: это кандидаты, не вердикт. Каждую находку по A1/A2/A4 "
          "проверь чтением кода: цикл может быть retry, dispatch — жёсткой картой.")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(findings, f, ensure_ascii=False, indent=2)
        print(f"\nJSON: {args.json_out}")


if __name__ == "__main__":
    sys.exit(main())
