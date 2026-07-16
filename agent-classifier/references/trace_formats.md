# Форматы трейсов и их приведение к канонической схеме

`analyze_trace.py` ожидает JSONL с полями `run_id, step, type, name, status`
(синонимы маппятся автоматически). Ниже — как привести типовые источники.

## Каноническая схема

```json
{"run_id": "r1", "step": 1, "type": "llm_call",    "name": "planner"}
{"run_id": "r1", "step": 2, "type": "tool_call",   "name": "web_search"}
{"run_id": "r1", "step": 3, "type": "tool_result", "name": "web_search", "status": "ok"}
{"run_id": "r1", "step": 4, "type": "llm_call"}
{"run_id": "r1", "step": 5, "type": "final"}
```

Типы: `llm_call | tool_call | tool_result | final`.

## OpenTelemetry (OTLP JSON / GenAI semantic conventions)

- `run_id` ← `traceId`
- `step` ← `startTimeUnixNano`
- `type` ← по атрибутам: `gen_ai.operation.name` = `chat`/`text_completion` →
  `llm_call`; `execute_tool` → `tool_call`
- `name` ← `gen_ai.tool.name` или имя спана
- `status` ← `status.code` (`STATUS_CODE_ERROR` → `error`)

Извлечение: спаны лежат в `resourceSpans[].scopeSpans[].spans[]` — разверни
в плоский JSONL перед подачей в скрипт.

## LangSmith / LangChain export

- `run_id` ← `trace_id` (не `id` — id уникален у каждого спана)
- `type` ← `run_type`: `llm` → `llm_call`, `tool` → `tool_call`,
  `chain` — пропускай (контейнер)
- `name` ← `name`, `status` ← `error` (непустое → `error`)
- `step` ← `start_time`

## Сырые логи приложения / messages API

Если трейсов нет, но есть лог messages: каждый `assistant`-message с
`tool_calls` → `tool_call` (по одному на вызов) + `llm_call`;
`role: tool` → `tool_result`; последний assistant без tool_calls → `final`.

## Чего достаточно / недостаточно

- **Минимум**: 3 прогона с разными входами. Меньше — дисперсионные сигналы
  (число шагов, порядок инструментов) помечай «Не определимо».
- **Недостаточно**: только агрегированные метрики (latency, token count)
  без последовательности событий — по ним агентность не определяется.
- **Идеально**: 5-10 прогонов, разные входы, с содержимым tool_result —
  тогда виден и A4 (влияние результата на следующий шаг), и self-correction.
