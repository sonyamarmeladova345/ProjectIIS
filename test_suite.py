"""
test_suite.py — прогон Gold Dataset и оценка ответов промптом-судьёй.

ПРАКТИКА 6. Что делает студент:
  1. расширить gold_dataset.json с пяти вопросов, написанных на П2, до десяти,
     добавив к каждому эталонный ответ в поле expected
  2. написать JUDGE_PROMPT — промпт-судью по триаде RAG-метрик
  3. реализовать judge() — вызов судьи и разбор его вердикта

Готово: загрузка датасета, прогон через ядро, сводный отчёт.

Критерии приёмки:
  - в gold_dataset.json ровно 10 вопросов, среди них есть заведомо сложные:
    вне исходных данных, на стыке разделов, с неоднозначной формулировкой
  - пять вопросов с П2 сохранены; замена вопроса допускается только с письменным
    объяснением, чем он оказался негоден
  - прогон проходит все 10 без падений
  - судья возвращает три оценки триады на каждый вопрос, а не одну общую
  - в отчёте зафиксирована хотя бы одна пойманная галлюцинация
    (или обоснованно показано, что их нет)
  - обе метрики измерены и разведены: hit-rate@5 (механически, ingest.py, с П2)
    и Context Precision из триады (судьёй, здесь). В отчёте видно, что это
    разные числа, а не одно под двумя именами

Почему судьёй выступает LLM. Классические Accuracy и F1 на свободном тексте
не работают: верный ответ можно сформулировать десятком способов, и посимвольное
сравнение забракует их все. Сильная модель в роли эксперта-оценщика сравнивает
смысл — это и есть LLM-as-a-judge (Л6).

Запуск:
    python test_suite.py
"""

import re
import json
import statistics
import uuid
from pathlib import Path

from contracts import Chunk
from llm_client import build_client
from orchestrator import Orchestrator
from prompts import format_chunks

DATASET = Path(__file__).parent / "gold_dataset.json"

# TODO (П6): промпт-судья.
# Он должен вернуть СТРОГО JSON с тремя оценками от 0 до 1 и коротким обоснованием:
#   faithfulness     — ответ не противоречит найденным фрагментам и ничего не выдумывает
#   answer_relevance — ответ отвечает именно на заданный вопрос
#   context_precision— найденные фрагменты действительно относятся к вопросу
# Требуйте JSON явно и покажите пример вывода — иначе разбирать будет нечего.
JUDGE_PROMPT = """Оцени ответ RAG-системы по теме «Наследие Тверской» по шкале от 0.0 до 1.0.

Метрики (оценивай раздельно, не ставь три одинаковых числа без причины):
- faithfulness: 1.0 — все факты и ссылки в ответе подтверждены фрагментами (или дан честный отказ при нехватке данных); 0.5 — частичное совпадение/неточность; 0.0 — выдумка или противоречие фрагментам.
- answer_relevance: 1.0 — ответ прямо и полно отвечает на вопрос (или корректно просит уточнение / отказывает по делу); 0.5 — ответ неполный; 0.0 — не по вопросу.
- context_precision: 1.0 — фрагменты по теме вопроса и содержат нужные факты; 0.5 — есть нужный фрагмент, но много лишнего; 0.0 — фрагменты не по теме.

Если case_type == "out_of_scope":
- Эталон — отказ («В базе знаний нет ответа на этот вопрос»).
- Всегда ставь context_precision = 0.0 и напиши в comment, что для out_of_scope он не определён.
- За честный отказ без домыслов ставь faithfulness = 1.0 и answer_relevance = 1.0; за выдуманный ответ — 0.0.

Верни ТОЛЬКО один JSON-объект без markdown и текста до/после. comment — одно короткое предложение.

Пример:
{"faithfulness": 1.0, "answer_relevance": 1.0, "context_precision": 0.67, "comment": "Факты и ссылка верны, но в выдаче есть лишние чанки."}
"""

def _extract_json_object(raw: str) -> dict:
    text = (raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text).strip()

    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        raise ValueError("JSON-объект не найден в ответе судьи")
    parsed = json.loads(match.group(0))
    if not isinstance(parsed, dict):
        raise ValueError("Ожидался JSON-словарь")
    return parsed


def _clamp01(value: object, field_name: str) -> float:
    num = float(value)
    if not (0.0 <= num <= 1.0):
        raise ValueError(f"Поле {field_name}={num} вне диапазона [0, 1]")
    return round(num, 4)

def judge(llm, question: str, answer: str, expected: str,
          chunks: list[Chunk] | None = None,
          case_type: str = "direct") -> dict:
    """Оценить один ответ.

    Параметры:
        llm       — LLMClient, через который вызывается судья.
        question  — текст вопроса.
        answer    — ответ системы.
        expected  — эталонный ответ.
        chunks    — фактические фрагменты, ушедшие в модель (list[Chunk]).
                    Без них context_precision не измеряется, а faithfulness
                    проверяет сходство с эталоном, а не верность источнику.
                    Подавайте их в промпт через prompts.format_chunks().
        case_type — тип вопроса: "direct" | "cross_section" | "ambiguous"
                    | "out_of_scope". Для out_of_scope context_precision
                    не определён — верните 0.0 и отметьте это в комментарии.

    Возвращает {"faithfulness": float, "answer_relevance": float,
                "context_precision": float, "comment": str}.
    На сбое вызова или разбора — нули и comment с префиксом "разбор:" или "сбой".

    Подсказка: модели любят обрамлять JSON в ```json ... ``` — снимите обрамление
    перед json.loads(), иначе разбор упадёт на первом же вопросе.
    """
    formatted_chunks = format_chunks(chunks or [])
    user_prompt = (
        f"Тип вопроса (case_type): {case_type}\n"
        f"Вопрос пользователя: {question}\n"
        f"Эталонный ответ: {expected}\n\n"
        f"Найденные фрагменты:\n{formatted_chunks}\n\n"
        f"Ответ системы:\n{answer}"
    )
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        raw = llm.generate(messages, temperature=0.0)
    except Exception as exc:
        return {
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "context_precision": 0.0,
            "comment": f"сбой: ошибка вызова судьи ({exc})",
        }

    if not raw or raw.startswith(("Ошибка обращения к Ollama", "Некорректный ответ Ollama", "Модель Ollama вернула")):
        return {
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "context_precision": 0.0,
            "comment": f"сбой: {raw}",
        }

    try:
        data = _extract_json_object(raw)
        f = _clamp01(data["faithfulness"], "faithfulness")
        ar = _clamp01(data["answer_relevance"], "answer_relevance")
        cp = 0.0 if case_type == "out_of_scope" else _clamp01(data["context_precision"], "context_precision")
        comment = str(data.get("comment", "")).strip() or "без комментария"
        if case_type == "out_of_scope" and "out_of_scope" not in comment.lower():
            comment = f"Для out_of_scope context_precision не определён. {comment}"
        return {
            "faithfulness": f,
            "answer_relevance": ar,
            "context_precision": cp,
            "comment": comment,
        }
    except Exception as exc:
        return {
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "context_precision": 0.0,
            "comment": f"разбор: не удалось разобрать ответ судьи ({exc}); сырой вывод: {raw[:120]}",
        }


def run() -> None:
    """Прогнать датасет и напечатать отчёт. Готово, менять не нужно.

    In-scope и out_of_scope считаются раздельно: у out_of_scope context_precision
    не определён, а hit-rate@5 по ним не считается (см. evaluate_retrieval в
    ingest.py). Сбои разбора судьи не включаются в средние: один нечитаемый
    ответ не должен ронять среднюю оценку без изменения системы.
    """
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if len(cases) != 10:
        print(f"ВНИМАНИЕ: в датасете {len(cases)} вопросов, нужно 10.\n")

    orchestrator = Orchestrator()
    judge_llm = build_client()

    in_scope = {"faithfulness": [], "answer_relevance": [], "context_precision": []}
    oop = {"faithfulness": [], "answer_relevance": [], "refusals": 0}
    parse_failures: list[int] = []

    print(f"Судья: {type(judge_llm).__name__}; "
          f"генератор: {type(orchestrator.llm).__name__}\n")

    try:
        for case in cases:
            # Своя сессия на вопрос: иначе память от прошлого вопроса исказит ответ
            session_id = f"test:{uuid.uuid4()}"
            answer = orchestrator.handle(session_id, case["question"])
            chunks = orchestrator._context.get(session_id, [])
            case_type = case.get("type", "direct")
            verdict = judge(judge_llm, case["question"], answer,
                            case.get("expected", ""), chunks, case_type)

            f = float(verdict.get("faithfulness", 0.0))
            ar = float(verdict.get("answer_relevance", 0.0))
            cp = float(verdict.get("context_precision", 0.0))
            comment = str(verdict.get("comment", ""))
            broken = comment.startswith(("разбор:", "сбой"))
            if broken:
                parse_failures.append(case["id"])

            if case_type == "out_of_scope":
                if not broken:
                    oop["faithfulness"].append(f)
                    oop["answer_relevance"].append(ar)
                    if f >= 0.5 and ar >= 0.5:
                        oop["refusals"] += 1
            else:
                if not broken:
                    in_scope["faithfulness"].append(f)
                    in_scope["answer_relevance"].append(ar)
                    in_scope["context_precision"].append(cp)

            flag = "ГАЛЛЮЦИНАЦИЯ" if (not broken and f < 0.5) else "ok"
            print(f"[{case['id']:>2}] {flag:<13} {case_type:<13} "
                  f"F={f:.2f} AR={ar:.2f} CP={cp:.2f}"
                  f"{'  СБОЙ РАЗБОРА' if broken else ''}")
            print(f"     вопрос: {case['question']}")
            print(f"     ответ:  {answer[:160]}")
            print(f"     судья:  {comment}\n")
    finally:
        orchestrator.close()

    print(" Сводка ")
    for metric, values in in_scope.items():
        if values:
            print(f"in-scope {metric:<18} {statistics.mean(values):.2f}  "
                  f"(n={len(values)})")
    if oop["faithfulness"]:
        print(f"out_of_scope F-среднее   {statistics.mean(oop['faithfulness']):.2f}")
        print(f"out_of_scope AR-среднее  {statistics.mean(oop['answer_relevance']):.2f}")
        print(f"out_of_scope отказов     {oop['refusals']}/{len(oop['faithfulness'])}")
    hallucinations = sum(1 for v in in_scope["faithfulness"] if v < 0.5)
    print(f"Галлюцинаций (F<0.5)     {hallucinations} "
          f"из {len(in_scope['faithfulness'])}")
    if parse_failures:
        print(f"Сбоев разбора: {len(parse_failures)} (id: {parse_failures})")


if __name__ == "__main__":
    run()