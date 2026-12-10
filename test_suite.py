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
JUDGE_PROMPT = """"""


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
    raise NotImplementedError("П6: реализуйте вызов судьи и разбор вердикта")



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
