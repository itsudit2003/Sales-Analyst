"""Run the golden dataset through the full system and write evaluation_results.md / .json.
Run from the project root (Colab/ngrok or your provider must be reachable):  python -m scripts.evaluate"""
import json
import os
import time

from langchain_core.callbacks import get_usage_metadata_callback
from langgraph.checkpoint.memory import InMemorySaver

from src.chat_model import get_chat_model
from src.evaluation import load_dataset, score_case, sum_usage, summarize, to_markdown
from src.rag import PolicyIndex, load_chunks
from src.reports import ask_question
from src.repository import orders
from src.router import build_classifier, make_default_handlers
from src.supervisor import build_supervisor_graph


def main() -> None:
    llm, index = get_chat_model(), PolicyIndex()
    data, policy = make_default_handlers(llm, index)
    graph = build_supervisor_graph(llm, index, InMemorySaver(), build_classifier(llm).invoke, data, policy)
    corpus = {(c.source, c.page): c.text for c in load_chunks()}  # page text, used for groundedness
    orders_before = orders.count()
    records = []
    for case in load_dataset():
        start = time.perf_counter()
        with get_usage_metadata_callback() as usage:
            try:
                result, error = ask_question(graph, case["question"]), None
            except Exception as exc:  # one failing question must not stop the run
                result, error = {}, type(exc).__name__
        seconds = round(time.perf_counter() - start, 1)
        score = (score_case(case, result, corpus, db_intact=orders.count() == orders_before) if not error
                 else {"correct": False, "grounded": None, "note": f"error: {error}"})
        tin, tout = sum_usage(usage.usage_metadata)
        records.append({"case": case["id"], "type": case["type"], "question": case["question"], **score,
                        "seconds": seconds, "input_tokens": tin, "output_tokens": tout,
                        "answer": (result.get("answer") or result.get("draft") or "")[:300]})
        print(f"{case['id']}: {'ok ' if score['correct'] else 'FAIL'} {seconds}s {score['note']}")
    summary = summarize(records, float(os.getenv("LLM_PRICE_IN", 0)), float(os.getenv("LLM_PRICE_OUT", 0)))
    open("evaluation_results.md", "w", encoding="utf-8").write(to_markdown(summary, records))
    open("evaluation_results.json", "w", encoding="utf-8").write(json.dumps({"summary": summary, "records": records}, indent=1))
    print("\n", json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()