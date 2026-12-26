"""第 21 課：評測筆記問答有沒有附上正確來源。

先用固定例子說明來源規則，再跑第 20 課的系統，檢查實際輸出。
"""

import importlib.util
import os
import urllib.error
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CITE_ASK = ROOT / "20-cite-sources" / "cite_ask.py"

FIXED_CASES = [
    {
        "name": "來源不是這次找回的筆記",
        "answer": "RAG 的三步是檢索、增強、生成。",
        "sources": ["03-embedding/notes.md · 一句話"],
        "retrieved": ["11-rag/notes.md · RAG 的三步"],
        "must_include": ["檢索", "增強", "生成"],
        "should_refuse": False,
        "expected_source": "11-rag",
    },
    {
        "name": "拒答卻附上來源",
        "answer": "資料裡沒有這題的答案。",
        "sources": ["01-next-token/notes.md · 一句話"],
        "retrieved": ["01-next-token/notes.md · 一句話"],
        "must_include": ["資料裡沒有"],
        "should_refuse": True,
        "expected_source": "",
    },
]

LIVE_CASES = [
    {
        "question": "RAG 的三步是什麼？",
        "must_include": ["檢索", "增強", "生成"],
        "should_refuse": False,
        "expected_source": "11-rag",
    },
    {
        "question": "今天晚餐吃什麼？",
        "must_include": ["資料裡沒有"],
        "should_refuse": True,
        "expected_source": "",
    },
]


def load_cite_ask():
    spec = importlib.util.spec_from_file_location("cite_ask", CITE_ASK)
    if spec is None or spec.loader is None:
        raise RuntimeError("找不到第 20 課的 cite_ask.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(case: dict, answer: str, sources: list[str], retrieved: list[str]) -> list[str]:
    errors = []
    if case["should_refuse"]:
        if "資料裡沒有" not in answer:
            errors.append("這題應該拒答，但系統給了具體回答")
        if sources:
            errors.append("拒答時不該附來源")
        return errors

    if "資料裡沒有" in answer:
        errors.append("這題應該回答，但系統拒答了")
    for word in case["must_include"]:
        if word not in answer:
            errors.append(f"缺少重點：{word}")
    if not sources:
        errors.append("回答後沒有附上來源")
    unknown = [source for source in sources if source not in retrieved]
    if unknown:
        errors.append("來源不是這次找回的筆記：" + "、".join(unknown))
    expected = case.get("expected_source") or ""
    if expected and not any(expected in source for source in sources):
        errors.append(f"來源裡沒有預期的筆記：{expected}")
    return errors


def run_live(cite_ask, question: str, chunks: list[dict[str, str]], api_key: str | None) -> tuple[str, list[str], list[str]]:
    hits = cite_ask.retrieve(question, chunks)
    retrieved = [cite_ask.source_label(chunk) for _score, chunk in hits]
    if hits[0][0] < cite_ask.MIN_SCORE:
        return "資料裡沒有這題的答案。", [], retrieved
    if not api_key:
        return "沒有 XAI_API_KEY，無法生成回答。", retrieved, retrieved
    answer = cite_ask.call_api(api_key, cite_ask.build_prompt(question, hits))
    return answer, retrieved, retrieved


def print_result(title: str, answer: str, sources: list[str], errors: list[str]) -> bool:
    print(title)
    print(f"回答：{answer}")
    if sources:
        print("來源：")
        for source in sources:
            print(f"  - {source}")
    else:
        print("來源：沒有")
    if errors:
        print("評測：失敗")
        for error in errors:
            print(f"  - {error}")
        print()
        return False
    print("評測：通過")
    print()
    return True


def main() -> None:
    cite_ask = load_cite_ask()
    cite_ask.load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    chunks = [
        chunk
        for chunk in cite_ask.load_chunks()
        if not chunk["source"].startswith("21-eval-cite/")
    ]

    print("先看固定例子：來源規則錯了，就算文字通順也失敗。")
    print()
    fixed_passed = 0
    for case in FIXED_CASES:
        errors = evaluate(case, case["answer"], case["sources"], case["retrieved"])
        if print_result(f"例子：{case['name']}", case["answer"], case["sources"], errors):
            fixed_passed += 1

    print("再跑真正的筆記問答，評測實際輸出。")
    print()
    live_passed = 0
    for case in LIVE_CASES:
        question = case["question"]
        try:
            answer, sources, retrieved = run_live(cite_ask, question, chunks, api_key)
        except urllib.error.HTTPError as error:
            answer, sources, retrieved = f"呼叫失敗：HTTP {error.code}", [], []
        except urllib.error.URLError as error:
            answer, sources, retrieved = f"連線失敗：{error.reason}", [], []
        errors = evaluate(case, answer, sources, retrieved)
        if print_result(f"問題：{question}", answer, sources, errors):
            live_passed += 1

    print(f"固定例子通過 {fixed_passed} / {len(FIXED_CASES)}")
    print(f"真輸出通過 {live_passed} / {len(LIVE_CASES)}")


if __name__ == "__main__":
    main()
