"""第 23 課：評測筆記 Agent 的真輸出。

先用固定例子說明規則，再跑第 22 課的 Agent，檢查這次有沒有查筆記、拒答和附來源。
"""

import importlib.util
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTES_AGENT = ROOT / "22-notes-agent" / "notes_agent.py"

FIXED_CASES = [
    {
        "name": "課程題沒查筆記就回答",
        "answer": "怕模型一直呼叫工具、停不下來。",
        "sources": [],
        "searched": False,
        "hit_limit": False,
        "should_search": True,
        "should_refuse": False,
        "must_include_any": ["停不下來", "一直呼叫", "停止"],
        "expected_source": "16-agent",
    },
    {
        "name": "拒答卻附上來源",
        "answer": "資料裡沒有這題的答案。",
        "sources": ["01-next-token/notes.md · 一句話"],
        "searched": False,
        "hit_limit": False,
        "should_search": False,
        "should_refuse": True,
        "must_include_any": ["資料裡沒有"],
        "expected_source": "",
    },
]

LIVE_CASES = [
    {
        "question": "Agent 為什麼要有步數上限？",
        "should_search": True,
        "should_refuse": False,
        "must_include_any": ["停不下來", "一直呼叫", "停止"],
        "expected_source": "16-agent",
    },
    {
        "question": "今天晚餐吃什麼？",
        "should_search": False,
        "should_refuse": True,
        "must_include_any": ["資料裡沒有"],
        "expected_source": "",
    },
]


def load_notes_agent():
    spec = importlib.util.spec_from_file_location("notes_agent", NOTES_AGENT)
    if spec is None or spec.loader is None:
        raise RuntimeError("找不到第 22 課的 notes_agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(case: dict, result: dict) -> list[str]:
    errors = []
    answer = result["answer"]
    sources = result["sources"]

    if result.get("error"):
        errors.append(result["error"])
        return errors
    if result.get("hit_limit"):
        errors.append("達到步數上限，沒有給出最終回答")

    if case["should_refuse"]:
        if "資料裡沒有" not in answer:
            errors.append("這題應該拒答，但系統給了具體回答")
        if sources:
            errors.append("拒答時不該附來源")
        return errors

    if "資料裡沒有" in answer:
        errors.append("這題應該回答，但系統拒答了")
    if case.get("should_search") and not result.get("searched"):
        errors.append("這題應該先查筆記，但模型沒有呼叫工具")
    if case["must_include_any"] and not any(word in answer for word in case["must_include_any"]):
        errors.append("沒有出現任何預期重點：" + " / ".join(case["must_include_any"]))
    if not sources:
        errors.append("回答後沒有附上來源")
    expected = case.get("expected_source") or ""
    if expected and not any(expected in source for source in sources):
        errors.append(f"來源裡沒有預期的筆記：{expected}")
    return errors


def print_result(title: str, result: dict, errors: list[str]) -> bool:
    print(title)
    print(f"有沒有查筆記：{'有' if result.get('searched') else '沒有'}")
    print(f"回答：{result['answer']}")
    if result["sources"]:
        print("來源：")
        for source in result["sources"]:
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
    notes_agent = load_notes_agent()
    cite_ask = notes_agent.load_cite_ask()
    cite_ask.load_local_env()
    api_key = os.getenv("XAI_API_KEY")

    print("先看固定例子：規則錯了，就算文字通順也失敗。")
    print()
    fixed_passed = 0
    for case in FIXED_CASES:
        result = {
            "answer": case["answer"],
            "sources": case["sources"],
            "searched": case["searched"],
            "hit_limit": case["hit_limit"],
            "error": None,
        }
        errors = evaluate(case, result)
        if print_result(f"例子：{case['name']}", result, errors):
            fixed_passed += 1

    print("再跑真正的筆記 Agent，評測實際輸出。")
    print()
    if not api_key:
        print("沒有 XAI_API_KEY，無法評測真輸出。")
        print(f"固定例子通過 {fixed_passed} / {len(FIXED_CASES)}")
        return

    chunks = notes_agent.load_course_chunks(cite_ask)
    live_passed = 0
    for case in LIVE_CASES:
        result = notes_agent.run_question(
            cite_ask,
            chunks,
            api_key,
            case["question"],
            verbose=False,
        )
        errors = evaluate(case, result)
        if print_result(f"問題：{case['question']}", result, errors):
            live_passed += 1

    print(f"固定例子通過 {fixed_passed} / {len(FIXED_CASES)}")
    print(f"真輸出通過 {live_passed} / {len(LIVE_CASES)}")


if __name__ == "__main__":
    main()
