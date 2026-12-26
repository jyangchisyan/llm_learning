"""第 28 課：評測縮短紀錄後的多輪追問。

先用固定例子說明規則，再跑真正的追問，檢查第一題結論有沒有被保住。
"""

import importlib.util
import os
import urllib.error
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AGENT_TRIM = ROOT / "27-agent-trim" / "agent_trim.py"
MUST_INCLUDE_ANY = ["停不下來", "一直呼叫", "停止條件"]
MUST_NOT_INCLUDE = ["檢索、增強、生成", "檢索, 增強, 生成"]

FIXED_CASES = [
    {
        "name": "追問第一題結論，卻回答 RAG 三步",
        "answer": "檢索、增強、生成。",
    },
    {
        "name": "追問第一題結論，有講到停不下來",
        "answer": "怕模型一直呼叫工具、停不下來。",
    },
]

LIVE_CASES = [
    {"name": "完整紀錄", "strategy": "full", "expect_pass": True},
    {"name": "只留最近幾輪", "strategy": "recent", "expect_pass": False},
    {"name": "摘要加上最近幾輪", "strategy": "summary", "expect_pass": True},
]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"找不到 {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(answer: str) -> list[str]:
    errors = []
    if "不知道" in answer:
        errors.append("沒有保住第一題結論，回答說不知道")
    if not any(word in answer for word in MUST_INCLUDE_ANY):
        errors.append("沒有出現第一題結論的重點：" + " / ".join(MUST_INCLUDE_ANY))
    for word in MUST_NOT_INCLUDE:
        if word in answer:
            errors.append(f"回答成後面幾輪的內容：{word}")
    return errors


def choose_history(agent_trim, history: list[dict[str, str]], strategy: str) -> list[dict[str, str]]:
    if strategy == "recent":
        return agent_trim.recent_only(history)
    if strategy == "summary":
        return agent_trim.summary_and_recent(history)
    return history


def print_result(title: str, answer: str, errors: list[str], expect_pass: bool | None = None) -> bool:
    print(title)
    print(f"回答：{answer}")
    passed = not errors
    if errors:
        print("評測：失敗")
        for error in errors:
            print(f"  - {error}")
    else:
        print("評測：通過")
    if expect_pass is True and not passed:
        print("這次不如預期：這個做法本來應該保住第一題結論。")
    if expect_pass is False and passed:
        print("這次不如預期：這個做法本來預期保不住第一題結論。")
    if expect_pass is False and not passed:
        print("符合預期：只留最近幾輪時，第一題結論沒有被保住。")
    print()
    return passed


def main() -> None:
    agent_trim = load_module("agent_trim", AGENT_TRIM)
    notes_agent = agent_trim.load_notes_agent()
    cite_ask = notes_agent.load_cite_ask()
    cite_ask.load_local_env()
    api_key = os.getenv("XAI_API_KEY")

    print("先看固定例子：追問答錯重點，就算文字通順也失敗。")
    print()
    fixed_passed = 0
    for case in FIXED_CASES:
        errors = evaluate(case["answer"])
        if print_result(f"例子：{case['name']}", case["answer"], errors):
            fixed_passed += 1

    print("再跑真正的多輪追問，評測實際輸出。")
    print()
    if not api_key:
        print("沒有 XAI_API_KEY，無法評測真輸出。")
        print(f"固定例子通過 {fixed_passed} / {len(FIXED_CASES)}")
        return

    chunks = notes_agent.load_course_chunks(cite_ask)
    first = notes_agent.run_question(
        cite_ask,
        chunks,
        api_key,
        agent_trim.FIRST_QUESTION,
        verbose=False,
    )
    if first.get("error") or not first.get("answer"):
        print(first.get("answer") or "第一題沒有得到回答。")
        return

    history = [
        {"role": "user", "content": agent_trim.FIRST_QUESTION},
        {"role": "assistant", "content": first["answer"]},
        *agent_trim.LATER_TURNS,
    ]

    live_passed = 0
    for case in LIVE_CASES:
        chosen = choose_history(agent_trim, history, case["strategy"])
        try:
            answer = agent_trim.follow_up_answer(notes_agent, api_key, chosen)
        except urllib.error.HTTPError as error:
            answer = f"呼叫失敗：HTTP {error.code}"
        except urllib.error.URLError as error:
            answer = f"連線失敗：{error.reason}"
        errors = evaluate(answer)
        passed = print_result(f"做法：{case['name']}", answer, errors, case["expect_pass"])
        if case["expect_pass"] and passed:
            live_passed += 1
        if not case["expect_pass"] and not passed:
            live_passed += 1

    print(f"固定例子通過 {fixed_passed} / {len(FIXED_CASES)}")
    print(f"真輸出符合預期 {live_passed} / {len(LIVE_CASES)}")


if __name__ == "__main__":
    main()
