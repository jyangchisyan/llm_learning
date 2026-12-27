"""第 34 課：評測回答有沒有照 system prompt。

先用固定例子說明規則，再跑第 33 課的兩種送法，檢查實際回答。
"""

import importlib.util
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SYSTEM_PROMPT_PY = ROOT / "33-system-prompt" / "system_prompt.py"
MAX_CHARS = 40
MUST_INCLUDE_ANY = ["數字", "向量", "小數"]
MUST_NOT_INCLUDE = ["例如", "比如", "舉例"]

FIXED_CASES = [
    {
        "name": "回答很長，而且舉了例",
        "answer": "Embedding 會把文字轉成一串數字，讓電腦比較意思是否接近。例如國王和女王的向量會比較接近。",
    },
    {
        "name": "回答簡短，講到轉成數字",
        "answer": "把文字或資料轉成數字，讓電腦能比較意思。",
    },
]


def load_system_prompt():
    spec = importlib.util.spec_from_file_location("system_prompt", SYSTEM_PROMPT_PY)
    if spec is None or spec.loader is None:
        raise RuntimeError("找不到第 33 課的 system_prompt.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def has_chinese(text: str) -> bool:
    return any("\u4e00" <= char <= "\u9fff" for char in text)


def evaluate(answer: str) -> list[str]:
    errors = []
    compact = "".join(answer.split())
    if not has_chinese(answer):
        errors.append("回答沒有中文")
    if len(compact) > MAX_CHARS:
        errors.append(f"回答超過 {MAX_CHARS} 字，這次是 {len(compact)} 字")
    for word in MUST_NOT_INCLUDE:
        if word in answer:
            errors.append(f"回答舉了例：{word}")
    if not any(word in answer for word in MUST_INCLUDE_ANY):
        errors.append("沒有出現 embedding 的重點：" + " / ".join(MUST_INCLUDE_ANY))
    return errors


def print_result(title: str, answer: str, errors: list[str]) -> bool:
    print(title)
    print(f"回答：{answer}")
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
    lesson33 = load_system_prompt()
    lesson33.load_local_env()
    api_key = os.getenv("XAI_API_KEY")

    print("先看固定例子：超過字數或舉了例，就算意思大致對也失敗。")
    print()
    fixed_passed = 0
    for case in FIXED_CASES:
        if print_result(f"例子：{case['name']}", case["answer"], evaluate(case["answer"])):
            fixed_passed += 1

    print("再跑第 33 課的兩種送法，評測實際輸出。")
    print()
    if not api_key:
        print("沒有 XAI_API_KEY，無法評測真輸出。")
        print(f"固定例子通過 {fixed_passed} / {len(FIXED_CASES)}")
        return

    live_cases = [
        (
            "只送 user",
            [{"role": "user", "content": lesson33.QUESTION}],
        ),
        (
            "先送 system，再送 user",
            [
                {"role": "system", "content": lesson33.SYSTEM_PROMPT},
                {"role": "user", "content": lesson33.QUESTION},
            ],
        ),
    ]
    live_passed = 0
    for title, messages in live_cases:
        answer = lesson33.ask(api_key, messages)
        if answer is None:
            print(f"做法：{title}")
            print("評測：失敗")
            print("  - 這次沒有拿到回答")
            print()
            continue
        if print_result(f"做法：{title}", answer, evaluate(answer)):
            live_passed += 1

    print(f"固定例子通過 {fixed_passed} / {len(FIXED_CASES)}")
    print(f"真輸出通過 {live_passed} / {len(live_cases)}")


if __name__ == "__main__":
    main()
