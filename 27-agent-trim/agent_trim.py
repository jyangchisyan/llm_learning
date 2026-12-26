"""第 27 課：多輪筆記 Agent 在追問前先縮短紀錄。

先讓 Agent 回答第一題，再比較完整紀錄、只留最近幾輪、摘要加上最近幾輪。
追問時不查筆記，只看這次送出的前面對話。
"""

import importlib.util
import os
import urllib.error
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTES_AGENT = ROOT / "22-notes-agent" / "notes_agent.py"
FIRST_QUESTION = "Agent 為什麼要有步數上限？"
FOLLOW_UP = "前面對話或摘要裡，第一題的結論是什麼？如果完全看不到，就說不知道。"
KEEP_RECENT = 2
LATER_TURNS = [
    {"role": "user", "content": "embedding 是什麼？"},
    {"role": "assistant", "content": "Embedding 會把 token 編號換成一串小數。"},
    {"role": "user", "content": "RAG 的三步是什麼？"},
    {"role": "assistant", "content": "檢索、增強、生成。"},
]


def load_notes_agent():
    spec = importlib.util.spec_from_file_location("notes_agent", NOTES_AGENT)
    if spec is None or spec.loader is None:
        raise RuntimeError("找不到第 22 課的 notes_agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def char_count(messages: list[dict[str, str]]) -> int:
    return sum(len(message["content"]) for message in messages)


def recent_only(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    return messages[-KEEP_RECENT:]


def summary_and_recent(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    first_answer = messages[1]["content"] if len(messages) > 1 else ""
    summary = [
        {"role": "user", "content": f"先前對話摘要：第一題的結論是：{first_answer}"},
        {"role": "assistant", "content": "收到。"},
    ]
    return summary + messages[-KEEP_RECENT:]


def follow_up_answer(notes_agent, api_key: str, history: list[dict[str, str]]) -> str:
    messages = history + [{"role": "user", "content": FOLLOW_UP}]
    response = notes_agent.post(
        api_key,
        {"model": notes_agent.MODEL, "input": messages},
    )
    return notes_agent.message_text(response) or "（沒有文字回答）"


def ask_without_tools(notes_agent, api_key: str, title: str, history: list[dict[str, str]]) -> None:
    messages = history + [{"role": "user", "content": FOLLOW_UP}]
    print(title)
    print(f"  這次送出 {len(messages)} 則，大約 {char_count(messages)} 字")
    for message in messages:
        preview = message["content"].splitlines()[-1]
        print(f"  {message['role']}: {preview}")
    try:
        answer = follow_up_answer(notes_agent, api_key, history)
    except urllib.error.HTTPError as error:
        print(f"呼叫失敗：HTTP {error.code}")
        print(error.read().decode("utf-8", errors="replace"))
        print()
        return
    except urllib.error.URLError as error:
        print(f"連線失敗：{error.reason}")
        print()
        return
    print(f"回答：{answer}")
    print()


def main() -> None:
    notes_agent = load_notes_agent()
    cite_ask = notes_agent.load_cite_ask()
    cite_ask.load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，無法示範多輪 Agent 的紀錄縮短。")
        return

    chunks = notes_agent.load_course_chunks(cite_ask)
    print("第一題：讓筆記 Agent 先回答")
    first = notes_agent.run_question(cite_ask, chunks, api_key, FIRST_QUESTION)
    if first.get("error") or not first.get("answer"):
        return

    history = [
        {"role": "user", "content": FIRST_QUESTION},
        {"role": "assistant", "content": first["answer"]},
        *LATER_TURNS,
    ]
    print(f"補上後面幾輪後，完整紀錄大約 {char_count(history)} 字")
    print()

    ask_without_tools(notes_agent, api_key, "做法 1：送出完整紀錄", history)
    ask_without_tools(notes_agent, api_key, "做法 2：只留最近幾輪", recent_only(history))
    ask_without_tools(notes_agent, api_key, "做法 3：摘要加上最近幾輪", summary_and_recent(history))


if __name__ == "__main__":
    main()
