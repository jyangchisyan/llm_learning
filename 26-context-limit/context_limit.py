"""第 26 課：多輪紀錄不能無限加長。

比較完整紀錄、只留最近幾輪、以及摘要加上最近幾輪。
這裡用字數當簡單尺度；真正系統通常用 token 計算。
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


API_URL = "https://api.grok.com/v1/responses"
MODEL = "grok-4.7"
QUESTION = "我叫什麼？請只回答名字；如果不知道，就說不知道。"
KEEP_RECENT = 4

HISTORY = [
    {"role": "user", "content": "我叫小明。"},
    {"role": "assistant", "content": "收到，小明。"},
    {"role": "user", "content": "embedding 是什麼？"},
    {"role": "assistant", "content": "Embedding 會把 token 編號換成一串小數。"},
    {"role": "user", "content": "attention 是什麼？"},
    {"role": "assistant", "content": "Attention 會決定目前該看上下文裡的哪些內容。"},
    {"role": "user", "content": "RAG 的三步是什麼？"},
    {"role": "assistant", "content": "檢索、增強、生成。"},
]


def load_local_env() -> None:
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip().strip('"').strip("'")


def call_api(api_key: str, messages: list[dict[str, str]]) -> str:
    payload = {"model": MODEL, "input": messages}
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]
    parts: list[str] = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            text = content.get("text")
            if text:
                parts.append(text)
    return "\n".join(parts)


def char_count(messages: list[dict[str, str]]) -> int:
    return sum(len(message["content"]) for message in messages)


def recent_only(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    return messages[-KEEP_RECENT:]


def summary_and_recent(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    summary = [
        {"role": "user", "content": "先前對話摘要：使用者叫小明。"},
        {"role": "assistant", "content": "收到。"},
    ]
    return summary + messages[-KEEP_RECENT:]


def ask(api_key: str, title: str, history: list[dict[str, str]]) -> None:
    messages = history + [{"role": "user", "content": QUESTION}]
    print(title)
    print(f"  這次送出 {len(messages)} 則，大約 {char_count(messages)} 字")
    for message in messages:
        print(f"  {message['role']}: {message['content']}")
    try:
        answer = call_api(api_key, messages)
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
    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，無法示範上下文裁切。")
        return

    print("最早的紀錄裡有：我叫小明。後面又聊了幾題課程內容。")
    print("現在問：我叫什麼？")
    print()
    ask(api_key, "做法 1：送出完整紀錄", HISTORY)
    ask(api_key, "做法 2：只留最近幾輪", recent_only(HISTORY))
    ask(api_key, "做法 3：摘要加上最近幾輪", summary_and_recent(HISTORY))


if __name__ == "__main__":
    main()
