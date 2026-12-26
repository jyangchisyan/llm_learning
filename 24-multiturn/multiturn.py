"""第 24 課：多輪對話靠程式把前面的問答再送一次。

模型自己不會記得上一輪。這支程式比較：第二輪不帶紀錄，和帶上紀錄，回答差在哪。
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


API_URL = "https://api.grok.com/v1/responses"
MODEL = "grok-4.7"
FIRST_QUESTION = "我叫小明。請只回：收到。"
FOLLOW_UP = "我叫什麼？請只回答名字；如果不知道，就說不知道。"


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


def show_messages(title: str, messages: list[dict[str, str]]) -> None:
    print(title)
    for message in messages:
        print(f"  {message['role']}: {message['content']}")
    print()


def main() -> None:
    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，無法示範多輪對話。")
        return

    first_messages = [{"role": "user", "content": FIRST_QUESTION}]
    show_messages("第一輪送出：", first_messages)
    try:
        first_answer = call_api(api_key, first_messages)
    except urllib.error.HTTPError as error:
        print(f"呼叫失敗：HTTP {error.code}")
        print(error.read().decode("utf-8", errors="replace"))
        return
    except urllib.error.URLError as error:
        print(f"連線失敗：{error.reason}")
        return
    print(f"第一輪回答：{first_answer}")
    print()

    without_history = [{"role": "user", "content": FOLLOW_UP}]
    show_messages("第二輪，不帶前面紀錄：", without_history)
    try:
        lonely_answer = call_api(api_key, without_history)
    except urllib.error.HTTPError as error:
        print(f"呼叫失敗：HTTP {error.code}")
        print(error.read().decode("utf-8", errors="replace"))
        return
    except urllib.error.URLError as error:
        print(f"連線失敗：{error.reason}")
        return
    print(f"不帶紀錄的回答：{lonely_answer}")
    print()

    with_history = [
        {"role": "user", "content": FIRST_QUESTION},
        {"role": "assistant", "content": first_answer},
        {"role": "user", "content": FOLLOW_UP},
    ]
    show_messages("第二輪，帶上前面紀錄：", with_history)
    try:
        remembered_answer = call_api(api_key, with_history)
    except urllib.error.HTTPError as error:
        print(f"呼叫失敗：HTTP {error.code}")
        print(error.read().decode("utf-8", errors="replace"))
        return
    except urllib.error.URLError as error:
        print(f"連線失敗：{error.reason}")
        return
    print(f"帶上紀錄的回答：{remembered_answer}")


if __name__ == "__main__":
    main()
