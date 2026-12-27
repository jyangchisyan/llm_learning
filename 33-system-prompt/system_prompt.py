"""第 33 課：用 system prompt 把任務規則講清楚。

同一個問題問兩次：一次只送 user，一次先送 system 規則再送 user。
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


API_URL = "https://api.grok.com/v1/responses"
MODEL = "grok-4.7"
QUESTION = "embedding 是什麼？"
SYSTEM_PROMPT = "用中文向完全初學者解釋。不要超過 40 字。不要舉例。"
TEMPERATURE = 0.7
TOP_P = 0.95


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


def extract_text(data: dict) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]
    parts: list[str] = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            text = content.get("text")
            if text:
                parts.append(text)
    return "\n".join(parts)


def call_api(api_key: str, messages: list[dict[str, str]]) -> str:
    payload = {
        "model": MODEL,
        "input": messages,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        data = json.loads(response.read().decode("utf-8"))
    return extract_text(data)


def show_messages(title: str, messages: list[dict[str, str]]) -> None:
    print(title)
    for message in messages:
        print(f"  {message['role']}: {message['content']}")
    print()


def ask(api_key: str, messages: list[dict[str, str]]) -> str | None:
    last_error = None
    for attempt in range(1, 3):
        try:
            return call_api(api_key, messages)
        except urllib.error.HTTPError as error:
            print(f"呼叫失敗：HTTP {error.code}")
            print(error.read().decode("utf-8", errors="replace"))
            return None
        except (TimeoutError, urllib.error.URLError, OSError) as error:
            last_error = error
            if attempt == 1:
                print("還沒回來，再試一次。", flush=True)
    print(f"連線失敗：{last_error}")
    return None


def main() -> None:
    without_system = [{"role": "user", "content": QUESTION}]
    with_system = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": QUESTION},
    ]

    show_messages("第一次送出，沒有 system：", without_system)
    show_messages("第二次送出，先放 system：", with_system)

    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，這次只印出兩種送出內容。")
        return

    print("第一次回答：", flush=True)
    first = ask(api_key, without_system)
    if first is None:
        return
    print(first)
    print()

    print("第二次回答：", flush=True)
    second = ask(api_key, with_system)
    if second is None:
        return
    print(second)
    print()
    print("比較兩次回答：有規則時，是否比較接近中文、簡短、不舉例。")


if __name__ == "__main__":
    main()
