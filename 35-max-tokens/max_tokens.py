"""第 35 課：用 max_output_tokens 限制回答長度。

同一個問題問兩次：一次上限很小，一次上限比較大。
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


API_URL = "https://api.grok.com/v1/responses"
MODEL = "grok-4.7"
QUESTION = "用中文詳細解釋什麼是 embedding。"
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


def call_api(api_key: str, max_output_tokens: int) -> dict:
    payload = {
        "model": MODEL,
        "input": QUESTION,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_output_tokens": max_output_tokens,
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
        return json.loads(response.read().decode("utf-8"))


def ask(api_key: str, max_output_tokens: int) -> dict | None:
    last_error = None
    for attempt in range(1, 3):
        try:
            return call_api(api_key, max_output_tokens)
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


def show_result(max_output_tokens: int, data: dict) -> None:
    status = data.get("status")
    details = data.get("incomplete_details") or {}
    reason = details.get("reason") if isinstance(details, dict) else None
    usage = data.get("usage") or {}
    output_details = usage.get("output_tokens_details") or {}
    text = extract_text(data)

    print(f"max_output_tokens = {max_output_tokens}")
    print(f"  status：{status}")
    if reason:
        print(f"  截斷原因：{reason}")
    if isinstance(output_details, dict) and "reasoning_tokens" in output_details:
        print(f"  推理 token：{output_details['reasoning_tokens']}")
    print("  回答：")
    print(text)
    if status == "incomplete":
        print("  這次回答沒有寫完。")
    print()


def main() -> None:
    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，無法示範 max_output_tokens。")
        return

    print(f"問題：{QUESTION}")
    print()
    for max_output_tokens in (16, 4000):
        data = ask(api_key, max_output_tokens)
        if data is None:
            return
        show_result(max_output_tokens, data)


if __name__ == "__main__":
    main()
