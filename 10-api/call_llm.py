"""第 10 課：用 API 呼叫 Grok。

有 XAI_API_KEY 就送出請求；沒有金鑰就只印出即將送出的內容。
金鑰只從環境變數讀取，不會寫進程式。
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


API_URL = "https://api.grok.com/v1/responses"
MODEL = "grok-4.7"
PROMPT = (
    "用中文向完全初學者解釋什麼是 embedding。"
    "不要超過 120 字。"
    "最後舉一個「貓」和「狗」的例子。"
)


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


def build_payload() -> dict[str, str]:
    return {"model": MODEL, "input": PROMPT}


def call_api(api_key: str, payload: dict[str, str]) -> dict:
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
        return json.loads(response.read().decode("utf-8"))


def extract_text(data: dict) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]

    chunks: list[str] = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            text = content.get("text")
            if text:
                chunks.append(text)
    return "\n".join(chunks)


def main() -> None:
    load_local_env()
    payload = build_payload()
    api_key = os.getenv("XAI_API_KEY")

    print("即將送出的請求：")
    print(f"  POST {API_URL}")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print()

    if not api_key:
        print("還沒有設定 XAI_API_KEY，所以這次沒有真的呼叫模型。")
        print("到 https://console.x.ai 建立金鑰後，先執行：")
        print('  export XAI_API_KEY="your_api_key"')
        print("再重新跑這支程式。")
        return

    try:
        data = call_api(api_key, payload)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        print(f"呼叫失敗：HTTP {error.code}")
        print(detail)
        return
    except urllib.error.URLError as error:
        print(f"連線失敗：{error.reason}")
        return

    text = extract_text(data)
    if text:
        print("模型回答：")
        print(text)
    else:
        print("有收到回應，但沒找到文字欄位。完整回應如下：")
        print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
