"""第 36 課：要模型用固定格式回答。

先比較自由文字和 JSON，再分別用 prompt 和 json_schema 要求固定欄位。
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


API_URL = "https://api.grok.com/v1/responses"
MODEL = "grok-4.7"
TEMPERATURE = 0.7
TOP_P = 0.95
MAX_OUTPUT_TOKENS = 400
PROMPT_ONLY = "embedding 是什麼？請用 JSON 回答。"
SCHEMA_QUESTION = "embedding 是什麼？"
TERM_SCHEMA = {
    "type": "object",
    "properties": {
        "term": {"type": "string"},
        "meaning": {"type": "string"},
    },
    "required": ["term", "meaning"],
    "additionalProperties": False,
}

FREE_TEXT = "Embedding 會把文字轉成一串數字，讓電腦比較意思是否接近。"
JSON_TEXT = '{"term": "embedding", "meaning": "把文字轉成一串數字，方便比較意思是否接近。"}'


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


def try_read_fields(text: str) -> None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        print("  程式讀不出 JSON 欄位。")
        return
    if not isinstance(data, dict):
        print("  讀到的不是物件，沒有 term / meaning。")
        return
    print(f"  讀到的欄位：{', '.join(data.keys())}")
    if "term" in data and "meaning" in data:
        print(f"  term = {data['term']}")
        print(f"  meaning = {data['meaning']}")
    else:
        print("  沒有同時找到 term 和 meaning。")


def show_local_examples() -> None:
    print("先看兩筆寫好的回答：")
    print()
    print("自由說明：")
    print(FREE_TEXT)
    try_read_fields(FREE_TEXT)
    print()
    print("JSON：")
    print(JSON_TEXT)
    try_read_fields(JSON_TEXT)
    print()


def call_api(api_key: str, payload: dict) -> dict:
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


def ask(api_key: str, payload: dict) -> dict | None:
    last_error = None
    for attempt in range(1, 3):
        try:
            return call_api(api_key, payload)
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


def show_live(title: str, data: dict) -> None:
    text = extract_text(data)
    print(title)
    print(f"  status：{data.get('status')}")
    print("  回答：")
    print(text)
    if data.get("status") == "incomplete":
        print("  這次回答沒有寫完，不應當成完整 JSON。")
    else:
        try_read_fields(text)
    print()


def main() -> None:
    show_local_examples()

    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，這次只示範本地的兩筆例子。")
        return

    prompt_payload = {
        "model": MODEL,
        "input": PROMPT_ONLY,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
    }
    schema_payload = {
        "model": MODEL,
        "input": SCHEMA_QUESTION,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "text": {
            "format": {
                "type": "json_schema",
                "name": "term_meaning",
                "schema": TERM_SCHEMA,
            }
        },
    }

    prompt_data = ask(api_key, prompt_payload)
    if prompt_data is None:
        return
    show_live("只靠 prompt 要求 JSON：", prompt_data)

    schema_data = ask(api_key, schema_payload)
    if schema_data is None:
        return
    show_live("用 json_schema 指定 term 和 meaning：", schema_data)


if __name__ == "__main__":
    main()
