"""第 15 課：讓模型決定何時查筆記。

模型只提出工具呼叫。真正查資料的是這支程式。
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


API_URL = "https://api.grok.com/v1/responses"
MODEL = "grok-4.7"
QUESTION = "第 03 課怎麼定義 embedding？請先查筆記再回答。"

LESSONS = {
    "01": "LLM 最核心的工作是根據上下文猜下一個 token。",
    "03": "Token 編號只是名字。Embedding 會把每個編號換成一串小數，讓意思相近的 token 比較靠近。",
    "04": "Attention 會決定目前這個位置該看上下文裡的哪些 token。",
}

TOOLS = [
    {
        "type": "function",
        "name": "lookup_lesson",
        "description": "查某一課的筆記。當問題提到第幾課，或需要課程定義時使用。",
        "parameters": {
            "type": "object",
            "properties": {
                "lesson_id": {
                    "type": "string",
                    "description": "兩位數課號，例如 03",
                }
            },
            "required": ["lesson_id"],
        },
    }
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


def post(api_key: str, payload: dict) -> dict:
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.loads(response.read().decode("utf-8"))


def lookup_lesson(lesson_id: str) -> dict[str, str]:
    text = LESSONS.get(lesson_id)
    if text is None:
        return {"lesson_id": lesson_id, "error": "找不到這一課"}
    return {"lesson_id": lesson_id, "text": text}


def function_calls(data: dict) -> list[dict]:
    return [item for item in data.get("output", []) if item.get("type") == "function_call"]


def message_text(data: dict) -> str:
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]
    chunks: list[str] = []
    for item in data.get("output", []):
        if item.get("type") != "message":
            continue
        for content in item.get("content", []):
            text = content.get("text")
            if text:
                chunks.append(text)
    return "\n".join(chunks)


def main() -> None:
    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，無法示範工具呼叫。")
        return

    print(f"問題：{QUESTION}")
    print("先把問題和工具說明送給模型。")
    print()

    try:
        first = post(
            api_key,
            {
                "model": MODEL,
                "input": [{"role": "user", "content": QUESTION}],
                "tools": TOOLS,
            },
        )
    except urllib.error.HTTPError as error:
        print(f"第一次呼叫失敗：HTTP {error.code}")
        print(error.read().decode("utf-8", errors="replace"))
        return
    except urllib.error.URLError as error:
        print(f"連線失敗：{error.reason}")
        return

    calls = function_calls(first)
    if not calls:
        print("模型這次沒有呼叫工具，直接回答：")
        print(message_text(first) or json.dumps(first, ensure_ascii=False, indent=2))
        return

    outputs = []
    for call in calls:
        args = json.loads(call.get("arguments") or "{}")
        print(f"模型要求呼叫：{call.get('name')} {args}")
        if call.get("name") != "lookup_lesson":
            result = {"error": f"未知工具：{call.get('name')}"}
        else:
            result = lookup_lesson(str(args.get("lesson_id", "")))
        print(f"程式查到的結果：{result}")
        outputs.append(
            {
                "type": "function_call_output",
                "call_id": call.get("call_id"),
                "output": json.dumps(result, ensure_ascii=False),
            }
        )
    print()

    try:
        second = post(
            api_key,
            {
                "model": MODEL,
                "previous_response_id": first.get("id"),
                "input": outputs,
                "tools": TOOLS,
            },
        )
    except urllib.error.HTTPError as error:
        print(f"第二次呼叫失敗：HTTP {error.code}")
        print(error.read().decode("utf-8", errors="replace"))
        return
    except urllib.error.URLError as error:
        print(f"連線失敗：{error.reason}")
        return

    print("模型根據工具結果回答：")
    print(message_text(second) or json.dumps(second, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
