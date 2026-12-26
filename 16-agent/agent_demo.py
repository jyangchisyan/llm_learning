"""第 16 課：最小 Agent 迴圈。

模型決定下一步。程式負責執行工具，並在模型給出最終回答或超過步數時停止。
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


API_URL = "https://api.grok.com/v1/responses"
MODEL = "grok-4.7"
MAX_STEPS = 5
GOAL = (
    "先查第 03 課，再查第 04 課，"
    "然後用兩句話比較 embedding 和 attention 的差別。"
    "沒查到筆記前不要直接回答。"
)

LESSONS = {
    "01": "LLM 最核心的工作是根據上下文猜下一個 token。",
    "03": "Token 編號只是名字。Embedding 會把每個編號換成一串小數，讓意思相近的 token 比較靠近。",
    "04": "Attention 會決定目前這個位置該看上下文裡的哪些 token，再依權重混合資訊。",
}

TOOLS = [
    {
        "type": "function",
        "name": "lookup_lesson",
        "description": "查某一課的筆記。需要課程定義或比較兩課內容時使用。",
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


def run_tool(call: dict) -> dict:
    args = json.loads(call.get("arguments") or "{}")
    if call.get("name") != "lookup_lesson":
        return {"error": f"未知工具：{call.get('name')}"}
    return lookup_lesson(str(args.get("lesson_id", "")))


def main() -> None:
    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，無法示範 Agent。")
        return

    print(f"目標：{GOAL}")
    print(f"最多跑 {MAX_STEPS} 步")
    print()

    payload = {
        "model": MODEL,
        "input": [{"role": "user", "content": GOAL}],
        "tools": TOOLS,
    }

    for step in range(1, MAX_STEPS + 1):
        print(f"第 {step} 步：把目前狀況交給模型")
        try:
            response = post(api_key, payload)
        except urllib.error.HTTPError as error:
            print(f"呼叫失敗：HTTP {error.code}")
            print(error.read().decode("utf-8", errors="replace"))
            return
        except urllib.error.URLError as error:
            print(f"連線失敗：{error.reason}")
            return

        calls = function_calls(response)
        if not calls:
            print("模型不再呼叫工具，給出最終回答：")
            print(message_text(response) or json.dumps(response, ensure_ascii=False, indent=2))
            return

        outputs = []
        for call in calls:
            args = json.loads(call.get("arguments") or "{}")
            result = run_tool(call)
            print(f"  模型要求：{call.get('name')} {args}")
            print(f"  程式執行結果：{result}")
            outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call.get("call_id"),
                    "output": json.dumps(result, ensure_ascii=False),
                }
            )
        print()
        payload = {
            "model": MODEL,
            "previous_response_id": response.get("id"),
            "input": outputs,
            "tools": TOOLS,
        }

    print("已達步數上限，停止。")


if __name__ == "__main__":
    main()
