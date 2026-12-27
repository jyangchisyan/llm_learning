"""第 22 課：筆記 Agent。

模型決定要不要查筆記、要查什麼。程式負責搜尋，並在回答或步數上限時停止。
"""

import importlib.util
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CITE_ASK = ROOT / "20-cite-sources" / "cite_ask.py"
API_URL = "https://api.grok.com/v1/responses"
MODEL = "grok-4.7"
MAX_STEPS = 5
SKIP_PREFIXES = ("19-", "20-", "21-", "22-", "23-", "24-", "25-", "26-", "27-", "28-", "29-", "30-", "31-", "32-", "33-", "34-", "35-", "36-")

TOOLS = [
    {
        "type": "function",
        "name": "search_notes",
        "description": "搜尋這門課的筆記。當問題在問課程教過的概念、定義或原因時使用。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "要查的問題或關鍵詞，例如 Agent 步數上限",
                }
            },
            "required": ["query"],
        },
    }
]


def load_cite_ask():
    spec = importlib.util.spec_from_file_location("cite_ask", CITE_ASK)
    if spec is None or spec.loader is None:
        raise RuntimeError("找不到第 20 課的 cite_ask.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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


def load_course_chunks(cite_ask) -> list[dict[str, str]]:
    return [
        chunk
        for chunk in cite_ask.load_chunks()
        if not chunk["source"].startswith(SKIP_PREFIXES)
    ]


def search_notes(cite_ask, chunks: list[dict[str, str]], query: str) -> dict:
    hits = cite_ask.retrieve(query, chunks)
    packed = []
    for score, chunk in hits:
        packed.append(
            {
                "score": score,
                "source": cite_ask.source_label(chunk),
                "text": chunk["text"][:500],
            }
        )
    if not hits or hits[0][0] < cite_ask.MIN_SCORE:
        return {
            "found": False,
            "message": "資料裡沒有這題的答案。",
            "hits": packed,
        }
    return {"found": True, "hits": packed}


def run_tool(cite_ask, chunks: list[dict[str, str]], call: dict) -> dict:
    args = json.loads(call.get("arguments") or "{}")
    if call.get("name") != "search_notes":
        return {"error": f"未知工具：{call.get('name')}"}
    query = str(args.get("query", "")).strip()
    if not query:
        return {"error": "query 不能空白"}
    return search_notes(cite_ask, chunks, query)


def build_prompt(question: str) -> str:
    return (
        "你是課程筆記助手。用中文簡短回答，不要超過 120 字。\n"
        "如果問題在問這門課的內容，先呼叫 search_notes，再根據查到的筆記回答。\n"
        "如果問題不是這門課的內容，或工具回報找不到，就說：資料裡沒有這題的答案。\n"
        "不要編造筆記裡沒有的內容。\n\n"
        f"問題：{question}"
    )


def run_question(
    cite_ask,
    chunks: list[dict[str, str]],
    api_key: str,
    question: str,
    verbose: bool = True,
) -> dict:
    if verbose:
        print(f"問題：{question}")
        print(f"最多跑 {MAX_STEPS} 步")
    used_sources: list[str] = []
    searched = False
    found = False
    payload = {
        "model": MODEL,
        "input": [{"role": "user", "content": build_prompt(question)}],
        "tools": TOOLS,
    }

    for step in range(1, MAX_STEPS + 1):
        if verbose:
            print(f"第 {step} 步：把目前狀況交給模型")
        try:
            response = post(api_key, payload)
        except urllib.error.HTTPError as error:
            message = f"呼叫失敗：HTTP {error.code}"
            if verbose:
                print(message)
                print(error.read().decode("utf-8", errors="replace"))
                print()
            return {
                "answer": message,
                "sources": [],
                "searched": searched,
                "found": found,
                "hit_limit": False,
                "error": message,
            }
        except urllib.error.URLError as error:
            message = f"連線失敗：{error.reason}"
            if verbose:
                print(message)
                print()
            return {
                "answer": message,
                "sources": [],
                "searched": searched,
                "found": found,
                "hit_limit": False,
                "error": message,
            }

        calls = function_calls(response)
        if not calls:
            answer = message_text(response) or "（沒有文字回答）"
            if verbose:
                print("模型不再呼叫工具，給出最終回答：")
                print(answer)
                if used_sources:
                    print("程式附上的來源：")
                    for source in used_sources:
                        print(f"  - {source}")
                else:
                    print("來源：沒有可引用的來源。")
                print()
            return {
                "answer": answer,
                "sources": used_sources,
                "searched": searched,
                "found": found,
                "hit_limit": False,
                "error": None,
            }

        outputs = []
        for call in calls:
            searched = True
            args = json.loads(call.get("arguments") or "{}")
            result = run_tool(cite_ask, chunks, call)
            if verbose:
                print(f"  模型要求：{call.get('name')} {args}")
            if result.get("found"):
                found = True
                if verbose:
                    print("  程式搜尋結果：找到相關筆記")
                for hit in result.get("hits", []):
                    if verbose:
                        print(f"    [{hit['score']}] {hit['source']}")
                    if hit["source"] not in used_sources:
                        used_sources.append(hit["source"])
            elif "error" in result:
                if verbose:
                    print(f"  程式搜尋結果：{result['error']}")
            elif verbose:
                print("  程式搜尋結果：資料裡沒有這題的答案。")
            outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call.get("call_id"),
                    "output": json.dumps(result, ensure_ascii=False),
                }
            )
        if verbose:
            print()
        payload = {
            "model": MODEL,
            "previous_response_id": response.get("id"),
            "input": outputs,
            "tools": TOOLS,
        }

    if verbose:
        print("已達步數上限，停止。")
        print()
    return {
        "answer": "已達步數上限，停止。",
        "sources": used_sources,
        "searched": searched,
        "found": found,
        "hit_limit": True,
        "error": None,
    }


def main() -> None:
    cite_ask = load_cite_ask()
    cite_ask.load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，無法示範筆記 Agent。")
        return

    chunks = load_course_chunks(cite_ask)
    print(f"已讀入 {len(chunks)} 塊筆記")
    print()

    questions = sys.argv[1:] or [
        "Agent 為什麼要有步數上限？",
        "今天晚餐吃什麼？",
    ]
    for question in questions:
        run_question(cite_ask, chunks, api_key, question)


if __name__ == "__main__":
    main()
