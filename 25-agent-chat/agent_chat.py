"""第 25 課：筆記 Agent 加上多輪對話。

追問時，程式要把前面的問答再送給模型。模型自己不會記得上一題。
"""

import importlib.util
import json
import os
import urllib.error
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTES_AGENT = ROOT / "22-notes-agent" / "notes_agent.py"
FIRST_QUESTION = "Agent 為什麼要有步數上限？"
FOLLOW_UP = "請用一句話重述你上一題的回答。"


def load_notes_agent():
    spec = importlib.util.spec_from_file_location("notes_agent", NOTES_AGENT)
    if spec is None or spec.loader is None:
        raise RuntimeError("找不到第 22 課的 notes_agent.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_turn(notes_agent, cite_ask, chunks, api_key: str, history: list[dict[str, str]], question: str) -> dict:
    messages = history + [{"role": "user", "content": notes_agent.build_prompt(question)}]
    print("這次送給模型的對話：")
    for message in messages:
        preview = message["content"].splitlines()[-1]
        print(f"  {message['role']}: {preview}")
    print()

    used_sources: list[str] = []
    searched = False
    payload = {
        "model": notes_agent.MODEL,
        "input": messages,
        "tools": notes_agent.TOOLS,
    }

    for step in range(1, notes_agent.MAX_STEPS + 1):
        print(f"第 {step} 步：把目前狀況交給模型")
        try:
            response = notes_agent.post(api_key, payload)
        except urllib.error.HTTPError as error:
            print(f"呼叫失敗：HTTP {error.code}")
            print(error.read().decode("utf-8", errors="replace"))
            return {"answer": "", "sources": [], "searched": searched, "error": True}
        except urllib.error.URLError as error:
            print(f"連線失敗：{error.reason}")
            return {"answer": "", "sources": [], "searched": searched, "error": True}

        calls = notes_agent.function_calls(response)
        if not calls:
            answer = notes_agent.message_text(response) or "（沒有文字回答）"
            print("最終回答：")
            print(answer)
            if used_sources:
                print("程式附上的來源：")
                for source in used_sources:
                    print(f"  - {source}")
            else:
                print("來源：沒有可引用的來源。")
            print()
            return {"answer": answer, "sources": used_sources, "searched": searched, "error": False}

        outputs = []
        for call in calls:
            searched = True
            args = json.loads(call.get("arguments") or "{}")
            result = notes_agent.run_tool(cite_ask, chunks, call)
            print(f"  模型要求：{call.get('name')} {args}")
            if result.get("found"):
                print("  程式搜尋結果：找到相關筆記")
                for hit in result.get("hits", []):
                    print(f"    [{hit['score']}] {hit['source']}")
                    if hit["source"] not in used_sources:
                        used_sources.append(hit["source"])
            elif "error" in result:
                print(f"  程式搜尋結果：{result['error']}")
            else:
                print("  程式搜尋結果：資料裡沒有這題的答案。")
            outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call.get("call_id"),
                    "output": json.dumps(result, ensure_ascii=False),
                }
            )
        print()
        payload = {
            "model": notes_agent.MODEL,
            "previous_response_id": response.get("id"),
            "input": outputs,
            "tools": notes_agent.TOOLS,
        }

    print("已達步數上限，停止。")
    print()
    return {"answer": "", "sources": used_sources, "searched": searched, "error": True}


def main() -> None:
    notes_agent = load_notes_agent()
    cite_ask = notes_agent.load_cite_ask()
    cite_ask.load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，無法示範多輪筆記 Agent。")
        return

    chunks = notes_agent.load_course_chunks(cite_ask)
    print(f"已讀入 {len(chunks)} 塊筆記")
    print()

    print("第一題：")
    first = run_turn(notes_agent, cite_ask, chunks, api_key, [], FIRST_QUESTION)
    if first["error"] or not first["answer"]:
        return

    print("追問，不帶前面紀錄：")
    run_turn(notes_agent, cite_ask, chunks, api_key, [], FOLLOW_UP)

    history = [
        {"role": "user", "content": notes_agent.build_prompt(FIRST_QUESTION)},
        {"role": "assistant", "content": first["answer"]},
    ]
    print("追問，帶上前面紀錄：")
    run_turn(notes_agent, cite_ask, chunks, api_key, history, FOLLOW_UP)


if __name__ == "__main__":
    main()
