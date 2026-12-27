"""第 32 課：抽樣前怎麼用 top_p 限制候選 token。

先用寫好的機率看不同 top_p 留下哪些字，再看同一個問題在不同 top_p 下的實際回答。
"""

import json
import os
import random
import urllib.error
import urllib.request
from pathlib import Path


API_URL = "https://api.grok.com/v1/responses"
MODEL = "grok-4.7"
QUESTION = "用一句話形容一種天氣。不要超過 20 字。"
TEMPERATURE = 1.0
NEXT_PROBS = [("好", 0.50), ("熱", 0.30), ("冷", 0.15), ("雨", 0.05)]
TOP_P_VALUES = (0.5, 0.8, 0.95)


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


def keep_nucleus(top_p: float) -> list[tuple[str, float]]:
    ranked = sorted(NEXT_PROBS, key=lambda item: item[1], reverse=True)
    kept: list[tuple[str, float]] = []
    total = 0.0
    for item in ranked:
        kept.append(item)
        total += item[1]
        if total >= top_p:
            break
    return kept


def pick_from(kept: list[tuple[str, float]]) -> str:
    chars = [item[0] for item in kept]
    weights = [item[1] for item in kept]
    return random.choices(chars, weights=weights, k=1)[0]


def show_local_top_p() -> None:
    print("看到「今天天氣很」時，假設下一個字的機率是：")
    for char, prob in NEXT_PROBS:
        print(f"  {char}  {prob:.0%}")
    print()

    for top_p in TOP_P_VALUES:
        kept = keep_nucleus(top_p)
        names = "、".join(char for char, _prob in kept)
        total = sum(prob for _char, prob in kept)
        print(f"top_p = {top_p}，留下：{names}（加總 {total:.0%}）")
        for index in range(1, 6):
            print(f"  第 {index} 次：{pick_from(kept)}")
        print()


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


def call_api(api_key: str, top_p: float) -> tuple[str, float | None]:
    payload = {
        "model": MODEL,
        "input": QUESTION,
        "temperature": TEMPERATURE,
        "top_p": top_p,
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
    used_top_p = data.get("top_p")
    if not isinstance(used_top_p, (int, float)):
        used_top_p = None
    return extract_text(data), used_top_p


def ask_many(api_key: str, top_p: float, times: int) -> None:
    print(
        f"temperature = {TEMPERATURE}，top_p = {top_p}，同一題問 {times} 次：",
        flush=True,
    )
    for index in range(1, times + 1):
        result = None
        last_error = None
        for attempt in range(1, 3):
            try:
                result = call_api(api_key, top_p)
                break
            except urllib.error.HTTPError as error:
                print(f"  第 {index} 次呼叫失敗：HTTP {error.code}")
                print(error.read().decode("utf-8", errors="replace"))
                return
            except (TimeoutError, urllib.error.URLError, OSError) as error:
                last_error = error
                if attempt == 1:
                    print(f"  第 {index} 次還沒回來，再試一次。", flush=True)
        if result is None:
            print(f"  第 {index} 次連線失敗：{last_error}")
            return
        answer, used_top_p = result
        if used_top_p is None:
            print(f"  第 {index} 次：{answer}", flush=True)
        else:
            print(f"  第 {index} 次（實際 top_p = {used_top_p}）：{answer}", flush=True)
    print()


def main() -> None:
    random.seed()
    show_local_top_p()

    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，這次只示範本地的 top_p。")
        return

    print(f"問題：{QUESTION}")
    print()
    ask_many(api_key, 0.1, 3)
    ask_many(api_key, 0.95, 3)


if __name__ == "__main__":
    main()
