"""第 31 課：同一題的回答為什麼可能不一樣。

先比較最高分和抽樣，再看同一個問題在不同 temperature 下的實際回答。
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
NEXT_PROBS = [("好", 0.50), ("熱", 0.30), ("冷", 0.20)]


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


def call_api(api_key: str, temperature: float) -> str:
    payload = {
        "model": MODEL,
        "input": QUESTION,
        "temperature": temperature,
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
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]
    parts: list[str] = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            text = content.get("text")
            if text:
                parts.append(text)
    return "\n".join(parts)


def pick_best() -> str:
    return max(NEXT_PROBS, key=lambda item: item[1])[0]


def pick_sample() -> str:
    chars = [item[0] for item in NEXT_PROBS]
    weights = [item[1] for item in NEXT_PROBS]
    return random.choices(chars, weights=weights, k=1)[0]


def show_local_choices() -> None:
    print("看到「今天天氣很」時，假設下一個字的機率是：")
    for char, prob in NEXT_PROBS:
        print(f"  {char}  {prob:.0%}")
    print()
    print("每次都選最高分：")
    for index in range(1, 4):
        print(f"  第 {index} 次：{pick_best()}")
    print()
    print("依機率抽樣：")
    for index in range(1, 6):
        print(f"  第 {index} 次：{pick_sample()}")
    print()


def ask_many(api_key: str, temperature: float, times: int) -> None:
    print(f"temperature = {temperature}，同一題問 {times} 次：", flush=True)
    for index in range(1, times + 1):
        answer = None
        last_error = None
        for attempt in range(1, 3):
            try:
                answer = call_api(api_key, temperature)
                break
            except urllib.error.HTTPError as error:
                print(f"  第 {index} 次呼叫失敗：HTTP {error.code}")
                print(error.read().decode("utf-8", errors="replace"))
                return
            except (TimeoutError, urllib.error.URLError, OSError) as error:
                last_error = error
                if attempt == 1:
                    print(f"  第 {index} 次還沒回來，再試一次。", flush=True)
        if answer is None:
            print(f"  第 {index} 次連線失敗：{last_error}")
            return
        print(f"  第 {index} 次：{answer}", flush=True)
    print()


def main() -> None:
    random.seed()
    show_local_choices()

    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        print("沒有 XAI_API_KEY，這次只示範本地的最高分和抽樣。")
        return

    print(f"問題：{QUESTION}")
    print()
    ask_many(api_key, 0.0, 3)
    ask_many(api_key, 1.0, 3)


if __name__ == "__main__":
    main()
