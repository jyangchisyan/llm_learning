"""第 14 課：切塊 + embedding 檢索 + 拒答 + 生成。

embedding 用本地概念詞做成，方便看見完整流程。
有 XAI_API_KEY 時，分數夠高才呼叫模型。
"""

import json
import math
import os
import urllib.error
import urllib.request
from pathlib import Path


LONG_NOTE = """
第 01 課：LLM 最核心的工作是根據上下文猜下一個 token。一整段回答是把這個步驟重複很多次。

第 03 課：Token 編號只是名字。Embedding 會把每個編號換成一串小數，讓意思相近的 token 比較靠近。

第 04 課：Attention 會決定目前這個位置該看上下文裡的哪些 token，再依權重混合資訊。

第 09 課：Prompt 就是模型此刻看到的上下文。任務、對象、限制和格式寫清楚，模型比較不用猜。
""".strip()

# 每個維度代表一個概念。同義詞會落到同一個維度。
CONCEPTS = [
    ["token", "下一個", "猜"],
    ["embedding", "詞向量", "小數", "編號"],
    ["attention", "注意力", "權重"],
    ["prompt", "提示", "寫清楚"],
]

MIN_SCORE = 0.55
QUESTIONS = [
    "詞向量是什麼？",
    "今天台北天氣如何？",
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


def chunk_by_paragraph(text: str) -> list[str]:
    return [part.strip() for part in text.split("\n\n") if part.strip()]


def embed(text: str) -> list[float]:
    lowered = text.lower()
    vector = []
    for words in CONCEPTS:
        vector.append(float(sum(1 for word in words if word.lower() in lowered)))
    if all(value == 0.0 for value in vector):
        return [0.0] * len(CONCEPTS)
    return vector


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if all(value == 0.0 for value in a) or all(value == 0.0 for value in b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def retrieve(question: str, chunks: list[str], top_k: int = 2) -> list[tuple[float, str]]:
    query_vector = embed(question)
    ranked = sorted(
        ((cosine_similarity(query_vector, embed(chunk)), chunk) for chunk in chunks),
        key=lambda item: item[0],
        reverse=True,
    )
    return ranked[:top_k]


def build_prompt(question: str, hits: list[tuple[float, str]]) -> str:
    materials = "\n".join(f"- {chunk}" for _score, chunk in hits)
    return (
        "只根據下面資料回答。"
        "如果問題和資料用詞不同，但講的是同一個概念，請依資料回答。"
        "資料沒寫的就說不知道。\n\n"
        f"資料：\n{materials}\n\n"
        f"問題：{question}"
    )


def call_api(api_key: str, prompt: str) -> str:
    payload = {"model": "grok-4.7", "input": prompt}
    request = urllib.request.Request(
        "https://api.grok.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]
    chunks: list[str] = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            text = content.get("text")
            if text:
                chunks.append(text)
    return "\n".join(chunks)


def run_question(question: str, chunks: list[str], api_key: str | None) -> None:
    hits = retrieve(question, chunks)
    print(f"問題：{question}")
    print("找回的塊：")
    for score, chunk in hits:
        preview = chunk if len(chunk) <= 46 else chunk[:46] + "..."
        print(f"  [{score:.3f}] {preview}")

    if hits[0][0] < MIN_SCORE:
        print("最高分太低，拒答：資料裡沒有這題的答案。")
        print()
        return

    prompt = build_prompt(question, hits)
    print("分數夠高，組成 prompt 後交給模型。")
    if not api_key:
        print("沒有 XAI_API_KEY，這次只做到檢索和組 prompt。")
        print(prompt)
        print()
        return

    try:
        answer = call_api(api_key, prompt)
        print("模型回答：")
        print(answer)
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        print(f"呼叫模型失敗：HTTP {error.code}")
        print(detail)
    except urllib.error.URLError as error:
        print(f"連線失敗：{error.reason}")
    print()


def main() -> None:
    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    chunks = chunk_by_paragraph(LONG_NOTE)

    print("完整小 RAG：切塊 → embedding 檢索 → 拒答或生成")
    print(f"切成 {len(chunks)} 塊")
    print()
    for question in QUESTIONS:
        run_question(question, chunks, api_key)


if __name__ == "__main__":
    main()
