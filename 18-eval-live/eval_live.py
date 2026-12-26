"""第 18 課：先跑真正的小 RAG，再評測它的實際輸出。"""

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

CONCEPTS = [
    ["token", "下一個", "猜"],
    ["embedding", "詞向量", "小數", "編號"],
    ["attention", "注意力", "權重"],
    ["prompt", "提示", "寫清楚"],
]

MIN_SCORE = 0.55

CASES = [
    {
        "question": "詞向量是什麼？",
        "must_include_any": ["小數", "向量", "Embedding", "embedding"],
        "must_not_include": ["天氣", "氣溫"],
        "should_refuse": False,
    },
    {
        "question": "今天台北天氣如何？",
        "must_include_any": ["資料裡沒有"],
        "must_not_include": ["晴", "氣溫"],
        "should_refuse": True,
    },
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
    return [float(sum(1 for word in words if word.lower() in lowered)) for words in CONCEPTS]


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


def answer_question(question: str, chunks: list[str], api_key: str | None) -> str:
    hits = retrieve(question, chunks)
    if hits[0][0] < MIN_SCORE:
        return "資料裡沒有這題的答案。"
    if not api_key:
        return "沒有 XAI_API_KEY，無法生成回答。"
    return call_api(api_key, build_prompt(question, hits))


def evaluate(case: dict, answer: str) -> list[str]:
    errors = []
    if case["should_refuse"] and "資料裡沒有" not in answer:
        errors.append("這題應該拒答，但系統給了具體回答")
    if case["must_include_any"] and not any(word in answer for word in case["must_include_any"]):
        errors.append("沒有出現任何預期重點：" + " / ".join(case["must_include_any"]))
    for word in case["must_not_include"]:
        if word in answer:
            errors.append(f"出現不該有的內容：{word}")
    return errors


def main() -> None:
    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    chunks = chunk_by_paragraph(LONG_NOTE)
    passed = 0

    print("先跑真正的小 RAG，再評測實際輸出。")
    print()

    for case in CASES:
        question = case["question"]
        try:
            answer = answer_question(question, chunks, api_key)
        except urllib.error.HTTPError as error:
            answer = f"呼叫失敗：HTTP {error.code}"
        except urllib.error.URLError as error:
            answer = f"連線失敗：{error.reason}"

        errors = evaluate(case, answer)
        print(f"問題：{question}")
        print(f"實際回答：{answer}")
        if errors:
            print("評測：失敗")
            for error in errors:
                print(f"  - {error}")
        else:
            passed += 1
            print("評測：通過")
        print()

    print(f"通過 {passed} / {len(CASES)}")


if __name__ == "__main__":
    main()
