"""第 11 課：最小 RAG。先檢索課程筆記，再組成 prompt。

沒有 XAI_API_KEY 時，只做到檢索和組 prompt。
有金鑰時，再把 prompt 送給模型。
"""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path


DOCUMENTS = [
    {
        "id": "01",
        "title": "第 01 課：下一個 token",
        "text": "LLM 最核心的工作是根據上下文猜下一個 token。一整段回答是把這個步驟重複很多次。",
    },
    {
        "id": "03",
        "title": "第 03 課：embedding",
        "text": "Token 編號只是名字。Embedding 會把每個編號換成一串小數，讓意思相近的 token 比較靠近。",
    },
    {
        "id": "04",
        "title": "第 04 課：attention",
        "text": "Attention 會替目前這個位置算出該把多少注意力分給上下文裡的其他 token，再依權重混合資訊。",
    },
    {
        "id": "08",
        "title": "第 08 課：前饋網路",
        "text": "前饋網路不看其他位置。它把 attention 混合後的向量再計算一次，整理成更適合猜下一個字的新向量。",
    },
    {
        "id": "09",
        "title": "第 09 課：prompt",
        "text": "使用現成 LLM 時，prompt 就是模型此刻看到的上下文。任務、對象、限制和格式寫清楚，模型比較不用猜。",
    },
]

QUESTIONS = [
    "embedding 是什麼？",
    "attention 在做什麼？",
    "為什麼 prompt 要寫清楚？",
]


def score(question: str, document: dict[str, str]) -> int:
    """用問題裡出現的字，計算和筆記重疊多少。這是教學用的簡化檢索。"""
    text = document["title"] + document["text"]
    return sum(1 for char in set(question) if char.strip() and char in text)


def retrieve(question: str, top_k: int = 2) -> list[tuple[int, dict[str, str]]]:
    ranked = sorted(
        ((score(question, document), document) for document in DOCUMENTS),
        key=lambda item: item[0],
        reverse=True,
    )
    return ranked[:top_k]


def build_prompt(question: str, hits: list[tuple[int, dict[str, str]]]) -> str:
    materials = []
    for _score, document in hits:
        materials.append(f"- {document['title']}：{document['text']}")
    joined = "\n".join(materials)
    return (
        "只根據下面資料回答。資料沒寫的就說不知道。\n\n"
        f"資料：\n{joined}\n\n"
        f"問題：{question}"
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


def main() -> None:
    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    print("RAG 示範：先找資料，再組成 prompt。")
    print()

    for question in QUESTIONS:
        hits = retrieve(question)
        print(f"問題：{question}")
        print("找回的資料：")
        for hit_score, document in hits:
            print(f"  [{hit_score}] {document['title']}")
        prompt = build_prompt(question, hits)
        print("組成的 prompt：")
        print(prompt)
        print()

        if api_key and question == QUESTIONS[0]:
            try:
                answer = call_api(api_key, prompt)
                print("模型回答：")
                print(answer)
                print()
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")
                print(f"呼叫模型失敗：HTTP {error.code}")
                print(detail)
                print()
            except urllib.error.URLError as error:
                print(f"連線失敗：{error.reason}")
                print()

    if not api_key:
        print("還沒有 XAI_API_KEY，所以這次只做到檢索和組 prompt。")
        print("有金鑰之後再跑一次，就會把第一個問題送給模型。")


if __name__ == "__main__":
    main()
