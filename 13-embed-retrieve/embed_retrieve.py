"""第 13 課：對照字面重疊和 embedding 檢索。

這裡的向量是手寫的，用來看見「意思接近」如何幫助找資料。
真正系統會用專門的 embedding 模型計算這些向量。
"""

import math


CHUNKS = [
    {
        "id": "01",
        "text": "LLM 最核心的工作是根據上下文猜下一個 token。",
        "vector": [0.95, 0.10, 0.10, 0.05],
    },
    {
        "id": "03",
        "text": "Embedding 會把每個編號換成一串小數，讓意思相近的 token 比較靠近。",
        "vector": [0.10, 0.95, 0.10, 0.05],
    },
    {
        "id": "04",
        "text": "Attention 會決定目前這個位置該看上下文裡的哪些 token。",
        "vector": [0.10, 0.10, 0.95, 0.05],
    },
    {
        "id": "09",
        "text": "Prompt 就是模型此刻看到的上下文，寫清楚比較不用猜。",
        "vector": [0.15, 0.05, 0.10, 0.95],
    },
]

# 手寫：讓「詞向量」靠近 embedding 那個方向。
QUERY = "詞向量是什麼？"
QUERY_VECTOR = [0.12, 0.92, 0.08, 0.06]


def overlap_score(question: str, text: str) -> int:
    return sum(1 for char in set(question) if char.strip() and char in text)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def show_overlap() -> None:
    print("1. 字面重疊檢索")
    ranked = sorted(
        ((overlap_score(QUERY, chunk["text"]), chunk) for chunk in CHUNKS),
        key=lambda item: item[0],
        reverse=True,
    )
    for score, chunk in ranked:
        print(f"  [{score}] 第 {chunk['id']} 課：{chunk['text']}")
    print("  問題用「詞向量」，資料寫「Embedding」，相同的字很少。")
    print()


def show_embedding() -> None:
    print("2. Embedding 檢索")
    ranked = sorted(
        (
            (cosine_similarity(QUERY_VECTOR, chunk["vector"]), chunk)
            for chunk in CHUNKS
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    for score, chunk in ranked:
        print(f"  [{score:.3f}] 第 {chunk['id']} 課：{chunk['text']}")
    print("  「詞向量」和 embedding 意思接近，所以第 03 課排到前面。")
    print()


def main() -> None:
    print(f"問題：{QUERY}")
    print()
    show_overlap()
    show_embedding()
    print("Embedding 檢索找的是意思接近的塊，不是只找用字相同的塊。")
    print("真正系統會用 embedding 模型計算向量；這裡先用手寫向量看懂原理。")


if __name__ == "__main__":
    main()
