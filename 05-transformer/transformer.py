"""第 05 課：把前幾課的零件串成一條簡化的 Transformer 流程。

文字 → token → embedding + 位置 → attention → 下一個 token 的機率。
這裡的數字是手寫的，用來看見整條路，不是真正訓練出來的 LLM。
"""

import math


TOKENS = ["今天", "天氣", "很"]
VOCAB = ["好", "熱", "冷", "棒"]

EMBEDDINGS = {
    "今天": [0.80, 0.20, 0.10],
    "天氣": [0.75, 0.45, 0.15],
    "很": [0.55, 0.50, 0.35],
    "好": [0.70, 0.40, 0.45],
    "熱": [0.25, 0.85, 0.30],
    "冷": [0.15, 0.75, 0.40],
    "棒": [0.35, 0.10, 0.90],
}

# 每個位置加一點不同的訊號，讓模型知道順序。
POSITIONS = {
    0: [0.10, 0.00, 0.00],
    1: [0.00, 0.10, 0.00],
    2: [0.00, 0.00, 0.10],
}


def add(a: list[float], b: list[float]) -> list[float]:
    return [x + y for x, y in zip(a, b)]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def softmax(scores: list[float]) -> list[float]:
    peak = max(scores)
    exps = [math.exp(score - peak) for score in scores]
    total = sum(exps)
    return [value / total for value in exps]


def with_position(tokens: list[str]) -> list[list[float]]:
    vectors = []
    for index, token in enumerate(tokens):
        vectors.append(add(EMBEDDINGS[token], POSITIONS[index]))
    return vectors


def attend_last(vectors: list[list[float]]) -> tuple[list[float], list[float]]:
    """用最後一個位置當 Query，去看目前所有位置。"""
    query = vectors[-1]
    scores = [4.0 * dot(query, vector) for vector in vectors]
    weights = softmax(scores)
    mixed = [0.0, 0.0, 0.0]
    for weight, vector in zip(weights, vectors):
        mixed = add(mixed, [weight * value for value in vector])
    return weights, mixed


def next_token_probs(context_vector: list[float]) -> list[tuple[str, float]]:
    scores = [8.0 * dot(context_vector, EMBEDDINGS[token]) for token in VOCAB]
    probs = softmax(scores)
    ranked = sorted(zip(VOCAB, probs), key=lambda item: item[1], reverse=True)
    return ranked


def main() -> None:
    print("1. 輸入文字：今天天氣很")
    print(f"2. Token：{TOKENS}")
    print()

    vectors = with_position(TOKENS)
    print("3. Embedding 加上位置資訊：")
    for token, vector in zip(TOKENS, vectors):
        pretty = ", ".join(f"{value:.2f}" for value in vector)
        print(f"  {token} → [{pretty}]")
    print()

    weights, mixed = attend_last(vectors)
    print("4. 最後一個位置「很」的 attention 權重：")
    for token, weight in zip(TOKENS, weights):
        print(f"  {token}: {weight:.1%}")
    pretty_mixed = ", ".join(f"{value:.3f}" for value in mixed)
    print(f"  混合後向量：[{pretty_mixed}]")
    print()

    print("5. 下一個 token 的機率：")
    for token, prob in next_token_probs(mixed):
        print(f"  {token}: {prob:.1%}")
    print()
    print("真正的 LLM 也是走這條路，只是層數更多、向量更長、資料更大。")
    print("猜出一個 token 後，會把它接回句子，再重複一次。")


if __name__ == "__main__":
    main()
