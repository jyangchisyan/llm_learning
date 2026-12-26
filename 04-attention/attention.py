"""第 04 課：用相似度做一個最小的 attention。

目前 token 會和上下文裡每個 token 打分數，
再把分數轉成加總為 1 的權重，最後做加權混合。
這裡直接用 embedding 相似度當分數，方便先看懂注意力分配。
"""

import math


TOKENS = ["貓", "坐在", "墊子", "上", "因為", "它", "很累"]

# 手寫的 2 維向量：動物方向 vs 物品/狀態方向。
# 真正模型裡的向量是訓練出來的。
EMBEDDINGS = {
    "貓": [0.95, 0.10],
    "坐在": [0.40, 0.40],
    "墊子": [0.15, 0.90],
    "上": [0.35, 0.45],
    "因為": [0.30, 0.30],
    "它": [0.90, 0.15],
    "很累": [0.70, 0.35],
}


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def softmax(scores: list[float]) -> list[float]:
    """把任意分數轉成加總為 1 的權重。"""
    peak = max(scores)
    exps = [math.exp(score - peak) for score in scores]
    total = sum(exps)
    return [value / total for value in exps]


def attend(query_token: str) -> tuple[list[float], list[float]]:
    query = EMBEDDINGS[query_token]
    # 把分數放大，權重差異會比較明顯，方便上課觀察。
    scores = [8.0 * dot(query, EMBEDDINGS[token]) for token in TOKENS]
    weights = softmax(scores)
    mixed = [0.0, 0.0]
    for weight, token in zip(weights, TOKENS):
        vector = EMBEDDINGS[token]
        mixed[0] += weight * vector[0]
        mixed[1] += weight * vector[1]
    return weights, mixed


def main() -> None:
    query_token = "它"
    weights, mixed = attend(query_token)

    print("句子：", " ".join(TOKENS))
    print(f"目前正在讀的 token：{query_token}")
    print()
    print("它分給每個 token 的注意力：")
    for token, weight in zip(TOKENS, weights):
        bar = "█" * round(weight * 40)
        print(f"  {token: <4} {weight:6.1%}  {bar}")
    print()
    print(f"權重加總：{sum(weights):.3f}")
    print(f"加權混合後的向量：[{mixed[0]:.3f}, {mixed[1]:.3f}]")
    print()
    print("權重高，代表現在比較該看這個 token。")
    print("最後得到的是依注意力混合後的新表示，不是只留下單一一個詞。")


if __name__ == "__main__":
    main()
