"""第 03 課：token 編號、one-hot、embedding 的差別。

編號只是名字。Embedding 才把「意思上的遠近」放進數字裡。
這裡的向量是為了上課手寫的，真正模型裡的 embedding 是訓練出來的。
"""

import math


VOCAB = {
    "貓": 0,
    "狗": 1,
    "汽車": 2,
    "卡車": 3,
}

# 故意寫成 2 維，方便直接看數字。
# 前兩個比較像動物，後兩個比較像車子。
EMBEDDINGS = {
    "貓": [0.90, 0.10],
    "狗": [0.80, 0.20],
    "汽車": [0.10, 0.90],
    "卡車": [0.20, 0.80],
}


def one_hot(token: str) -> list[int]:
    vector = [0] * len(VOCAB)
    vector[VOCAB[token]] = 1
    return vector


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b)


def show_ids() -> None:
    print("1. Token 編號只是座位號碼")
    for token, index in VOCAB.items():
        print(f"  {token} → {index}")
    print("  不能因為 狗 的編號是 1、貓 是 0，就說狗比貓大。")
    print()


def show_one_hot() -> None:
    print("2. One-hot：每個 token 只有自己的位置是 1")
    for token in VOCAB:
        print(f"  {token} → {one_hot(token)}")
    cat_dog = cosine_similarity(one_hot("貓"), one_hot("狗"))
    cat_car = cosine_similarity(one_hot("貓"), one_hot("汽車"))
    print(f"  貓 和 狗 的相似度: {cat_dog:.2f}")
    print(f"  貓 和 汽車 的相似度: {cat_car:.2f}")
    print("  兩個分數一樣，代表 one-hot 分不出誰比較像。")
    print()


def show_embeddings() -> None:
    print("3. Embedding：每個 token 換成一串比較短的小數")
    for token, vector in EMBEDDINGS.items():
        print(f"  {token} → {vector}")
    print()

    pairs = [("貓", "狗"), ("汽車", "卡車"), ("貓", "汽車"), ("狗", "卡車")]
    print("  用餘弦相似度看誰比較靠近：")
    for left, right in pairs:
        score = cosine_similarity(EMBEDDINGS[left], EMBEDDINGS[right])
        print(f"    {left} 和 {right}: {score:.3f}")
    print()
    print("  動物跟動物比較近，車子跟車子比較近，動物跟車子比較遠。")


def main() -> None:
    show_ids()
    show_one_hot()
    show_embeddings()


if __name__ == "__main__":
    main()
