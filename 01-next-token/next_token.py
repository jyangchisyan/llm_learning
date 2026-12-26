"""第 01 課：用「數次數」做一個最小的下一個字預測器。

這不是真正的 LLM。它只示範同一件事：
看到前面的字，估計下一個字，接上去，再繼續猜。
"""

from collections import Counter, defaultdict


# 訓練資料：模型只能從這些句子裡學規律。
TRAINING_SENTENCES = [
    "今天天氣很好",
    "今天天氣很熱",
    "今天天氣很冷",
    "今天天氣很好出門走走",
    "明天天氣很好",
    "明天天氣很熱",
]


def train(sentences: list[str]) -> dict[str, Counter]:
    """統計：看到某個字之後，下一個字各出現幾次。"""
    next_counts: dict[str, Counter] = defaultdict(Counter)
    for sentence in sentences:
        for current_char, next_char in zip(sentence, sentence[1:]):
            next_counts[current_char][next_char] += 1
    return next_counts


def show_probabilities(model: dict[str, Counter], context: str) -> None:
    """印出：根據最後一個字，下一個字的次數與比例。"""
    last_char = context[-1]
    counts = model.get(last_char)
    print(f"上下文：{context}")
    print(f"模型實際只看最後一個字：{last_char}")

    if not counts:
        print("訓練資料裡沒看過這個字後面還能接什麼。")
        return

    total = sum(counts.values())
    print("下一個字的可能：")
    for char, count in counts.most_common():
        probability = count / total
        print(f"  {char}  出現 {count} 次  約 {probability:.0%}")


def generate(model: dict[str, Counter], context: str, steps: int) -> str:
    """每次都選目前最常出現的下一個字，連續猜 steps 次。"""
    text = context
    for _ in range(steps):
        counts = model.get(text[-1])
        if not counts:
            break
        next_char, _count = counts.most_common(1)[0]
        text += next_char
    return text


def main() -> None:
    model = train(TRAINING_SENTENCES)

    print("訓練句子：")
    for sentence in TRAINING_SENTENCES:
        print(f"  {sentence}")
    print()

    prompt = "今天天氣很"
    show_probabilities(model, prompt)
    print()

    generated = generate(model, prompt, steps=4)
    print(f"從「{prompt}」連續猜 4 個字：{generated}")
    print()
    print("注意：這個小模型只看最後一個字。")
    print("真正的 LLM 會看更長的上下文，所以比較不容易亂接。")


if __name__ == "__main__":
    main()
