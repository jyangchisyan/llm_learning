"""第 06 課：用純 Python 訓練一個很小的下一個字模型。

任務和第 01 課相同：看上下文，猜下一個字。
差別是這裡會自己調整 embedding 和內部權重，而不是數次數。
"""

import math
import random


TRAINING_TEXT = (
    "今天天氣很好。"
    "今天天氣很熱。"
    "今天天氣很冷。"
    "明天天氣很好。"
    "明天天氣很熱。"
    "今天天氣很好出門走走。"
    "明天天氣很冷待在家裡。"
) * 8

BLOCK_SIZE = 3
EMBED_SIZE = 6
HIDDEN_SIZE = 16
LEARNING_RATE = 0.08
STEPS = 2500
SEED = 0


def build_vocab(text: str) -> tuple[list[str], dict[str, int]]:
    chars = sorted(set(text))
    stoi = {char: index for index, char in enumerate(chars)}
    return chars, stoi


def make_examples(text: str, stoi: dict[str, int]) -> list[tuple[list[int], int]]:
    ids = [stoi[char] for char in text]
    examples = []
    for i in range(len(ids) - BLOCK_SIZE):
        context = ids[i : i + BLOCK_SIZE]
        target = ids[i + BLOCK_SIZE]
        examples.append((context, target))
    return examples


def rand_matrix(rows: int, cols: int, scale: float) -> list[list[float]]:
    return [[random.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]


def zeros(size: int) -> list[float]:
    return [0.0] * size


def softmax(logits: list[float]) -> list[float]:
    peak = max(logits)
    exps = [math.exp(logit - peak) for logit in logits]
    total = sum(exps)
    return [value / total for value in exps]


class TinyModel:
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        scale = 0.2
        self.embed = rand_matrix(vocab_size, EMBED_SIZE, scale)
        self.w1 = rand_matrix(BLOCK_SIZE * EMBED_SIZE, HIDDEN_SIZE, scale)
        self.b1 = zeros(HIDDEN_SIZE)
        self.w2 = rand_matrix(HIDDEN_SIZE, vocab_size, scale)
        self.b2 = zeros(vocab_size)

    def forward(self, context: list[int]) -> tuple[list[float], dict[str, list]]:
        pieces = [self.embed[index][:] for index in context]
        joined = [value for piece in pieces for value in piece]

        hidden_raw = self.b1[:]
        for i, value in enumerate(joined):
            for j in range(HIDDEN_SIZE):
                hidden_raw[j] += value * self.w1[i][j]
        hidden = [math.tanh(value) for value in hidden_raw]

        logits = self.b2[:]
        for i, value in enumerate(hidden):
            for j in range(self.vocab_size):
                logits[j] += value * self.w2[i][j]

        cache = {"context": context, "joined": joined, "hidden": hidden}
        return logits, cache

    def loss_and_backward(self, context: list[int], target: int) -> float:
        logits, cache = self.forward(context)
        probs = softmax(logits)
        loss = -math.log(max(probs[target], 1e-12))

        dlogits = probs[:]
        dlogits[target] -= 1.0

        hidden = cache["hidden"]
        joined = cache["joined"]
        dhidden = zeros(HIDDEN_SIZE)
        for i in range(HIDDEN_SIZE):
            for j in range(self.vocab_size):
                dhidden[i] += self.w2[i][j] * dlogits[j]
                self.w2[i][j] -= LEARNING_RATE * hidden[i] * dlogits[j]
        for j in range(self.vocab_size):
            self.b2[j] -= LEARNING_RATE * dlogits[j]

        dhidden_raw = [
            dhidden[i] * (1.0 - hidden[i] * hidden[i]) for i in range(HIDDEN_SIZE)
        ]
        djoined = zeros(BLOCK_SIZE * EMBED_SIZE)
        for i, value in enumerate(joined):
            for j in range(HIDDEN_SIZE):
                djoined[i] += self.w1[i][j] * dhidden_raw[j]
                self.w1[i][j] -= LEARNING_RATE * value * dhidden_raw[j]
        for j in range(HIDDEN_SIZE):
            self.b1[j] -= LEARNING_RATE * dhidden_raw[j]

        for pos, token_id in enumerate(cache["context"]):
            start = pos * EMBED_SIZE
            for k in range(EMBED_SIZE):
                self.embed[token_id][k] -= LEARNING_RATE * djoined[start + k]
        return loss

    def predict(self, context: list[int]) -> list[float]:
        logits, _cache = self.forward(context)
        return softmax(logits)


def context_ids(text: str, stoi: dict[str, int]) -> list[int]:
    padded = ("." * BLOCK_SIZE + text)[-BLOCK_SIZE:]
    return [stoi[char] for char in padded]


def show_next_probs(
    model: TinyModel, chars: list[str], stoi: dict[str, int], prompt: str
) -> None:
    probs = model.predict(context_ids(prompt, stoi))
    ranked = sorted(enumerate(probs), key=lambda item: item[1], reverse=True)[:5]
    print(f"看到「{prompt}」時，下一個字的前幾名：")
    for index, prob in ranked:
        print(f"  {chars[index]}  {prob:.1%}")


def average_loss(model: TinyModel, examples: list[tuple[list[int], int]]) -> float:
    total = 0.0
    for context, target in examples:
        probs = model.predict(context)
        total += -math.log(max(probs[target], 1e-12))
    return total / len(examples)


def generate(
    model: TinyModel, chars: list[str], stoi: dict[str, int], prompt: str, steps: int
) -> str:
    text = prompt
    for _ in range(steps):
        probs = model.predict(context_ids(text, stoi))
        next_id = max(range(len(probs)), key=lambda index: probs[index])
        text += chars[next_id]
        if chars[next_id] == "。":
            break
    return text


def main() -> None:
    random.seed(SEED)
    chars, stoi = build_vocab(TRAINING_TEXT)
    examples = make_examples(TRAINING_TEXT, stoi)
    model = TinyModel(len(chars))

    print(f"訓練文字長度：{len(TRAINING_TEXT)} 個字")
    print(f"詞表大小：{len(chars)}")
    print(f"每次看前面 {BLOCK_SIZE} 個字，猜下一個字")
    print()
    print("訓練前：")
    show_next_probs(model, chars, stoi, "今天天氣很")
    print("  生成：", generate(model, chars, stoi, "今天天氣很", 12))
    print()

    print("開始訓練...")
    print(f"  step {0:4d}  平均 loss {average_loss(model, examples):.3f}")
    for step in range(1, STEPS + 1):
        context, target = random.choice(examples)
        model.loss_and_backward(context, target)
        if step % 500 == 0:
            print(f"  step {step:4d}  平均 loss {average_loss(model, examples):.3f}")
    print()

    print("訓練後：")
    show_next_probs(model, chars, stoi, "今天天氣很")
    print("  生成：", generate(model, chars, stoi, "今天天氣很", 12))
    print()
    print("Loss 下降，代表正確下一個字的機率變高了。")
    print("它只學過這些短句子，所以比較會接這裡出現過的規律。")


if __name__ == "__main__":
    main()
