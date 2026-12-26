"""第 07 課：訓練一個帶單頭 attention 的下一個字模型。

最後一個位置會對上下文做 Query-Key 打分數，
再依權重混合 Value，然後猜下一個字。
所有數字都由訓練調整，不再手寫。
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

BLOCK_SIZE = 4
EMBED_SIZE = 8
LEARNING_RATE = 0.05
STEPS = 3000
SEED = 1


def build_vocab(text: str) -> tuple[list[str], dict[str, int]]:
    chars = sorted(set(text))
    return chars, {char: index for index, char in enumerate(chars)}


def make_examples(text: str, stoi: dict[str, int]) -> list[tuple[list[int], int]]:
    ids = [stoi[char] for char in text]
    examples = []
    for i in range(len(ids) - BLOCK_SIZE):
        examples.append((ids[i : i + BLOCK_SIZE], ids[i + BLOCK_SIZE]))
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


def matvec(vector: list[float], matrix: list[list[float]]) -> list[float]:
    out = zeros(len(matrix[0]))
    for i, value in enumerate(vector):
        for j in range(len(out)):
            out[j] += value * matrix[i][j]
    return out


def add_inplace(target: list[float], source: list[float], scale: float = 1.0) -> None:
    for i, value in enumerate(source):
        target[i] += scale * value


class TinyAttentionModel:
    def __init__(self, vocab_size: int) -> None:
        scale = 0.2
        self.vocab_size = vocab_size
        self.embed = rand_matrix(vocab_size, EMBED_SIZE, scale)
        self.pos = rand_matrix(BLOCK_SIZE, EMBED_SIZE, scale)
        self.wq = rand_matrix(EMBED_SIZE, EMBED_SIZE, scale)
        self.wk = rand_matrix(EMBED_SIZE, EMBED_SIZE, scale)
        self.wv = rand_matrix(EMBED_SIZE, EMBED_SIZE, scale)
        self.wout = rand_matrix(EMBED_SIZE, vocab_size, scale)
        self.bout = zeros(vocab_size)

    def token_vector(self, token_id: int, position: int) -> list[float]:
        return [
            self.embed[token_id][i] + self.pos[position][i] for i in range(EMBED_SIZE)
        ]

    def forward(self, context: list[int]) -> tuple[list[float], dict]:
        xs = [self.token_vector(token_id, pos) for pos, token_id in enumerate(context)]
        query = matvec(xs[-1], self.wq)
        keys = [matvec(x, self.wk) for x in xs]
        values = [matvec(x, self.wv) for x in xs]

        scale = 1.0 / math.sqrt(EMBED_SIZE)
        scores = [
            scale * sum(query[i] * key[i] for i in range(EMBED_SIZE)) for key in keys
        ]
        weights = softmax(scores)

        mixed = zeros(EMBED_SIZE)
        for weight, value in zip(weights, values):
            add_inplace(mixed, value, weight)

        logits = self.bout[:]
        add_inplace(logits, matvec(mixed, self.wout))
        cache = {
            "context": context,
            "xs": xs,
            "query": query,
            "keys": keys,
            "values": values,
            "weights": weights,
            "mixed": mixed,
            "scale": scale,
        }
        return logits, cache

    def predict(self, context: list[int]) -> tuple[list[float], list[float]]:
        logits, cache = self.forward(context)
        return softmax(logits), cache["weights"]

    def loss_and_backward(self, context: list[int], target: int) -> float:
        logits, cache = self.forward(context)
        probs = softmax(logits)
        loss = -math.log(max(probs[target], 1e-12))

        dlogits = probs[:]
        dlogits[target] -= 1.0

        mixed = cache["mixed"]
        dmixed = zeros(EMBED_SIZE)
        for i in range(EMBED_SIZE):
            for j in range(self.vocab_size):
                dmixed[i] += self.wout[i][j] * dlogits[j]
                self.wout[i][j] -= LEARNING_RATE * mixed[i] * dlogits[j]
        for j in range(self.vocab_size):
            self.bout[j] -= LEARNING_RATE * dlogits[j]

        weights = cache["weights"]
        values = cache["values"]
        dweights = zeros(BLOCK_SIZE)
        dvalues = [zeros(EMBED_SIZE) for _ in range(BLOCK_SIZE)]
        for t in range(BLOCK_SIZE):
            for i in range(EMBED_SIZE):
                dweights[t] += dmixed[i] * values[t][i]
                dvalues[t][i] += weights[t] * dmixed[i]

        dscores = zeros(BLOCK_SIZE)
        for t in range(BLOCK_SIZE):
            dscores[t] = weights[t] * (
                dweights[t] - sum(weights[k] * dweights[k] for k in range(BLOCK_SIZE))
            )

        query = cache["query"]
        keys = cache["keys"]
        scale = cache["scale"]
        dquery = zeros(EMBED_SIZE)
        dkeys = [zeros(EMBED_SIZE) for _ in range(BLOCK_SIZE)]
        for t in range(BLOCK_SIZE):
            for i in range(EMBED_SIZE):
                dquery[i] += scale * dscores[t] * keys[t][i]
                dkeys[t][i] += scale * dscores[t] * query[i]

        xs = cache["xs"]
        dxs = [zeros(EMBED_SIZE) for _ in range(BLOCK_SIZE)]

        # Query comes from the last position only.
        for i in range(EMBED_SIZE):
            for j in range(EMBED_SIZE):
                dxs[-1][i] += self.wq[i][j] * dquery[j]
                self.wq[i][j] -= LEARNING_RATE * xs[-1][i] * dquery[j]

        for t in range(BLOCK_SIZE):
            for i in range(EMBED_SIZE):
                for j in range(EMBED_SIZE):
                    dxs[t][i] += self.wk[i][j] * dkeys[t][j]
                    dxs[t][i] += self.wv[i][j] * dvalues[t][j]
                    self.wk[i][j] -= LEARNING_RATE * xs[t][i] * dkeys[t][j]
                    self.wv[i][j] -= LEARNING_RATE * xs[t][i] * dvalues[t][j]

        for t, token_id in enumerate(context):
            for i in range(EMBED_SIZE):
                self.embed[token_id][i] -= LEARNING_RATE * dxs[t][i]
                self.pos[t][i] -= LEARNING_RATE * dxs[t][i]
        return loss


def context_ids(text: str, stoi: dict[str, int]) -> list[int]:
    padded = ("." * BLOCK_SIZE + text)[-BLOCK_SIZE:]
    return [stoi[char] for char in padded]


def average_loss(model: TinyAttentionModel, examples: list[tuple[list[int], int]]) -> float:
    total = 0.0
    for context, target in examples:
        probs, _weights = model.predict(context)
        total += -math.log(max(probs[target], 1e-12))
    return total / len(examples)


def show_next_probs(
    model: TinyAttentionModel, chars: list[str], stoi: dict[str, int], prompt: str
) -> None:
    ids = context_ids(prompt, stoi)
    probs, weights = model.predict(ids)
    ranked = sorted(enumerate(probs), key=lambda item: item[1], reverse=True)[:5]
    print(f"看到「{prompt}」時，模型實際看的最後 {BLOCK_SIZE} 個字：")
    for char, weight in zip(("." * BLOCK_SIZE + prompt)[-BLOCK_SIZE:], weights):
        print(f"  {char}  attention {weight:.1%}")
    print("下一個字的前幾名：")
    for index, prob in ranked:
        print(f"  {chars[index]}  {prob:.1%}")


def generate(
    model: TinyAttentionModel,
    chars: list[str],
    stoi: dict[str, int],
    prompt: str,
    steps: int,
) -> str:
    text = prompt
    for _ in range(steps):
        probs, _weights = model.predict(context_ids(text, stoi))
        next_id = max(range(len(probs)), key=lambda index: probs[index])
        text += chars[next_id]
        if chars[next_id] == "。":
            break
    return text


def main() -> None:
    random.seed(SEED)
    chars, stoi = build_vocab(TRAINING_TEXT)
    examples = make_examples(TRAINING_TEXT, stoi)
    model = TinyAttentionModel(len(chars))

    print(f"每次看前面 {BLOCK_SIZE} 個字，用 attention 決定看哪裡，再猜下一個字")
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
    print("注意力權重是訓練出來的。高低不同，代表模型決定多看或少看某些字。")


if __name__ == "__main__":
    main()
