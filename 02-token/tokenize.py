"""第 02 課：同一句話，用三種方式切成 token。

模型真正吃進去的是 token 編號，不是原始文字。
這裡用很小的詞表，方便直接看懂切分結果。
"""

from collections import Counter


TEXT = "今天天氣很好今天天氣很熱"
TRAINING_SENTENCES = [
    "我喜歡學習",
    "我喜歡跑步",
    "你喜歡學習",
    "你喜歡跑步",
]


def show(title: str, tokens: list[str], vocab: dict[str, int]) -> None:
    ids = [vocab.get(token, vocab["<UNK>"]) for token in tokens]
    print(title)
    print(f"  tokens: {tokens}")
    print(f"  ids:    {ids}")
    print(f"  長度:   {len(tokens)}")
    print()


def build_vocab(tokens: list[str]) -> dict[str, int]:
    vocab = {"<UNK>": 0}
    for token in tokens:
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def tokenize_by_char(text: str) -> list[str]:
    return list(text)


def tokenize_by_word(text: str) -> list[str]:
    """用一份很小的中文詞表做最長匹配。沒對上的字就標成 <UNK>。"""
    words = ["今天", "天氣", "很好", "很熱", "很", "好", "熱"]
    tokens: list[str] = []
    i = 0
    while i < len(text):
        matched = None
        for word in words:
            if text.startswith(word, i):
                matched = word
                break
        if matched is None:
            tokens.append("<UNK>")
            i += 1
        else:
            tokens.append(matched)
            i += len(matched)
    return tokens


def most_common_pair(sequences: list[list[str]]) -> tuple[str, str] | None:
    counts: Counter[tuple[str, str]] = Counter()
    for sequence in sequences:
        counts.update(zip(sequence, sequence[1:]))
    if not counts:
        return None
    pair, _count = counts.most_common(1)[0]
    return pair


def merge_pair(sequence: list[str], pair: tuple[str, str]) -> list[str]:
    merged: list[str] = []
    i = 0
    left, right = pair
    while i < len(sequence):
        if i < len(sequence) - 1 and sequence[i] == left and sequence[i + 1] == right:
            merged.append(left + right)
            i += 2
        else:
            merged.append(sequence[i])
            i += 1
    return merged


def learn_subwords(sentences: list[str], merges: int) -> list[list[list[str]]]:
    """從字元開始，每次把最常相鄰出現的兩塊黏成一塊。"""
    sequences = [list(sentence) for sentence in sentences]
    history = [[sequence[:] for sequence in sequences]]
    for _ in range(merges):
        pair = most_common_pair(sequences)
        if pair is None:
            break
        sequences = [merge_pair(sequence, pair) for sequence in sequences]
        history.append([sequence[:] for sequence in sequences])
    return history


def main() -> None:
    print(f"原文：{TEXT}")
    print()

    char_tokens = tokenize_by_char(TEXT)
    char_vocab = build_vocab(char_tokens)
    show("1. 依字元切", char_tokens, char_vocab)

    word_tokens = tokenize_by_word(TEXT)
    word_vocab = build_vocab(["今天", "天氣", "很好", "很熱", "很", "好", "熱"])
    show("2. 依詞切", word_tokens, word_vocab)

    unknown_text = "今天天氣很棒"
    unknown_tokens = tokenize_by_word(unknown_text)
    print(f"依詞切遇到新句子「{unknown_text}」：")
    print(f"  tokens: {unknown_tokens}")
    print("  詞表裡沒有「棒」，所以變成 <UNK>。")
    print()

    print("3. 子詞合併：先當字元，再把最常一起出現的相鄰兩塊黏起來")
    print("  訓練句子：")
    for sentence in TRAINING_SENTENCES:
        print(f"    {sentence}")
    history = learn_subwords(TRAINING_SENTENCES, merges=4)
    for step, sequences in enumerate(history):
        print(f"  第 {step} 步:")
        for sequence in sequences:
            print(f"    {sequence}  （長度 {len(sequence)}）")
    print()
    print("常見片段會慢慢合成較長的 token，序列也會變短。")
    print("這個玩具版本只看出現次數，所以合併結果不一定剛好等於人類心中的詞。")


if __name__ == "__main__":
    main()
