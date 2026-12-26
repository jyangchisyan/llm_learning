"""對照 attention 和前饋網路：一個看別人，一個只整理自己。"""


def mix(vectors: list[list[float]], weights: list[float]) -> list[float]:
    size = len(vectors[0])
    mixed = [0.0] * size
    for vector, weight in zip(vectors, weights):
        for i in range(size):
            mixed[i] += weight * vector[i]
    return mixed


def feed_forward(vector: list[float]) -> list[float]:
    """一個故意寫死的小前饋網路：只看輸入的這一個向量。"""
    hidden = [
        max(0.0, 0.8 * vector[0] + 0.2 * vector[1]),
        max(0.0, -0.1 * vector[0] + 0.9 * vector[1]),
        max(0.0, 0.4 * vector[0] + 0.4 * vector[1]),
    ]
    return [
        0.7 * hidden[0] + 0.1 * hidden[1] + 0.2 * hidden[2],
        0.2 * hidden[0] + 0.6 * hidden[1] + 0.2 * hidden[2],
    ]


def show(title: str, vector: list[float]) -> None:
    pretty = ", ".join(f"{value:.3f}" for value in vector)
    print(f"  {title}: [{pretty}]")


def main() -> None:
    positions = {
        "今天": [0.80, 0.20],
        "天氣": [0.70, 0.40],
        "很": [0.30, 0.80],
    }
    print("三個位置目前的向量：")
    for name, vector in positions.items():
        show(name, vector)
    print()

    print("1. Attention：最後一個位置「很」去混合其他位置")
    weights = [0.20, 0.50, 0.30]
    mixed = mix(list(positions.values()), weights)
    print("  權重：今天 20%，天氣 50%，很 30%")
    show("混合後", mixed)
    print("  這一步有看其他位置。")
    print()

    print("2. 前饋網路：只整理「很」手上這份混合後的向量")
    digested = feed_forward(mixed)
    show("整理後", digested)
    print("  這一步沒有再去看「今天」或「天氣」。")
    print()

    print("3. 如果只改「今天」的向量，再重做一次")
    changed = {
        "今天": [0.10, 0.90],
        "天氣": [0.70, 0.40],
        "很": [0.30, 0.80],
    }
    mixed_again = mix(list(changed.values()), weights)
    digested_from_old_mixed = feed_forward(mixed)
    digested_from_new_mixed = feed_forward(mixed_again)
    show("新的 attention 混合", mixed_again)
    show("用舊混合結果做前饋", digested_from_old_mixed)
    show("用新混合結果做前饋", digested_from_new_mixed)
    print()
    print("Attention 會因為別的位置改變而改變。")
    print("前饋網路只看它拿到的那一個向量；向量變了，結果才變。")


if __name__ == "__main__":
    main()
