"""五課總整理：用同一句話，把整條流程用白話印出來。"""


def main() -> None:
    print("目標：看到「今天天氣很」，猜下一個 token。")
    print()
    print("第 02 課  先切成 token")
    print("  今天天氣很 → [今天, 天氣, 很]")
    print("  再把每個 token 換成編號。模型計算的是編號，不是原文。")
    print()
    print("第 03 課  編號換成 embedding")
    print("  每個 token 變成一串小數。意思相近的 token，數字也比較靠近。")
    print()
    print("第 05 課  加上位置")
    print("  讓模型知道「今天」在前、「很」在後。順序不同，意思可能不同。")
    print()
    print("第 04 課  attention 看上下文")
    print("  最後一個位置「很」會決定要多看「今天」「天氣」還是自己。")
    print("  權重加總為 1，再依權重把資訊混合起來。")
    print()
    print("第 01 課  輸出下一個 token 的機率")
    print("  例如：好 比較高，熱 次之，冷 和 棒 較低。")
    print("  選一個接上去，得到「今天天氣很好」。")
    print()
    print("若要繼續寫下去，就把新句子再走同一條路，猜下一個 token。")
    print("Transformer 就是把這些步驟組成模型，並重複疊很多層。")


if __name__ == "__main__":
    main()
