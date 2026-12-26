"""第 09 課：對照含糊 prompt 和清楚 prompt。

這支程式不呼叫模型，只幫你看清楚：你到底有沒有把任務講完。
"""


EXAMPLES = [
    {
        "topic": "解釋 embedding",
        "vague": "講一下 embedding",
        "clear": (
            "用中文向完全初學者解釋什麼是 embedding。"
            "不要超過 120 字。"
            "最後舉一個「貓」和「狗」的例子。"
        ),
        "why": "清楚版指定了語言、對象、長度和例子，模型比較不用猜你要什麼。",
    },
    {
        "topic": "修改一句話",
        "vague": "這句不好，幫我改",
        "clear": (
            "把下面這句改成給國中生看的說明，保留原意，不要超過兩句：\n"
            "Attention 會依相關程度分配權重。"
        ),
        "why": "清楚版給了原文、讀者、長度和目標，比較不會被改成另一篇文章。",
    },
    {
        "topic": "請它檢查事實",
        "vague": "這樣對嗎",
        "clear": (
            "判斷下面這句對不對，並用一句話說明理由：\n"
            "LLM 一次就能直接輸出完整一段答案，不必逐個猜 token。"
        ),
        "why": "清楚版給了要判斷的原句，也要求說明理由，比較容易看出它有沒有講錯。",
    },
]


def main() -> None:
    print("使用 LLM 時，prompt 就是模型此刻看到的上下文。")
    print()
    for index, example in enumerate(EXAMPLES, start=1):
        print(f"{index}. {example['topic']}")
        print("  含糊：")
        print(f"    {example['vague']}")
        print("  清楚：")
        for line in example["clear"].splitlines():
            print(f"    {line}")
        print(f"  差別：{example['why']}")
        print()
    print("你可以挑一組，到聊天視窗各問一次，比較回答差在哪。")


if __name__ == "__main__":
    main()
