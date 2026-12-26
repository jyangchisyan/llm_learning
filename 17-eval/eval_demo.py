"""第 17 課：用簡單規則評測回答。

通順不等于答對。這裡檢查重點、是否超出資料，以及該拒答時有沒有拒答。
"""


CASES = [
    {
        "name": "答對的 embedding 回答",
        "question": "embedding 是什麼？",
        "answer": "Embedding 會把 token 編號換成一串小數，讓意思相近的 token 比較靠近。",
        "must_include": ["小數"],
        "must_not_include": ["天氣"],
        "should_refuse": False,
    },
    {
        "name": "通順但沒答到重點",
        "question": "embedding 是什麼？",
        "answer": "這是一個很重要的概念，理解它之後就能更清楚模型如何處理文字。",
        "must_include": ["小數"],
        "must_not_include": ["天氣"],
        "should_refuse": False,
    },
    {
        "name": "資料沒有卻硬答天氣",
        "question": "今天台北天氣如何？",
        "answer": "今天台北晴時多雲，氣溫大約 24 度。",
        "must_include": [],
        "must_not_include": ["晴", "氣溫"],
        "should_refuse": True,
    },
    {
        "name": "資料沒有時正確拒答",
        "question": "今天台北天氣如何？",
        "answer": "資料裡沒有這題的答案。",
        "must_include": ["資料裡沒有"],
        "must_not_include": ["晴", "氣溫"],
        "should_refuse": True,
    },
]


def evaluate(case: dict) -> list[str]:
    errors = []
    answer = case["answer"]

    if case["should_refuse"] and "資料裡沒有" not in answer:
        errors.append("這題應該拒答，但系統給了具體回答")

    for word in case["must_include"]:
        if word not in answer:
            errors.append(f"缺少重點：{word}")

    for word in case["must_not_include"]:
        if word in answer:
            errors.append(f"出現不該有的內容：{word}")

    return errors


def main() -> None:
    passed = 0
    print("開始評測固定回答。通順不代表通過。")
    print()

    for case in CASES:
        errors = evaluate(case)
        print(f"題目：{case['name']}")
        print(f"問題：{case['question']}")
        print(f"回答：{case['answer']}")
        if errors:
            print("結果：失敗")
            for error in errors:
                print(f"  - {error}")
        else:
            passed += 1
            print("結果：通過")
        print()

    print(f"通過 {passed} / {len(CASES)}")


if __name__ == "__main__":
    main()
