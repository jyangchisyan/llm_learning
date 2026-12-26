"""第 12 課：長文件先切塊，檢索分數太低就拒答。

這裡仍用簡化的字面重疊來檢索，方便看見切塊和找錯時的差別。
"""


LONG_NOTE = """
第 01 課：LLM 最核心的工作是根據上下文猜下一個 token。一整段回答是把這個步驟重複很多次。

第 03 課：Token 編號只是名字。Embedding 會把每個編號換成一串小數，讓意思相近的 token 比較靠近。

第 04 課：Attention 會替目前這個位置算出該把多少注意力分給上下文裡的其他 token，再依權重混合資訊。

第 08 課：前饋網路不看其他位置。它把 attention 混合後的向量再計算一次，整理成更適合猜下一個字的新向量。
""".strip()

MIN_SCORE = 4


def chunk_by_paragraph(text: str) -> list[str]:
    return [part.strip() for part in text.split("\n\n") if part.strip()]


def chunk_by_size(text: str, size: int, overlap: int) -> list[str]:
    compact = text.replace("\n", "")
    chunks = []
    start = 0
    while start < len(compact):
        end = min(start + size, len(compact))
        chunks.append(compact[start:end])
        if end == len(compact):
            break
        start += size - overlap
    return chunks


def score(question: str, chunk: str) -> int:
    return sum(1 for char in set(question) if char.strip() and char in chunk)


def retrieve(question: str, chunks: list[str], top_k: int = 2) -> list[tuple[int, str]]:
    ranked = sorted(
        ((score(question, chunk), chunk) for chunk in chunks),
        key=lambda item: item[0],
        reverse=True,
    )
    return ranked[:top_k]


def show_chunks(title: str, chunks: list[str]) -> None:
    print(title)
    for index, chunk in enumerate(chunks, start=1):
        preview = chunk if len(chunk) <= 42 else chunk[:42] + "..."
        print(f"  塊 {index}: {preview}")
    print()


def answer_with_guard(question: str, chunks: list[str]) -> None:
    hits = retrieve(question, chunks)
    print(f"問題：{question}")
    print("找回的塊：")
    for hit_score, chunk in hits:
        preview = chunk if len(chunk) <= 42 else chunk[:42] + "..."
        print(f"  [{hit_score}] {preview}")

    best_score = hits[0][0]
    if best_score < MIN_SCORE:
        print("最高分太低，判定資料裡沒有可靠答案。")
        print("系統回覆：資料裡沒有這題的答案。")
    else:
        print("分數夠高，可以把這些塊放進 prompt，再交給模型生成。")
    print()


def main() -> None:
    paragraph_chunks = chunk_by_paragraph(LONG_NOTE)
    size_chunks = chunk_by_size(LONG_NOTE, size=36, overlap=8)

    print("原始筆記是一份長文件，先切塊再檢索。")
    print()
    show_chunks("1. 依段落切：", paragraph_chunks)
    show_chunks("2. 依固定長度切，塊長 36、重疊 8：", size_chunks)

    print("3. 用段落塊做檢索，並在分數太低時拒答")
    print()
    answer_with_guard("embedding 是什麼？", paragraph_chunks)
    answer_with_guard("今天台北天氣如何？", paragraph_chunks)


if __name__ == "__main__":
    main()
