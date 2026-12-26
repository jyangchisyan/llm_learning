"""第 20 課：筆記問答回答後，附上這次真正用到的來源。

沿用第 19 課的檢索。分數太低就拒答，不附來源。
分數夠高才請模型回答，並由程式列出交給模型的筆記來源。
"""

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MIN_SCORE = 5
SYNONYMS = {
    "詞向量": "embedding",
    "提示詞": "prompt",
    "提示": "prompt",
    "智能體": "agent",
    "代理": "agent",
}


def load_local_env() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ[key.strip()] = value.strip().strip('"').strip("'")


def heading_of(text: str) -> str:
    first = text.splitlines()[0].strip()
    return first.lstrip("#").strip() or "開頭"


def load_chunks() -> list[dict[str, str]]:
    chunks = []
    for path in sorted(ROOT.glob("*/notes.md")):
        if path.parent.name in {"19-notes-rag", "20-cite-sources"}:
            continue
        text = path.read_text()
        parts = re.split(r"\n(?=## )", text)
        for part in parts:
            cleaned = part.strip()
            if len(cleaned) < 20:
                continue
            chunks.append(
                {
                    "source": str(path.relative_to(ROOT)),
                    "heading": heading_of(cleaned),
                    "text": cleaned,
                }
            )
    return chunks


def tokens(text: str) -> set[str]:
    lowered = text.lower()
    english = set(re.findall(r"[a-z0-9_]+", lowered))
    chinese = {char for char in text if "\u4e00" <= char <= "\u9fff"}
    for source, target in SYNONYMS.items():
        if source in text or target in lowered:
            english.add(target)
    stop = set("的是什麼怎麼為什麼一個這個我們你我他她它在有和與或就都也要會把被讓今天如何")
    return (english | chinese) - stop


def score(question: str, chunk: str) -> int:
    question_tokens = tokens(question)
    chunk_tokens = tokens(chunk)
    overlap = question_tokens & chunk_tokens
    english_hits = {token for token in overlap if re.fullmatch(r"[a-z0-9_]+", token)}
    chinese_hits = overlap - english_hits
    return len(chinese_hits) + 3 * len(english_hits)


def retrieve(question: str, chunks: list[dict[str, str]], top_k: int = 4) -> list[tuple[int, dict[str, str]]]:
    usable = [
        chunk
        for chunk in chunks
        if not chunk["text"].startswith("## 跑完之後，試著回答")
    ]
    ranked = sorted(
        ((score(question, chunk["text"]), chunk) for chunk in usable),
        key=lambda item: item[0],
        reverse=True,
    )
    return ranked[:top_k]


def source_label(chunk: dict[str, str]) -> str:
    return f"{chunk['source']} · {chunk['heading']}"


def build_prompt(question: str, hits: list[tuple[int, dict[str, str]]]) -> str:
    materials = []
    for _score, chunk in hits:
        materials.append(f"來源：{source_label(chunk)}\n{chunk['text']}")
    joined = "\n\n".join(materials)
    return (
        "只根據下面筆記回答。"
        "如果問題和筆記用詞不同，但講的是同一個概念，請依筆記回答。"
        "筆記沒寫的就說不知道。回答請用中文，不要超過 120 字。"
        "回答最後另起一行，寫出你主要根據的來源，格式必須是：來源：檔名 · 小標。"
        "只能寫下面筆記裡出現過的來源，不要編造。\n\n"
        f"筆記：\n{joined}\n\n"
        f"問題：{question}"
    )


def call_api(api_key: str, prompt: str) -> str:
    payload = {"model": "grok-4.7", "input": prompt}
    request = urllib.request.Request(
        "https://api.grok.com/v1/responses",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.loads(response.read().decode("utf-8"))
    if isinstance(data.get("output_text"), str) and data["output_text"]:
        return data["output_text"]
    parts: list[str] = []
    for item in data.get("output", []):
        for content in item.get("content", []):
            text = content.get("text")
            if text:
                parts.append(text)
    return "\n".join(parts)


def cited_sources(answer: str) -> list[str]:
    found = []
    for line in answer.splitlines():
        stripped = line.strip()
        if stripped.startswith("來源："):
            found.append(stripped.removeprefix("來源：").strip())
    return found


def check_model_sources(answer: str, allowed: set[str]) -> None:
    cited = cited_sources(answer)
    if not cited:
        print("模型沒有寫來源。請以程式附上的來源為準。")
        return
    unknown = [item for item in cited if item not in allowed]
    if unknown:
        print("模型寫的來源不可信，因為這次沒有把這些筆記交給它：")
        for item in unknown:
            print(f"  - {item}")
        return
    print("模型寫的來源有出現在這次交出的筆記裡。仍以程式附上的來源為準。")


def answer(question: str, chunks: list[dict[str, str]], api_key: str | None) -> None:
    hits = retrieve(question, chunks)
    print(f"問題：{question}")
    print("找回的筆記：")
    for hit_score, chunk in hits:
        print(f"  [{hit_score}] {source_label(chunk)}")

    if hits[0][0] < MIN_SCORE:
        print("回答：資料裡沒有這題的答案。")
        print("來源：沒有可引用的來源。")
        print()
        return

    if not api_key:
        print("沒有 XAI_API_KEY，只做到檢索。")
        print("程式可附上的來源：")
        for _hit_score, chunk in hits:
            print(f"  - {source_label(chunk)}")
        print()
        return

    try:
        result = call_api(api_key, build_prompt(question, hits))
    except urllib.error.HTTPError as error:
        print(f"呼叫失敗：HTTP {error.code}")
        print(error.read().decode("utf-8", errors="replace"))
        print()
        return
    except urllib.error.URLError as error:
        print(f"連線失敗：{error.reason}")
        print()
        return

    print("回答：")
    print(result)
    print("程式附上的來源：")
    allowed = set()
    for _hit_score, chunk in hits:
        label = source_label(chunk)
        allowed.add(label)
        print(f"  - {label}")
    check_model_sources(result, allowed)
    print()


def main() -> None:
    load_local_env()
    api_key = os.getenv("XAI_API_KEY")
    chunks = load_chunks()
    print(f"已讀入 {len(chunks)} 塊筆記")
    print()

    questions = sys.argv[1:] or [
        "RAG 的三步是什麼？",
        "今天晚餐吃什麼？",
    ]
    for question in questions:
        answer(question, chunks, api_key)


if __name__ == "__main__":
    main()
