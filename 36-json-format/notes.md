# 第 36 課：要模型用固定格式回答

## 一句話

人可以直接讀一段說明。程式比較需要固定欄位。**JSON** 把回答拆成有名字的欄位，程式才能取出 `term`、`meaning` 這些值。只在 prompt 裡請模型用 JSON，格式和欄位仍可能每次不同。API 的 **json_schema** 可以指定必須有哪些欄位。

## 為什麼需要固定格式

如果模型回：

```
Embedding 會把文字轉成一串數字，讓電腦比較意思是否接近。
```

人看得懂。但程式很難穩定取出「這個詞是什麼」和「意思是什麼」。

JSON 比較適合程式：

```json
{"term": "embedding", "meaning": "把文字轉成一串數字，方便比較意思是否接近。"}
```

程式可以讀出：

- `term`：embedding
- `meaning`：後面那句解釋

第 09 課說過，prompt 要把格式講清楚。第 17 課評測也看格式對不對。這一課把格式收成程式能讀的 JSON。

## 只靠 prompt，仍可能對不上

你可以在問題裡寫：`請用 JSON 回答。`

模型這次可能真的回 JSON。但欄位名稱不一定是你要的。它可能寫 `definition`，而不是 `meaning`；也可能多出 `examples`、`purpose`。程式如果寫死要讀 `meaning`，就會找不到。

所以：

- prompt 裡的格式要求，仍是請模型遵守的規則
- 就算這次剛好能被讀成 JSON，也不代表欄位一定符合程式需要

## json_schema 在指定什麼

這門課用的 Grok API，可以在請求裡加上：

```json
"text": {
  "format": {
    "type": "json_schema",
    "name": "term_meaning",
    "schema": {
      "type": "object",
      "properties": {
        "term": {"type": "string"},
        "meaning": {"type": "string"}
      },
      "required": ["term", "meaning"],
      "additionalProperties": false
    }
  }
}
```

這是在告訴 API：回答必須是物件，必須有 `term` 和 `meaning`，而且不要多出其他欄位。在支援的 schema 範圍內，回應會符合這個結構。

格式對了，不代表意思一定正確。`meaning` 仍可能講錯。程式讀出欄位之後，重要內容仍要核對。第 35 課也說過：如果 `status` 是 `incomplete`，回答可能被切斷，這時也不該當成完整 JSON。

## 這堂課的程式在示範什麼

`json_format.py` 會做三件事：

1. 先用兩筆寫好的文字，比較自由說明和 JSON 能不能被程式讀出欄位
2. 只在 prompt 裡寫「請用 JSON 回答」，看這次實際欄位是什麼
3. 再用 `json_schema` 要求必須有 `term` 和 `meaning`

你要看的是：程式能不能讀到指定欄位。就算這次只靠 prompt 剛好也有 `term` 和 `meaning`，也不代表每次都會用這兩個名字。

## 跑完之後，試著回答

1. 為什麼程式比較希望模型用 JSON 這類固定格式回答？
2. 只在 prompt 裡寫「請用 JSON 回答」，為什麼還不夠穩？
3. `json_schema` 比只靠 prompt 多做了什麼？格式對了，是否代表意思一定正確？

## 參考答案

1. 因為 JSON 有固定欄位，程式比較好讀取，例如取出 `term` 和 `meaning`。
2. 因為模型可能改欄位名稱，也可能加上說明，或包在程式碼區塊裡。就算這次剛好是 JSON，欄位也不一定是程式要的。
3. `json_schema` 會指定必須有哪些欄位。格式對了，不代表 `meaning` 的意思一定正確。重要內容仍要核對。
