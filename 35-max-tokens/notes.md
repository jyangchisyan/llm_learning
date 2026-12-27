# 第 35 課：用 max_output_tokens 限制回答長度

## 一句話

第 33、34 課在 prompt 裡寫「不要超過 40 字」，那是請模型遵守的規則。**max_output_tokens** 是 API 的硬上限：可見回答寫到這麼多 token，就停下來。

## 字數規則和 token 上限不一樣

第 02 課說過：模型真正處理的是 token，不一定是一個中文字。

兩種限制做法不同：

- **prompt 裡的字數規則**：例如「不要超過 40 字」。模型可能照做，也可能寫太長。第 34 課就是在檢查這件事。
- **max_output_tokens**：程式告訴 API，可見回答最多產生多少 token。到了上限，生成會停。

所以 prompt 規則是請求；`max_output_tokens` 是截斷。

## 上限太小時，回答可能被切斷

如果問題需要一段完整解釋，但上限只給很少的 token，回答可能停在半句：

```
**Embedding（嵌入）**是把離散、高維或難以直接
```

這時文字看起來不完整，不是因為模型突然不會解釋，而是因為已經碰到上限。

這門課用的 Grok API，回應裡可以看：

- `status`：正常寫完通常是 `completed`；被截斷會是 `incomplete`
- `incomplete_details.reason`：如果是因為長度上限，會是 `max_output_tokens`

程式不該只把文字印出來。如果狀態是 `incomplete`，就要知道這次回答被切斷了。

`grok-4.7` 回答前可能先花一些 token 做推理。那些推理 token 不算進可見回答的 `max_output_tokens`。所以上限限制的是你看得到的那段回答，不是模型內部全部花掉的 token。

上限也不是越小越好。太小，回答會斷掉；太大，回答可能比較長、比較慢。要依任務留夠寫完的空間。

## 這堂課的程式在示範什麼

`max_tokens.py` 會用同一個問題 `用中文詳細解釋什麼是 embedding。` 呼叫模型兩次：

1. `max_output_tokens = 16`：上限很小，回答比較可能被切斷
2. `max_output_tokens = 4000`：上限比較大，比較可能寫完

你要看的是：兩次的 `status`、有沒有出現 `max_output_tokens` 這個截斷原因，以及回答是否完整。上限如果還是不夠，就算比 16 大，也仍可能被切斷。就算這次 16 剛好寫完，也不代表這麼小的上限保證夠用。

## 跑完之後，試著回答

1. `max_output_tokens` 限制的是什麼？
2. 如果上限太小，回答可能怎樣？程式要看哪個狀態？
3. 在 prompt 裡寫「不要超過 40 字」，和設定 `max_output_tokens`，差在哪？

## 參考答案

1. 限制的是可見回答的長度。單位是 token，不是中文字。
2. 回答可能被切斷，停在半句。程式要看 `status`：寫完通常是 `completed`，被截斷會是 `incomplete`。
3. prompt 裡的「不要超過 40 字」是請模型遵守的規則，模型可能照做，也可能寫太長。`max_output_tokens` 是硬上限，到了就停。
