# 0050 盤後開盤成果頁與執行方式

[線上成果頁](https://tw0050-research-lab.jaaack1203.chatgpt.site) 依發報日列出四個期限及目標日，分開呈現未到期、已結算、缺報、遲報及行情待齊。累計準確率以每個已到期交易日的完整 50 檔為分母。歷史回測表使用 2026/03/23–09/21 的同批次歷史重建資料。

## 本機成果頁

```bash
.venv/bin/python -m twquant --root artifacts/opening-paper-202612 serve --port 8000
```

本機網頁從同一工作目錄的 `results.json` 讀取發報彙總。預測、行情收件及模型版本都由命令列及私人帳本維護。

## 凍結、發報與結算

1. 用 `scripts.research_opening_horizons` 重跑歷史模型並保存版本，或使用本機已驗證的既有回測封存。 [回測指令](AUCTION_DIRECTION_SCOPE.md#重跑)
2. 使用 `freeze` 驗證模型指紋，匯入證交所年曆，將未來 126 個發報日及各期限目標日封存。下例把 2026/12/04 作為協定的預定首日；正式執行前以已授權的未來交易日為準。 [市場開休市日期](https://www.twse.com.tw/zh/trading/holiday.html)
3. 交易日早上用 `collect-roster` 保存元大適用 T 日的申贖名單。盤後用 `collect-market` 保存證交所未還原日行情。過往已取得的日行情可用於產生個股價量特徵；未齊的市場日保留缺值。
4. 在 19:45–20:00 以 `forecast` 產生 200 筆，整批獨立確認須早於 20:00，20:00 生效。重試保留首筆整批資料及實際確認時間。可選的來源特徵檔含 `date,ticker,feature,value,published_at,received_at`，只採快照時點實收的該日資料。沒有實收記錄的海外、夜盤、匯率或籌碼欄位保留缺值。
5. 到期交易日 16:00 起用 `settle` 收取正式行情並產生 `results.json`。私人 `evaluation.json` 按期限保存逐檔命中、最弱五檔、兩類召回、覆蓋率，以及相對固定猜開高的救回與新增錯誤。可重跑補齊答案，逐筆預測及實際收件時間仍留在帳本。以 `publish` 向既有 Site 送出彙總，需要本站存取及簽章設定。

```bash
root=artifacts/opening-paper-202612
.venv/bin/python -m scripts.operate_opening_horizons --root "$root" freeze \
  --research artifacts/opening-horizons-20261203-v3 \
  --calendars artifacts/opening-capture/official-calendar-2026.json \
              artifacts/opening-capture/official-calendar-2027.json \
  --start 2026-12-04

pin=$(shasum -a 256 "$root/protocol.json" | cut -d ' ' -f 1)
.venv/bin/python -m scripts.operate_opening_horizons --root "$root" collect-roster --pin "$pin"
.venv/bin/python -m scripts.operate_opening_horizons --root "$root" collect-market --pin "$pin"
.venv/bin/python -m scripts.operate_opening_horizons --root "$root" forecast --pin "$pin" \
  --history artifacts/direction-research-20261108/phase16/reference_inputs/response_lag2.parquet
.venv/bin/python -m scripts.operate_opening_horizons --root "$root" settle --pin "$pin"
```

上傳使用站端與 VM 共用的 `PAPER_WRITE_KEY`，存取受限時另需經授權的 `PAPER_SITE_SERVICE_TOKEN`。網站只接收發報日、期限、到期日、應答、命中及答案筆數彙總。上線新頁面與啟用 VM 實際發報／網站同步各自驗證。

在已確認執行路徑的 Linux VM，可用 `units --pin "$pin" --runtime <私人執行目錄> --workspace <專案路徑> --python <Python絕對路徑> --history <私人歷史檔> --out <輸出路徑>` 產生四組服務及排程檔。08:18／08:24 收件名單，19:55／19:58 嘗試發報，16:10／18:30／20:02 收取行情並結算，可選的站端更新在 18:45／20:15 執行。匯出不會啟用排程。

## 封存工作台

以 `.venv/bin/python -m twquant --root artifacts/fixed-ten serve-archive` 開啟原本的私人歷史研究工作台。它可接受舊的 `--opening-study` 和 `--opening-capture`。原始行情、模型與發報帳本仍在原私有目錄。

`twquant export-web` 繼續提供舊研究工作台的合成靜態匯出。線上成果頁更新則一律使用 `site/` 的新四期限 Worker 與既有 Site 身分。
