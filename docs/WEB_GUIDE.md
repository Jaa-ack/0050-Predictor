# 0050 盤後開盤成果頁與執行方式

[線上成果頁](https://tw0050-research-lab.jaaack1203.chatgpt.site) 依發報日列出四個期限及目標日，分開呈現未到期、已結算、缺報、遲報及行情待齊。累計準確率以每個已到期交易日的完整 50 檔為分母。歷史回測表使用 2026/03/23–09/21 的同批次歷史重建資料。

## 成果站與私人資料

成果站讀取既有 D1 的期限彙總資料，每筆由發報日和期限辨識。網站在當日發報後顯示批次狀態，正式行情到齊後才更新命中數及累計準確率。VM 的 `deliveries.sqlite` 保存逐股機率、凍結門檻與實收時間，可由機率和門檻還原方向。元大清單、證交所回應、模型和逐檔評分報告隨私人執行目錄保存。

VM 每個排定發報或到期日 20:35 將發報、收件與結算服務的結束狀態、各期限評分和網站彙總寫入 `/opt/twquant-opening-paper/runtime/records/YYYY-MM-DD.json`。每日記錄保存在原 VM，逐檔預測與原始行情仍從帳本和收件目錄查核。網站自動同步暫停。

新權重策略的實盤紙上預測與同批基準比較，可在 VM 的 `/opt/twquant-horizon-weight-paper/runtime/evaluation.json` 查閱。這個私人報表由獨立排程更新，涵蓋足格準確率、兩類召回及成對結果。 [權重候選排程](CLOUD_PILOT.md#2026-12-04-權重候選的前瞻紙上驗證)

在 VM 具備代行服務帳號權限時，可匯出當下累計的站端彙總。輸出只含日期、期限與評分計數，與逐檔資料、服務狀態分開。日後獲准發布時，`publish` 會將同一份彙總依原站規格分批簽章寫入。

```bash
cd /opt/twquant-opening-paper/app
sudo -u twquant-pilot env PYTHONPATH=/opt/twquant-opening-paper/app/src \
  /opt/twquant-pilot/venv/bin/python -m scripts.archive_horizon_records \
  --root /opt/twquant-opening-paper/runtime --export
```

## 本機成果頁

```bash
.venv/bin/python -m twquant --root artifacts/opening-paper-202612 serve --port 8000
```

本機網頁從同一工作目錄的 `results.json` 讀取發報彙總。架構圖的各個節點支援滑鼠移入、鍵盤聚焦和觸控點選，顯示詳情及相關資料路徑。預測、行情收件及模型版本都由命令列及私人帳本維護。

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

上傳使用站端與 VM 共用的 `PAPER_WRITE_KEY`。現有成果站只限站主存取，VM 另需經授權的 `PAPER_SITE_SERVICE_TOKEN` 才能寫入。網站只接收發報日、期限、到期日、應答、命中及答案筆數彙總。Site 使用既有的 D1，逐股資料繼續保存在私人 VM。

在已確認執行路徑的 Linux VM，可用 `units --pin "$pin" --runtime <私人執行目錄> --workspace <專案路徑> --python <Python絕對路徑> --history <私人歷史檔> --out <輸出路徑>` 產生服務及排程檔。08:18／08:24 收件名單，19:55／19:58 嘗試發報，16:10／18:30／20:02 收取行情並結算，20:35 保存執行紀錄。站端更新排程可選，預設保留停用。匯出不會啟用排程。

日常狀態使用 `systemctl list-timers 'twquant-horizon-*' --all` 檢查。排程使用凍結的證交所年曆。日後若公告臨時全日休市，需先按官方公告核對受影響的發報日及到期日，再以保留舊協定和回執的方式重排。 [證交所停止上班處理](https://wwwc.twse.com.tw/zh/clearing/suspended.html)

## 除權息與法人研究的實收留存

`scripts.observe_horizon_factors` 的 `collect` 保存證交所除權息預告、帶各筆發言時間的上市公司重大訊息與當日三大法人日報。依台灣日期分目錄保存原始回應、指紋、實收時鐘、可核對的公告時鐘及失敗原因。預告與法人日報未提供可核對的逐筆發布時間時，只保留實收時間。研究快照時間為 19:55，較晚的收件不能用於當日對照。 [除權息預告](https://www.twse.com.tw/zh/announcement/ex-right/twt48u.html) [重大訊息](https://mops.twse.com.tw/) [三大法人日報](https://www.twse.com.tw/zh/trading/foreign/t86.html)

既有 VM 已依授權啟用 `twquant-horizon-factor-research.timer`。凍結範圍是 2026/12/04 至 2027/06/17 的 126 個交易日，每天台灣時間 18:45、19:50 各執行一次。原始回應與收件紀錄限存 `/opt/twquant-opening-paper/factor-research`，由服務帳號以 0700 目錄權限管理。資料不會自動加入模型或上傳網站。 [配對研究結果](AUCTION_DIRECTION_SCOPE.md#20261203-現金股利與法人籌碼配對研究)

用 `units --protocol <凍結協定> --pin <指紋> --workspace <VM程式目錄> --python <Python絕對路徑> --out <輸出目錄>` 可重新匯出部署檔。匯出不會啟用排程，後續延長或變更收件範圍需有明確授權。

## 封存工作台

以 `.venv/bin/python -m twquant --root artifacts/fixed-ten serve-archive` 開啟原本的私人歷史研究工作台。它可接受舊的 `--opening-study` 和 `--opening-capture`。原始行情、模型與發報帳本仍在原私有目錄。

`twquant export-web` 繼續提供舊研究工作台的合成靜態匯出。線上成果頁更新則一律使用 `site/` 的新四期限 Worker 與既有 Site 身分。

## 私人影子研究

從專案根目錄執行 `.venv/bin/python -m twquant.horizon_next`。各命令的 `--root` 必須是 `artifacts/horizon-next/` 下的私人目錄。用 `collect-features --official <現有研究收件目錄>` 匯入既有 T86、TWT48U 和重大訊息。指定單一封存檔可匯入歷史日期的原收件。操作員另獲授權時，`--fetch-public` 可單次呼叫既有收件器。

其他來源使用 `collect-features --bundle <私人收件描述.json>`。描述檔欄位為 `day`、`source`、`evidence`、`received_at`、`payload`、`sha256`、`adapter`。原文檔必須位在描述檔所在目錄內。`adapter` 可用 `margin`、`borrow`、`daytrade`、`tdcc`、`mops_revenue`、`taifex`、`night` 或 `normalized`。後者輸入數值因子的 `ticker,feature,value,effective_date`，選用 `published_at,available_at,expires_at`。結構化公司行動用穩定 `event_id`、生效日、`state` 及已核對的每股現金、配股率、認購價、換股率。只有經來源核定的完整涵蓋區間才輸入 `kind=action_coverage`。來源檔沒有發布時間時以實收作為發布上界。推估歷史時間使用 `evidence=historical_proxy`。

Fugle 夜盤可將既有私人行情封包透過 `night` 匯入，另帶 `contract` 所需的商品、具體月契約和當日日盤收盤。取得單次唯讀採集授權後，可傳入 `--fugle-contracts <私人設定.json>` 讀取 TX、MTX、電子期、金融期。各商品設定需提供與同一具體契約核對的 `contract`、`day_close`，選用 `spot_close`、`prior_volume`。19:50 和 19:55 各需截止前已實收的封包，並使用同一版期貨基準資料。憑證從伺服端環境讀取。

影子候選準備完成後，用 `freeze --start <未來交易日> --calendars <已核實年曆...> --research <消融輸出> --legacy <原凍結協定的私人複本>` 封存，另存返回的協定指紋。已上市場年曆較短時可先凍結至少 126 日的連續範圍，再以 `extend-calendar --pin <指紋> --calendars <後續年曆...>` 追加官方公布的未來年度。

- `forecast --pin <指紋> --history <日線> --market <官方開收盤收件> --membership <名單收件>` 讀取凍結模型。19:50 後先跑主版，19:55 後可跑四組對照。每日私有診斷含狀態碼、模型可用欄位、用時及回執。
- `settle --pin <指紋> --market <官方開收盤收件> --membership <名單收件>` 產出時間戳私有評分。`units` 只匯出可檢查的影子 unit，供日後取得獨立部署授權使用。
- `serve --pin <指紋>` 在 `http://127.0.0.1:8765` 顯示影子發報權重、門檻、經濟預期報酬及信心。`explain` 可查逐標的完整機率歸因。

模型、來源原文、SQLite、日誌及私人逐格結果存放於忽略目錄。這組介面與現行成果站的發布路徑隔離。
