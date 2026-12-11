# 0050 盤前開盤方向

使用已訓練的同一組模型，預測目標交易日的正式開盤是否高於基準交易日 T 的原始收盤。四個期限是交易所交易日 T+1、T+5、T+10、T+30，持平算未上漲。可在本機瀏覽器查看各標的、上漲機率、方向和到期結果。

## 下載並開始

從 [GitHub Releases](https://github.com/Jaa-ack/0050-Preopen/releases/latest) 下載符合電腦的檔案。執行檔已內建 Python 環境與原凍結權重，離線即可開啟合成示範。

| 系統 | 檔案 | 解壓後執行 |
| --- | --- | --- |
| macOS Apple Silicon | `0050-preopen-macos-arm64.tar.gz` | 在終端機進入解壓目錄，執行 `./0050-preopen` |
| macOS Intel | `0050-preopen-macos-x64.tar.gz` | 在終端機進入解壓目錄，執行 `./0050-preopen` |
| Windows 64 位元 | `0050-preopen-windows-x64.zip` | 在 PowerShell 進入解壓目錄，執行 `.\0050-preopen.exe` |

預設會開啟 `http://127.0.0.1:8765/`。留著執行中的終端機，結束時按 Ctrl+C。下載頁同時提供 SHA-256 校驗清單。可用 macOS 的 `shasum -a 256 檔名` 或 Windows PowerShell 的 `Get-FileHash 檔名 -Algorithm SHA256` 核對。發行檔無 Apple 公證或 Windows Authenticode 簽章。受公司或系統政策限制時，可改用下方的原始碼安裝。

## 匯入行情、實際推論與驗收

下面以 macOS 指令示範，Windows 將 `./0050-preopen` 換成 `.\0050-preopen.exe`。即時推論於 T+1 台北時間 08:30 前，使用當時已收件的輸入。本機結果保存在自己指定的檔案。超過截止才執行會標為歷史重播。

```bash
./0050-preopen collect --input input --start 2026-12-01 --end 2026-12-10
./0050-preopen collect --input input --macro
./0050-preopen predict --input input --anchor 2026-12-10 --tickers 0050 1216 2002 2412 IX0001 --out forecast.json
./0050-preopen serve --result forecast.json
```

日期是範例。將證交所正式開市表中的後續交易日加到 `input/calendar.csv`，至少要有 T+1，建議加到 T+30 以顯示所有到期日。日期順序不可重複。正式推論應先下載更長的行情暖機，再每日補上近期資料。短線需要期交所 TX／TE 夜盤和美國已收盤資訊。長線有長達 504 交易日的標準化視窗，另有較短的價量、籌碼和估值特徵。若只用行情，缺少的來源走原模型的缺值處理，推論結果可能與原部署不同。

目標日行情可用同一收集指令更新。以下指令用官方開盤對比原基準收盤並輸出新檔。未到期或缺開盤的預測仍顯示為待驗收。

```bash
./0050-preopen collect --input input --start 2026-12-11 --end 2026-12-11
./0050-preopen settle --input input --result forecast.json --out settled.json
./0050-preopen serve --result settled.json
```

TWSE 收集器下載正式日行情及加權指數。歷史批次使用 17:00 台北時間作已發布日行情的重建時間，同日取得的行情記實收時間。歷史下載所得的時間戳供重播與訓練。美國及匯率行情由 Yahoo Finance 的公開日行情功能取得，來源限流或無已收盤行情時可改用同格式的自備 CSV。收集可分段執行。日期太新的交易所日行情要在收盤後取得。IX0001 為指數研究用途。

## 資料格式

檔案為 UTF-8 CSV。台股代號請保留前導零。日期用 `YYYY-MM-DD`，`available_at` 與 `available_utc` 用含時區的 ISO 8601。時間應是該值可供使用的時間。請按來源條款取得自己的資料。

| 檔案 | 欄位 |
| --- | --- |
| `calendar.csv` | `date`，逐列寫正式開市日 |
| `prices.csv` | `date,ticker,open,high,low,close,adj_close,volume,available_at`。開收盤使用原始價格。若無合格還原價，`adj_close` 先使用原始收盤 |
| `macro.csv` | `symbol,available_utc,close`。使用 `^SOX,XLF,^VIX,TWD=X,^IRX,^FVX,^TNX,^TYX,AVGO` 等來源代碼 |
| `futures.csv` | `trade_date,contract,expiry,session,open,high,low,close,volume,available_at`。`session` 為 `regular` 或 `night`，到期月用 `YYYYMM`，夜盤日期使用期交所歸屬日 |
| `institutional.csv` | `date,ticker,foreign_net,trust_net,dealer_net,available_at`，買賣超以股數計 |
| `valuation.csv` | `date,ticker,dividend_yield,PBR,available_at`，殖利率以百分點計 |
| `ownership.csv` | `date,ticker,foreign_ratio,available_at`，外資持股以百分點計 |
| `sbl.csv` | `date,ticker,SBLShortSalesCurrentDayBalance,SBLShortSalesShortSales,SBLShortSalesReturns,SBLShortSalesShortCovering,SBLShortSalesQuota,available_at` |
| `actions.csv` | `date,ticker,drop_ratio,available_at`，`date` 為除權息日，`drop_ratio` 為比例 |
| `m2.csv` | `date,f_macro_m2_yoy,available_at` |
| `options.csv` | `date,f_txo_skew_10d,available_at` |
| `cash_yields.csv` | `date,ticker,horizon,yield,available_at`，基準日、交易日期限和截至決策時已公告的現金除息殖利率比例 |

只有日曆和價格為必填，其他來源可個別接入。價格檔需含所有固定十檔以重建正式模型的同儕特徵。可加入 ETF 成分股和其他移轉標的，並在 `--tickers` 指定要預測的代號。

## 修改、重訓和匯出

需要 Python 3.14。下載原始碼後，在專案根目錄建立環境。Windows 使用 `py -3.14 -m venv .venv`，把下方的 `.venv/bin/python` 換成 `.venv\Scripts\python.exe`。macOS 重新訓練 LightGBM 若缺 OpenMP，先安裝 `libomp`。

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install ".[training]"
.venv/bin/python -m open_preopen.train prepare --input input --freeze 2026-03-23 --out prepared
.venv/bin/python -m open_preopen.train train --input input --freeze 2026-03-23 --panels prepared --out models
.venv/bin/python -m open_preopen.app --models models predict --input input --anchor 2026-03-23 --out refit.json
```

`prepare` 將同一基準日的資料整理成 `short.csv` 與 `long.csv`。調整模型時可修改原始碼，或提供自己的盤前特徵表，欄位是 `date,ticker` 和以 `f_` 起頭的特徵。訓練時從原始開收盤重新產生答案。請準備至少 1,000 個交易日，建議五年以上，並加入有變化的總經序列。只有價量也能用預訓練模型推論，重訓雙層模型則需要總經特徵。重訓結果取決於供給的時間戳、資料範圍與來源。發布的權重可原樣使用，原研究用的私有快照及供應商歷史資料需自行依法取得。

- 固定訓練與同儕宇宙為 2330、2454、2317、2308、3711、1303、2383、2881、2891、3037。只使用凍結日之前成熟的答案。外部標的可評分及推論。
- T+1 用隔夜同月合約報酬、短期海外變動及價量特徵建構報酬分布，經 Student-t 分布換算開高機率。訓練 756 日，時間隔離後用 126 日校準。實作在 `horizon_structural_combo.py`，特徵與可攜推論在 `horizon_v3.py`。
- T+5／10／30 先用日期層級的總經特徵估計市場方向與上漲廣度，再用個股價量、估值、籌碼、排除移轉標的的同儕特徵、以及可用除息資訊，合成 LightGBM、CatBoost 和 sklearn 梯度樹的機率。實作在 `horizon_v7.py`，特徵與可攜推論在 `horizon_v7_portable.py`。
- 匯出器寫出純 JSON 參數（長線以 gzip 壓縮）和 SHA-256。重訓出口會核對 Python 原模型與可攜推論的機率差。交易日例行用途是載入已完成訓練的權重並輸入新資料。只有主動執行 `train` 才會重新擬合。
- 網頁的 175 日回測固定顯示原始發行權重的歷史成績。個人重訓、現行預測和已驗收結果可由各自輸出的 JSON 切換查看。

要在原始碼環境使用原凍結模型，從 Releases 下載 `model-weights.zip`，解到 `models/`，再執行 `.venv/bin/python -m open_preopen.app --models models demo`。若要重新產生執行檔，先安裝 `.[build]`，再在對應作業系統執行 `python build_release.py --weights model-weights.zip --name 0050-preopen-local`。

## 授權與資料

程式採 MIT 授權。發行包含原凍結參數、六組歷史彙總與本機合成示範。歷史彙總以已有官方開盤答案的格子計分。第三方套件與行情依各自授權。網站只綁定本機，無帳戶或 API 金鑰欄位。只有手動執行 `collect` 會對外送出公開行情查詢。程式沒有券商委託功能。
