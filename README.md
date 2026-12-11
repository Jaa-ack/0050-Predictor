# 0050 Predict · 盤後開盤預測

每個交易日台灣時間 **20:00**，對當日 50 檔 0050 成分股各發出 **T+1、T+5、T+10、T+30** 的方向預測。T 是發報日。各期限以目標交易日的正式開盤價與 T 日的原始收盤價比較，平盤列未上漲。每日共 200 個應答名額。

[線上成果頁](https://tw0050-research-lab.jaaack1203.chatgpt.site) · [模型與評分架構](docs/ARCHITECTURE.md) · [歷史回測及重跑指令](docs/AUCTION_DIRECTION_SCOPE.md)

## 盤前模型的開源發行

獨立的 [0050 盤前開盤方向](https://github.com/Jaa-ack/0050-Preopen) 發行使用目前的凍結模型，提供 macOS、Windows 執行套件、離線成果網頁、行情 CSV 格式、重新訓練及可攜匯出。下載和操作方式見 [發行版 README](distribution/preopen/README.md)。

## 目前成果

歷史留出期為 2026/03/23–09/21，共 126 個發報日。每日依官方定審重建 50 檔名單。隔日分來源加權加雙向門檻為 **57.22%**，固定答上漲為 **56.30%**。5、10、30 日未顯示相對固定基準的可靠增益。四期限均需以凍結模型在新交易日發報，驗證完整覆蓋、逐檔至少 75% 及雙向辨識能力。

20:00 執行入口沿用回測封存的模型。發報批次與獨立確認時間寫入私人帳本；各期限到期後用證交所原始開收盤評分，缺答、遲報與缺答案保留在分母。原始來源與逐檔發報留在本機，成果頁接收盤後彙總。

外部標的移轉測試沿用固定十檔訓練的 V3。0050 ETF、1216、2002、2412 與加權股價指數各有四期限的正式紙上發報，每日 20 格另存私人帳本。成果頁的「移轉測試」提供五標的歷史回測。 [VM 操作與發報窗口](docs/CLOUD_PILOT.md#v3-外部標的正式移轉測試)

本機正式執行版 v2 可另行凍結。T+1 使用 19:50 前的臺指期夜盤訊號與個股 beta，T+5／T+10 只對有合格實收公告的純除息格調整機率，T+30 沿用封存配方。兩套配方在同一私人批次保存，結算時逐格比較。 [本機操作與資料契約](docs/WEB_GUIDE.md#本機正式執行版-v2)

## 本機啟動

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m twquant --root artifacts/opening-paper-local-v2 serve
.venv/bin/python -m scripts.operate_opening_horizons_v2 --help
```

開啟 <http://127.0.0.1:8000>。報表區在本機帳本產生結算後更新。每個操作及部署條件見 [操作與成果頁](docs/WEB_GUIDE.md)。

## 封存研究

先前的開盤試撮、盤中首次變價、1／5／20 日日線研究及發報紀錄保留在私人封存。可用 `serve-archive` 重開舊研究工作台。 [雲端批次與歸檔](docs/CLOUD_PILOT.md) · [舊方向研究協定](docs/DIRECTION_RESEARCH.md)

[原始碼](https://github.com/Jaa-ack/0050-Predictor) · [版本紀錄](CHANGELOG.md)
