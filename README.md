# 0050 Predict · 盤前開盤方向

以 T 為基準交易日，在下一個交易日 **台灣時間 08:30 前**發出 **T+1、T+5、T+10、T+30** 的開盤方向預測。各期限以目標日正式開盤價與 T 日原始收盤價比較，平盤列未上漲。50 檔成分股每批共 200 格，0050 ETF、1216、2002、2412 與加權股價指數另計 20 格。

[線上成果頁](https://tw0050-research-lab.jaaack1203.chatgpt.site) · [模型與評分架構](docs/ARCHITECTURE.md) · [歷史回測及重跑指令](docs/AUCTION_DIRECTION_SCOPE.md)

## 盤前模型的開源發行

獨立的 [0050 盤前開盤方向](https://github.com/Jaa-ack/0050-Preopen) 發行使用目前的凍結模型，提供 macOS、Windows 執行套件、離線成果網頁、行情 CSV 格式、重新訓練及可攜匯出。下載和操作方式見 [發行版 README](distribution/preopen/README.md)。

## 目前成果

成果頁分別呈現凍結盤前模型的 175 個基準交易日歷史重建，以及紙上發報的每日驗收。歷史分母按已有正式開盤答案的格數列示。前瞻評分保留缺答、遲報及缺答案，並分開追蹤四個期限的覆蓋率與成熟結果。

## 操作入口

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m scripts.operate_preopen_paper --help
```

正式紙上發報使用私人凍結權重、交易日曆和帳本。本機獨立推論可用上方發行版。 [操作與成果頁](docs/WEB_GUIDE.md)

## 封存研究

20:00 四期限策略、08:59 開盤試撮、10:00 盤中首次變價及更早研究均可從 Git 歷史和原私人封存追溯。`main` 維護成果頁採用的盤前策略，封存標籤固定舊研究的版本。 [封存標籤](https://github.com/Jaa-ack/0050-Predictor/tags) · [雲端批次與歸檔](docs/CLOUD_PILOT.md)

[原始碼](https://github.com/Jaa-ack/0050-Predictor) · [版本紀錄](CHANGELOG.md)
