# Titanic 生還預測

用 Kaggle「[Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)」資料，以 scikit-learn 建立分類模型，預測乘客是否生還。

**最終模型：** 隨機森林（max_depth=5、min_samples_leaf=5）
**結果：** 交叉驗證準確率 82.9%、驗證集 82.7%、Kaggle 公開分數 **0.78229**

## 做了什麼

1. **探索資料（EDA）：** 缺值、生還比例、性別與艙等的交叉分析
2. **特徵工程：** 從姓名取出稱謂（Title）、家庭人數（FamilySize）、是否獨自搭船（isAlone）、性別轉 0/1
3. **前處理 Pipeline：** 用 `ColumnTransformer` 分別處理數值欄（中位數補值，線性模型另加標準化）與類別欄（眾數補值＋one-hot），補值只從訓練資料學，避免資料洩漏
4. **模型比較：** 決策樹、隨機森林、HistGradientBoosting、邏輯迴歸、KNN、SVC，5 折交叉驗證
5. **調參：** 用 `GridSearchCV` 調隨機森林、SVC、邏輯迴歸
6. **驗證集評估：** 混淆矩陣、門檻分析（0.3～0.7）、ROC 曲線與 AUC
7. **提交：** 用全部 891 筆重新訓練，預測 test.csv 並上傳 Kaggle

## 主要發現

- **性別和艙等影響最大：** 女性在一、二、三等艙的生還率是 97%、92%、50%，男性只有 37%、16%、14%
- **模型之間差距很小：** 調參後三個模型的 CV 準確率相差約 1 個百分點，比各自的標準差還小
- **以交叉驗證為準，不看單次驗證集：** 驗證集（179 人）上邏輯迴歸的 AUC 最高，但 5 折交叉驗證的 AUC 是隨機森林第一、且兩者差距遠小於標準差；準確率和 AUC 的交叉驗證都是隨機森林最好，所以維持選它

## 結果

**調參後比較**

| 模型 | 最佳參數 | CV 準確率 | CV AUC |
|---|---|---|---|
| 隨機森林 | max_depth=5、min_samples_leaf=5 | **82.9%** | **0.870 ± 0.020** |
| SVC | C=1、gamma=scale | 82.4% | 0.853 ± 0.015 |
| 邏輯迴歸 | alpha=1 | 81.9% | 0.866 ± 0.013 |

**隨機森林在驗證集上**

- 準確率 82.7%（148/179）
- 混淆矩陣：實際罹難 110 人中誤判 13 人，實際生還 69 人中漏判 18 人（recall 74%）
- Kaggle 公開分數 0.78229，比驗證集低約 4.5 個百分點

![ROC 曲線](images/roc_curve.png)

## 重現方式

1. 從 [Kaggle 競賽頁面](https://www.kaggle.com/competitions/titanic/data) 下載 `train.csv` 和 `test.csv`（需登入並接受競賽規則），放到 `data/` 資料夾
2. 安裝套件：

   ```bash
   pip install -r requirements.txt
   ```

3. 開啟 `notebooks/titanic.ipynb`，執行 Restart & Run All，提交檔會輸出到 `submissions/submission.csv`

開發環境：Python 3.15、scikit-learn 1.10。

## 專案結構

```
titanic-survival/
├── README.md
├── requirements.txt
├── notebooks/
│   └── titanic.ipynb      # 完整分析流程
├── images/
│   └── roc_curve.png
├── data/                  # train.csv、test.csv（不上傳，請自行下載）
└── submissions/           # 提交檔輸出位置
```

## 改進方向

- Age 依 Title、Pclass 分組補值，取代全體中位數
- 加入艙位甲板（Cabin 首字母）、同票號人數等特徵
- 梯度提升模型調參，或用 VotingClassifier 組合多個模型
