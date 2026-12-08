# Nghiên Cứu & Dự Đoán Mức Độ Béo Phì Bằng Học Máy (Estimation of Obesity Levels)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-CatBoost%20%7C%20Scikit--Learn-green.svg)](https://catboost.ai/)
[![Dataset](https://img.shields.io/badge/Kaggle-Obesity%20Levels-orange.svg)](https://www.kaggle.com/datasets/fatemehmehrparvar/obesity-levels)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Track](https://img.shields.io/badge/Artificial%20Intelligence-Research%20Track-red.svg)](#)

> **Dự án Nghiên cứu Giữa kỳ — Môn học Trí tuệ Nhân tạo (Research Track)**  
> **Đơn vị:** Khoa Công nghệ Thông tin, Trường Đại học Công nghệ — Đại học Quốc gia Hà Nội (VNU-UET)  
> **Nhóm thực hiện:** Nhóm 1  
> **Nhiệm vụ trọng tâm:** Tái lập độc lập và phản biện hai công trình khoa học quốc tế của **Maulana et al. (2024)** (*CatBoost & Baselines*) và **Yagin et al. (2023)** (*ANN tối ưu Bayesian & Lựa chọn đặc trưng*) trên cùng bộ dữ liệu **2.111 mẫu**, kèm đối chứng **XGBoost**, **KNN Tuned**, **Soft Voting** và **Ablation Study**.

---

## 📌 Tóm Tắt Đề Tài & Mục Tiêu Nghiên Cứu

* **Bài toán y tế công cộng:** Béo phì là nguyên nhân hàng đầu gây ra các bệnh tim mạch và rối loạn chuyển hóa. Đề tài tập trung phân loại chính xác 7 mức độ thể trạng (`NObeyesdad`) dựa trên 16 đặc trưng nhân trắc học và thói quen sinh hoạt (2.111 mẫu: 498 khảo sát gốc + 1.613 mẫu SMOTE).
* **Hai trục tái lập song song trên bộ 2.111 mẫu:**
  * **Pipeline A (Maulana et al., 2024 — Split 80:20, `N = 423`, One-Hot 27 chiều):** **CatBoost** (`learning_rate=0.05, depth=8, l2_leaf_reg=5, iterations=300`) đạt **95.51%** (sát mức 95.98%, $\Delta = -0.47$ pp; Brier = **0.0809**), đối chứng với **XGBoost Tuned** (**95.51%**, Brier = **0.0687**), **Random Forest** (**94.33%**), **Logistic Regression** (**93.14%**), **KNN Tuned** (**87.71%**), **Naive Bayes** (**52.25%**) và tổ hợp **Soft Voting** (**96.45%**, Brier = **0.0673**, chỉ 15/423 lỗi).
  * **Pipeline B (Yagin et al., 2023 — Split 75:25, `N = 528`, Ordinal 16 chiều):** **ANN 3 tầng tối ưu Bayesian** (`10 trials`, `seed 1..10`) đạt **90.49% $\pm$ 0.54%** (Brier = **0.1431**) trên bộ đầy đủ và vượt **Logistic Regression** từ $+8.63$ đến $+17.03$ pp trên 3 bộ rút gọn Top-5 (trong khi LR đạt **96.02%**, Brier = **0.0654** trên bộ đầy đủ).
* **Đóng góp phản biện khoa học & hiệu chuẩn xác suất:** (1) Chứng minh lỗi đánh máy (Typo) giữa Accuracy 94.07% và Weighted Recall 64.07% ở Naive Bayes; (2) Giải mã lỗi dừng sớm `max_iter=100` của Logistic Regression; (3) Phát hiện 5 biến `F-Classify` trong Yagin et al. thực chất có điểm thống kê F thấp nhất; (4) Đo thống nhất **Brier Score đa lớp** cho cả hai pipeline để đánh giá chất lượng xác suất dự đoán.

---

## 🔄 Sơ Đồ Quy Trình Thực Nghiệm (Pipeline Architecture)

```mermaid
flowchart LR
    A[Obesity Levels Dataset\n2,111 mẫu × 16 đặc trưng] --> PA[Pipeline A: Stratified 80:20\n1,688 Train / 423 Test\nOne-Hot 27 chiều + Z-score]
    A --> PB[Pipeline B: Stratified 75:25\n1,583 Train / 528 Test\nOrdinal 16 chiều + Val 1,266/317]
    PA --> MA[CatBoost, XGBoost Tuned/HoTuAn\nRF, LR, KNN Base/Tuned, NB\nSoft Voting + BMI Ablation]
    PB --> MB[ANN 3 tầng + Bayesian gp_minimize\nvs. Logistic Regression\ntrên Full 16 & 3 bộ Top-5]
    MA & MB --> EVAL[Đánh giá & Hiệu chuẩn\nAccuracy, F1-Score, Specificity\nBrier Score đa lớp, r_err]
    EVAL --> CRIT[Phản biện Khoa học & Lưu results/]
```

---

## 📂 Cấu Trúc Repository

Cấu trúc dự án được chuẩn hóa theo phong cách nghiên cứu tái lập (Reproducible Research):

| Thư mục / Tệp | Vai trò & Nội dung chi tiết |
| :--- | :--- |
| [`src/`](src/) | Toàn bộ mã nguồn cốt lõi tái sử dụng: `preprocess.py`, `train.py`, `train_xgboost.py`, `train_knn.py`, `analyze_models.py`, `select_features.py`, `lr_baseline.py`, `ann_model.py`, `bayes_search.py`, `run_trials.py`, `metrics_ann.py`, `evaluate.py`, `download_data.py` |
| [`data/`](data/) | Dữ liệu cục bộ (được `.gitignore` bảo vệ, tự động tải qua script; xem [`data/README.md`](data/README.md)) |
| [`notebooks/`](notebooks/) | Các sổ tay Jupyter chạy theo quy trình: `01_eda` $\rightarrow$ `02_baseline` $\rightarrow$ `03_main_model` |
| [`results/`](results/) | Bảng số liệu thực nghiệm (`.csv`, `.json`) và các biểu đồ phân tích trực quan ([`results/figures/`](results/figures/)) |
| [`reports/`](reports/) | Các báo cáo nghiên cứu markdown: [`san_pham_1_khao_sat.md`](reports/san_pham_1_khao_sat.md), [`san_pham_2_nghien_cuu.md`](reports/san_pham_2_nghien_cuu.md), [`ket_luan_sau_khi_thuc_nghiem_tu_bai_bao_nay.md`](reports/ket_luan_sau_khi_thuc_nghiem_tu_bai_bao_nay.md) |
| `Sản phẩm 1–2 (.pdf)` | Hai báo cáo bài báo khoa học biên dịch bằng LuaLaTeX ([Sản phẩm 1](Sản%20phẩm%201%20–%20Báo%20cáo%20khảo%20sát%20và%20lựa%20chọn%20phương%20pháp.pdf), [Sản phẩm 2](Sản%20phẩm%202%20-%20Báo%20cáo%20phần%20Thực%20nghiệm.pdf)) |
| [`ai_log/`](ai_log/) | **Sản phẩm 3:** Nhật ký minh bạch hóa việc sử dụng AI theo quy định của môn học ([`ai_log/README.md`](ai_log/README.md)) |
| [`docs/`](docs/) | Tài liệu đề bài (`AI_Midterm_Project.pdf`) và các bài báo khoa học tham chiếu gốc (`.pdf`) |
| `CITATION.cff` | Tệp siêu dữ liệu trích dẫn chuẩn hóa của dự án |
| `LICENSE` | Giấy phép mã nguồn mở MIT |

---

## 🚀 Hướng Dẫn Cài Đặt & Chạy Thực Nghiệm (Quick Start)

Dự án được tối ưu hóa để chạy hoàn toàn trên **CPU thông thường**, không đòi hỏi phần cứng GPU chuyên dụng.

### 1. Khởi tạo môi trường ảo

**Trên Windows (PowerShell / CMD):**
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Trên Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Tải dữ liệu từ Kaggle
```bash
python -m src.download_data
```

### 3. Huấn luyện mô hình & Xuất kết quả
```bash
# Tiền xử lý dữ liệu và kiểm tra cấu trúc đặc trưng
python -m src.preprocess

# Huấn luyện bộ 5 mô hình theo bài báo Maulana et al. (2024)
python -m src.train

# Chạy đối chứng XGBoost (cấu hình của HoTuAn & GridSearchCV)
python -m src.train_xgboost

# Chạy tối ưu KNN (Đặng Đình Đức — GridSearchCV 5-Fold)
python -m src.train_knn

# Phân tích lỗi, độ tương quan mô hình & thí nghiệm phản biện BMI (Ablation Study)
python -m src.analyze_models

# (Tùy chọn) Tái lập nhánh ANN + Bayesian Optimization (cần cài thêm requirements-ann.txt)
python -m src.select_features --mode paper
python src/lr_baseline.py
python src/bayes_search.py --set full --n_calls 60
python src/run_trials.py
python src/metrics_ann.py --set full
```

> [!IMPORTANT]
> Luôn thực thi các câu lệnh từ thư mục gốc của repository (`obesity-ml-research/`) để đảm bảo các đường dẫn tương đối trỏ chính xác vào `data/` và `results/`.

> [!TIP]
> Để chạy thử nghiệm dò lại lưới siêu tham số mở rộng của CatBoost, thêm cờ:
> ```bash
> python -m src.train --tune-catboost
> ```

---

## 📊 Kết Quả Thực Nghiệm Đối Chiếu (Local CPU vs. Paper Benchmarks)

> **Lưu ý về so sánh 2 pipeline:** Pipeline A (Maulana et al., 2024: **80:20, `N = 423`, One-Hot 27 chiều**) và Pipeline B (Yagin et al., 2023: **75:25, `N = 528`, Ordinal 16 chiều**) khác tập test và cách mã hóa nên được trình bày thành **2 bảng tách biệt**. Cả hai pipeline cùng áp dụng công thức **Brier Score đa lớp** thống nhất $\text{Brier} = \frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{7}(p_{ic} - y_{ic})^2 \in [0, 2]$ (*càng thấp = hiệu chuẩn xác suất càng tốt*).

### 1. Pipeline A — Maulana et al. (2024) & Mở rộng (`N = 423`, Stratified 80:20, `random_state=42`)

| Mô hình (Model) | Accuracy Paper (%) | Accuracy Local (%) | Độ lệch $\Delta$ (pp) | Recall Local (%) | F1-Score Local (%) | Brier Local | Số lỗi / 423 | Ghi chú & Đánh giá |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Soft Voting (CB + XGB + LR)** *(Thử nghiệm)* | — | **96.45** | — | **96.45** | **96.48** | **0.0673** | **15** | Tổ hợp bù lỗi chéo & hiệu chuẩn tốt nhất |
| **CatBoost (Chính)** | **95.98** | **95.51** | **−0.47** | **95.51** | **95.53** | 0.0809 | **19** | Tái lập sát bài báo, mô hình gốc dẫn đầu |
| **XGBoost (Tuned)** *(Mở rộng)* | — | **95.51** | — | **95.51** | **95.55** | **0.0687** | **19** | GridSearchCV (`lr=0.1, depth=4, n=200`), Brier < CB |
| **XGBoost (HoTuAn)** *(Mở rộng)* | — | 94.56 | — | 94.56 | 94.61 | 0.0747 | 23 | Cấu hình mặc định (`lr=0.1, depth=6, n=100`) |
| **Random Forest** | 95.04 | 94.33 | −0.71 | 94.33 | 94.44 | 0.1286 | 24 | Bám sát bài báo, xác suất cây kém mịn hơn LR |
| **Logistic Regression** | 65.48 | 93.14 | **+27.66** | 93.14 | 93.10 | 0.1184 | 29 | Hội tụ khi `max_iter=2000` và scale Z-score |
| **KNN (Tuned — Đặng Đình Đức)** *(Mở rộng)* | 88.18 | **87.71** | −0.47 | **87.71** | **87.24** | 0.1833 | **52** | GridSearchCV (`manhattan, k=3, weights=distance`, CV=87.80%) |
| **KNN (Baseline Pipeline)** | 88.18 | 84.40 | −3.78 | 84.40 | 83.52 | 0.2484 | 66 | Khoảng cách Euclidean bị nhiễu bởi biến One-Hot |
| **Naive Bayes** | ⚠️ 94.07 | 52.25 | **−41.82** | 52.25 | 48.53 | 0.9152 | 202 | Vi phạm giả định độc lập & lỗi Typo bài báo |

### 2. Pipeline B — ANN Tối ưu Bayesian (Chử Đức Minh) & LR Đối chứng (`N = 528`, Stratified 75:25)

Thực nghiệm tái lập **Yagin et al. (2023)** (*Applied Sciences*): mạng ANN 3 tầng (`Dense(ReLU)` $\rightarrow$ `BatchNormalization` $\rightarrow$ `Softmax(7)`), tối ưu siêu tham số bằng Gaussian Process (`skopt.gp_minimize`, `n_calls=60` trên `trainForVal=1.266 / testForVal=317`) và đánh giá lặp **10 trials** (`seed 1..10`) trên `test` ($N=528$):

| Bộ đặc trưng | ANN Accuracy (TB $\pm$ SD) | ANN F1 (%) | ANN Spec (%) | ANN Brier | LR Accuracy (%) | LR Brier | Yagin et al. (Acc / Brier) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full (16 đặc trưng)** | 90.49% $\pm$ 0.54% | 90.46% | 98.44% | 0.1431 | **96.02%** | **0.0654** | 93.06% / 0.094 |
| **Chi-Square (Top 5)** | **75.68%** $\pm$ 0.83% | 75.71% | 96.00% | **0.3307** | 67.05% | 0.4285 | 89.04% / 0.147 |
| **Mutual Info (Top 5)** | **70.25%** $\pm$ 0.98% | 69.92% | 94.99% | **0.4067** | 58.14% | 0.5345 | 86.52% / 0.194 |
| **F-Classify (Top 5)** | **51.69%** $\pm$ 1.38% | 50.20% | 91.79% | **0.6405** | 34.66% | 0.7568 | 90.32% / 0.122 |

> *(Ghi chú: Không so trực tiếp trị số Brier với bài báo Yagin et al. 2023 vì bài báo không nêu rõ công thức Brier đa lớp có chia cho số lớp 7 hay không; Bảng 2 này dùng chung hàm `brier_multiclass` với Bảng 1 nên so sánh nội bộ giữa ANN, LR và các mô hình Pipeline A hoàn toàn nhất quán.)*

---

## 📈 Trực Quan Hóa Kết Quả Thực Nghiệm

Toàn bộ biểu đồ được tự động sinh và lưu tại [`results/figures/`](results/figures/):

| So sánh độ chính xác Pipeline A ($N=423$) | Ma trận nhầm lẫn CatBoost (95.51%) | Mức độ quan trọng của đặc trưng |
| :---: | :---: | :---: |
| ![Model Comparison](results/figures/model_comparison_extended.png) | ![Confusion Matrix](results/figures/confusion_matrix_catboost.png) | ![Feature Importance](results/figures/feature_importance_catboost.png) |
| *CatBoost & XGBoost Tuned dẫn đầu nhóm mô hình đơn (95.51%); Soft Voting đạt 96.45%* | *Phân loại xuất sắc cả 7 lớp, cực kỳ nhạy với béo phì nặng* | *Weight và Height chi phối mạnh nhất, kế đến FCVC, Age, Gender* |

| Hiệu chuẩn Brier Score Pipeline A | Pipeline B: ANN Bayes vs. LR (Acc & Brier) | Phản biện F-Classify (ANOVA F Thực tế) |
| :---: | :---: | :---: |
| ![Pipeline A Brier](results/figures/brier_comparison_pipelineA.png) | ![ANN vs LR](results/figures/ann_vs_lr_comparison.png) | ![F-Classify Critique](results/figures/f_classify_critique.png) |
| *Soft Voting (0.0673) & XGBoost Tuned (0.0687) hiệu chuẩn xác suất tốt nhất* | *LR vượt ANN ở Full (96.02%, Brier 0.0654); ANN vượt LR ở cả 3 bộ Top-5* | *5 biến F-Classify trong Yagin (đỏ) nằm ở nhóm có điểm F thấp nhất* |

---

## 🔍 Phân Tích Lỗi, Tương Quan Mô Hình & Phản Biện Luật BMI

### 1. Các mô hình thường sai ở đâu? (Error Analysis)
* **Điểm nghẽn chung ở ranh giới BMI = 25.0 (`Overweight_Level_I` $\leftrightarrow$ `Normal_Weight`):** Khi chỉ có `Weight` và `Height` rời rạc mà chưa có biến phi tuyến $BMI = W / H^2$, cả 3 mô hình mạnh nhất đều dồn phần lớn lỗi vào cặp liền kề này: chiếm **36.8%** lỗi của CatBoost (7/19 ca), **50.0%** lỗi của Random Forest (12/24 ca), **51.7%** lỗi của Logistic Regression (15/29 ca), và **43.5%** lỗi của XGBoost HoTuAn (10/23 ca).
* **Lỗi đặc thù của KNN (66 lỗi):** F1 lớp `Normal_Weight` tụt xuống **55.32%** (bị nhầm sang `Insufficient_Weight` 12 ca, `Overweight_Level_I` 8 ca...) do các biến One-Hot thói quen sinh hoạt làm loãng khoảng cách Euclidean.
* **Nghịch lý Naive Bayes (202 lỗi):** F1 ở 6 lớp đầu rất thấp (23%–54%), nhưng riêng **`Obesity_Type_III` đạt F1 = 99.22%** do nhóm béo phì nặng có đặc trưng đồng nhất và tách biệt hẳn về mặt phân phối.

### 2. Mức độ tương quan & Khả năng bù lỗi giữa các mô hình
* **Độ đồng thuận (Prediction Agreement):** `CatBoost` và `XGBoost Tuned` đồng thuận tới **96.69%** (chỉ khác nhau trên 14/423 mẫu — mỗi bên thắng đúng 7 mẫu). `CatBoost` với `Random Forest` đồng thuận **95.27%**.
* **Tương quan lỗi ($r_{\text{err}}$):** `CatBoost` $\leftrightarrow$ `XGBoost Tuned` có $r_{\text{err}} = 0.61$, `CatBoost` $\leftrightarrow$ `RandomForest` là $0.59$ (cùng họ cây nên hay sai chung các mẫu sát biên BMI). Trong khi đó, `Logistic Regression` có tương quan lỗi thấp hơn rõ rệt với nhóm cây ($r_{\text{err}} = 0.30$ với XGBoost và $0.39$ với CatBoost). Nhờ tính bổ trợ này, **Soft Voting (CatBoost + XGBoost + LogisticRegression)** giảm số lỗi từ 19 xuống chỉ còn **15 ca (96.45%)**.

| Tương quan đồng thuận dự đoán (%) & Tương quan lỗi ($r_{\text{err}}$) | Thí nghiệm Phản biện BMI (Ablation Study) |
| :---: | :---: |
| ![Correlation Heatmaps](results/figures/model_correlation_heatmaps.png) | ![BMI Ablation Study](results/figures/bmi_ablation_study.png) |

### 3. Tại sao có `Weight` & `Height` mà không dùng công thức BMI luôn? (Ablation Study)
Nhóm thực hiện kiểm chứng trực tiếp bằng thực nghiệm đối chứng (chi tiết tại [`results/bmi_ablation_results.csv`](results/bmi_ablation_results.csv)):

| Kịch bản thử nghiệm | Phạm vi đánh giá | Accuracy (%) | F1-Score (%) | Số mẫu sai | Ý nghĩa khoa học |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **CatBoost (Bỏ `Weight` & `Height`)** | Test ($N=423$) | **82.98** | 82.96 | 72 | Chỉ dùng 14 biến thói quen/tuổi/giới tính vẫn dự báo rất tốt (random = 14.3%) |
| **Luật cứng BMI WHO ($W/H^2$)** | Full ($N=2111$) | **91.95** | 91.90 | 170 | **Thua CatBoost!** Do SMOTE nội suy tuyến tính làm phi tuyến ngưỡng BMI (sót 56 ca Type III có BMI < 40) |
| **CatBoost (Pipeline chuẩn)** | Test ($N=423$) | **95.51** | 95.53 | 19 | Tự động bù đắp độ lệch biên nhờ học kết hợp tín hiệu hành vi |
| **CatBoost (+ Cột `BMI` tường minh)** | Test ($N=423$) | **98.82** | 98.82 | 5 | Xác nhận khi cung cấp đặc trưng phi tuyến tường minh, hiệu năng đạt gần tuyệt đối |

---

## 🔬 Các Phát Hiện & Phản Biện Khoa Học Từ Hai Bài Báo Gốc

1. **Phát hiện lỗi đánh máy (Typo) toán học ở Naive Bayes (Maulana et al., 2024):**
   * Trong bài báo gốc Table 4, mô hình Naive Bayes được ghi nhận có *Weighted Recall = 64.07%* nhưng *Accuracy = 94.07%*.
   * Về mặt toán học trong phân loại đa lớp có trọng số, công thức tính $\text{Weighted Recall}$ đồng nhất tuyệt đối với $\text{Accuracy}$. Do đó, tác giả bài báo đã mắc lỗi đánh máy (gõ nhầm số `6` thành `9`), và độ chính xác thực tế chỉ đạt ~52%–64%.
2. **Giải mã nghịch lý Logistic Regression (93.14% vs. 65.48%):**
   * Lớp `LogisticRegression` của Scikit-learn có giá trị mặc định `max_iter=100`, không đủ để thuật toán L-BFGS hội tụ trên dữ liệu 27 chiều. Khi chuẩn hóa Z-score và đặt `max_iter=2000`–`5000`, Logistic Regression hội tụ hoàn toàn đạt **93.14%** (Pipeline A) và **96.02%** (Pipeline B).
3. **Phản biện kết luận `F-Classify` trong Yagin et al. (2023):**
   * 5 biến `F-Classify` trong Bảng 5 bài báo (`FAF, CALC, TUE, FAVC, FCVC`) thực chất là 5 biến có điểm thống kê ANOVA F **thấp nhất**; khi tính lại `SelectKBest(f_classif)` trên `train_for_val` ([`results/feature_selection_scores.csv`](results/feature_selection_scores.csv)), `Weight` đứng đầu (**1152.66**), còn `TUE` (3.79) và `FAF` (13.20) ở cuối bảng. Việc loại cả `Weight` lẫn `Height` khiến ANN tụt xuống **51.69%** và LR xuống **34.66%**.
4. **Hiệu chuẩn xác suất (Multiclass Brier Score):**
   * Trên Pipeline A, **Soft Voting** đạt Brier tốt nhất (**0.0673**); dù cùng Accuracy **95.51%**, **XGBoost Tuned** (**0.0687**) hiệu chuẩn tốt hơn **CatBoost** (**0.0809**), và **Logistic Regression** (**0.1184**) hiệu chuẩn tốt hơn **Random Forest** (**0.1286**).
   * Trên Pipeline B, LR có Brier tốt hơn ANN trên bộ Full (**0.0654** vs. **0.1431**), nhưng trên cả 3 bộ rút gọn Top-5, ANN luôn đạt Brier thấp hơn LR (**0.3307** vs. 0.4285; **0.4067** vs. 0.5345; **0.6405** vs. 0.7568).

> Chi tiết luận cứ toán học và mã nguồn phân tích được trình bày tại [`Sản phẩm 2 PDF`](Sản%20phẩm%202%20-%20Báo%20cáo%20phần%20Thực%20nghiệm.pdf) và [`reports/ket_luan_sau_khi_thuc_nghiem_tu_bai_bao_nay.md`](reports/ket_luan_sau_khi_thuc_nghiem_tu_bai_bao_nay.md).

---

## 🧩 Chi Tiết Triển Khai Bổ Sung (Pipeline B, XGBoost & KNN Tuned)

<details>
<summary><b>1. Chi tiết mã nguồn & cấu hình tối ưu nhánh ANN + Bayesian (Yagin et al., 2023) — Click để xem</b></summary>

* Siêu tham số tối ưu Gaussian Process (`n_calls=60`) trên `testForVal` ($N=317$) lưu tại [`results/bayes_best_params.json`](results/bayes_best_params.json); 10 trials đánh giá trên `test` ($N=528$) lưu tại [`results/ann_summary.csv`](results/ann_summary.csv) và [`results/lr_results.csv`](results/lr_results.csv).
* Mã nguồn hợp nhất trên `main`: [`src/select_features.py`](src/select_features.py), [`src/lr_baseline.py`](src/lr_baseline.py), [`src/ann_model.py`](src/ann_model.py), [`src/bayes_search.py`](src/bayes_search.py), [`src/run_trials.py`](src/run_trials.py), [`src/metrics_ann.py`](src/metrics_ann.py), [`src/benchmark_ann.py`](src/benchmark_ann.py), [`src/check_ann.py`](src/check_ann.py).
</details>

<details>
<summary><b>2. Thử nghiệm đối chứng XGBoost (HoTuAn) & KNN Tuned (Đặng Đình Đức) — Click để xem</b></summary>

* Đã chuẩn hóa script của HoTuAn từ nhánh `xgboost` vào [`src/train_xgboost.py`](src/train_xgboost.py) sử dụng chung pipeline [`src/preprocess.py`](src/preprocess.py) và [`src/evaluate.py`](src/evaluate.py) (`XGBoost_HoTuAn`: **94.56%** / Brier **0.0747**, `XGBoost_Tuned`: **95.51%** / Brier **0.0687**).
* Đã tích hợp và hợp nhất module KNN của Đặng Đình Đức ([`src/train_knn.py`](src/train_knn.py), [`results/knn_results.csv`](results/knn_results.csv)) vào bảng so sánh mở rộng [`results/extended_comparison.csv`](results/extended_comparison.csv) (`KNN_Tuned`: **87.71%** / Brier **0.1833**, CV **87.80%**).
</details>

---

## 👥 Nhóm Tác Giả & Phân Công (Authors & Affiliations)

**Nhóm 1 — Môn học Trí tuệ Nhân tạo (Research Track)**  
*Khoa Công nghệ Thông tin, Trường Đại học Công nghệ — Đại học Quốc gia Hà Nội (VNU-UET)*

* **Thành viên nhóm:** Nhóm 1 ([`@hai-dep-try`](https://github.com/hai-dep-try) — Ninh Đức Hải, [`@chử minh`](https://github.com/chuducminnh) — Chử Đức Minh, [`@HoTuAn2007`](https://github.com/HoTuAn2007) — Hồ Tú An, [`@Ducci1337`](https://github.com/Ducci1337) Đặng Đình Đức )
* **Phân công nghiên cứu:**
  * **Ninh Đức Hải:** Xây dựng kiến trúc repo & pipeline tiền xử lý, tái lập **CatBoost & 4 baseline** (Maulana et al., 2024), chuẩn hóa **XGBoost**, **Soft Voting**, **BMI Ablation**, phân tích tương quan lỗi, phản biện toán học Naive Bayes/LR,hỗ trợ chuyển các báo cáo sản phẩm 1 và sản phẩm 2 sang LaTeX.
  * **Chử Đức Minh:** Khảo sát & triển khai mạng **ANN 3 tầng + Bayesian Optimization** và đối chứng **Logistic Regression** (Yagin et al., 2023), hoàn thiện 10-trial metrics & phản biện `F-Classify`, biên soạn khảo sát ban đầu (Sản phẩm 2).
  * **Hồ Tú An:** Biên soạn khảo sát ban đầu (Sản phẩm 1), thử nghiệm **XGBoost** (`HoTuAn` params), tham gia tinh chỉnh `prepare()` và chạy **Bayesian Optimization** cho 3 bộ Top-5, chuẩn bị phần slide thuyết trình.
  * **Đặng Đình Đức:** Xây dựng, tinh chỉnh `GridSearchCV` 5-Fold cho mô hình **KNN Tuned** (`manhattan, k=3, distance`, đạt **87.71%**) và xuất bộ kết quả chuẩn hóa, bổ sung thêm lý thuyết các mô hình vào sản phẩm 2, biên soạn sản phẩm 3. 

---

## 📖 Tài Liệu Tham Chiếu (References)

1. **Maulana, A., Afidh, R. P. F., Maulydia, N. B., Idroes, G. M., & Rahimah, S. (2024).** *Predicting Obesity Levels with High Accuracy: Insights from a CatBoost Machine Learning Model*. Infolitika Journal of Data Science, 2(1), 17–27. [DOI: 10.60084/ijds.v2i1.195](https://doi.org/10.60084/ijds.v2i1.195).
2. **Yagin, F. H., Gülü, M., Gormez, Y., Castañeda-Babarro, A., Colak, C., Greco, G., Fischetti, F., & Cataldi, S. (2023).** *Estimation of Obesity Levels with a Trained Neural Network Approach optimized by the Bayesian Technique*. Applied Sciences, 13(6), 3875. [DOI: 10.3390/app13063875](https://doi.org/10.3390/app13063875).
3. **Palechor, F. M., & de la Hoz Manotas, A. (2019).** *Dataset for estimation of obesity levels based on eating habits and physical condition in individuals from Colombia, Peru and Mexico*. Data in Brief, 25, 104344. [DOI: 10.1016/j.dib.2019.104344](https://doi.org/10.1016/j.dib.2019.104344).

---

## 🤖 Tuyên Bố Minh Bạch Sử Dụng AI (Statement of AI Use)

Theo đúng quy định tại Mục II đề tài nghiên cứu giữa kỳ môn Trí tuệ Nhân tạo:
* Toàn bộ mã nguồn, thiết kế thực nghiệm, quá trình phân tích số liệu và các phát hiện phản biện khoa học trong dự án này do các thành viên trong nhóm trực tiếp xây dựng, kiểm chứng và chịu trách nhiệm học thuật.
* Các công cụ AI (như Claude, ChatGPT) chỉ được sử dụng với vai trò trợ lý hỗ trợ tra cứu cú pháp thư viện, gợi ý định dạng Markdown/LaTeX và rà soát lỗi chính tả.
* Mọi tương tác chuyên môn với công cụ AI đều được nhóm ghi chép đầy đủ, minh bạch tại thư mục [`ai_log/`](ai_log/) (Sản phẩm 3).
