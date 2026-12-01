# Nhật Ký Sử Dụng AI — Phiên AI-005

* **Mã nhật ký:** `AI-005`
* **Thời gian:** 01/12/2026
* **Công cụ AI:** Antigravity
* **Người thực hiện:** Nhóm 1 — Môn học Trí tuệ Nhân tạo (Research Track)

---

### 1. Mục đích
1. Thống nhất tính **Brier Score đa lớp** ($\frac{1}{N}\sum_{i=1}^{N}\sum_{c=1}^{7}(p_{ic}-y_{ic})^2$, không chia 7) cho toàn bộ 9 mô hình của **Pipeline A** (`CatBoost`, `XGBoost Tuned/HoTuAn`, `RandomForest`, `LogisticRegression`, `KNN Tuned`, `KNN`, `NaiveBayes`, `SoftVoting_CB_XGB_LR`) nhằm đồng bộ hóa chỉ số hiệu chuẩn xác suất với **Pipeline B** (ANN tối ưu Bayesian & LR).
2. Vẽ bổ sung biểu đồ hiệu chuẩn xác suất cho Pipeline A (`results/figures/brier_comparison_pipelineA.png`).
3. Nâng cấp `README.md` đưa bảng kết quả **Pipeline B (ANN + Bayesian — Chử Đức Minh)** và cột `Brier Score` của cả hai pipeline lên mục kết quả chính cùng đầy đủ biểu đồ trực quan, đồng thời cập nhật và biên dịch lại **Sản phẩm 1 & 2** bằng LuaLaTeX.

---

### 2. Prompt chính từ nhóm
> "ơ sao bảng readme trên github tôi chưa thấy model ann bayes của chử minh chúng ta bị thiếu gì à"
>
> "bạn kiểm tra xem chúng ta có đề cập đến điểm brier ở đâu không và tại sao lại tôi ko thấy metric này vậy"
>
> "oke làm theo phương án 2 đi"

---

### 3. Tóm tắt nội dung thực hiện & kiểm chứng
1. **Bổ sung Brier Score đa lớp vào khung đánh giá ([`src/evaluate.py`](../src/evaluate.py) & [`src/analyze_models.py`](../src/analyze_models.py)):**
   * Thêm hàm `compute_brier_multiclass(y_true, y_proba, classes=None)` vào `src/evaluate.py` (cùng công thức với `brier_multiclass` trong `src/lr_baseline.py`).
   * Tích hợp tính `brier` trên `predict_proba` trong `src/analyze_models.py` và chạy lại `python -m src.analyze_models` cập nhật [`results/extended_comparison.csv`](../results/extended_comparison.csv): `SoftVoting` (**0.0673**), `XGBoost_Tuned` (**0.0687**), `XGBoost_HoTuAn` (0.0747), `CatBoost` (0.0809), `LogisticRegression` (0.1184), `RandomForest` (0.1286), `KNN_Tuned` (0.1833), `KNN` (0.2484), `NaiveBayes` (0.9152).
2. **Trực quan hóa & Đồng bộ Tài liệu:**
   * Thêm hàm `plot_pipeline_a_brier()` vào `src/plot_paper_figures.py`, sinh [`results/figures/brier_comparison_pipelineA.png`](../results/figures/brier_comparison_pipelineA.png) và kiểm tra trực quan không bị cắt chữ.
   * Cập nhật `README.md` (tách rõ Bảng 1 Pipeline A và Bảng 2 Pipeline B ngay tại mục Kết quả chính, cập nhật sơ đồ Mermaid 2 nhánh song song, bổ sung cột Brier và hàng biểu đồ thứ 2).
   * Cập nhật `paper_latex/main.tex` (thêm cột Brier vào Bảng 2, chèn hình `brier_comparison_pipelineA.png` và mục phân tích Brier đa lớp `4.5`) cùng `paper_latex/sp1_khao_sat.tex`, biên dịch lại bằng `lualatex` + `bibtex` và cập nhật hai bản PDF ở thư mục gốc repo.
