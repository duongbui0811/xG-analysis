# Contextual xG: XGBoost + Calibration + SHAP

**Decoding Contextual Expected Goals (xG): An End-to-End Visual Investigation of Shot Conversion Dynamics Using Gradient Boosted Trees (XGBoost) and SHAP**

Mô hình xác suất ghi bàn (xG) cho từng cú sút ở 5 giải hàng đầu châu Âu, giai đoạn 2012–2017. Mô hình dùng vị trí sút và bối cảnh trận đấu (tỷ số, phản công, bộ phận dứt điểm, …). Kết quả được hiệu chỉnh xác suất, giải thích bằng SHAP, và dùng để đánh giá lại khả năng dứt điểm của cầu thủ và đội.

| Câu hỏi | Nội dung | Ở đâu |
|---|---|---|
| **RQ1** | Phân bố cú sút và tỷ lệ chuyển hóa theo vùng sút; khác biệt theo match state, phản công, bộ phận dứt điểm | Bước 3 · `notebook/02_eda_rq1.ipynb` |
| **RQ2** | XGBoost ước lượng xG tốt đến đâu, xác suất có đáng tin (calibration) không | Bước 5–6 · `notebook/03_modeling_rq2.ipynb` |
| **RQ3** | SHAP: yếu tố và tương tác nào chi phối xG; xG đánh giá lại hiệu suất dứt điểm thế nào | Bước 7–8 · `notebook/04_shap_finishing_rq3.ipynb` |

---

## 1. Dữ liệu

[Kaggle: Football Events](https://www.kaggle.com/datasets/secareanualin/football-events). Đặt 3 file vào `data/raw/` (không sửa các file này):

```
data/raw/events.csv       # ~941k sự kiện trong trận
data/raw/ginf.csv         # thông tin trận (giải, mùa, tỷ số cuối)
data/raw/dictionary.txt   # bảng mã
```

Sau khi lọc (bước 2.2–2.3), tập mô hình gồm **219.801 cú sút từ 9.049 trận**, không tính penalty, đá phạt trực tiếp và phản lưới nhà. Mọi số liệu xG trong dự án là **non-penalty**.

## 2. Cài đặt

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Đã chạy với Python 3.12.6, pandas 2.3.1, scikit-learn 1.7.1, xgboost 3.1.3, optuna 5.1.0, shap 0.54.1.

## 3. Chạy

```bash
python run_all.py                 # toàn bộ pipeline; lần đầu sẽ tuning Optuna (~12 phút), các lần sau chạy tiếp từ models/optuna_xgb.db
python run_all.py --fresh         # xóa study Optuna -> tuning lại từ đầu (~20 phút trên laptop)
python run_all.py --from 6        # chạy từ một bước (các bước trước phải đã có kết quả)
python run_all.py --notebooks     # chạy lại cả 5 notebook ở cuối
python -m pytest -q               # 28 test
python -m src.quality             # quality gates -> report/tables/quality_gates.csv
```

Mỗi bước cũng có thể chạy riêng: `python -m src.models.xgb_model` (bước 5), `python -m src.evaluate` (6), `python -m src.explain` (7), `python -m src.finishing` (8).

**Tái lập:** `RANDOM_STATE = 42` cho mọi thành phần ngẫu nhiên (GroupKFold, Optuna TPE, XGBoost, bootstrap, mô phỏng). Mọi tham số nằm trong `config.yaml`. Chạy lại từ đầu cho ra đúng các bảng cũ (gate 6b, xem mục 6).

## 4. Pipeline

```
[2.1] Đọc + audit        events.csv + ginf.csv → kiểm tra mã, thiếu dữ liệu, số bàn khớp tỷ số cuối
   │
[2.2-2.3] Bảng cú sút    lọc cú sút thật · match state (tỷ số TRƯỚC cú sút) · bối cảnh · leakage guard
   │                     bỏ 25 trận mà số bàn từ sự kiện không khớp tỷ số cuối
[2.4] Chia dữ liệu       train 2012–2015 · calib 2016 · test 2017 (theo mùa)
   │                     + GroupKFold(5) theo trận trên train
[3]   EDA (RQ1)          tỷ lệ theo vùng/bối cảnh, CI Wilson, chi², chuẩn hóa theo vùng, odds ratio
   │
[5]   Mô hình (RQ2)      hằng số → Logistic (location) → Logistic (đủ feature) → XGBoost
   │                     Optuna 60 trial, tối ưu log loss, không cân bằng lại lớp
[6]   Calibration (RQ2)  raw / Platt / Isotonic, chọn bằng CV trong tập calib → đánh giá trên test,
   │                     bootstrap 1000 lần theo trận
[7]   SHAP (RQ3)         TreeSHAP + interaction values trên test
   │
[8]   Finishing (RQ3)    xG out-of-fold toàn bộ 6 mùa → goals − xG cho cầu thủ/đội,
   │                     bootstrap, FDR, mô phỏng không kỹ năng, độ bền giữa các mùa
[10]  Số liệu bài báo    src/report_numbers.py → report/ieee/{numbers.tex, tab_*.tex} (macro LaTeX sinh từ CSV)
   │
[9]   Quality gates      src/quality.py (chạy cuối cùng)
```

**9 feature của mô hình:** `location`, `bodypart`, `situation`, `assist_method`, `match_state`, `league` (categorical gốc của XGBoost); `fast_break`, `is_home` (nhị phân); `time` (số).
**Không bao giờ dùng** `shot_place`, `shot_outcome`, `text`, `player2`. Đây là thông tin sau cú sút, tức leakage; điều này được kiểm tra trong test và quality gate.

## 5. Cấu trúc thư mục

```
config.yaml                 tham số (split, features, tuning, calibration, bootstrap, finishing)
run_all.py                  chạy toàn bộ pipeline + quality gates
src/
  config.py                 đọc config.yaml, PATHS, RANDOM_STATE
  codebook.py               bảng mã (đối chiếu với dictionary.txt)
  data_loader.py            bước 2.1: đọc, merge, audit
  features.py               bước 2.2–2.3: lọc cú sút, match state, bối cảnh, leakage guard
  split.py                  bước 2.4: chia theo mùa + GroupKFold theo trận
  eda.py, viz.py            bước 3 (RQ1) + style hình dùng chung + sơ đồ vùng sút
  models/
    common.py               ma trận thiết kế (categorical với level cố định), vòng lặp CV
    baseline.py             hằng số, Logistic
    xgb_model.py            bước 5: Optuna, XGBoost, phân tích độ nhạy
    calibrate.py            Platt / Isotonic, chọn calibrator, predict_xg()
    plots*.py               hình của bước 5–8
  evaluate.py               bước 6: metric, ECE, slope/intercept, bootstrap theo trận, reliability
  explain.py                bước 7: TreeSHAP, interaction, waterfall
  finishing.py              bước 8: goals − xG, bootstrap, FDR, mô phỏng, độ bền
  quality.py                bước 9: quality gates + so sánh tái lập
  report_numbers.py         bước 10: macro LaTeX + bảng từ CSV, kiểm tra gate 6a
tests/                      28 test: leakage, match state, mô hình, SHAP, finishing
notebook/                   00 xem dữ liệu · 01 audit · 02 EDA (RQ1) · 03 mô hình (RQ2) · 04 SHAP + finishing (RQ3)
models/                     mô hình cuối: xgb_raw.json, xgb_params.json, logreg.pkl, 2 calibrator
data/raw/                   đặt dữ liệu Kaggle vào đây (không kèm trong repo)
data/interim, data/processed   # sinh ra bởi run_all.py (không kèm trong repo)
report/tables/*.csv         MỌI con số của báo cáo được đọc từ đây
report/figures/*.png        rq0_* (dữ liệu, pipeline) · rq1_* · rq2_* · rq3_*
```

Bài báo IEEE và slide không kèm trong repo. `run_all.py` vẫn sinh các file số liệu cho chúng (`report/ieee/`, `report/slide/`) ở máy cục bộ; các thư mục này nằm trong `.gitignore`.

## 6. Quality gates (`report/tables/quality_gates.csv`)

| Gate | Kiểm tra | Kết quả |
|---|---|---|
| 1a–1d | Không có cột leakage trong feature và trong bảng đã lưu; mỗi trận chỉ thuộc 1 tập; các mùa không chồng lấn | PASS |
| 2a–2b | Match state: 3 trận kiểm tra tay; khớp với tỷ số trong bình luận ở 99,89% bàn thắng (trên các trận được giữ lại) | PASS |
| 3a–3d | AUC test 0,780 (trong khoảng 0,75–0,82, < 0,90); CI của calibration slope chứa 1; ECE < 0,01 | PASS |
| 4a | Tổng xG so với tổng bàn trên test: −5,2% (ngưỡng 3%) | **FAIL, giới hạn đã biết** |
| 4b–4c | Out-of-fold toàn bộ 6 mùa: +0,01%; độ lệch chuẩn theo giải × mùa 4,3% → nửa mùa lệch 5% vẫn nằm trong biến động bình thường giữa các mùa | PASS / INFO |
| 5a–5b | Không cân bằng lại lớp; toàn bộ test pass | PASS |
| 6a | Mọi con số trong bài báo (`report/ieee/main.tex`) được sinh từ CSV (`src/report_numbers.py`). Gate tự bỏ qua khi không có `main.tex` | PASS: 217 macro, 0 con số gõ tay |
| 6b | Chạy lại từ đầu (`run_all.py --fresh`, kể cả tuning lại Optuna) cho ra đúng các bảng cũ | **PASS**: 58/58 bảng giống hệt; mô hình, parquet và SHAP giống từng byte/giá trị (16,5 phút) |

## 7. Kết quả chính (chi tiết trong `report/tables/` và các notebook)

- **RQ1:** vị trí sút chi phối tỷ lệ ghi bàn.
  - Tỷ lệ ghi bàn: 1–3% từ ngoài vòng cấm hoặc xa hơn; 15% ở giữa vòng cấm; 50% ở cự ly rất gần.
  - 40% số cú sút được thực hiện từ ngoài vòng cấm.
  - Sau khi kiểm soát vị trí, bộ phận dứt điểm và phản công: đang dẫn so với hòa có odds ratio 1,30; bị dẫn so với hòa là 0,92.
- **RQ2:**
  - XGBoost trên test: log loss 0,2676, AUC 0,780, ECE 0,006, calibration slope 1,03.
  - Tốt hơn Logistic một chút nhưng có ý nghĩa thống kê (log loss −0,0008, CI loại 0).
  - Không cần calibration thêm: Platt không cải thiện, Isotonic làm kém đi.
- **RQ3:**
  - Hình học cú sút (location + bodypart) chiếm 67,7% tổng mean |SHAP|, áp lực trận đấu chiếm 10,6%. Tương tác chiếm khoảng 25%, chủ yếu location × assist và location × bodypart.
  - 88% cầu thủ dứt điểm đúng như xG. Chỉ 9 cầu thủ vượt xG có ý nghĩa sau FDR (Messi +49).
  - Dứt điểm vượt xG kém bền vững giữa các mùa (r = 0,09), còn chất lượng vị trí sút thì rất bền (r = 0,71).

## 8. Giới hạn

- Không có tọa độ chính xác: `location` chỉ là 13 vùng. Không có thông tin thủ môn hay vị trí hậu vệ.
- Mùa test 2016/17 chỉ có nửa mùa; tổng xG thấp hơn tổng bàn 5,2% (gate 4a).
- `goals − xG` gộp cả kỹ năng, may mắn và các biến mô hình không có.
- Mọi kết quả là liên hệ, không phải nhân quả. Ví dụ: tác động của match state có thể lẫn với sức mạnh của đội.
