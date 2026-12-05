# ARCHITECTURE

---

## 1. Cấu trúc thư mục

```
project/
├── data/
│   ├── raw/<dataset>/               # file gốc tải về, không sửa
│   └── processed/<dataset>/         # train.csv, dev.csv, test.csv, meta.json
├── src/
│   ├── config.py                    # Config, PRESETS, parse_args
│   ├── preprocess.py                # load_* riêng từng dataset + chuẩn hóa chung
│   ├── data.py                      # đọc CSV chuẩn, tokenizer, collate, sampler, DataLoader
│   ├── model.py                     # encoder + pooling + head phân loại + head chiếu
│   ├── losses.py                    # CE, SupCon (3 dạng), thống kê positive, self_test()
│   ├── results.py                   # metric, thống kê embedding, ghi summary/history
│   ├── train.py                     # vòng lặp huấn luyện, run_one(), main()
│   └── baseline_ml.py               # TF-IDF + LR/SVM, ghi cùng schema với train.py
├── requirements.txt
└── README.md

# sinh ra khi chạy (đưa vào .gitignore):
results/
├── summary.csv                      # mỗi run một dòng: mọi số liệu báo cáo
├── history.csv                      # mỗi (run, epoch) một dòng
└── runs/<run_id>/                   # config.json, preds.csv, embeddings.npz
```

Quy ước import: chạy từ thư mục gốc bằng `python src/train.py ...`, các file trong `src/` import nhau theo tên phẳng (`from config import Config`). Không đóng gói thành package.

Quan trọng: `preprocess.py` làm mọi thứ *trước khi có CSV chuẩn* và chỉ chạy một lần. `data.py` làm mọi thứ *từ CSV chuẩn trở đi* và chạy mỗi lần huấn luyện.

---

## 2. Luồng tổng thể

```
OFFLINE (một lần)
  data/raw ──preprocess.py──▶ data/processed/<ds>/{train,dev,test}.csv + meta.json

ONLINE (mỗi run, train.py: run_one(cfg))
  Config ─▶ set_seed
         ─▶ data.py: tokenizer, DataLoader, class_weights, meta
         ─▶ model.py: SCLClassifier
         ─▶ for epoch:
               train_one_epoch:  batch ─▶ nhân V view ─▶ model ─▶ {logits, z}
                                 ─▶ losses.py (CE, SupCon) ─▶ backward ─▶ step
               evaluate(dev) ─▶ results.compute_metrics ─▶ history, early stopping
         ─▶ nạp lại best ─▶ evaluate(test hoặc dev) ─▶ metric + thống kê embedding
         ─▶ results.py: ghi runs/<run_id>/, history.csv, summary.csv (cuối cùng)

BASELINE (baseline_ml.py) ─▶ cùng CSV chuẩn ─▶ cùng summary.csv

SAU NÀY (notebook, ngoài khung): đọc summary.csv, history.csv, preds.csv, embeddings.npz
```

---

## 3. Hợp đồng dữ liệu

### 3.1 CSV chuẩn (`data/processed/<ds>/{train,dev,test}.csv`)

| Cột | Kiểu | Ý nghĩa |
|---|---|---|
| `id` | int/str | Định danh ổn định, dùng để nối với `preds.csv` |
| `text` | str | Văn bản đã chuẩn hóa (NFC, URL, mention, ký tự lặp, khoảng trắng) |
| `text_seg` | str | Văn bản đã tách từ (chỉ cần khi dùng PhoBERT) |
| `label` | int | `0..C-1`, theo thứ tự `label_names` trong `meta.json` |

### 3.2 `meta.json`

Nguồn thông tin duy nhất về dataset.

```json
{
  "name": "vsmec",
  "task": "emotion_7",
  "num_labels": 7,
  "label_names": ["Enjoyment", "Disgust", "Sadness", "Fear", "Anger", "Surprise", "Other"],
  "sizes": {"train": 5548, "dev": 686, "test": 693},
  "train_label_counts": {"Enjoyment": 0, "Disgust": 0},
  "imbalance_ratio": 0.0,
  "text_len_words": {"mean": 0.0, "p95": 0, "p99": 0},
  "leakage_exact_dupes": {"train_test": 0, "train_dev": 0, "dev_test": 0},
  "preprocess": {"segmented": true, "keep_emoji": true}
}
```

Các con số trên chỉ minh họa cấu trúc; số thật do `preprocess.py` điền.

---

## 4. Các module

### 4.1 `config.py`

**Trách nhiệm**: mọi tham số của một run nằm ở đây. Không file nào khác có hằng số "ngầm".

**Quy tắc ghi đè** (ưu tiên tăng dần): mặc định của `Config` → preset (`--exp`) → tham số dòng lệnh.

**`run_id`** tự sinh từ `dataset`, `backbone`, `exp`, các tham số bị ghi đè và `seed`. Ví dụ `--exp ce_scl --tau 0.1` cho `vsmec__phobert-base__ce_scl[tau=0.1]__seed42`. Nhờ vậy chạy lưới không phải đặt tên và không bị trùng.

**Các trường của `Config`**

| Nhóm | Trường (mặc định) |
|---|---|
| Định danh | `dataset` (`vsmec`), `exp` (`ce`, tên preset), `seed` (42), `tag` (tự sinh) |
| Dữ liệu | `data_dir` (`data/processed`), `text_col` (`auto`), `max_length` (128; PhoBERT giới hạn khoảng 256), `batch_size` (32, số mẫu gốc B chưa nhân view), `sampler` (`random`/`balanced`), `classes_per_batch` K (4), `samples_per_class` M (8) |
| Mô hình | `backbone` (`vinai/phobert-base`), `pooling` (`cls`/`mean`), `feature_mode` (`proj_head`/`logits`/`pooled`), `proj_dim` (128), `dropout` (0.1) |
| Loss | `alpha` (0.0 = CE thuần), `tau` (0.1), `num_views` V (1), `scl_form` (`out`/`in`/`neg_only`), `class_weight` (bật), `l2_logits_ce` (tắt) |
| Tối ưu | `lr` (2e-5), `weight_decay` (0.01), `warmup_ratio` (0.1), `epochs` (10), `patience` (3), `grad_clip` (1.0), `fp16` (bật) |
| Đầu ra | `output_dir` (`results`), `eval_test` (bật; tắt cho run tuning), `save_embeddings` (bật) |

**Preset** (mỗi preset chỉ ghi đè vài trường)

| `exp` | Ghi đè | Vai trò |
|---|---|---|
| `ce` | `alpha=0`, V=1 | baseline |
| `ce_multiview` | `alpha=0`, V=2 | đối chứng ngân sách tính toán |
| `ce_l2logits` | `alpha=0`, V=1, `l2_logits_ce` | đối chứng logits chuẩn hóa |
| `ce_scl` | `alpha=0.5`, V=2 | phương pháp chính (`alpha` chỉ là điểm xuất phát, tune trên dev) |
| `scl_pooled` | `alpha=0.5`, V=2, `feature_mode=pooled` | đối chứng projection head |
| `scl_logits` | `alpha=0.5`, V=2, `feature_mode=logits` | SCL trên logits |
| `scl_negonly` | `alpha=0.5`, V=2, `scl_form=neg_only` | ablation dạng loss |

**Hàm**

- `parse_args` trả `(cfg, seeds)`; `--seeds 42 43 44` để chạy nhiều seed.
- `validate`: kiểm tra giá trị các trường lựa chọn; với `sampler=balanced` yêu cầu K không vượt số lớp C và `batch_size = K·M`; cảnh báo khi `alpha>0` mà V=1.

**Tham số ghi đè luôn vào `tag`**, kể cả `eval_test=False`. Vì thế run tuning (`eval_test=False`) và run chính thức có `run_id` khác nhau và không chặn nhau.

---

### 4.2 `preprocess.py`

**Trách nhiệm**: biến file raw của từng dataset thành CSV chuẩn + `meta.json`. Chạy một lần: `python src/preprocess.py --dataset vsmec --segment`.

**Chia việc**

| Riêng từng dataset (`load_*`) | Dùng chung |
|---|---|
| Đọc file raw (txt/xlsx/csv), đổi tên cột | `clean_text` |
| Chọn nhiệm vụ (VSFC: sentiment hay topic) | `standardize`: mã hóa nhãn, kiểm tra rò rỉ, tách dev nếu thiếu |
| Gán split | `segment`: sinh `text_seg` |
| | `write_outputs`: ghi 3 CSV + `meta.json` |

**Hợp đồng của `load_*`**: trả `DataFrame` có đúng 3 cột `text`, `label_name`, `split` (`"train"|"dev"|"test"`). Mọi khác biệt giữa dataset bị chặn ở đây.

**Hàm**

| Hàm | Việc |
|---|---|
| `clean_text` | NFC; URL → `http`; mention → `@user`; gộp chữ cái lặp (không đụng số); gộp khoảng trắng. Giữ hay đổi emoji: cần quyết định (tex khuyến nghị giữ với nhãn cảm xúc) |
| `load_vsmec`, `load_vsfc_sentiment` | đọc file raw; kiểm tra định dạng, tên cột thật khi đã tải dữ liệu |
| `standardize` | làm sạch, bỏ dòng rỗng ở train/dev và in số dòng bỏ (test mất dòng thì báo lỗi), mã hóa nhãn theo thứ tự cố định, tách dev một lần (stratified, seed cố định) nếu thiếu, gán `id` |
| `leakage_report` | đếm câu trùng chính xác giữa các split; chỉ báo cáo, không xóa |
| `segment` | sinh `text_seg` (`py_vncorenlp` cần Java, hoặc `underthesea`) |
| `write_outputs` | ghi 3 CSV (`id`, `text`, `text_seg`, `label`) và `meta.json` (mục 3.2) |

`LOADERS` là dict ánh xạ tên dataset sang hàm `load_*`.

**Thêm dataset mới** chỉ cần `load_xxx` + một dòng trong `LOADERS`. Pipeline phía sau không sửa gì.

---

### 4.3 `data.py`

**Trách nhiệm**: từ CSV chuẩn đến DataLoader. Không biết gì về từng dataset cụ thể, mọi thứ đọc từ CSV và `meta.json`.

| Hàm | Nhận | Trả |
|---|---|---|
| `load_meta(cfg)` | `cfg` | dict meta |
| `resolve_text_col(cfg, df)` | `cfg`, DataFrame | tên cột (`text`/`text_seg`) |
| `make_collate_fn(tokenizer, max_length)` | tokenizer | hàm gom batch |
| `compute_class_weights(labels, C)` | nhãn train | tensor `[C]`, `w_c = N / (C·N_c)` |
| `BalancedBatchSampler` | nhãn train, K, M, seed | sinh các list chỉ số |
| `build_dataloaders(cfg, tokenizer)` | `cfg`, tokenizer | dict (xem dưới) |
| `suggest_max_length(texts, tokenizer, pct)` | danh sách chuỗi | số nguyên (dùng để chọn `max_length`, gọi tay) |

**Batch mà collate trả về**: `input_ids [B,T]`, `attention_mask [B,T]`, `labels [B]`, `idx [B]` (chỉ số dòng trong split, để nối với `id` khi ghi `preds.csv`).

**Thiết kế**

- Padding động theo batch, truncation tại `max_length`.
- `resolve_text_col` với `auto`: `text_seg` nếu backbone là PhoBERT, ngược lại `text`.
- `BalancedBatchSampler`: mỗi batch K lớp, mỗi lớp M mẫu; lớp hiếm bị lấy lặp nên phân phối nhãn của train thay đổi, phải ghi rõ trong báo cáo.
- **Batch size**: batch thật là B = K·M, với K ≤ C. K và M đặt theo từng dataset (ví dụ C=3 không dùng được K=4); không tự cắt K ngầm, để `batch_size` ghi trong kết quả đúng với batch chạy thật. Số dòng đưa vào model là V·B.
- Train: `random` (shuffle có seed) hoặc `balanced`. Dev/test: không shuffle, không nhân view, giữ phân phối nhãn; batch size gấp đôi train.
- `build_dataloaders` trả dict: `train`, `dev`, `test`, `meta`, `label_names`, `class_weights` (hoặc `None`), `ids` theo split.

Ghi chú:

- Trọng số lớp chỉ tính trên **train**.
- `suggest_max_length`: tokenize toàn bộ train, lấy phân vị 95–99 của độ dài token, rồi đặt tay `max_length` trong Config.
- Nếu sau này cần view bằng biến đổi văn bản (bỏ dấu, xóa token), điểm chèn là `collate`.

---

### 4.4 `model.py`

**Trách nhiệm**: biến `(input_ids, attention_mask)` thành các đại lượng mà loss cần. **Không chứa loss và không chứa vòng lặp huấn luyện.**

**Đầu ra của `forward`** là dict:

| Khóa | Shape | Ý nghĩa |
|---|---|---|
| `h` | `[B,d]` | vector câu sau pooling (không gian biểu diễn) |
| `logits` | `[B,C]` | cho CE và suy luận |
| `z` | `[B,D]` | vector chuẩn hóa L2 cho SCL (phụ thuộc `feature_mode`) |

`feature_mode`:

- `proj_head`: `z = normalize(MLP(h))`, MLP `d → d → proj_dim`. Đây là phương án A trong tex (SupCon gốc).
- `logits`: `z = normalize(logits)`, không thêm tham số. Phương án B (Huang & Usbeck).
- `pooled`: `z = normalize(h)`, SCL áp trực tiếp lên biểu diễn encoder (đối chứng cho projection head).

**Thiết kế**

- `SCLClassifier`: encoder `AutoModel` (fine-tune toàn bộ) → pooling → dropout + linear `d → C`; projector chỉ dùng cho `proj_head`.
- Pooling: `cls` lấy token `<s>`; `mean` lấy trung bình có mask, bỏ token đệm.
- `count_params`: tổng số tham số.

Dropout ngẫu nhiên theo từng dòng của batch khi `model.train()`. Đây là nguồn khác biệt giữa các view (kiểu SimCSE), nên **không bật `eval()` khi tính SCL**.

---

### 4.5 `losses.py`

**Trách nhiệm**: chỉ ba thứ: CE, SupCon, thống kê positive. Có `self_test()` chạy bằng `python src/losses.py`.

**Hợp đồng `supcon_loss`**

- Vào: `z [N,D]` đã chuẩn hóa L2, `labels [N]`, `tau`, `form`, `sample_ids [N]`.
- Ra: `(loss, stats)`.
- Bố cục **view-major**: `N = V·B`, các dòng `0..B-1` là view 1, `B..2B-1` là view 2... `sample_ids = arange(B).repeat(V)` cho biết dòng nào cùng một câu gốc.
- `stats`: `avg_pos` (positive trung bình mỗi neo), `frac_cross_pos` (tỷ lệ neo có ít nhất một positive là câu *khác*, không tính view của chính nó), `n_valid`.

Ba dạng (`form`) chỉ khác ở mẫu số và vị trí của log:

| `form` | Mẫu số | Neo hợp lệ |
|---|---|---|
| `out` (mặc định, Khosla) | mọi `a ≠ i` | có ≥1 positive |
| `in` | mọi `a ≠ i`, log nằm ngoài trung bình positive | có ≥1 positive |
| `neg_only` | chỉ các âm | có ≥1 positive **và** ≥1 âm |

**Thiết kế**

- `ce_loss(logits, labels, class_weights)`.
- Các bước của `supcon_loss`: ép float32 → ma trận `z·zᵀ/τ` → trừ max mỗi hàng (không truyền gradient) → mặt nạ self/positive/negative → log mẫu số theo `form` → trung bình theo positive → trung bình theo neo hợp lệ.
- Mask bằng số âm lớn (-1e9), không dùng `-inf` vì backward có thể ra NaN.
- Không có neo hợp lệ: trả loss 0 nhưng vẫn nằm trong đồ thị tính toán.

**`self_test()`** (tex Mục 5.4 và 7.4): (i) khớp bảng tính tay; (ii) không NaN khi lớp chỉ có một mẫu, kể cả mọi lớp đơn lẻ, ở cả ba dạng; (iii) gradient chỉ chảy qua `z`; (iv) bất biến khi hoán vị batch.

Số liệu tham chiếu của tex (đã kiểm tra lại bằng numpy): τ=0.1 → 0.001 / 9.398; τ=0.5 → 0.291 / 2.170; τ=0.9 → 0.545 / 1.589 (cụm đúng / cụm sai).

**Quy ước loss cuối** (cố định để báo cáo nhất quán): `L = α·L_SCL + (1−α)·L_CE`, không nhân thêm `τ/τ_base`.

---

### 4.6 `results.py`

**Trách nhiệm**: mọi thứ liên quan *đo* và *ghi* kết quả. `train.py` và `baseline_ml.py` đều dùng file này, nên hai bên luôn ra cùng schema.

| Hàm | Việc |
|---|---|
| `compute_metrics(y_true, y_pred, label_names)` | accuracy, macro-F1, weighted-F1, F1 từng lớp, ma trận nhầm lẫn |
| `embedding_stats(emb, labels, suffix)` | cosine trung bình cặp cùng nhãn, khác nhãn, và hiệu hai giá trị |
| `build_summary_row(...)` | gộp config + metric + thống kê + chi phí thành 1 dòng |
| `append_row(path, row)`, `append_history(rows, path)` | ghi tăng dần |
| `run_is_done(run_id, summary_path)` | để bỏ qua run đã xong |
| `save_run_artifacts(run_dir, cfg, ids, y_true, y_pred, probs, emb)` | `config.json`, `preds.csv`, `embeddings.npz` |

**Thiết kế**

- `compute_metrics`: truyền đủ danh sách nhãn, lớp vắng trong dự đoán vẫn tính F1=0.
- `embedding_stats`: chuẩn hóa L2 trước khi tính cosine, bỏ cặp của một mẫu với chính nó; so sánh bằng hiệu (gap) vì vector CLS thô thường có cosine cao với mọi cặp.
- `append_row`: đọc, nối, ghi lại; cột thiếu để rỗng (DL và ML khác cột).
- `build_summary_row`: theo schema ở mục 5; `per_class_f1` và `confusion_matrix` ghi dạng chuỗi JSON.
- `preds.csv` và `embeddings.npz`: định dạng ở mục 5.3.

---

### 4.7 `train.py`

**Trách nhiệm**: điều phối một run từ đầu đến cuối. Đây là nơi duy nhất biết thứ tự các bước.

Các hàm: `set_seed`, `build_optimizer`, `train_one_epoch`, `evaluate`, `run_one`, `main`.

**Một bước tối ưu** (khớp 8 bước trong tex Mục 3.9 và 7.6): nhân view → `zero_grad` → forward ở chế độ `train()` → CE + SCL → `backward` → clip gradient → `optimizer.step` → `scheduler.step`.

**Hai nguyên tắc quan trọng**

1. **Test chỉ chạy một lần, ở cuối**, và chỉ khi `cfg.eval_test=True`. Khi `False`, bước đánh giá cuối chạy trên dev.
2. **Dòng `summary.csv` ghi sau cùng**, khi mọi artifact đã nằm trên đĩa. Có dòng nghĩa là run xong hẳn. Kaggle ngắt giữa chừng thì chạy lại sẽ chạy lại run đó.

**Thiết kế các hàm**

- `set_seed`: `random`, `numpy`, `torch`.
- `build_optimizer`: AdamW + warmup và decay tuyến tính; tổng số bước = số batch × `epochs`.
- `train_one_epoch`: chế độ `train()`; nhân view theo view-major (`input_ids`, `attention_mask`, nhãn, `sample_ids`); mixed precision; CE trên toàn bộ V·B dòng; SCL chỉ tính khi `alpha>0`; trả trung bình `loss`, `ce`, `scl`, `avg_pos`, `frac_cross_pos`.
- `evaluate`: chế độ `eval()`, không gradient, không nhân view; trả `y_true`, `y_pred`, `probs`, `idx`, `loss`, thêm `h`, `z` khi cần.
- `run_one`: bỏ qua nếu run đã xong → seed → dữ liệu, model, optimizer → vòng epoch, chọn checkpoint theo dev macro-F1, early stopping → nạp lại best → đánh giá cuối → thống kê embedding trên `h` (thêm `z` nếu `alpha>0`) và chi phí → ghi artifact, history, summary.
- `main`: chạy `run_one` cho từng seed.

Ghi chú:

- Với `eval_test=False`, các cột `test_*` để trống và thống kê embedding tính trên dev (cột `embedding_split` cho biết).
- `torch.amp.GradScaler("cuda", ...)` cần torch ≥ 2.3; với bản cũ hơn dùng `torch.cuda.amp.GradScaler`.
- Dev loss là CE thuần (không trọng số, không L2), dùng để vẽ đường cong học và so sánh giữa các phương pháp.

---

### 4.8 `baseline_ml.py`

**Trách nhiệm**: chạy các baseline ML trên **cùng CSV chuẩn, cùng split, cùng hàm `compute_metrics`**, ghi vào **cùng `summary.csv`**.

| Mô hình (`method`) | Vector hóa | Bộ phân loại | Lưới tìm trên dev |
|---|---|---|---|
| `majority` | không | `DummyClassifier("most_frequent")` | không |
| `tfidf_word_lr` | TF-IDF từ 1–2-gram, `min_df=2`, `sublinear_tf` | `LogisticRegression` | `C ∈ {0.1,0.3,1,3,10}` |
| `tfidf_char_svm` | TF-IDF ký tự `char_wb` 2–5-gram | `LinearSVC` | `C ∈ {0.1,0.3,1,3,10}` |

Mọi mô hình dùng `class_weight="balanced"`. Vector hóa **chỉ fit trên train**. Chọn `C` theo dev macro-F1, giữ luôn mô hình tốt nhất (huấn luyện trên train, nên không cần "huấn luyện lại"), rồi đánh giá test đúng một lần.

**Thiết kế**

- `run_baseline(dataset, method, data_dir, output_dir)`: đọc CSV → fit vectorizer trên train → chọn `C` theo dev macro-F1 (`majority` bỏ qua) → dự đoán test một lần → ghi `preds.csv` và dòng summary.
- TF-IDF từ dùng `text_seg` nếu có; TF-IDF ký tự dùng `text`.
- Dòng summary: `family=ml`, `method` theo bảng trên, `backbone` rỗng, `seed=0`, `n_params` = số hệ số bộ phân loại, `vocab_size`, `extra` = JSON chứa `best_C`.
- CLI: `--dataset`, `--methods`.

---

## 5. Schema kết quả

Notebook phân tích chỉ cần đọc các file này, không cần tính lại từ nhãn thô.

### 5.1 `results/summary.csv` (một dòng mỗi run, DL và ML cùng một file)

| Nhóm | Cột |
|---|---|
| Định danh | `run_id`, `dataset`, `family` (`dl`/`ml`), `method` (`ce`, `ce_scl`, `tfidf_word_lr`...), `backbone`, `seed` |
| Siêu tham số | mọi trường của `Config` (`alpha`, `tau`, `num_views`, `scl_form`, `feature_mode`, `pooling`, `proj_dim`, `l2_logits_ce`, `class_weight`, `sampler`, `batch_size`, `max_length`, `lr`, `epochs`, `eval_test`...); với ML: `extra` (JSON, ví dụ `{"best_C": 1}`) |
| Dev | `best_epoch`, `dev_accuracy`, `dev_macro_f1`, `dev_weighted_f1` |
| Test | `test_accuracy`, `test_macro_f1`, `test_weighted_f1`, `test_per_class_f1` (JSON), `test_confusion_matrix` (JSON). Trống nếu `eval_test=False` |
| Biểu diễn | `embedding_split`, `cos_same_h`, `cos_diff_h`, `cos_gap_h`, và `cos_same_z`, `cos_diff_z`, `cos_gap_z` (chỉ khi `alpha>0`) |
| SCL | `scl_avg_pos`, `scl_frac_cross_pos` (trung bình của epoch tốt nhất) |
| Chi phí | `n_params`, `train_time_sec`, `peak_vram_mb`, `vocab_size` (ML) |

`test_per_class_f1` và `test_confusion_matrix` lưu dạng chuỗi JSON vì tên lớp khác nhau giữa dataset; để thành cột riêng thì schema chung bị vỡ. Notebook dùng `json.loads`.

### 5.2 `results/history.csv` (mỗi (run, epoch) một dòng)

`run_id, epoch, train_loss, train_ce, train_scl, scl_avg_pos, scl_frac_cross_pos, dev_loss, dev_accuracy, dev_macro_f1, lr`

### 5.3 `results/runs/<run_id>/`

| File | Nội dung | Dùng cho |
|---|---|---|
| `config.json` | toàn bộ Config của run | tái lập |
| `preds.csv` | `id, y_true, y_pred, prob_0..prob_{C-1}` | phân tích lỗi, bootstrap |
| `embeddings.npz` | `h`, `z`, `y`, `id` (float16) trên tập đánh giá cuối | t-SNE |

---

## 6. Quy tắc viết code và lỗi hay gặp

**Quy tắc**

- Mỗi hàm làm một việc, ngắn (đa số dưới ~40 dòng), có docstring ghi nhận gì, trả gì, shape tensor.
- Không biến toàn cục ngầm; mọi tham số đi qua `cfg`.
- Chú thích shape ở các dòng tensor quan trọng (`# [B,T,d]`).
- Dùng thư viện cho phần đã chuẩn (tokenizer, encoder, AdamW, scheduler, metric sklearn), nhưng phải giải thích được thư viện đó thực hiện gì bên dưới.
- Pipeline tiền xử lý giống nhau giữa train/dev/test và giữa ML với DL.
