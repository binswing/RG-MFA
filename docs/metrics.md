# Định nghĩa chỉ số đánh giá RG-MFA

## Bài toán và quy ước

Phân loại single-label với K = 45 lớp. Mỗi ảnh có đúng một nhãn thật `y_i` và một dự đoán Top-1 `ŷ_i = argmax_k logits[i,k]`. Khi logits bằng nhau, PyTorch chọn chỉ số đầu tiên; không đổi quy tắc giữa các mô hình. Không cần softmax để lấy argmax. Cùng một thứ tự class ID phải được dùng xuyên suốt dataset, checkpoint, evaluation và paper.

Trong JSON/API mọi score nằm trong [0,1]. Trong CSV/paper, các cột `_pct` là phần trăm. Accuracy Drop dùng **điểm phần trăm (pp)**. Ví dụ 90% xuống 80% là giảm 10 pp, không phải giảm tương đối 10%.

## Accuracy

Với N ảnh, `Accuracy = (1/N) Σ_i 1[ŷ_i = y_i]`.

Cao hơn tốt hơn. Đây là tỷ lệ dự đoán đúng trên toàn tập, không lấy trung bình các batch có kích thước khác nhau. Accuracy dễ hiểu nhưng có thể che khuất lớp khó/lớp hiếm và không đo độ tin cậy xác suất hay calibration.

## Confusion matrix và Macro-F1

`C[a,b]` đếm số ảnh nhãn thật a được dự đoán thành b. Hàng là nhãn thật; cột là nhãn dự đoán. Với lớp k:

```text
TP_k = C[k,k]
FP_k = sum_a C[a,k] - TP_k
FN_k = sum_b C[k,b] - TP_k
Precision_k = TP_k / (TP_k + FP_k)
Recall_k    = TP_k / (TP_k + FN_k)
F1_k        = 2 TP_k / (2 TP_k + FP_k + FN_k)
Macro-F1    = (1/45) sum_(k=0..44) F1_k
support_k   = sum_b C[k,b]
```

Mẫu số bằng 0 thì chỉ số tương ứng bằng 0 (`zero_division=0`). **Luôn trung bình trên đủ 45 lớp**, kể cả lớp không xuất hiện trong một smoke subset. Không tính `F1(mean precision, mean recall)` và không dùng weighted-F1 thay Macro-F1. Tập đánh giá thật dự kiến có 140 ảnh/lớp; nếu audit xác nhận một split khác, ghi rõ và đăng ký lại protocol trước test.

Macro-F1 cao hơn tốt hơn; mỗi lớp có trọng số như nhau nên phản ánh lớp khó rõ hơn Accuracy. Nó không mô tả cấu trúc nhầm lẫn hay mức độ nghiêm trọng khác nhau của lỗi và không đo calibration. Vì vậy phải kèm per-class F1/support và confusion matrix.

Ví dụ tính tay với K=3 để kiểm tra công thức (không phải số đo nghiên cứu):

```text
y_true = [0,0,1,1,2,2]
y_pred = [0,0,0,1,1,1]
C = [[2,0,0], [1,1,0], [0,2,0]]
Accuracy = 3/6 = 0.5
F1 = [4/5, 2/5, 0]
Macro-F1 = (4/5 + 2/5 + 0)/3 = 0.4
```

Nếu giữ chính ví dụ đó trong universe 45 lớp, 42 lớp còn lại có F1=0 và Macro-F1=1.2/45. Đây là lý do phải ghi rõ universe; không diễn giải F1 của smoke subset như hiệu năng thật.

## Robustness và primary metric

**Điều chỉnh khi tích hợp repo nhóm:** `docs/protocol.md` hiện đề xuất **Unseen Mean Accuracy** làm primary, Overall Mean Corrupted Accuracy là secondary. Giữ đề xuất hiện tại của repo để cả nhóm review trước freeze; không coi lựa chọn trong bản Word cũ là đã tự động thay thế protocol mới. Chọn checkpoint bằng `(clean val Accuracy + mean seen val Accuracy)/2` theo `configs/base.yaml`, không dùng unseen.

Mỗi condition là một cặp `(corruption family, severity)`. Có 5 họ × 3 mức = 15 condition; clean riêng, severity=0. Mỗi condition đánh giá trên **cùng image ID, cùng nhãn**, cùng instance corruption giữa các model/seed.

```text
A_corr = (1/15) Σ_(c=1..5) Σ_(s=1..3) A_(c,s)
A_seen = (1/9) Σ_(c thuộc 3 họ seen) Σ_(s=1..3) A_(c,s)
A_unseen = (1/6) Σ_(c thuộc 2 họ unseen) Σ_(s=1..3) A_(c,s)
F1_corr = (1/15) Σ_(c,s) MacroF1_(c,s)
A_worst = min_(c,s) A_(c,s)
Drop_pp = 100 × (A_clean - A_corr)
```

Primary dự kiến của repo: **Unseen Mean Top-1 Accuracy**. Supporting: overall mean corrupted Accuracy, clean Accuracy/Macro-F1, mean corrupted Macro-F1, seen Accuracy, worst condition, Drop_pp. Trung bình theo điều kiện có trọng số bằng nhau; Overall = (9×Seen + 6×Unseen)/15, **không phải** (Seen+Unseen)/2. Corrupted Macro-F1 là trung bình các Macro-F1 từng condition, không gộp dự đoán từ 15 condition rồi mới tính F1.

`A_worst` là condition có Accuracy thấp nhất, không phải độ bền vững đối kháng trên từng ảnh. `Drop_pp` có thể âm nếu một corruption giúp model đoán tốt hơn; không ép về 0. Trung bình tốt vẫn có thể che mức nhiễu nặng, nên cần bảng từng family/severity. Bộ nhiễu này do nhóm thiết kế; không gọi là benchmark RESISC45-C chính thức hoặc mCE ImageNet-C.

Evaluator repo dùng chỉ số `level_idx=0,1,2`, clean `=-1`; các mức L1/L2/L3 trong paper tương ứng idx+1. Tên family là `gaussian_noise`, `gaussian_blur`, `jpeg`, `motion_blur`, `haze` đúng YAML hiện có.

Trước freeze, scope là clean + 9 seen condition. `suite_complete` chỉ nói scope đã chọn đủ hay chưa; `full_suite_complete` mới xác nhận clean + toàn bộ seen/unseen. Unseen/overall/worst/drop để `null` nếu chưa đủ điều kiện tương ứng, tránh gọi trung bình trên vài condition là overall. `selection_score` cũng để `null` nếu chưa đủ 9 seen. Partial smoke không được đưa vào bảng nghiên cứu.

## Tổng hợp giữa seed

Với R training seed và cùng checkpoint-selection/evaluation protocol:

```text
mean = (1/R) Σ_r m_r
sample_SD = sqrt[Σ_r (m_r - mean)^2 / (R - 1)]
```

Tính summary theo condition cho **từng training seed trước**, sau đó lấy mean ± sample SD của cùng chỉ số giữa seed. Dùng `ddof=1`; một seed có SD chưa xác định (`null`/để trống), không báo `±0`. Cần ghi n_seeds và seed IDs. SD giữa seed không phải khoảng tin cậy; không suy ra significance từ 3 lần chạy.

Nếu bootstrap sau này: resample **image ID gốc**, giữ toàn bộ phiên bản clean/corrupted và cặp dự đoán hai model đi cùng ID. Không giả định 100.800 bản ảnh là các mẫu độc lập. Giai đoạn nền tảng chưa triển khai bootstrap.

## Đối chiếu nguồn

Implementation `rgmfa/metrics.py` tương ứng [scikit-learn Accuracy](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html) và [scikit-learn F1](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html), với `labels=range(45), average="macro", zero_division=0`. Public API giữ thứ tự `accuracy(pred, target)`, `macro_f1(pred, target, num_classes=45)`, `confusion(pred, target)`; hàm chi tiết `classification_metrics(y_true, y_pred, num_classes)` dùng thứ tự nhãn thật trước. Định nghĩa corruption lấy cảm hứng từ [Hendrycks & Dietterich](https://arxiv.org/abs/1903.12261); mean accuracy ở đây là lựa chọn giao thức của nhóm, không tái sử dụng định nghĩa mCE.
