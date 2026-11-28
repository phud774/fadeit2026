# PuDy-style FadeIT Subtask B pipeline

Pipeline tái triển khai theo [paper PuDy at FadeIT](https://ceur-ws.org/Vol-4195/8.pdf) cho bài toán nhận diện span ngụy biện trong bài đăng tiếng Ý. Mã mới nằm trong `src/fadeit/`; các script thử nghiệm cũ đã được thay bằng CLI và module đánh giá trong package.

## Phương pháp

1. Đọc CoNLL bốn cột, giữ riêng nhãn BIO của hai annotator và các fallacy chồng lấp.
2. Tokenize lại các token gốc bằng [UmBERTo cased](https://huggingface.co/Musixmatch/umberto-commoncrawl-cased-v1), giữ ánh xạ token ↔ subword. Bài dài được chia thành các cửa sổ chồng lấp.
3. Liệt kê mọi span dài tối đa 20 **token gốc**. Biểu diễn span bằng hidden state ở subword đầu/cuối và learned embedding cho độ dài span; linear head dự đoán 20 nhãn độc lập qua sigmoid. Candidate cắt qua gold span quá dài hoặc qua biên cửa sổ bị loại khỏi loss để tránh học nhầm thành nhãn âm.
4. Train bằng multi-label focal loss. Với mỗi nhãn dương, nhãn **parent trực tiếp** nhận target ít nhất bằng `confidence_floor` (mặc định 1.0). Hai annotator được gộp bằng phép hợp khi train; khi đánh giá, điểm được tính riêng cho từng người rồi lấy trung bình như evaluator của task.
5. Contextual Enrichment gọi Gemini chỉ để viết lại token `O`. Đầu ra bị từ chối nếu token hoặc nhãn của bất kỳ fallacy span nào, xét trên **cả hai annotator**, bị thay đổi. Mỗi mẫu giữ `source_post_id` để kiểm tra rò rỉ train/dev.
6. Khi infer, các span cùng nhãn chồng lấp được chọn tham lam theo xác suất để chuyển về BIO hợp lệ; span khác nhãn vẫn có thể chồng lấp. File dự đoán ghi cùng nhãn vào hai cột annotator theo định dạng submission.

## Cài đặt

Python 3.10+; cần PyTorch và Transformers cho train/infer. Tạo môi trường riêng và cài:

```bash
python -m pip install -e ".[augment,test]"
```

Nếu không dùng Gemini, cài `python -m pip install -e ".[test]"`. Model UmBERTo sẽ được tải ở lần train đầu. Có thể truyền `--backbone` trỏ đến bản model đã lưu cục bộ.

## Chạy từ đầu

Dữ liệu CoNLL cần được lấy hợp lệ theo điều khoản FAINA. Đường dẫn dưới đây chỉ minh họa với bản có sẵn trong workspace:

```bash
fadeit inspect --input faina-v1.0_fadeit-shared-task/data/subtask-b/train-dev.conll
fadeit split --input faina-v1.0_fadeit-shared-task/data/subtask-b/train-dev.conll --train outputs/train.conll --dev outputs/dev.conll --seed 42
```

Chạy baseline không augmentation:

```bash
fadeit train --data outputs/train.conll --dev outputs/dev.conll --output checkpoints/pudy-baseline --confidence-floor 1.0
fadeit predict --checkpoint checkpoints/pudy-baseline --input outputs/dev.conll --output outputs/dev-pred.conll
fadeit score --gold outputs/dev.conll --pred outputs/dev-pred.conll
```

Chạy Contextual Enrichment theo cấu hình 800 mẫu của paper (cần biến môi trường `GEMINI_API_KEY`):

```bash
fadeit augment --input outputs/train.conll --exclude outputs/dev.conll --output outputs/augmented.conll --count 800
fadeit train --data outputs/train.conll --dev outputs/dev.conll --augmentation outputs/augmented.conll --output checkpoints/pudy-context
```

Mặc định lệnh augment dùng hai ví dụ minh họa tổng hợp. Có thể dùng `--examples examples.jsonl` để cung cấp một tập cặp ví dụ đầu vào/đầu ra đã duyệt; mỗi dòng là `{"input": [{"token": "...", "label": "O"}], "output": [{"token": "...", "label": "O"}]}`. Lệnh sẽ chọn ngẫu nhiên hai cặp theo seed. Chỉ dùng ví dụ từ tập train. Nếu API trả về ít hơn 800 mẫu hợp lệ, lệnh ghi số mẫu chấp nhận/từ chối; không tự bù nhãn hoặc chấp nhận rewrite lỗi. Nếu API gián đoạn, các mẫu hợp lệ đã tạo được lưu lại và lần chạy sau tiếp tục từ file đó.

Khi có test CoNLL không nhãn, chạy `fadeit predict --checkpoint checkpoints/pudy-context --input test.conll --output outputs/test-pred.conll`. Lệnh `score` dùng công thức overlap và parent-credit của evaluator Subtask B; có `--strict` để tắt parent-credit.

Checkpoint gồm weights, tokenizer, cấu hình encoder, hyperparameter và `history.json`; `split.json` ghi ID train/dev. Mọi lệnh ghi file vào đường dẫn đầu ra do người chạy chọn.

## Giới hạn tái lập

Paper công bố kiến trúc, giới hạn 20 token, parent floor, phương pháp augmentation và kết quả, nhưng không nêu rõ biến thể UmBERTo, seed, learning rate, batch size, focal-loss gamma/alpha, ngưỡng infer, cách gộp hai annotator hay chính xác checkpoint của Run 1. Mã mặc định dùng UmBERTo commoncrawl cased. Các giá trị ở CLI là cấu hình tái lập **có thể điều chỉnh**, không phải hyperparameter được paper xác nhận. Pipeline hiện chọn checkpoint có Soft F1 validation cao nhất, tương ứng với tiêu chí Run 2 hơn là Run 1. Không thể khẳng định tái tạo điểm Soft F1 50.92 nếu chưa train và chạy trên test chính thức.

Dữ liệu FAINA trong repo cũ có điều khoản không cho phát tán công khai khi chưa được tác giả đồng ý. Nhánh phát hành được tạo lại từ một commit gốc sạch, không chứa dữ liệu hay file API key trong cây file và ancestry của `master`. Các object cũ có thể còn tồn tại trong cache hoặc được truy cập bằng commit SHA đã biết. Cần thu hồi và thay các key đã lộ; việc xóa hoàn toàn khỏi GitHub cần kiểm tra thêm mọi ref, fork và cache liên quan.

## Kiểm tra

```bash
python -m pytest -q
```
