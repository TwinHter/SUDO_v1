# Giải thích cách tạo dataset aspect-wise

File này mô tả cách notebook [prepare_sudo_aspect_dataset.ipynb](prepare_sudo_aspect_dataset.ipynb) tạo ra bộ dữ liệu mới trong thư mục `data/sudo/data/aspect_reviews`.

## Mục tiêu

Từ dataset pairwise ban đầu:
- `data/sudo/data/reviews/beer-com-reviews_{split}.csv`
- `data/sudo/data/sentences/beer-com-sentences_{split}.csv`

chuyển mỗi sample thành 4 dòng riêng theo 4 aspect:
- `appearance`
- `aroma`
- `palate`
- `taste`

Mỗi dòng mới chỉ giữ lại phần review liên quan tới đúng aspect đó.

## Ý tưởng chính

File `reviews` chứa dữ liệu mức review-pair:
- một dòng gồm `reviewText_1`, `reviewText_2`
- label cho 4 aspect ở các cột `appearance`, `aroma`, `palate`, `taste`

File `sentences` chứa dữ liệu mức câu:
- mỗi dòng là một câu `reviewSentence`
- cùng metadata của review
- có cờ aspect theo từng câu ở các cột `appearance`, `aroma`, `palate`, `taste`

Vì vậy pipeline làm theo hướng:
1. Dùng file `sentences` để biết câu nào thuộc aspect nào.
2. Dùng file `reviews` để lấy label pairwise gốc giữa review 1 và review 2.
3. Với mỗi aspect, ghép các câu liên quan lại thành `review_1` và `review_2`.
4. Sinh ra 1 dòng output cho mỗi aspect.

## Cách join giữa `reviews` và `sentences`

Mỗi review trong file `sentences` được group theo khóa:
- `profileName`
- `beerId`
- `beerName`
- `beerStyle`

Khi map từ file `reviews`, notebook dùng:
- `profileName`
- `beerId_1` hoặc `beerId_2`
- `beerName_1` hoặc `beerName_2`
- `beerStyle_1` hoặc `beerStyle_2`

để tìm đúng tập câu của từng review.

## Vì sao không dùng `beerABV`

Ban đầu tôi kiểm tra join với `beerABV`, nhưng cột này không ổn định giữa hai nguồn:
- có chỗ là ngày kiểu `2025-02-07 00:00:00`
- có chỗ là số như `5`, `7`
- có chỗ rỗng

Nếu đưa `beerABV` vào khóa join thì match bị thiếu rất nhiều. Khi bỏ `beerABV` và dùng khóa:
- `profileName + beerId + beerName + beerStyle`

thì toàn bộ review trong `reviews` đều map được sang `sentences`.

Kết quả kiểm tra cuối cùng:
- `missing_review_keys = 0` cho `train`
- `missing_review_keys = 0` cho `validation`
- `missing_review_keys = 0` cho `test`

## Cách tạo từng dòng output

Với mỗi dòng trong file `beer-com-reviews_{split}.csv`:

1. Tìm tất cả câu của `review 1` trong file `sentences`.
2. Tìm tất cả câu của `review 2` trong file `sentences`.
3. Lặp qua 4 aspect: `appearance`, `aroma`, `palate`, `taste`.
4. Ở mỗi aspect:
- lấy các câu của review 1 có cờ aspect khác `0`, `0.0`, rỗng, `nan`, `null`
- lấy các câu của review 2 theo logic tương tự
- ghép các câu đó lại thành chuỗi `review_1` và `review_2`
- lưu luôn vị trí câu theo thứ tự xuất hiện trong review gốc
- lấy label từ cột aspect tương ứng trong file `reviews`
5. Ghi ra một dòng mới.

## Các cột trong file output

Mỗi file output có các cột:
- `id`: định danh theo format `{split}_{row_index}_{aspect}`
- `aspect`: một trong 4 aspect
- `label`: label pairwise gốc của aspect đó
- `review_1`: phần review 1 chỉ gồm các câu chứa aspect đó
- `review_2`: phần review 2 chỉ gồm các câu chứa aspect đó
- `review_1_sentence_indices`: vị trí 1-based của các câu được chọn trong review 1
- `review_2_sentence_indices`: vị trí 1-based của các câu được chọn trong review 2

Ví dụ:

```csv
id,aspect,label,review_1,review_2,review_1_sentence_indices,review_2_sentence_indices
train_00001_appearance,appearance,1,...,...,"[1, 7, 8]",[2]
```

## Cách xác định `sentence_indices`

`sentence_indices` không được tách lại từ `reviewText` bằng regex mới.

Thay vào đó, notebook dùng đúng thứ tự các dòng câu đã có trong file `sentences`:
- câu đầu tiên của review trong file `sentences` được xem là vị trí `1`
- câu tiếp theo là `2`
- ...

Nếu một câu có cờ cho aspect đang xét, vị trí của nó sẽ được thêm vào danh sách index.

Ví dụ:
- nếu các câu số `1`, `7`, `8` của review có cờ `appearance`
- thì `review_1_sentence_indices = [1, 7, 8]`

## Chuẩn hóa text trong output

`review_1` và `review_2` hiện được ghép trực tiếp từ cột `reviewSentence` trong file `sentences`.

Điều này có nghĩa là text output:
- đã lowercase
- đã bị bỏ phần lớn dấu câu
- đã được normalize từ trước trong dataset sentence-level

Điểm mạnh của cách này:
- bám đúng annotation câu-level đã có
- ít rủi ro lệch câu hơn so với tự split lại từ `reviewText`

Giới hạn:
- output không giữ nguyên casing và punctuation của review gốc

Nếu cần, có thể viết thêm một phiên bản khác để ánh xạ ngược sang câu gốc trong `reviewText_1` và `reviewText_2`.

## Rule nhận diện câu có aspect

Một câu được coi là thuộc aspect nếu giá trị cột aspect của nó không nằm trong các giá trị:
- `""`
- `0`
- `0.0`
- `nan`
- `none`
- `null`

Trong dataset hiện tại, điều này tương ứng với các câu được annotate cho aspect đó.

## Cách xử lý label

Label của từng aspect được lấy từ file `reviews`.

Notebook dùng rule:
- nếu ô rỗng thì trả `None`
- nếu là số thực như `1.0`, `-1.0`, `0.0` thì ép về `int`

Khi ghi ra CSV:
- `None` sẽ thành ô trống
- còn lại sẽ là `-1`, `0`, `1`

## Các file output đã tạo

Pipeline đã sinh ra:
- `beer-com-aspect-reviews_train.csv`
- `beer-com-aspect-reviews_validation.csv`
- `beer-com-aspect-reviews_test.csv`

Số dòng:
- `train`: `13280`
- `validation`: `1680`
- `test`: `1640`

Các con số này đúng bằng:
- số dòng pairwise ban đầu nhân `4` aspect

## Tóm tắt ngắn

Pipeline hiện tại làm đúng theo hướng:
- dùng `reviews` để lấy pair label
- dùng `sentences` để lấy đúng các câu có chứa aspect
- tạo 4 dòng mới cho mỗi sample pairwise
- lưu kèm text aspect-specific và vị trí câu trong review gốc theo thứ tự sentence annotation

Nếu bạn muốn, tôi có thể viết tiếp một file `.md` thứ hai mô tả luôn schema input/output theo kiểu tài liệu dataset ngắn gọn hơn để đưa vào repo.
