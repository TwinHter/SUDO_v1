# Gemini API — sinh Teacher data một lần/pair

## Chuẩn bị

- Dùng project **Free tier** trong Google AI Studio, không bật Cloud Billing nếu chỉ muốn miễn phí. Gói Education không tự bảo đảm API quota cao hơn.
- Dán key vào `.env.gemini` ở root SUDO: `GEMINI_API_KEY=...`. File đã được ignore, quyền0600. Không gửi key vào chat/Git. Biến môi trường cùng tên nếu có sẽ được ưu tiên; đổi file bằng `--key-file`.
- Model mặc định `gemini-3.8-flash`: bảng giá Google31/10/2026 có Free tier Standard. Project của bạn phải thực sự có quyền dùng; script không tự fallback/đổi account. API response không chứng nhận request miễn phí; kiểm tra project/tier trước khi chạy.

## Logic hiện tại

```text
Train CSV / batch input JSONL
          ↓
2 reviews + Gold labels + prompt + 2 few-shot
          ↓
Gemini — 1 request/pair
          ↓
Lưu nguyên output và metadata
```

**Không có bước kiểm format, grounding, word count, NONE hoặc STOP để lọc output. Không accepted/rejected, không phân high/low và không retry nội dung.** Những rules này vẫn nằm trong prompt để hướng dẫn Gemini, nhưng code không kiểm/chỉnh output.

Mỗi pair nhận response được lưu một lần, kể cả output không đúng format, rỗng, bị safety block hoặc finishReason=MAX_TOKENS. Trạng thái kết thúc chỉ là metadata. Raw provider response luôn được giữ. Khi chạy tiếp, các ID đã nhận response được bỏ qua.

Lỗi HTTP/API/network/quota: dừng và giữ tiến độ; ID chưa nhận response vẫn pending. Không tự retry ngay hoặc đổi model. Chạy lại lệnh để tiếp tục sau khi khắc phục. Không chạy đồng thời hai process cùng output folder.

Script dùng Python3.10+ thư viện chuẩn, endpoint REST `models.generateContent`; không cần SDK, pip hoặc GPU. Prompt lấy rules cap **12 từ/review/aspect** và đúng hai few-shot từ `DEEPSEEK_TEACHER_PROMPT.txt`, bỏ wrapper web/file/batch. Một request độc lập gồm system instruction + hai cặp user/model examples + pair thật; không dùng lịch sử pair trước, Search hay tools.

## Chạy

Từ root SUDO, preview offline (không đọc key/gọi API/tạo output):

```bash
python3 -B distillation/tools/generate_gemini_teacher.py --dry-run
```

Sau khi dán key vào `.env.gemini`, chạy50pairs đầu để xem output:

```bash
python3 -B distillation/tools/generate_gemini_teacher.py \
  --model gemini-3.8-flash --limit 50 --rpm 2 \
  --daily-request-cap 100 \
  --output distillation/results/teacher/gemini-flash-cap12
```

Để chạy hết3.320pairs, dùng cùng lệnh và đổi `--limit 50` thành `--limit 0`. ID đã có response không bị gọi lại. Có thể chọn `--input path/to/batch001_input.jsonl`, nhưng nếu đổi input từ batch sang CSV phải dùng output folder mới. Dataset mặc định là trainCSV gốc; reviews và mapping nhãn giữ nguyên như notebook, không cắt review.

## Settings chính

| Option | Default | Ý nghĩa |
|---|---|---|
|`--model`|gemini-3.8-flash|Model cố định|
|`--input`|trainCSV củaSUDO|Hoặc batchJSONL đã tạo|
|`--key-file`|`.env.gemini` ởroot|Envvar nếu có sẽoverride|
|`--limit`|50|0=toàn bộ input|
|`--rpm`|2|Pacing local, không phải quota Google|
|`--daily-request-cap`|100|Local cap theo ngàyPacific, tính API attempts trong folder này|
|`--max-output-tokens`|2048|Trần generation; thinking có thể dùng chung tuỳ model|
|`--temperature`|không gửi|Provider default|
|`--thinking-level`|không gửi|Chỉ đặt nếu model hỗ trợminimal/low/medium/high|
|`--thinking-budget`|không gửi|Numericbudget nếu model hỗ trợ; không kết hợp level|
|`--export-only`|tắt|Rebuild file generated từ raw, không validation/API|

Các project/app khác có thể dùng chungquota. TPM không được đo trước mỗi request; HTTP429 làm script dừng. Không cam kết thời gian hoàn tất. Model/prompt/input/generationconfig khác phải dùng folder khác; limit và pacing có thể đổi để tiếp tục. Không có quota cap nào tự bảo đảm miễn phí nếu project đã bật billing.

## Ba output files

- `raw_responses.jsonl`: journal append-only, nguyên response provider, ID/hash, thời gian, API error nếu có. Không sửa tay.
- `teacher_generated.jsonl`: mỗi ID có hai review, Gold, raw output, model/version, finishReason và usage. Không thêm `quality_status=accepted`, không suy ra rationale hoặc gán EOS giả. Thought parts không đưa vào trường raw_output, nhưng response provider vẫn còn trong journal.
- `summary.json`: config/prompt snapshot, số generated/pending, request count, token usage, finishReasons; ghi rõ validation=not performed.

Filegenerated **chưa phải teacher_accepted** theo contract loaderStudent hiện tại. Chưa sửa Student để coi mọi output là supervision hợp lệ. Việc parse/chuyển schema để train là bước riêng sau khi có output; không âm thầm thay bằng bộ data đã sửa.

Codekhông sửa Teacher/Student notebooks, loss/evaluation hay data split. Thay đổi loaderGemini đã chuẩn bị trước đó được bỏ vì flow hiện tại không tạo acceptedrecords. APIkey và outputJSONL không được commit. Không tự stage/commit/push.

## Kiểm chứng / nguồn

7smoketests offline: lưu cả output không đúng format/MAX_TOKENS/rỗng mà không retry; resume; quota-stop; keyfile; dry-run; dataset/hash; giữ response gốc. Đã gọi API thật: 1 mẫu thành công; các lượt còn lại gặp HTTP 503 hoặc timeout. Chưa đủ mẫu để đánh giá chất lượng toàn bộ.

- https://ai.google.dev/api/generate-content
- https://ai.google.dev/gemini-api/docs/pricing
- https://ai.google.dev/gemini-api/docs/rate-limits


## Cron chạy tiếp mỗi 5 phút

Code: `distillation/tools/run_gemini_job.py`; lịch mẫu Mac: `distillation/tools/gemini_job.crontab`.
Lịch cron mẫu chỉ phục vụ local; hiện dùng LaunchAgent do người dùng tự cài. Model trong job là `gemini-3.8-flash`, đã nhận được output thật; `gemini-2.5-flash` trả 404 với account này. Chỉ sử dụng project Free tier; job không kiểm chứng được billing của project.

- Mặc định tiếp tục pilot 20 pairs, giữ nguyên folder đã có ID 0. Không gọi lại ID đã nhận response.
- Mỗi tick chạy một process; tick khác bỏ qua nếu process trước còn chạy. Lịch là mỗi 5 phút theo đồng hồ, không phải chính xác 5 phút sau khi process kết thúc.
- Timeout 120 giây hoặc HTTP 5xx: process dừng; tick kế tiếp tiếp tục ID chưa nhận response.
- HTTP 400/401/403/404/429: tạo `.job-stopped.json`, tick sau không gọi API. Đây là dừng bảo thủ: 429 có thể chỉ là RPM/TPM tạm thời, không đồng nghĩa key hết hạn hoặc hết tiền. Không tự thử lại khi đã có marker.
- Hoàn tất phạm vi: cũng tạo stop marker. Cron entry vẫn tồn tại nhưng không gọi API nữa.
- Local cap 100 attempts/ngày Pacific; đạt cap thì chờ ngày mới, không tăng quota hay đổi account.
- Không đánh giá/lọc/retry nội dung evidence. Raw output giữ nguyên.

Kiểm trạng thái offline:
```bash
/opt/anaconda3/bin/python3 -B distillation/tools/run_gemini_job.py --status
```
Sau khi giải quyết lỗi key/quota, mở lại (không gọi API ngay):
```bash
/opt/anaconda3/bin/python3 -B distillation/tools/run_gemini_job.py --resume
```
Chạy toàn bộ 3.320 pairs thay cho pilot: thêm `--limit 0` vào lệnh cron, và clear stop marker nếu pilot đã hoàn tất. Việc này không sinh lại ID 0–19. Không chạy script generation trực tiếp song song với cron vì script trực tiếp không dùng job lock.

### Máy tắt / cloud

Cron local chỉ chạy khi máy bật và thức; sleep/tắt máy sẽ ngừng. Codex automation local cũng không giải quyết được việc máy tắt. Muốn chạy độc lập cần VPS hoặc cloud có persistent disk và scheduler/worker. Copy repo, CSV gốc, prompt, toàn bộ output folder (raw + summary để resume), và đưa key vào secret riêng trên server. Không upload key vào Git. Thay đường dẫn Python/repo trong cron theo server.

Không tự tạo dịch vụ cloud trả phí. Free-tier model không có nghĩa cloud host miễn phí. Cần xác định host và project Free tier trước khi kích hoạt job cloud.


### macOS: tự chạy khi đăng nhập (người dùng tự cài)

Dùng `distillation/tools/local.sudo.gemini.plist` thay cho cron nếu cần tự chạy khi đăng nhập. `RunAtLoad=true`, `StartInterval=300`; cùng worker, cùng output/resume, scope 20. Không có sudo, shell download, lệnh đổi password, Keychain hay API key trong plist. Người dùng tự cài LaunchAgent; đã xác nhận scheduler chạy và resume ID 1. Hai file cấu hình lịch riêng cho Mac được ignore, không nằm trong repo chia sẻ.

Kiểm `crontab -l` trước; nếu lịch Gemini cũ đã được cài, dùng `crontab -e` xoá riêng dòng chứa `run_gemini_job.py` để chỉ giữ một scheduler. Không xoá các job khác.

```bash
cd /Users/henry/Documents/hehe/NLP-Group/SUDO
cat distillation/tools/local.sudo.gemini.plist
mkdir -p "$HOME/Library/LaunchAgents"
cp distillation/tools/local.sudo.gemini.plist "$HOME/Library/LaunchAgents/local.sudo.gemini.plist"
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/local.sudo.gemini.plist"
launchctl print "gui/$(id -u)/local.sudo.gemini"
```

Bootstrap thành công sẽ chạy ngay, và tự chạy lại khi đăng nhập. Nếu bootstrap báo đã tồn tại, kiểm `launchctl print` thay vì cài trùng. Dừng và xoá lịch đã cài:

```bash
launchctl bootout "gui/$(id -u)/local.sudo.gemini"
rm "$HOME/Library/LaunchAgents/local.sudo.gemini.plist"
```

Bootout có thể ngắt request đang chạy; record đã ghi vẫn được giữ. Bật máy nhưng chưa đăng nhập, máy sleep hoặc tắt thì job không chạy. Nếu macOS chặn đọc folder Documents, lỗi nằm trong launchagent-error.log; không tự cấp Full Disk Access. Stop marker quota/key vẫn được giữ qua reboot, vì vậy reboot không làm job tự gọi API khi đã bị dừng.
