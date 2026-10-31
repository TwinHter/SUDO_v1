# Hướng dẫn train SUDO

## Gemini API Teacher — 31/10/2026

Xem `../GEMINI_API_GUIDE.md`. Script `../../tools/generate_gemini_teacher.py` sinh gold+evidence+semantic bằng API, một request/pair, mặc định pilot50pairs; promptcap12vàhai few-shot. Keyđặt ởfilelocal `.env.gemini` đãignore; xác nhận Free tier trước khi chạy.

Theo yêu cầu mới, **không kiểm/lọc output hoặc retry nội dung**. Script lưu `raw_responses.jsonl`, `teacher_generated.jsonl`, `summary.json`; STOP/MAX_TOKENS chỉ là metadata. Có resume và quota-stop, không accepted/rejected/high/low. Filegenerated chưa phải contract acceptedcủaStudent; không sửa các notebookStudent để coi output chưa kiểm là hợp lệ. Chưa gọi APIthật.

## Hai lượt tăng evidence coverage — chỉ dùng output inference, 29/10/2026

**Ràng buộc của người dùng:** không dùng Teacher data có evidence được sửa tay, repaired/recovered theo cách thay nội dung. Các lượt mới chỉ dùng output inference có provenance. Cho phép merge/dedup các shards hoặc resumed runs tương thích; không viết lại evidence để làm hợp lệ. Các chỉ dẫn recovered/revalidated ở phần lịch sử phía dưới không được dùng làm mặc định cho run mới.

**Dọn dữ liệu ngày 30/10/2026:** đã xoá các export recovered, expanded, priority-mix và hai export 14B V2 chứa records phục hồi. Chỉ dùng output inference; merge/dedup tương thích và chọn quota trong Student vẫn được phép. Các số liệu trên corpus đã xoá chỉ còn ý nghĩa lịch sử, không phải hướng dẫn upload lại. Giữ kết quả Student, checkpoint và provenance lịch sử. Nhật ký xoá nằm trong `../../results/reports/WORKSPACE_CLEANUP_2026-10-23.json`, mục `subsequent_cleanups`.

Teacher dùng chung là Qwen3-8B V4/P6 sinh từ run `nguyentwinhter/teacher-v4`, không phải V3 converted:

```python
TEACHER_FULL_PATH = "/kaggle/input/datasets/nguyentwinhter/teacher-evd-8b-v4-1710/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl"
```

File local: `../../results/teacher/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl`; SHA256 `2f30434980a40a2abe6b2696fa8247d9a6dd6cb383b09054347f27cdb88263e1`. Merge report ghi nguồn partial và continuation từ2956; 1.802accepted =1.153high+649low. Đối chiếu parsed evidence với từng record raw_output:1.786khớp nguyên trường,16chỉ khác khoảng trắng quanh dấu`;`,0thay đổi nội dung. Không sửa JSONL khi kiểm tra này. High/low là validator status, chưa bảo đảm đúng hoặc đủ ngữ nghĩa.

| Run | Notebook | Settings | Coverage / budget |
|---|---|---|---|
| V3.1 Rationale | `SUDO_Student_Rationale_V3_1.ipynb` | `TEACHER_DATA_VERSION=4`, `EVIDENCE_PAIRS=1328`, `EVIDENCE_LOSS_WEIGHT=1.0`, balance `{"max_gap":0.05,"allow_smaller_quota":False}` |40%Gold pairs cóevidence;3.320pair records;1.245updates/3epochs. CPU selector:1.078high+250low, không phải toànhigh. |
| V6.1 Rationale | `SUDO_Student_Rationale_V6_1.ipynb` | `LABEL_FRACTION=0.65`, bridge `{"mode":"evidence","pairs":512,"task_scale":0.1}`,curriculumon0.6,swap0 |1.788evidence pairs=53,86%Gold pairs;35%evidence-only trướcbridge.5.620records→5.624paddedslots/epoch;2.109updates/3epochs. Dự kiến1.153high+635low,khôngrepeat. |

Giữ StudentQwen3-1.7B, NF4,2×T4,3epochs,seed42,LR2e-4,batch/GPU1,accum4,LoRAr16/alpha32/dropout0.05,7projectiontargets,weight decay0.01,gradientcheckpointing,input2048/total2560 vàreviewđầyđủ. Evalbatch1/generation40/loss128/print2. Freshbase,khôngcần Studentcheckpoint hoặc Teacher mới.

V6.1 giữ bridge512×0.1 để tham chiếu run cùngP6 `361206648`; chỉ đổi fraction từ0.7→0.65. BridgeIDs có thể đổi do auxiliary pool mở rộng. Compute và low-priority share tăng; không khẳng định giữ nguyên chất lượng chỉ vì số samples tăng. RationaleV3.1 giữ balanced selection; runtime solver có thể chọn IDs khác nên kiểm manifest.

Cell1 đầy đủ ở HTML `SUDO_V2_TRAINING_PLAN.html`, section **Kế hoạch tăng evidence coverage ·29/10/2026**. Outputs: `rat_v31_s17_t8p6_k1328_w10`, `rat_v61_s17_t8p6_f65_b512_s01`. Chưa sửa source/defaults notebooks hoặc bật utility selection. RationaleV3.1K1200/P6 là đối chiếu tùy chọn vớiV7.1K1200, không phải thiếu Teacher data.

Gom tài liệu ngày 16/10/2026; cập nhật V7/V7.1 ngày26/10/2026.

## Dependencies V3.1 trên Kaggle (28/10/2026)

**Fix Save Version ngày 30/10/2026:** hai notebook V3.1 không còn dừng chỉ vì Kaggle đã import NumPy. Cell lưu phiên bản các package đã nạp trước pip rồi đối chiếu với phiên bản sau cài và `__version__` trong RAM. Package không đổi thì chạy tiếp; package đã nạp thực sự đổi hoặc RAM còn phiên bản cũ thì mới yêu cầu restart. Không tự reload/unload NumPy hoặc thư viện native. Upload bản notebook đã sửa lên Kaggle, giữ cell1 của run rồi chọn **Save Version → Save & Run All**; trường hợp log chỉ có NumPy đã nạp nhưng không thay phiên bản sẽ không bị chặn nữa. Các worker DDP được tạo từ cell setup đã sửa.

Hai notebook Rationale/Label-First V3.1 giữ Transformers4.56.2 và Accelerate1.10.1 để tương thích implementation đã chạy. SciPy đổi từ `==1.13.1` sang `>=1.15,<2`: giữ bản Kaggle1.16.3 nếu đã có, hỗ trợ Python3.13 và MILP. Cài cả training stack trong một lượt pip; nếu training dependencies đã được import trước khi thay phiên bản thì cell yêu cầu restart kernel, sau đó Run All từ đầu. Không sửa loss, sampling, preprocessing hoặc evaluation. Solver version vẫn được ghi trong audit; SciPy khác phiên bản có thể chọn tập evidence khác khi có nghiệm đồng hạng, nên đối chiếu selected IDs khi so sánh run.

Pip có thể vẫn báo Gradio/Diffusers cần Hub1.x trong khi Transformers4.56.2 cần Hub<1. Đây là xung đột với gói có sẵn không dùng trong SUDO; không nâng Hub riêng lên1.x hoặc gỡ gói toàn môi trường. Cảnh báo Pillow cũng thuộc Gradio. Cảnh báo torchao thiếu Triton tự nó không xác nhận training bị lỗi; traceback khi load/generate/backward mới cần chẩn đoán riêng. Nếu pip trả lỗi exit code, import thất bại hoặc quantized forward/backward thất bại thì không tiếp tục training. Chưa xác nhận CUDA/Triton của session người dùng từ log này.

## Evidence-First V7 và V7.1 — hai nhánh kế thừa (26/10/2026)

**V7 kế thừa V3; V7.1 kế thừa V3.1.** Cả hai đảo output thành evidence trước, đủ bốn labels sau. Không thêm task Rationale/bridge mới ngoài hai contracts label-only và evidence-first đã mô tả.

| | V7 ← Label-First V3 | V7.1 ← Label-First V3.1 |
|---|---|---|
| Notebook | `SUDO_Student_EvidenceFirst_V7.ipynb` | `SUDO_Student_EvidenceFirst_V7_1.ipynb` |
| Pool train | Toàn bộ Gold label-only + append combined examples | Một record cho mỗi Gold pair; selected record dùng combined target |
| Knob số lượng | `LABEL_ONLY_FRACTION=0.70` | `EVIDENCE_PAIRS=900` |
| Teacher selection | High trước low, seed42; repeat chỉ sau khi hết unique IDs, giống V3 | Balanced theo16aspect/label marginals; high ưu tiên trong constraint |
| Loss | Weighted token mean/example, `LABEL_TOKEN_WEIGHT=8.0`, `AUX_TOKEN_WEIGHT=1.0` | Mean label CE + `EVIDENCE_LOSS_WEIGHT=1.0` × mean evidence CE, mean theo pair |
| Default examples/epoch | 3.320label-only +1.423combined =4.743 | 900combined +2.420label-only =3.320 |
| Selected Teacher P6 | 1.153high +270low | 857high +43low, balance max_gap0.05 |
| DDP padding/epoch | 1extra slot →4.744; chỉ phục vụ batch/sharding | 0; mỗi Gold row đúng một lần |
| Updates/epoch;3epochs | 593;1.779 | 415;1.245 |
| OUTPUT_DIR | `/kaggle/working/sudo_student_evidence_first_v7` | `/kaggle/working/sudo_student_evidence_first_v7_1` |
| Checkpoint name | `Qwen3-1.7B_sem_v7_ef_e3_YYMMDD-HHMMSSZ` | `Qwen3-1.7B_sem_v71_ef_e3_YYMMDD-HHMMSSZ` |

V7 đổi output order và prompt contracts để evidence-first, còn pool/selection/token-weighted objective theo nhánh V3; không gọi là reproduce V3 bit-for-bit. V7.1 là bản fixed-pair trước đó đã được đặt lại version đúng, **không phải** phiên bản thêm cả direct-label task và combined task trên cùng selected pair.

Upload **một notebook** muốn chạy lên Kaggle, bật **2×T4 + Internet**, attach dataset gốc và Teacher JSONL có sẵn. Không cần checkpoint Student hoặc sinh Teacher mới. Teacher data version độc lập với Student version. Path chung đã điền trong settings:

```text
/kaggle/input/datasets/nguyentwinhter/teacher-evd-8b-v4-1710/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl
```

Defaults chung: Qwen3-1.7B (đổi được0.6B), semantic, NF4, seed42,3epochs, LR2e-4, batch/GPU1, accumulation4, input2048, tổng train2560, generation384. Settings ở đầu, system prompts ngay sau. Native TeacherV3 dùng được khi đặt `TEACHER_DATA_VERSION=3`, word cap12 và path đúng; V4/P6 giữ version4/max14.

```text
Label-only target: four Gold labels
Combined target:   four Teacher evidence lines → <LABELS> → four Gold labels
Val/test:          reviews → Student-generated evidence → <LABELS> → four predicted labels
```

V7 giữ direct-label supervision cho mọi pair, kể cả pair được append combined. V7.1 giữ một target/pair: selected học labels trong Teacher-evidence context, còn non-selected học labels bằng prompt label-only riêng. Cả hai giữ đủ3.320unique Gold source rows. Fraction0.7 là tỷ lệ examples, không phải token/loss/gradient fraction; λ của V7.1 là hệ số section loss, không đổi qua fraction một cách trực tiếp.

Evidence + marker nhận auxiliary loss; final labels + EOS nhận label loss, prompt/padding masked. Full-target offsets xác định token spans; in decoded masks trước train. **V7.1 λ=0 vẫn cho labels nhìn Teacher evidence prefix khi train, nên không phải no-Teacher control.** V7 không có knob λ; chỉnh token weights đúng nhánh nếu cần. Không đổi loss giữa hai version rồi xem là chỉ thay record count.

**Val/test giống nhau:** chỉ reviews, không Gold/Teacher evidence trong input. Student sinh liên tục một response; parser lấy đủ bốn labels sau marker, thiếu/không đủ là invalid, không fallback label-only. Chấm evaluator ba lớp/MISSING hiện tại; evidence content không đưa vào F1. Generation384 thay40 vì nhãn nằm cuối. Preflight báo lỗi khi input/target vượt cap, không truncate.

**Log/output chung:** full prompts/targets và section masks trước train; mỗi epoch có train losses, exposure/token/update audit, validation overall/per-aspect P/R/F1/accuracy, random full response + prompt, thời gian và GPU memory. CE sau inference là **reviews-only label-task diagnostic**, không phải full-response evidence-first CE. Log thêm final-label validity, evidence-layout validity, output token lengths và generation-cap count; không chạy Teacher/model audit.

Sau train test best validation adapter. Kết quả ở `OUTPUT_DIR/semantic/evidence_first/`, gồm metrics/report, `test_predictions.json` có extracted `predictions` và full `raw_generations`, cùng best `adapter/`. Mỗi epoch lưu checkpoint ở `OUTPUT_DIR/checkpoints/`; metadata ghi parent implementation, version, settings và Teacher identity.

**Đã kiểm tra CPU/static:**16tests PASS,1test SKIP vì Accelerate chưa có local (không cài thêm dependency chỉ để test). Standalone workers và seed của21notebooks; loss, parser, sampling, DDP-padding audit và preflight Qwen tokenizer/Teacher8B P6 thật. Train input max1305, val1432, test1168; target max185, total train max1451, vừa caps2048/2560/generation384. Chưa GPU training/F1. Số examples/updates giữa hai bản khác nhau có chủ đích; không quy chênh lệch F1 tương lai chỉ cho một yếu tố.

### Chạy tiếp sau sửa reporter V7 — 27/10/2026

Đã sửa `update_reports()` của **V7**: đọc `label_token_weight` và `aux_token_weight` từ preflight, thay key `loss_weight` không tồn tại. V7.1 vẫn dùng `loss_weight` cho hệ số section loss của chính nhánh đó. Regression test chạy reporter thật với preflight được tạo bởi code notebook: tái hiện KeyError trước sửa, PASS sau sửa.

1. Attach dataset SUDO và **Teacher8B V4/P6 có sẵn**, theo path Kaggle ở trên. Không cần sinh Teacher mới hoặc attach checkpoint Student.
2. Chạy `SUDO_Student_EvidenceFirst_V7.ipynb` trước, Student1.7B,3epochs. Upload bản đã sửa, bật **2×T4 + Internet**, restart session rồi Run All từ cell settings.
3. Chạy `SUDO_Student_EvidenceFirst_V7_1.ipynb` sau, cùng Student/data/seed/epochs; khởi tạo từ base, **không tiếp tục checkpoint V7**.

| Hyperparameter cell1 | V7 | V7.1 |
|---|---|---|
| `STUDENT_VERSION` | `"7"` | `"7.1"` |
| `STUDENT_MODEL` | `"Qwen/Qwen3-1.7B"` | giống V7 |
| `TRAIN["epochs"]` | `{"evidence_first": 3}` | giống V7 |
| Số lượng evidence | `LABEL_ONLY_FRACTION=0.70` →1.423combined append | `EVIDENCE_PAIRS=900`; balance gap0.05, allow_smaller_quota=True |
| Loss | `LABEL_TOKEN_WEIGHT=8.0`, `AUX_TOKEN_WEIGHT=1.0` | `EVIDENCE_LOSS_WEIGHT=1.0` |
| Priority | `high_then_low_v1` | `balanced_high_preference_v1` |
| `OUTPUT_DIR` | `/kaggle/working/sudo_student_evidence_first_v7` | `/kaggle/working/sudo_student_evidence_first_v7_1` |

Giữ defaults chung: `NUM_GPUS=2`, `QUANT_4BIT=True`, LR2e-4, batch/GPU1, gradient accumulation4, LoRA r16/alpha32/dropout0.05 và đủ7projection targets, weight decay0.01, gradient checkpointing bật, logging20steps, seed42. Caps input2048/tổng train2560; review đầy đủ. `EVAL` batch1, generation384, diagnostic loss128samples, print2samples. Toàn bộ train/val/test, semantic, gold/evidence, Teacher data version4, word caps high12/max14; dependencies tự cài khi cần.

**Toàn bộ cell1 của từng run đã được copy nguyên từ notebook vào hai box đầu của [HTML kế hoạch](SUDO_V2_TRAINING_PLAN.html)**; mở mũi tên và dùng **Copy cell1**. Không dùng cell V7 cho V7.1 vì sampling/loss knobs khác nhau. Chưa cần đổi model0.6B, quét hyperparameters hoặc chạy các nhánh V5/V6 để bắt đầu hai lượt này.

HTML và state JSON đã tick15artifact V3.1/V4/V6.1 hoàn tất cùng Teacher8B P6; giữ các lượt V2/V3 đã tick. Hai run V7/V7.1 để chưa hoàn tất, vì chưa có artifact GPU training. Run kernel mang tên `student-v5-2210` được tính đúng là V6.1 theo metadata; V5 thật chưa được tick.

## Seed và cân bằng evidence — cập nhật 20/10/2026

**Seed:** 21 notebook Teacher/Student đang duy trì (không Legacy/output) dùng `SEED=42` cho Python, NumPy, Torch CPU, CUDA từng GPU/toàn GPU; TrainingArguments nhận cả `seed` và `data_seed`. Worker kế thừa `PYTHONHASHSEED` và `CUBLAS_WORKSPACE_CONFIG` ngay từ lúc khởi động. Tắt cuDNN benchmark/TF32, bật deterministic algorithms ở chế độ **warn-only** để không chặn NF4. Cấu hình và phiên bản thư viện được lưu trong `reproducibility.json`. Các helpers đã nhúng sẵn: chỉ upload notebook, không cần upload folder resources.

Cần giữ cùng GPU, thư viện, data SHA, seed và settings để tái hiện; không hứa bitwise giữa các môi trường hay kernel 4-bit không deterministic. `PYTHONHASHSEED` không thể thay đổi hash của kernel notebook đã khởi động, nhưng có hiệu lực với mọi worker mới. Khởi động session sạch trước run. [Giới hạn tái hiện của PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html).

**Hai Student V3.1:** chọn Teacher sao cho tỷ lệ R1/R2/SAME/MISSING của **mỗi aspect** giữa nhóm có và không có evidence lệch tối đa 3 điểm phần trăm. Giữ phân phối tự nhiên của Gold; không ép mỗi nhãn thành 25%. Selection chỉ dùng train Gold và priority, không dùng validation/test, predictions hoặc confidence.

```python
TEACHER_FULL_PATH = None  # Bắt buộc đặt path JSONL sau khi upload lên Kaggle
TEACHER_DATA_VERSION = 4  # V4 contract; nguồn generation có thể vẫn là V3
MAX_EVIDENCE_WORDS = 14
HIGH_PRIORITY_MAX_EVIDENCE_WORDS = 12
EVIDENCE_PAIRS = 1423  # Quota tối đa, không phải số bắt buộc
EVIDENCE_BALANCE = {"max_gap": 0.03, "allow_smaller_quota": True}
TEACHER_PRIORITY_POLICY = "balanced_high_preference_v1"
EVIDENCE_LOSS_WEIGHT = 0.4
SEED = 42
```

Dữ liệu 14B mở rộng **đã xoá ngày 30/10/2026, không upload/train mới**. Thống kê lịch sử: **1.733 mẫu = 1.313 high + 420 low**, phục hồi từ output 14B V3 theo validator V4; đây không phải generation V4/P6 mới. Các con số selection bên dưới mô tả corpus lịch sử này, không áp dụng cho Teacher 8B P6.

Với dữ liệu này và seed42/SciPy1.13.1: chọn **1.115 evidence pairs = 1.053 high + 62 low**, còn **2.205 label-only pairs**. Tối ưu ưu tiên high **sau khi** thỏa constraint phân phối; vì vậy một số high vẫn chỉ học Gold. Giữ nguyên **3.320 Gold pairs,415updates/epoch**, loss weight0.4. Lệch lớn nhất giảm từ **17,9274 điểm %** (high-first trên pool mở rộng, quota1.423) còn **2,9971 điểm %**. Không thể giữ đủ1.423 trong ngưỡng3 điểm %: riêng palate=R1 pool chỉ có93, trong khi constraint cần ít nhất123.

Nếu pool không đủ, code giảm quota có log; `allow_smaller_quota=False` sẽ báo lỗi thay vì giảm. Sau khi gặp constraint joint bất khả thi, có bước giảm5%: không tuyên bố quota cuối là tối đa toán học. Không repeat evidence hoặc bỏ Gold pairs. Hệ số loss0.4 giữ nguyên nên giảm coverage cũng giảm tổng ảnh hưởng auxiliary; phải đọc audit, không coi đây chỉ là thay đổi shuffle.

Native V3 vẫn dùng được: đặt `TEACHER_DATA_VERSION=3`, `MAX_EVIDENCE_WORDS=12` và path native V3; giữ validator strict và low policy V3. Với Teacher V4/P6 hoặc V3 revalidated, đặt version4/max14. Không tự trộn 8B/14B hay các source contract/prompt revision; import dừng nếu phát hiện pool trộn. Một file V4 đã có thể dùng là `../../results/teacher/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl`; chọn lại quota theo pool đó, không dùng số1.115 của14B mặc định.

Audit lưu đủ16 aspect/label cells: counts và tỷ lệ hai nhóm, max gap trước/sau, selected high/low IDs, quota, seed, Teacher SHA256/source model/contract/revision và solver version. Chọn bằng [MILP deterministic của SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html) trên CPU, chỉ trước train; không thêm model inference hay GPU pass. Manifest của dataset mở rộng nằm cạnh JSONL, ghi nguồn và SHA256.

Đối chứng0.4/0.0 phải dùng **cùng file Teacher mới, balance config, seed, quota và selected IDs**; đây là selection khác run0.3 lịch sử, không dùng run0.3 đó làm matched control. Label-First vẫn3.320 sequences/epoch; Rationale là3.320 Gold +1.115 evidence sequences/epoch (vẫn3.320pair records), không claim cùng token/compute budget với Gold-only.

Kiểm tra: 70 tests PASS,3SKIP do điều kiện/dependency local; compile/schema của19notebooks và8bản generator trong memory đều pass. Preflight CPU với tokenizer Qwen local: toàn bộ train/val/test vừa input2048/total2560. Label-First max input1414/total1428; Rationale Gold max1287/1301, evidence1034/1195. Chưa full training2×T4.

---



Tài liệu chạy duy nhất cho Teacher và Student. Phần đầu là Student V4–V6; phần sau giữ cấu hình Teacher và các nhánh V2/V3/Hard/Soft để tái lập. Các giới hạn và settings của từng version không dùng thay thế lẫn nhau.

Nguồn hiện tại cho Student V4–V6 là output inference Teacher V4/P6. File 8B đã có sẵn:

```text
../results/teacher/teacher-qwen3-8b-v4-p6-evidence-semantic-2026-10-16-complete.jsonl
```

Upload JSONL này lên Kaggle rồi đặt `TEACHER_FULL_PATH`; đây là Teacher 8B V4/P6 inference, không phải V3 chuyển contract. Giữ cùng corpus cho các comparison Student; không trộn các prompt revisions.

- [Evidence-First V7/V7.1: kế thừa V3/V3.1](#evidence-first-v7-và-v71--hai-nhánh-kế-thừa-26102026)
- [Chạy Student V4–V6](#student-v4-v6)
- [Student V3.1: giữ nguyên số train pairs](#student-v3-1)
- [Student V6.1: nhánh V4 + bridge, độc lập V5](#student-v6-1)
- [Teacher V4 và các nhánh V2/V3, Hard, Soft](#teacher-and-v2-v3)


---

<a id="student-v3-1"></a>

## Student V3.1 — một pair, một record

Có hai notebook độc lập: `SUDO_Student_LabelFirst_V3_1.ipynb` và `SUDO_Student_Rationale_V3_1.ipynb`. Phần đầu dưới đây mô tả Label-First; khác biệt Rationale nằm cuối mục này. Cả hai nhận Teacher native V3 hoặc V4 contract theo config ở mục cập nhật trên; defaults Student1.7B/3epochs/2GPU/NF4/input2048/total2560 và EVIDENCE_LOSS_WEIGHT=0.4.

Dùng **`SUDO_Student_LabelFirst_V3_1.ipynb`** để kiểm tra distillation khi không tăng số examples hoặc optimizer updates. Đây là nhánh độc lập từ Label-First V3; V3 giữ nguyên. Upload một notebook lên Kaggle, bật **2×T4 + Internet**, attach dataset gốc và Teacher đúng `TEACHER_DATA_VERSION` rồi Run All. Không cần checkpoint Student hoặc sinh Teacher mới.

Cell settings đã có defaults:

```python
STUDENT_MODEL = "Qwen/Qwen3-1.7B"  # cũng hỗ trợ Qwen/Qwen3-0.6B
TEACHER_FULL_PATH = None  # Đặt path JSONL mở rộng sau khi upload, xem mục cập nhật trên
OUTPUT_DIR = "/kaggle/working/sudo_student_label_first_v3_1"
EVIDENCE_PAIRS = 1423
EVIDENCE_LOSS_WEIGHT = 0.4
```

Pool priority-mix 14B và pool 14B mở rộng đã bị xoá. Nếu cần native V3, dùng strict output đúng contract; quota phải được kiểm balance lại. Hai lượt mới ở đầu tài liệu dùng Teacher 8B V4/P6 inference.

- Mỗi epoch: **3.320 unique pairs = (3.320−K) label-only + K label+evidence**, K là quota thực tế sau balance. Combined target bắt đầu bằng đủ bốn Gold labels, tiếp theo `<EVIDENCE>` và bốn evidence lines. Không append evidence-only examples. Pair không có Teacher hợp lệ vẫn học Gold labels.
- Loss từng pair: **mean label CE + 0.4 × mean auxiliary CE**; sau đó mean qua pairs. Main coefficient luôn bằng 1, không normalize hai sections chung với nhau. Auxiliary gồm marker, evidence và EOS; label-only EOS thuộc main. `0.4` là hệ số loss, **không phải** fraction examples hoặc gradient; không dùng `LABEL_ONLY_FRACTION`/token weight8 của V3.
- `EVIDENCE_PAIRS` là quota unique tối đa; chọn balance trước, ưu tiên high trong các lựa chọn đạt constraint; deterministic theo seed, thiếu thì giảm quota có log, không repeat/drop pair. `0` tạo labels-only targets, không cần Teacher file.
- Defaults: **3 epochs, LR2e-4, batch/GPU1, accumulation4, NF4, LoRA16/32/dropout0.05, seed42; input2048/total2560**, review đầy đủ, không truncate. Không curriculum, scoring pass, swap, bridge hoặc token cleaning. Dependency Transformers4.56.2/Accelerate1.10.1 được pin cho custom-loss gradient accumulation.
- Preflight **lịch sử, trước balanced selection** với tokenizer Qwen đã lưu và Teacher14B native V3: **3.320 train + 420 val + 410 test đều vừa cap**; train max input1.401, target190, total1.415 tokens. Notebook vẫn kiểm lại khi chạy với corpus/tokenizer/config khác; đây không phải kết quả full training trên GPU.
- Effective batch8 → **415 updates/epoch, 1.245 updates/3 epochs**. Notebook kiểm số pairs chia hết effective batch để không padding lặp/drop pair; nếu đổi batch2 thì đặt accumulation2 để giữ batch8. Smoke test dùng train16. Manifest lưu ordered pair IDs, Teacher SHA256, selection high/low, loss weight và actual optimizer steps.
- Training DDP cả hai T4; validation/test chia inference lên cả hai GPU. Mỗi epoch in validation loss/F1/accuracy/precision/recall tổng và từng aspect, random predictions và runtime/memory. Checkpoint ở `OUTPUT_DIR/checkpoints/`; best adapter theo **validation macro-class F1** tại `OUTPUT_DIR/semantic/label_first/adapter/`. Test dùng adapter này, không dùng Teacher evidence trong input; evaluator MISSING giữ nguyên V3. Loss log có `main_label_ce`, `aux_ce`, `aux_contribution`, `objective`; đây là loss contribution, không phải gradient share.

Đối chứng cùng notebook nếu cần: giữ `EVIDENCE_PAIRS=1423`, mọi settings/input/seed giống nhau, đổi `EVIDENCE_LOSS_WEIGHT=0.0` và dùng OUTPUT_DIR khác. Target tensors, IDs, token counts và updates giữ nguyên, nhưng evidence suffix không nhận loss; causal masking ngăn suffix ảnh hưởng các label trước đó. Đây là control **không auxiliary loss**, không phải target labels-only literal (combined examples không học EOS cuối label). `EVIDENCE_PAIRS=0` là control labels-only thông thường, có chuỗi ngắn hơn và convention EOS khác nên không thay thế control trên.

**Audit V3.1:** không cần config mới; dùng `TRAIN["logging_steps"]` hiện tại. Trước train in coverage Teacher, high/low, phân phối Gold theo từng aspect trên selected Teacher pairs, cùng tổng/median/p95/max token input, label, auxiliary, total. Phân phối audit có cả MISSING; không thay semantics evaluation.

- Mỗi logging window gộp tất cả microbatches trên hai ranks: `main_label_ce`, `aux_ce`, `aux_contribution`, `objective`, `aux_loss_share`, `aux_to_main_loss_ratio`; kèm số pairs/combined pairs, label/aux/input tokens và padding fraction. `window_start_step/end_step` xác định khoảng log, có thể qua ranh giới epoch. `aux_ce` chỉ lấy mean trên combined pairs; `aux_contribution` lấy mean trên **mọi pair**, kể cả label-only đóng góp0. `aux_loss_share = Σ(weight × auxiliary CE) / Σ(objective)`, **không phải gradient share**. Auxiliary token fraction tính cả marker/format/EOS; không phải số lexical evidence tokens.
- Sau mỗi epoch có bảng audit ngay trước validation: số pair seen/unique/missing/repeat thực tế, combined coverage, optimizer updates actual/expected, loss breakdown, tốc độ pairs/s và sequence tokens/s. Thời gian này loại validation/checkpoint ở cuối epoch; sequence tokens gồm input+target, không gồm padding. Hiện riêng pairs/microbatches, thời gian và peak allocated/reserved VRAM/CPU RAM của từng rank. VRAM peak lấy bộ đếm PyTorch hiện tại, có thể gồm model load ở epoch đầu; không đo hardware utilization%.
- Đếm ID từ chính training forwards, không chỉ thống kê dataset kế hoạch. Cuối epoch gộp hai GPU, kiểm đủ mỗi pair đúng1lần, token/exposure counts và updates khớp budget; sai thì lưu audit rồi dừng. Kiểm tra này không đổi sampler, data, loss hay optimizer.
- Log chi tiết tại `OUTPUT_DIR/semantic/label_first/train_metrics.jsonl`: `event=train_window` và `event=train_epoch` (lọc theo `run_id`). File `training_audit.json` cùng folder chứa preflight và audit từng epoch; manifest cuối run nhúng cùng báo cáo. Bảng hiện trực tiếp trong notebook; không cần mở worker log. Không thêm inference, gradient probes hoặc model audit; chỉ cộng counters, một reduction nhỏ mỗi logging window và gộp counters/ID counts mỗi epoch.

Giữ nguyên số pairs/updates chưa đồng nghĩa cùng target tokens hoặc FLOPs với baseline lịch sử. Để claim lợi ích Teacher, cần control cùng Student/model/prompt/seed/budget; baseline T5-large trước đây không phải matched control cho Qwen1.7B. Đã có một run Label-First V3.1 Student0.6B + Teacher14B V3 với weight0.3: test Macro F1=0.6410, best epoch4/5. Weight0.4 là default mới, chưa có kết quả để khẳng định cải thiện.

**Rationale V3.1:** dùng `SUDO_Student_Rationale_V3_1.ipynb`. Kế thừa preprocessing, mapping và evaluator của `SUDO_Student_Distillation_V3.ipynb`; task chính `[LABEL] → đủ bốn Gold labels`, task phụ `[RATIONALE] → bốn dòng evidence`. Không đưa Teacher evidence hoặc Gold vào input inference. Không thêm curriculum/bridge/swap.

```python
OUTPUT_DIR = "/kaggle/working/sudo_student_rationale_v3_1"
EVIDENCE_PAIRS = 1423
EVIDENCE_LOSS_WEIGHT = 0.4
TRAIN["epochs"] = {"rationale": 3}
```

Teacher path/model/các defaults còn lại giống Label-First V3.1 ở trên, đã đặt sẵn trong cell settings. Không cần checkpoint Student hoặc sinh Teacher mới. Mỗi dataset record có một Gold task và tối đa một evidence task; loss từng pair là `Gold_mean_CE + 0.4 * evidence_mean_CE`, evidence bằng0 nếu không có. Mean qua số **pairs**, không qua số sequences; mọi pair giữ hệ số Gold1.

Với K=1.423 (lịch sử): **3.320 pair records =3.320Gold +1.423evidence =4.743task sequences/epoch**; với pool14B mở rộng/balance hiện tại K=1.115 →4.435task sequences/epoch, 415 updates/epoch và1.245updates/3epochs. Như vậy giữ pair/update budget, **không giữ Gold-only sequence/token/compute budget**. Rationale V3.0 xếp hai task thành các dataset examples riêng; V3.1 gom theo pair. Label-First V3.1 chỉ có3.320sequences vì labels/evidence nằm chung target. Không dùng con số3.320records để claim Rationale không tăng training supervision.

Collator flatten các task độc lập thành một model forward cho mỗi pair batch để DDP hoạt động dù hai ranks có số evidence tasks khác nhau; không để evidence sequence làm context cho Gold sequence. `batch_size=1` tính theo pair, có thể thành2task sequences trên GPU, VRAM/padding có thể cao hơn Label-First/Gold-only; giữ NF4 và gradient checkpointing, kiểm pilot Kaggle trước khi tăng batch. Các token caps áp dụng riêng từng sequence, không phải cộng hai tasks rồi truncate. Validation/test dùng prompt/target Gold gốc của Rationale V3 (có EOS khi tính CE), evaluator MISSING giữ nguyên.

Audit hiện riêng `pairs_seen`, `sequence_examples_seen`, token sums và `by_task` (label/evidence). Mỗi epoch kiểm3.320unique pair exposures,3.320+Ktask sequences, token sums và415updates đúng kế hoạch; hai GPU cùng contribute trước validation. Logs/report ở `OUTPUT_DIR/semantic/rationale/`; best adapter trong `adapter/` dưới folder này, epoch checkpoints tại `OUTPUT_DIR/checkpoints/`. `aux_loss_share` vẫn là phần giá trị loss, không phải gradient share. Weight0.0 giữ tasks/pair IDs/budget để làm no-aux-loss control; Rationale Gold task vẫn học EOS bình thường, evidence task có zero loss.

Preflight **lịch sử, trước balanced selection** với Teacher14B V3 priority mix và tokenizer Qwen đã lưu: Gold task max input1.287/total1.301 tokens; evidence task max input1.011/target173/total1.141 tokens. Cả3.320train Gold +1.423evidence +420val +410test vừa input2048/total2560. Đã kiểm CPU loss/gradients, collator nullable auxiliary qua Arrow, audit counters và worker compile; chưa full training/đo VRAM2×T4 trên Kaggle.

---

### Đối chứng weight0.4/0.0 (20/10/2026; dùng selection balanced mới ở đầu tài liệu)

Ưu tiên **hai run Label-First V3.1 Student0.6B + Teacher14B V3**, không cần sinh Teacher mới. Run đã tải có weight0.3,5epochs,batch/GPU2,accumulation2; kernel slug ghi8B nhưng SHA256 xác nhận14B, nên giữ Teacher14B, nhưng dùng cùng selection mới giữa hai arms; run0.3 lịch sử không còn là matched control.

| Run | Weight | Mục đích | OUTPUT_DIR |
|---|---:|---|---|
| LF0.6B / Teacher14B / w04 | 0.4 | So với kết quả weight0.3 đã có | /kaggle/working/lf_v31_s06_t14_w04 |
| LF0.6B / Teacher14B / w00 | 0.0 | Matched no-aux-loss control | /kaggle/working/lf_v31_s06_t14_w00 |

Cả hai chạy notebook `SUDO_Student_LabelFirst_V3_1.ipynb`, dataset gốc và **cùng** Teacher14B mở rộng path + balance config ở đầu tài liệu. Giữ:

```python
STUDENT_MODEL = "Qwen/Qwen3-0.6B"
EVIDENCE_PAIRS = 1423  # Giữ cả ở control weight0 để tasks/tensors/IDs giống nhau
TRAIN["epochs"] = {"label_first": 5}
TRAIN["batch_size"] = 2
TRAIN["gradient_accumulation"] = 2
SEED = 42
```

Đặt weight/OUTPUT_DIR theo bảng; giữ settings của hai arms giống nhau. Run0.3 dùng selection cũ nên không phải matched control. Effective batch8 →415updates/epoch,2075updates/5epochs ở cả hai arms. Khởi tạo từ cùng base Student, không tiếp tục từ adapter đã train0.3. Giữ test ngoài quá trình chọn weight; chọn bằng validation, báo cáo test đã quan sát minh bạch. Control0 giữ combined suffix nhưng zero auxiliary loss, không phải target labels-only literal.

Ước lượng sau chỉ áp dụng selection1.423 lịch sử, không tự tương đương với K1.115 hiện tại. Weight0.4 gần **tỷ trọng hệ số loss tổng thể** của Label-First V3 cũ nếu cũ dùng token weights8:1 và mix70/30: từ1.423targets thực tế, ước lượng lambda≈0.388. Metadata lịch sử không lưu đầy đủ token weights nên đây là ước lượng có điều kiện, không exact gradient/trajectory matching. **Không áp phép tương đương này sang Rationale**: hai task/pool/loss khác nhau. Cả hai notebooks được đặt default0.4 theo cấu hình mới thống nhất, nhưng0.4 của Rationale vẫn là setting thử nghiệm.

Sau hai run trên, nếu đánh giá thêm Rationale thì chạy `SUDO_Student_Rationale_V3_1.ipynb` với cùng corpus/model/seed/5epochs và hai arms weight0.4/0.0, OUTPUT_DIR riêng, TRAIN epochs key là rationale. Batch tính theo pair và collator có thể tạo2task sequences/pair; kiểm pilot VRAM trước khi dùng batch2, nếu cần dùng batch1/accum4 cho cả hai arms. Chưa cần mở toàn bộ ma trận8B/14B ×0.6B/1.7B trước khi có control này.

---

<a id="student-v4-v6"></a>

## Chạy Student V4–V6

## Chạy Student V4–V6

Cập nhật 16/10/2026. Chỉ **gold + evidence + semantic**. Mỗi notebook độc lập: upload đúng một `.ipynb` lên Kaggle, bật **2×T4 + Internet**, sửa settings rồi Run All. Không cần upload `../resources/`.

### 1. Notebook và thứ tự chạy

| Version | Rationale | Label-First | Phần thêm |
|---|---|---|---|
| V4 | `SUDO_Student_Rationale_V4.ipynb` | `SUDO_Student_LabelFirst_V4.ipynb` | H1 riêng Label-First; H4 curriculum; H6 swap, mặc định tắt |
| V5 | `SUDO_Student_Rationale_V5.ipynb` | `SUDO_Student_LabelFirst_V5.ipynb` | Kế thừa V4 + H3 Token Cleaning |
| V6 | `SUDO_Student_Rationale_V6.ipynb` | `SUDO_Student_LabelFirst_V6.ipynb` | Kế thừa V5 + H5 evidence→joint-label bridge |
| V6.1 | `SUDO_Student_Rationale_V6_1.ipynb` | `SUDO_Student_LabelFirst_V6_1.ipynb` | Kế thừa trực tiếp V4 + H5; không H3 Token Cleaning |

Tên `SUDO_Student_Distillation_V4.ipynb` được thay bằng `SUDO_Student_Rationale_V4.ipynb`. V2/V3/Legacy và historical results giữ nguyên. H2 context overlay chưa implement đợt này.

Chạy V4 trước cho từng strategy. V5/V6 dùng **best adapter V4 cùng model/strategy làm reference cố định để scoring**; training vẫn khởi tạo từ base Student, không tiếp tục train từ reference. Reference chọn bằng validation, không bằng test. Giữ cùng reference khi so V5 với V6. Không cần sinh Teacher thêm lần nữa.

### 2. Settings cần sửa

```python
STUDENT_MODEL = "Qwen/Qwen3-1.7B"
DATASET_PATH = "/kaggle/input/datasets/nhphuoc/data-training"
TEACHER_FULL_PATH = "/kaggle/input/<teacher-dataset>/<teacher-v4-p6-full>.jsonl"
OUTPUT_DIR = "/kaggle/working/<ten-run-rieng>"
```

Teacher JSONL cần contract V4 `sudo_gold_evidence_v4`, đúng condition/supervision, ID/hash/gold và EOS. Ưu tiên corpus P6 mới; không trộn prompt revisions để so như cùng experiment. V2/V3 cần chuyển/revalidate contract trước; đổi tên file không đủ. Student kiểm lại high/low, dùng high trước low.

V5/V6 cần thêm:

```python
REFERENCE_CHECKPOINT_PATH = "/kaggle/input/<checkpoint-dataset>/<best-adapter-v4>"
```

Upload cả folder adapter gồm `adapter_config.json`, `adapter_model.safetensors`, tokenizer files và **`checkpoint_metadata.json`**. Reference cần metadata xác nhận model/strategy/semantic; hoặc giữ run `manifest.json` đúng nguồn ngay ở folder cha adapter. Thiếu thông tin sẽ báo chưa xác minh và dừng reference scoring, không tự đoán strategy từ notebook hoặc tên folder. Không tự viết metadata suy đoán cho checkpoint lịch sử. Không dùng reference 1.7B cho Student 0.6B. Reference có thể đã ghi nhớ train; score không chứng nhận evidence đúng nghĩa.

Defaults: **1.7B, 3 epochs, LR 2e-4, batch/GPU 1, accumulation 4, NF4, LoRA r16/alpha32/dropout0.05, seed42**. Effective batch=8. Input cap **2048** gồm toàn bộ chat; total cap **2560** gồm input+target+EOS. Giữ review đầy đủ, không cắt token; preflight actual targets kể cả swap/bridge. Vượt cap sẽ báo lỗi để tăng giới hạn. Chưa có audit toàn bộ corpus P6 mới để cam kết vừa cap.

`LABEL_FRACTION=0.7` điều khiển tỷ lệ **examples**, trước bridge/DDP padding:

- Rationale: 3.320 label-only + 1.423 evidence-only slots.
- Label-First: 3.320 label-only + 1.423 combined slots; combined cũng có đủ bốn Gold labels.

Auxiliary quota cố định qua epochs. Unique high trước low; chỉ lặp sau khi hết unique. Không tự luân phiên sang Teacher IDs chưa dùng ở epoch sau.

### 3. Enhancement và controls

**H1 — Label-First:** label/auxiliary có mean CE riêng. `SECTION_ALPHA=None` lấy mean hệ số label của weighted-token control trên selected combined train targets. `LABEL_TOKEN_WEIGHT=8`, `AUX_TOKEN_WEIGHT=1` dùng tính hệ số này, độc lập với `LABEL_FRACTION`. Combined loss=α×label mean CE+(1−α)×aux mean CE; label-only giữ convention EOS cũ. `SECTION_LOSS=False` là weighted-token control với cùng examples. Có decoded group preview.

**H4 — Curriculum:** `CURRICULUM={"enabled":True,"start_strength":0.6}`. Score mean lexical-evidence NLL một lần bằng frozen Student; V4 reference `None` dùng base Student. Strength 0.6→0.3→0 với 3 epochs; epoch cuối random. Chỉ đổi auxiliary ordering; giữ Gold slot locations và exposure. `enabled=False` là random-order control. NONE-only không có lexical score, thuộc nhóm neutral/random. Difficulty không phải quality/confidence.

Nếu chỉ1epoch, convention hiện tại giữ `start_strength` cho epoch đó; không tự đổi thành random. Muốn random đặt `enabled=False` hoặc `start_strength=0`.

**H6 — Swap:** `SWAP_FRACTION=0.0` mặc định. Đặt 0–1, ví dụ `0.25`: thay 25% label-only slots bằng pair đảo chiều và đổi R1↔R2; SAME/MISSING giữ nguyên. Deterministic theo seed, không append data/steps. Với 1.0, mọi label-only slot được đảo; combined/evidence vẫn hướng gốc. Chưa có position-bias diagnostic riêng để kết luận swap có ích.

**H3 — V5/V6:** `CLEANING={"mode":"score","retain_fraction":0.6}`. Score NLL_base−NLL_reference, giữ ceil(60% lexical tokens) mỗi auxiliary example theo score giảm dần. `random` giữ cùng quota ngẫu nhiên; `off` không mask. Không mask label, format, NONE hoặc EOS; tokens vẫn nguyên trong context. H1 coefficient tính từ groups gốc, không đổi theo cleaning. Mask không giảm forward cost/VRAM và không bảo đảm giữ negation/scope.

**H5 — V6:** `BRIDGE={"mode":"evidence","pairs":256,"task_scale":0.1}`. Thêm tối đa256 unique IDs từ selected Teacher pool: reviews+evidence→đủ bốn Gold labels. Input không chứa gold. `replay` dùng cùng IDs, reviews→Gold, cùng scale/count/steps để đối chứng extra-Gold exposure; `off` bỏ bridge. Eligibility kiểm cho cả hai arms trên cùng IDs; giảm quota nếu thiếu, không drop main Gold pairs. Chưa semantic-audit informativeness của bridge IDs; high priority không chứng minh evidence informative.

`task_scale=0.1` nhân loss từng bridge/replay example rồi mean qua batch; không phải 10% dataset/gradient. Với đủ3.320pairs, fraction0.7,256bridge: cả evidence/replay có4.999examples, pad5.000slots→625steps/epoch,1.875steps/3epochs. V4/V5 không bridge:4.743examples, pad4.744→593steps/epoch,1.779steps/3epochs. Padding IDs cố định và được log. So V6-vs-V5 đơn lẻ chưa tách hiệu ứng thêm training.

Versions mặc định cộng dồn. Để đo từng contribution, chỉ đổi một option, giữ teacher IDs/reference/seed/TRAIN/EVAL. So bridge với `replay`, cleaning với `random`/`off`, curriculum với `enabled=False`, H1 với `SECTION_LOSS=False`. Không dùng test để chọn cấu hình.

### 4. Chi phí và kết quả

Scoring train-only trước DDP, GPU0/batch1/không gradient: V4 một pass; V5/V6 hai pass base/reference, load tuần tự. GPU1 có thể rảnh ở bước này. `SCORING_CACHE_PATH` tùy chọn để reuse cache đã upload, chỉ khi fingerprint khớp. **Training dùng DDP cả hai GPU; inference chia pairs cho hai GPU.** Không cần Teacher weights trong Student session.

Cache kiểm đủ required phases, token count và finite values. Chuyển cleaning `off→score` sẽ tính bổ sung base phase nếu thiếu, giữ reference phase hợp lệ; `score→off` và `random→score` có thể reuse scores tương ứng. Giữ cùng `REFERENCE_CHECKPOINT_PATH` khi so các cleaning modes: difficulty luôn là frozen-reference lexical NLL, không tự đổi theo cleaning mode. Manifest có `curriculum_source.fingerprint` để đối chiếu. Nếu đổi reference thì đó là đổi điều kiện thí nghiệm.

`OUTPUT_DIR/semantic/` chứa selection IDs, `enhancement_manifest.json`, encoded payload, scoring cache, curriculum order mỗi epoch. Manifest log α, task counts, retained tokens, padding, batches/steps; cuối train assert optimizer steps thực tế. Resources phát triển đã được nhúng vào notebook.

Field `exposure` trong manifest tách nominal counts, exposure mỗi epoch gồm padding và planned run totals: Gold tính cả combined/bridge/replay, kèm label/aux/lexical token counts trước/sau cleaning và orientation. Group auxiliary chứa cả formatting/EOS theo convention; lexical counts mới chỉ evidence content. Đây là số lượng supervision, không phải gradient contribution.

V6 xuất `paired_control` ngay trong manifest, không thêm file spec riêng. Hai run evidence/replay phải có cùng `paired_control.fingerprint`; field này kiểm main examples/tensors, IDs/Gold của extra slots, Teacher identity, initialization, reference/difficulty, α, settings và budget. Ví dụ kiểm sau khi tải cả hai run:

```python
import json
from pathlib import Path
a = json.loads(Path("run_evidence/semantic/enhancement_manifest.json").read_text())["paired_control"]
b = json.loads(Path("run_replay/semantic/enhancement_manifest.json").read_text())["paired_control"]
assert a["applicable"] and b["applicable"]
assert {a["arm"], b["arm"]} == {"evidence", "replay"}
assert a["fingerprint"] == b["fingerprint"], "Comparison settings/data differ; inspect shared specs."
```

Không tự claim comparison sạch chỉ vì fingerprint khớp: token/input cost hai arms khác nhau; presence/NONE shortcuts vẫn cần audit nếu muốn claim lexical-evidence transfer.

Mỗi epoch in validation metrics/loss/predictions; checkpoint lưu trong `OUTPUT_DIR/checkpoints/`. Best adapter theo validation macro-class F1 ở `OUTPUT_DIR/semantic/<strategy>/adapter/`. Test dùng adapter này, xuất HTML/CSV/JSON tổng/per-aspect và runtime/memory. Giữ evaluator MISSING hiện tại. Không thêm exact-resume tự động; reference adapter không phải optimizer resume.

Best adapter và epoch checkpoint đều có metadata nguồn run, model/strategy, Teacher hash, dataset hash, selected epoch/step và validation selection. Metadata của best adapter không bị cập nhật thành epoch cuối nếu epoch cuối kém hơn.

Training loss diagnostics gộp toàn khoảng logging qua mọi microbatches/ranks, ghi vào `train_metrics.jsonl` hiện có: `main_label_ce`, `aux_ce`, `bridge_loss_unscaled`, `replay_loss_unscaled`, `objective` và các contribution đã weighting; kèm `_sum`/`_examples` để kiểm denominator. Raw section CE là mean các per-example means, không phải token mean. Bridge/replay tách riêng; LF label-only EOS tính vào main-label contribution. Không đổi loss dùng backward. Thêm một all-reduce nhỏ ở mốc logging, không thêm model forward. Validation history có global step. Không thêm logger framework hoặc file audit mới.

Đã chạy static/CPU smoke tests; chưa full training/đo VRAM trên Kaggle. H1/H3/H4/H5/H6 là adaptations cần ablation, chưa có bằng chứng tăng F1 từ notebooks mới.


---

<a id="student-v6-1"></a>

## Student V6.1 — V4 + bridge, độc lập V5

Cập nhật 17/10/2026. Dùng `SUDO_Student_Rationale_V6_1.ipynb` hoặc `SUDO_Student_LabelFirst_V6_1.ipynb`. V6.1 giữ các task/loss/curriculum/swap của V4 rồi thêm H5; **không Token Cleaning H3**. V6 ban đầu (V5 + H5) giữ nguyên để so sánh.

**Hai input:** dataset SUDO gốc và Teacher accepted JSONL đúng contract V4. Có thể dùng Teacher P6 mới hoặc Teacher V3 đã revalidate sang V4; không đưa native V3 JSONL trực tiếp vào notebook. Giữ cùng file Teacher với run V4 dùng để so sánh. Nếu Teacher chưa chạy hết, ghi nhận run dùng accepted subset và không thay corpus giữa các arms.

Chỉ upload một notebook, bật 2×T4 + Internet, sửa hai path trong cell settings rồi Run All:

```python
TEACHER_FULL_PATH = "/kaggle/input/<teacher-dataset>/<accepted-teacher>.jsonl"
REFERENCE_CHECKPOINT_PATH = None
BRIDGE = {"mode": "evidence", "pairs": 256, "task_scale": 0.1}
```

Không cần checkpoint V4/V5. `None` dùng frozen base Student cho H4 như V4; training cũng khởi tạo mới từ base. Giữ defaults **Qwen3-1.7B, 3 epochs, LR2e-4, batch/GPU1, accumulation4, fraction0.7, swap0, NF4, input2048/total2560**. `CLEANING` không có option ở cell1 và được cố định `off` trong setup; không cắt loss evidence xuống60% như V5/V6. Input/target được preflight, không tự truncate.

Task chính vẫn `reviews → đủ bốn labels`; task bridge train-only là `reviews + evidence → đủ bốn Gold labels`. Validation/test không có Teacher evidence. Scoring H4 hiện chạy GPU0; train DDP, validation và test chia trên hai GPUs.

Để đánh giá contribution H5, chạy cùng notebook lần hai với:

```python
BRIDGE = {"mode": "replay", "pairs": 256, "task_scale": 0.1}
OUTPUT_DIR = "/kaggle/working/student_v6_1_<strategy>_replay"
```

Giữ Teacher/model/seed/TRAIN/reference giống arm evidence. Replay dùng cùng IDs, full Gold labels, scale/count/optimizer-step budget nhưng không cung cấp evidence. Kiểm hai `paired_control.fingerprint` bằng nhau. `task_scale=0.1` là hệ số loss mỗi example, không phải10% dữ liệu. `BRIDGE["mode"]="off"` trả về objective V4 để kiểm parity; so trực tiếp V4 với V6.1 evidence vẫn có confound thêm Gold/steps.

Với đủ3320Gold, fraction0.7 và đủ256bridge: **4999examples, 625optimizer steps/epoch, 1875steps/3epochs** sau padding; evidence/replay có cùng budget. Checkpoint mỗi epoch trong `OUTPUT_DIR/checkpoints/`; best theo validation tại `OUTPUT_DIR/semantic/<strategy>/adapter/`. `STUDENT_VERSION="6.1"` được lưu riêng trong manifests/checkpoint metadata; không ghi đè output V6.

V6.1 không yêu cầu chạy V4 trước về mặt kỹ thuật; chạy V4 trước giúp có control để đánh giá enhancement. Đây là nhánh ablation triển khai từ H5 hiện có, chưa có bằng chứng tăng F1 và chưa full training trên Kaggle.

---

<a id="teacher-and-v2-v3"></a>

## Teacher V4 và các nhánh V2/V3, Hard, Soft

## Hướng dẫn training SUDO Distillation V2–V6

**Student V4–V6 (16/10/2026):** sáu notebooks Rationale/Label-First. Xem [`TRAINING_GUIDE.md#student-v4-v6`](TRAINING_GUIDE.md#student-v4-v6) để chọn file, settings và controls. Defaults: evidence/semantic, Qwen3-1.7B, 3 epochs, input2048/total2560, 2GPU. V4=H1(Label-First)+H4+H6(default0); V5 thêm H3; V6 thêm H5. V5/V6 cần best adapter V4 cùng Student/strategy để scoring; training vẫn từ base. Các cấu hình V2/V3 bên dưới giữ để tái lập, không phải defaults V4–V6.

Sau review16/10: upload kèm `checkpoint_metadata.json` của reference adapter hoặc run manifest tương ứng; không đoán strategy của artifact thiếu nguồn. Cache phase/diagnostics/exposure đã sửa; settings mặc định giữ nguyên. Chi tiết nhận xét nào FIXED/PASS/SKIPPED: [`IMPLEMENTATION_REFERENCE.md#review-decisions`](IMPLEMENTATION_REFERENCE.md#review-decisions).

### Notebook cần dùng

| Mục đích | File |
|---|---|
| Sinh Teacher token-grounded evidence mới | `SUDO_Teacher_Supervision_V4.ipynb` |
| Rationale với Teacher V4 | `SUDO_Student_Rationale_V4.ipynb` |
| Label-First với Teacher V4 | `SUDO_Student_LabelFirst_V4.ipynb` |
| Thêm Token Cleaning | `SUDO_Student_Rationale_V5.ipynb`, `SUDO_Student_LabelFirst_V5.ipynb` |
| Thêm evidence→joint-label bridge | `SUDO_Student_Rationale_V6.ipynb`, `SUDO_Student_LabelFirst_V6.ipynb` |
| Sinh Teacher multi-span evidence mới | `SUDO_Teacher_Supervision_V3.ipynb` |
| Distillation thông thường với multi-span evidence | `SUDO_Student_Distillation_V3.ipynb` |
| Teacher/Student single-span cũ để tái lập kết quả | `SUDO_Teacher_Supervision_V2.ipynb`, `SUDO_Student_Distillation_V2.ipynb` |
| Label-first với Teacher V3 strict | `SUDO_Student_LabelFirst_V3.ipynb` |
| Label-first V2 để tái lập run Teacher V2 cũ | `SUDO_Student_LabelFirst_V2.ipynb` |
| Soft-label KD | `SUDO_SoftLabel_KD_V2.ipynb` |
| Hard mining, Hard-SFT, Hard-KD | `SUDO_Student_Hard_V2.ipynb` |

Các file có `Legacy` chỉ để tham khảo. Với run evidence mới, dùng Teacher V4 và Student Rationale V4 hoặc Label-First V4. V4 cho phép evidence rút gọn nhưng yêu cầu mọi từ phải xuất hiện trong đúng review; không đưa JSONL V2/V3 trực tiếp vào Student V4 nếu chưa chuyển contract bằng tool revalidate.

### Teacher/Student V4 — cấu hình khuyến nghị

#### Kiểm tra input thực tế — 16/10/2026

Teacher V4 P6 mặc định `MAX_INPUT_TOKENS=2560`, `MAX_REVIEW_CHARS=None`, `MAX_NEW_TOKENS=384`. Đã đo đầy đủ3320train pairs bằng tokenizer chính thức Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, Transformers4.56.2/tokenizers0.22.1; cùng chat template và enable_thinking=False như notebook. Có cả hai few-shot, actual reviews/gold, generation prefix và cả hai suffix retry có thể xuất hiện; không tải weights/generate output.

| Label format | Max input ban đầu | Max kể cả retry | Vượt2560 |
|---|---:|---:|---:|
| semantic | 1874 | 1938 | 0/3320 |
| numeric | 1862 | 1926 | 0/3320 |

Cap2560 còn622tokens so với maximum đo được; không cần tăng thêm. Row dài nhất là791 (0-based). Dataset gốc local có3320pairs;1683sample hashes có trong Teacher8B V3 strict history đều khớp, không mismatch. Chi tiết/checksums trong `TEACHER_V4_INPUT_LENGTH_AUDIT.json`. Kết quả áp dụng cho full/gold/evidence/P6/Qwen3-8B và dữ liệu đã đo; đổi model/prompt/dataset/hard requests cần chạy lại preflight. Không cắt reviews, không đổi evaluation hoặc data split.

V4 giữ output bốn dòng như V3, nâng `MAX_EVIDENCE_WORDS=14` và dùng policy `format_eos_multispan_token_grounded_v5`. Grounding không yêu cầu cụm từ liên tục: evidence hợp lệ khi từng từ, sau chuẩn hóa hoa thường và dấu câu, tồn tại ở đúng review. Target leakage, quan hệ `NONE`/gold, format và EOS vẫn được kiểm tra.

Prompt Teacher ưu tiên chunk liên tục lấy trực tiếp từ review và yêu cầu tách các từ ở xa nhau thành nhiều chunk bằng `;`. Với gold non-missing (`R1/R2/SAME` hoặc `1/-1/0`), cả hai phía bắt buộc khác `NONE`; retry prompt yêu cầu sinh lại theo toàn bộ system rules, đủ requested aspect lines và word cap; không nhắc riêng các rules grounding/presence.

Teacher V4 evidence hiện dùng `PROMPT_REVISION="p6-evaluative-context"`: kiểm từng review độc lập; MISSING không có nghĩa cả hai phía NONE; ưu tiên fragments giữ negation, intensity và scope trước descriptors bổ sung. Few-shot minh họa đủ bốn nhãn và trường hợp Review 1 thiếu nhưng Review 2 có evidence. Không yêu cầu câu hoàn chỉnh, không thêm semantic model audit hoặc partial retry; retry vẫn toàn request và cap 14/high cap 12 giữ nguyên. Flow và full prompt nằm trong [`IMPLEMENTATION_REFERENCE.md#flow-and-prompts`](IMPLEMENTATION_REFERENCE.md#flow-and-prompts).

P6 hiện tại (16/10): sửa few-shot1 để preferences được writer evaluation hỗ trợ; giải thích SAME/0 gồm tương đương hoặc text không xác lập preference; nhận diện aspect từ context nhưng chỉ lấy source-supported evidence; retry dùng "Generate a new response". Giữ đúng hai few-shot, ví dụ2 không đổi. Không áp dụng enhancement4: rule negation/intensity/scope và keyword/fragment semantics hiện có, validator và word cap giữ nguyên. System309từ, tăng18từ so với P5 (word count, không phải token count). Không thêm feedback theo aspect/side, model audit hoặc partial retry. Cần preflight input+retry; không merge P5/P6 như cùng prompt package.

Lịch sử P5 compact: system evidence giảm515→291từ, gộp các rule trùng ý; retry rút gọn nhưng vẫn nhắc system constraints và cap từ hyperparameter. Giữ nguyên hai few-shot, format, grounding, NONE/gold và negation/intensity/scope; không thêm sentiment nếu nguồn chỉ mô tả. Explanation/Student/settings/evaluation giữ nguyên. Token count thật cần đo bằng Kaggle preflight; không đảm bảo toàn corpus vừa2048 chỉ từ số từ. Chạy notebook từ settings; P5 là output mới, không resume/merge P4 như cùng prompt package.

Cập nhật16/10/2026: full evidence có đúng hai few-shot, tối đa hai. Ví dụ thứ hai minh hoạ SAME do các thuộc tính taste khác nhau nhưng không thể hiện ưu tiên, vẫn output đủ bốn aspect. System prompt giữ nguyên; cả hai ví dụ được đưa vào cache signature. Hard/explanation không thêm few-shot. P4 lưu output mới, không resume P3; preflight gồm cả hai ví dụ và retry.

Bản sửa correctness 15/10/2026 giữ prompt P3, thêm `validation_revision="v4-guards-20261015"`: preflight cả retry evidence; xử lý input overflow theo request; cache kiểm sample hash/request key và revalidate raw output; priority được tính lại khi resume; recovery giữ records ngoài selection và cách ly fragment cuối JSONL ghi dở. Teacher/Student V4 cho phép từ nguồn `same`/`missing` trong phrase nhưng vẫn cấm output nhãn/target relation. Giữ mapping gold hợp lệ, từ chối boolean/thập phân sai miền. Chạy lại notebook từ settings để cập nhật worker; không cần thêm settings. Các kiểm tra không chứng nhận evidence đúng nghĩa và không thêm GPU/model audit. `no_gold` chưa phải ablation gold-free vì acceptance còn dùng gold; hướng hiện tại dùng `gold + evidence`.

Revision được lưu trong metadata, cache key và tên output; P6 là prompt package mới, không resume/merge với P5/P4/P3/P2 hoặc artifact P1/V3. Giữ dữ liệu cũ và chạy output mới để so sánh; muốn resume P6 phải giữ settings/date/prompt tương ứng. Teacher V3 và nhánh explanation giữ prompt revision hiện có; không gọi thay đổi prompt này là đã chứng minh tăng F1 hoặc task-agnostic generalization.

Teacher ghi `quality_priority=high` cho record vẫn đạt chuẩn V3 strict; record chỉ hợp lệ nhờ token-grounding, 13–14 từ, safe layout repair hoặc recovery được ghi `low`. Student luôn dùng hết quota từ `high` trước rồi mới lấy `low`, và lưu audit tại `teacher_priority_selection.json`. Xem [`IMPLEMENTATION_REFERENCE.md#validity-priority`](IMPLEMENTATION_REFERENCE.md#validity-priority).

Teacher V3 và V4 đều hỗ trợ chạy riêng rejected IDs:

```python
START_FROM = None
EXTRA_IDS = []
RETRY_IDS_PATH = "/kaggle/input/<dataset>/<file>.retry-ids.json"
```

`RETRY_IDS_PATH` nhận JSON có key `quality_review_ids`, `retry_ids`, `rejected_ids`, hoặc nhận trực tiếp quality-review JSONL. Output có hậu tố `_retry-ids`.

Upload danh sách rejected IDs từ chính output inference để Teacher chỉ chạy lại các ID đó. Chỉ merge các phần chạy tiếp nếu provenance/prompt package tương thích. Với prompt P6 mới, lưu corpus riêng; không chuyển contract hoặc phục hồi output bị loại thành một corpus train mới theo quy tắc dữ liệu hiện tại.

### Cấu hình đề xuất cho các nhánh V2/V3

Dùng `Qwen3-8B` làm Teacher và `Qwen3-1.7B` làm Student trên `2 × T4`.

| Run | Epoch | LR | Batch/GPU | Grad accum | Thiết lập chính |
|---|---:|---:|---:|---:|---|
| Student distillation thường | 3 | `2e-4` | 1 | 4 | label fraction `0.7` |
| Label-first V3 | 3 | `2e-4` | 1 | 4 | label weight `8`, aux weight `1`, label-only `0.7` |
| Soft-label KD | 3 | `2e-4` | 1 | 4 | `lambda=0.5`, `T=2`, candidate microbatch `4` |
| Hard-SFT / Hard-KD Stage 2 | 2 | `2e-5` | 1 | 4 | hard-label `0.30`, evidence tối đa `0.15` |

Giữ `QUANT_4BIT=True`, LoRA `r=16`, `alpha=32`, dropout `0.05`, `max_input_tokens=1536`, `max_train_tokens=1792`. Nếu token audit báo vượt giới hạn, tăng cả hai; notebook không tự cắt token.

### 1. Distillation thông thường

#### Sinh Teacher full multi-span evidence V3

Trong `SUDO_Teacher_Supervision_V3.ipynb`:

```python
MODE = "full"
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
LABEL_FORMAT = ["semantic"]
TEACHER_MODEL = "Qwen/Qwen3-8B"
NUM_GPUS = 2
QUANT_4BIT = True
MAX_INPUT_TOKENS = 2048
MAX_NEW_TOKENS = 384
MAX_EVIDENCE_WORDS = 12
RETRIES = 3
START_FROM = None
MAX_SAMPLES = None
```

V3 cho phép một hoặc nhiều evidence chunks trên mỗi review/aspect. Dấu `;` phân cách chunks; các dạng `A;B`, `A; B`, `A ;B`, `A ; B` đều hợp lệ và được lưu canonical thành `A ; B`. Dấu phẩy vẫn được giữ bên trong chunk. Từng chunk phải xuất hiện trong đúng review sau khi chuẩn hóa hoa thường, dấu câu và khoảng trắng; tổng mọi chunk trên một phía không quá `MAX_EVIDENCE_WORDS`. Với gold `R1/R2/SAME`, cả hai phía phải có evidence. Với `MISSING/null`, ít nhất một phía phải là `NONE`; `NONE | NONE` vẫn hợp lệ khi cả hai review đều thiếu evidence.

Mỗi chunk V3 phải giữ nguyên toàn bộ chuỗi từ liên tiếp trong nguồn. Nếu các từ cần lấy không liền nhau, Teacher phải tách thành nhiều chunk thay vì bỏ từ ở giữa. Retry prompt cũng bắt buộc cả hai phía non-`NONE` khi gold là quan hệ non-missing.

Contract V3 là `sudo_gold_evidence_v3`, quality policy là `format_eos_multispan_grounded_v4`. Prompt/hash/contract khác V2 nên phải chạy từ đầu, không resume bằng cache single-span.

Teacher full evidence dùng một lượt few-shot `user → assistant`; assistant example chỉ gồm đúng bốn dòng evidence, không có heading. Student học evidence dưới prompt auxiliary `[RATIONALE]`, nhưng validation/test inference dùng `[LABEL]` và output một dòng đủ bốn nhãn.

Không dùng recovery để nâng output bị loại thành Teacher train data mới. Các utility recovery được giữ làm mã tham khảo lịch sử, không nằm trong quy trình train hiện tại.

#### Train Student

Trong `SUDO_Student_Distillation_V3.ipynb`, đặt `TEACHER_FULL_PATH` tới Teacher V3 JSONL vừa sinh, sau đó chạy toàn bộ notebook. Student kiểm tra lại contract, quality policy, từng grounded chunk, giới hạn tổng 12 từ và quan hệ `MISSING/NONE` trước khi train. Main target và inference luôn là một dòng đủ bốn labels; multi-span evidence chỉ là auxiliary supervision.

V3 native accepted records có priority `high`. Nếu file đã qua recovery và có record `low`, Student chỉ dùng chúng sau khi pool `high` không đủ quota auxiliary.

Với Teacher Qwen3-14B V3, strict output còn giữ có 1.313 records. Pool tuyển chọn 1.313 high +110 low đã xoá theo yêu cầu; không dùng lại file priority-mix trên Kaggle cho run mới. Chọn quota trong code Student từ output inference đúng contract; không chuẩn bị một pool bổ sung bên ngoài.

Teacher JSONL V2 không dùng trực tiếp cho Student V3 vì khác contract và delimiter. Chọn checkpoint bằng validation macro-class F1; không chọn bằng test.

### 2. Label-first V3

Dùng `SUDO_Student_LabelFirst_V3.ipynb` với Teacher V3 strict JSONL (`sudo_gold_evidence_v3`, `format_eos_multispan_grounded_v4`). Cấu hình khuyến nghị:

```python
TEACHER_FULL_PATH = "/kaggle/input/<dataset>/teacher-qwen3-8b-v3-evidence-semantic-2026-09-30-complete-strict.jsonl"
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
MAX_EVIDENCE_WORDS = 12
TEACHER_PRIORITY_POLICY = "high_then_low_v1"
LOW_PRIORITY_VALIDATION_POLICY = "token_grounded_noncontiguous_balanced_v1"
LABEL_TOKEN_WEIGHT = 8.0
AUX_TOKEN_WEIGHT = 1.0
LABEL_ONLY_FRACTION = 0.70
TRAIN["epochs"]["label_first"] = 3
```

Notebook lấy label span từ offset của **full tokenized target**. Chỉ dòng đủ bốn labels nhận `LABEL_TOKEN_WEIGHT`; `<EVIDENCE>` và bốn dòng evidence nhận `AUX_TOKEN_WEIGHT`. Target combined giữ đúng format nhiều chunk của Teacher V3. Student kiểm tra lại contract, EOS, grounding từng chunk, giới hạn 12 từ và quan hệ `MISSING/NONE`.

`LABEL_ONLY_FRACTION=0.70` tạo 3.320 label-only targets và khoảng 1.423 label+evidence targets. Tất cả targets đều chứa đủ bốn nhãn. Notebook lấy record `high` không lặp trước, chỉ dùng `low` nếu quota còn thiếu, rồi mới lặp sau khi mọi record hợp lệ đã dùng hết. Với file strict hiện tại có 1.683 record `high`, 1.423 combined targets không cần lặp. Selection audit được lưu tại `OUTPUT_DIR/<format>/teacher_priority_selection.json`.

Trước training notebook in một target label-only, một target combined và decoded weighted spans để kiểm tra alignment. Inference chỉ chấm dòng bốn labels đầu.

Không dùng checkpoint Label-first cũ làm kết quả V2 vì loss cũ có thể lệch token boundary.

### 3. Soft-label KD

Trong `SUDO_SoftLabel_KD_V2.ipynb`:

```python
RUN_STAGE = "all"  # hoặc teacher rồi student ở hai Kaggle session
KD = {"lambda": 0.5, "temperature": 2.0, "candidate_microbatch": 4}
```

Teacher và Student score toàn bộ token của từng candidate bằng mean log-probability:

```text
score = sum(candidate token log-probabilities) / candidate token count
```

Notebook log token IDs/count của `R1/R2/SAME/MISSING` và lưu scoring metadata. Soft-label JSONL cũ dùng raw sum sẽ bị từ chối.

Đây là **aspect-level auxiliary soft-label KD**: KL dùng single-aspect conditional prompts. Main Gold CE vẫn học joint four-label output và inference vẫn predict bốn labels cùng lúc. Đây không phải exact joint-output KD.

### 4. Hard Distillation

Cần Stage-1 Student checkpoint đã chọn trên validation.

#### Bước A — Mine hard samples

Trong `SUDO_Student_Hard_V2.ipynb`:

```python
PIPELINE_STAGE = "mine"
BASELINE_CHECKPOINT_PATH = "/kaggle/input/<dataset>/<stage1-checkpoint>"
MIN_WRONG_ASPECTS = 2
```

Một pair là hard khi sai ít nhất `2/4` aspects; mismatch `MISSING` và output `INVALID` vẫn tính là sai. Output chung cho cả Hard-SFT/Hard-KD nằm tại:

```text
OUTPUT_DIR/<label_format>/mining/hard_requests.jsonl
```

Mỗi record lưu `wrong_aspects` và `wrong_aspect_count`. Nếu đặt `DATA_LIMITS["hard"]`, notebook chỉ random-cap có seed, không stratify theo confidence/transition.

#### Bước B — Sinh Teacher hard evidence

Chạy Teacher V2:

```python
MODE = "hard"
TEACHER_CONDITION = "gold"
TEACHER_SUPERVISION = "evidence"
HARD_REQUESTS_PATH = "/kaggle/input/<hard-requests>/hard_requests.jsonl"
MAX_NEW_TOKENS = 160
```

Teacher chỉ sinh grounded evidence cho `wrong_aspects`; không sinh lại Teacher full dataset.

#### Bước C — Train cùng hard full-label pool

Cấu hình chung:

```python
PIPELINE_STAGE = "stage2"
MIN_WRONG_ASPECTS = 2
HARD_LABEL_FRACTION = 0.30
HARD_EVIDENCE_FRACTION = 0.15
TRAIN["epochs"] = 2
TRAIN["learning_rate"] = 2e-5
```

- Notebook tách `normal_pool` và `hard_pool`, rồi tạo Gold pool có đúng khoảng 30% hard examples. Không cộng hard duplicates lên toàn bộ train như implementation cũ.
- `hard_sft`: dùng shared Gold pool và các zero-loss control slots để giữ cùng dataloader/optimizer-step budget.
- `hard_kd`: dùng đúng shared Gold pool; các matched slots chứa Teacher evidence cho `wrong_aspects`.

Student Stage 2 luôn predict đủ `appearance + aroma + palate + taste`. `wrong_aspects` chỉ dùng để mine pair và giới hạn nội dung Teacher correction. Notebook log Gold/auxiliary counts, planned optimizer steps và `comparison_budget_key`; nếu output mode còn lại tồn tại, key phải khớp. Để so sánh công bằng, giữ nguyên Stage-1 checkpoint, file `hard_requests.jsonl`, seed và training settings; chỉ đổi `STAGE2_MODE` và thêm `TEACHER_HARD_PATH` cho `hard_kd`.

### Artifact cũ có thể dùng lại

- Stage-1 rationale checkpoint tốt có thể dùng để mine hard samples nếu đúng model/label format.
- Teacher/Soft-label output tạo trước các validator và score normalization mới không nên dùng lại.
- Label-first và Hard checkpoint cũ không dùng làm kết quả V2.
- Checkpoint LoRA upload lên Kaggle phải giữ ít nhất `adapter_config.json`, `adapter_model.safetensors`, tokenizer files và metadata.
