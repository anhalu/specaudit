# check.py: máy chủ có áp dụng đúng tham số sampling không? / Does the server apply the sampling values?

## Tiếng Việt

**Cần có:** Python 3.10 trở lên; năm tệp `check.py`, `more.py`, `pathself.py`, `pathself2.py`, `prompts.txt` trong cùng một thư mục; gói `numpy` (thiếu numpy thì phần `text` bị bỏ qua và báo cáo nói rõ). Không cần GPU hay trọng số mô hình.

**1. Kiểm tra một máy chủ vLLM.** Công cụ tự gửi yêu cầu, khoảng 300.000 token; với mô hình nhỏ mất khoảng 2 phút.

```bash
python3 check.py http://DIA_CHI:8000 --defaults '{"temperature": 0.6, "top_k": 20}'; echo "ma thoat: $?"
```

- `--defaults`: giá trị sampling mặc định của máy chủ (trong `generation_config.json` của mô hình). Dùng `{}` nếu máy chủ chạy với `--generation-config vllm`. Có thể bỏ qua nếu máy chạy công cụ đọc được thư mục mô hình. Nếu biết chắc máy chủ dùng backend xgrammar cho JSON schema (`--structured-outputs-config.backend xgrammar`), ghi thêm `"structured_outputs_backend": "xgrammar"`: khi đó một stop token cắt ngang JSON được tính là WRONG. Nếu không ghi, trang kết quả chỉ báo (REPORTED), mã thoát không đổi, vì có backend không hứa giữ stop token lại.
- `--text-only`: cho máy chủ không trả log-probability (khoảng 1 phút). Với SGLang công cụ tự làm như vậy, và chỉ hỏi những gì SGLang có.
- `--tokenizer THU_MUC`: cho máy chủ vLLM đứng sau một front end không có `/tokenize`, ví dụ NVIDIA Dynamo. Thư mục chứa các tệp tokenizer của đúng mô hình đang chạy; cần thêm gói `transformers`. Công cụ đếm token của câu hỏi ở cả hai phía, và dừng lại nếu hai số khác nhau.
- `--chat-encoding TỆP`: đi kèm `--tokenizer`, cho mô hình không có chat template (ví dụ DeepSeek-V4): tệp Python của mô hình có hàm `encode_messages`. Tệp này được chạy, nên chỉ dùng tệp tin cậy.
- `--at-once 32`: thêm vào nếu máy chủ chạy được ít hơn 100 yêu cầu cùng lúc (`--max-num-seqs`). `--seed 2`: câu hỏi và thứ tự khác. Khóa API: biến môi trường `ANSWERCHECK_API_KEY`.
- Đừng dùng máy chủ đang phục vụ khách hàng, và đừng gửi yêu cầu khác trong lúc chạy.

**2. Đọc câu trả lời đã lưu.** Không gửi gì tới máy chủ.

```bash
python3 check.py --log answers.jsonl --defaults '{"temperature": 0.6, "top_k": 20}'
```

Mỗi dòng là `{"request": {...}, "response": {...}, "start": giây, "end": giây}`; `start` và `end` có thể bỏ. Yêu cầu phải xin từ 5 đến 20 log-probability, càng nhiều càng tốt (`"logprobs": 20` cho `/v1/completions`, kèm `"return_tokens_as_token_ids": true`; `"logprobs": true, "top_logprobs": 20` cho chat). Nếu giá trị mặc định của máy chủ có `presence_penalty` hoặc `frequency_penalty` khác 0, câu trả lời của chat chỉ được đánh giá khi yêu cầu có `"return_tokens_as_token_ids": true`, hoặc gửi cả hai giá trị này bằng 0. Với SGLang (`/generate`), thêm `--engine sglang`. Log chứa nội dung của khách hàng: hãy chạy ngay tại nơi lưu log.

Yêu cầu có `seed`: máy chủ dùng cùng một nhiễu cho cùng một seed. Vì vậy trong các câu trả lời lấy mẫu cùng loại và chung seed, chỉ câu đầu được tính là bằng chứng; ở các câu còn lại, công cụ chỉ tìm token không thể xuất hiện. Nếu máy khách luôn gửi cùng một seed thì phần lớn log không chấm được; báo cáo ghi rõ số câu bị ảnh hưởng.

Loại yêu cầu có ít token: phép thử `goodness of fit` chỉ lên tiếng khi đủ dữ liệu (tổng phương sai từ 500, thường là vài nghìn token; nếu một token gần như luôn thắng thì cần nhiều hơn), vì dưới mức đó nó báo oan nhiều hơn mức đã hứa. Các bằng chứng khác vẫn chạy; báo cáo ghi số loại bị ảnh hưởng.

**Đọc báo cáo** (màn hình và `check_out/report.md`), từ trên xuống:

1. Dòng đầu: `NOTHING WRONG` (mã thoát 0), `WRONG` (1), `NOT CHECKED` (2). `NOTHING WRONG (not judged: responses)`: endpoint này trả về gần như toàn câu trả lời rỗng, nên kết luận không bao gồm nó.
2. Dòng `Cause:` cho biết giá trị nào giải thích được ít nhất hai phần ba số nhóm sai, hoặc nói rõ là chưa biết nguyên nhân. `One group alone points to` chỉ là gợi ý yếu; `would explain … too` nghĩa là giá trị thứ hai cũng khớp gần như vậy. Khi chưa biết, các tên bên dưới chỉ là nơi thấy lỗi. Sau đó là điều gì sai, theo từng tham số. Trong ngoặc vuông là loại bằng chứng: `text` (chỉ so câu trả lời), `rows` (log-probability), `draws` (số ngẫu nhiên), `both` (cả text và log-probability).
3. Bảng đầu: kết luận của từng loại bằng chứng. Bảng sau: `asked` là giá trị yêu cầu; `applied` là khoảng giá trị mà các token còn cho phép; `right` hoặc `fits` là đúng nhưng không đo được khoảng; `not told apart from X` là khớp, nhưng chưa đủ token để loại X, giá trị sẽ có hiệu lực nếu giá trị yêu cầu bị mất; `-` là không kiểm tra.
4. `could not judge`: những gì lần chạy này không kết luận được. Đây không phải là lỗi, cũng không phải là bằng chứng rằng chúng đúng.

Khi thấy `WRONG`: chạy lại một lần, rồi mở `check_out/check.json`; mỗi nhóm sai có yêu cầu đã gửi (`sent`) và, nếu có, một token cụ thể (`example`). Một máy chủ đúng bị báo sai nhiều nhất khoảng 1 lần trong 1.000 lần chạy; với `--log` là 1,1 phần nghìn cho mỗi loại yêu cầu.

**3. So sánh hai phiên bản trước khi nâng cấp.** Dùng `check.py` 1.3.2 và `compare.py` trong `earlier/second-version-1.3.2/` (xem HOWTO.md ở đó, cần Python 3.12). `compare.py` không dùng cho trang kết quả của phiên bản 1.4 này.

## English

**You need:** Python 3.10 or later; the five files `check.py`, `more.py`, `pathself.py`, `pathself2.py` and `prompts.txt` in one folder; the package `numpy` (without it the `text` part is left out, and the report says so). No GPU, no model weights.

**1. Check a vLLM server.** The tool sends its own requests, about 300,000 tokens; with a small model this takes about 2 minutes.

```bash
python3 check.py http://ADDRESS:8000 --defaults '{"temperature": 0.6, "top_k": 20}'; echo "exit code: $?"
```

- `--defaults`: the server's default sampling values (in the model's `generation_config.json`). Use `{}` if the server runs with `--generation-config vllm`. Not needed if this machine can read the model folder. If you know that the server uses the backend xgrammar for JSON schemas (`--structured-outputs-config.backend xgrammar`), add `"structured_outputs_backend": "xgrammar"`: then a stop token that cuts the JSON counts as WRONG. Without it the page only reports it (REPORTED) and the exit code stays the same, because some backends do not hold stop tokens back.
- `--text-only`: for a server that returns no log-probabilities (about 1 minute). With SGLang the tool does this by itself, and asks only what SGLang has.
- `--tokenizer FOLDER`: for vLLM behind a front end without `/tokenize`, such as NVIDIA Dynamo. The folder holds the tokenizer files of the model that is served; it also needs the package `transformers`. The tool counts the prompt tokens on both sides, and stops if the numbers differ.
- `--chat-encoding FILE`: with `--tokenizer`, for a model without a chat template, such as DeepSeek-V4: the model's own Python file with `encode_messages`. The file is executed, so use only a file you trust.
- `--at-once 32`: add it if the server runs fewer than 100 requests at a time (`--max-num-seqs`). `--seed 2`: other prompts in another order. API key: the environment variable `ANSWERCHECK_API_KEY`.
- Do not use a server with customers on it, and send nothing else to it meanwhile.

**2. Read saved answers.** Nothing is sent to any server.

```bash
python3 check.py --log answers.jsonl --defaults '{"temperature": 0.6, "top_k": 20}'
```

Each line is `{"request": {...}, "response": {...}, "start": seconds, "end": seconds}`; `start` and `end` may be missing. The requests must ask for 5 to 20 log-probabilities, the more the better (`"logprobs": 20` for `/v1/completions`, with `"return_tokens_as_token_ids": true`; `"logprobs": true, "top_logprobs": 20` for chat). If the server's defaults hold a `presence_penalty` or `frequency_penalty` other than 0, chat answers are judged only if the request has `"return_tokens_as_token_ids": true`, or sends both values as 0. For SGLang (`/generate`) add `--engine sglang`. A log holds customers' text: run the tool where the log is kept.

Requests with a `seed`: an engine draws the same noise for the same seed. So of all sampled answers of one kind that share a seed only the first counts as evidence; in the others the tool looks only for tokens that cannot come. If your clients always send the same seed, little of the log can be judged; the report says how many answers this concerns.

Kinds with few tokens: the goodness of fit speaks only when there is enough data (a total variance of 500, often a few thousand tokens, and more if one token nearly always wins), because below that it accuses right servers more often than promised. The other evidence still counts; the report says how many kinds this concerns.

**Read the report** (screen and `check_out/report.md`) from the top:

1. First line: `NOTHING WRONG` (exit code 0), `WRONG` (1), `NOT CHECKED` (2). `NOTHING WRONG (not judged: responses)`: nearly all answers of this endpoint were empty, so the verdict does not cover it.
2. The line `Cause:` says which value explains at least two thirds of the wrong groups, or that the cause is not known. `One group alone points to` is only a weak hint; `would explain … too` means that a second value fits nearly as well. If the cause is not known, the names below only show where the problem is seen. After it, what is wrong, value by value. In square brackets the kind of evidence: `text` (answers compared with each other), `rows` (log-probabilities), `draws` (random numbers), `both` (the text and the log-probabilities).
3. First table: the verdict of each kind of evidence. Second table: `asked` is the value of the request; `applied` is the range that the tokens still allow; `right` or `fits` means right, without a range; `not told apart from X` means that the tokens fit, but too few of them speak against X, the value that would apply if the asked one were lost; `-` means not tested.
4. `could not judge`: what this run cannot tell. This is not a fault, and no proof that these parts are right.

After `WRONG`: run it once more, then open `check_out/check.json`; each wrong group has the request that was sent (`sent`) and, if there is one, a token to look at (`example`). A right server is called wrong at most about once in 1,000 runs; with `--log`, 1.1 in 1,000 for each kind of request.

**3. Compare two versions before an upgrade.** Use `check.py` 1.3.2 and `compare.py` in `earlier/second-version-1.3.2/` (see the HOWTO.md there; Python 3.12). `compare.py` is not meant for the pages of this version 1.4.
