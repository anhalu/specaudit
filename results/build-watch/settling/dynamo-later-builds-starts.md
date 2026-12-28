# The later Dynamo builds: versions, start lines, servers

| Build | Tag | ai-dynamo and ai-dynamo-runtime | Engine | Answers |
|---|---|---|---|---|
| 14 December 2026 | 20261214-f8811ac | 1.9.0.dev20261214 | vLLM 0.35.0, torch 2.14.0+cu132 | dynamo-1214-answers.json.gz |
| 16 December 2026 | 20261216-675e52b | 1.9.0.dev20261216 | vLLM 0.35.0, torch 2.14.0+cu132 | dynamo-1216-answers.json.gz |
| 17 December 2026 | 20261217-df1603d | 1.9.0.dev20261217 | vLLM 0.35.0, torch 2.14.0+cu132 | dynamo-1217-answers.json.gz |
| 19 December 2026 | 20261219-dccb646 | 1.9.0.dev20261219 | vLLM 0.35.0, torch 2.14.0+cu132 | dynamo-1219-answers.json.gz |
| 20 December 2026 | 20261220-46c7305 | 1.9.0.dev20261220 | vLLM 0.35.0, torch 2.14.0+cu132 | dynamo-1220-answers.json.gz |
| 21 December 2026 | 20261221-4fd60bc | 1.9.0.dev20261221 | vLLM 0.35.0, torch 2.14.0+cu132 | dynamo-1221-answers.json.gz |
| 22 December 2026 | 20261222-8b6e02f | 1.9.0.dev20261222 | vLLM 0.35.0, torch 2.14.0+cu132 | dynamo-1222-answers.json.gz |
| 23 December 2026 | 20261223-a1e81f6 | 1.9.0.dev20261223 | vLLM 0.35.0, torch 2.14.0+cu132 | dynamo-1223-answers.json.gz |

- **Start lines, the same for every build:** `python3 -m dynamo.vllm --model Qwen3-0.6B --served-model-name m --gpu-memory-utilization 0.5` and `python3 -m dynamo.frontend --http-port 8000`
- **Values the model's generation_config.json sets:** temperature 0.6, top_p 0.95, top_k 20
- **Servers:** one server per build gave all 1,218 answered requests (3,000 answers, all of status 200); none was started a second time. Requests were sent 16 at a time. The same server had answered other requests before these.
- **Not sent to these builds:** the requests of dynamo-1213-more-requests.json. There are no dynamo-12DD-more-answers files.
