# Answers of real and documented servers

`tests/test_provider_contract.py` plays these files to the adapters. Every kind of server
has a folder, with one file per case. A file is what `curl -i` shows of an answer: the
status, the headers that matter, an empty line, and the body.

All of them answer the same question: "What is the capital of France?", with the system
prompt "Answer with one short sentence.". No file contains a key of anybody.

## Where they come from

| Folder | Source | Verified with a real server |
|---|---|---|
| `ollama` | recorded from Ollama 0.24.0, with qwen2.5-coder:3b and, for the reasoning, qwen3.5:0.8b | yes |
| `llamacpp` | recorded from llama.cpp b13171 (`llama-server`), with qwen2.5-coder:3b | yes |
| `vllm` | written after the source code of vLLM (main branch, 2026-12-30) | not live-verified |
| `mlx` | written after the source code of `mlx_lm.server` (main branch, 2026-12-30) | not live-verified |
| `openai` | written after the API reference and the list of errors | not live-verified |
| `huggingface` | written after the documentation of the router and of OpenRouter, which it uses; the wrong key and the unknown model are from reports in the forum | not live-verified |
| `mistral` | written after the API reference, the page about reasoning and the error glossary | not live-verified |
| `anthropic` | written after the documentation of the Claude API | not live-verified |

The errors of `openai`, `huggingface` and `mlx` have the right form, but nobody documents
their exact words: those are examples.

The files `anthropic/*.sse` are streams for the tests of that adapter alone. So are the
`*.jsonl` files in `claude_code` and `antigravity`: what these programs wrote once.

What had to be done to record some of them:

- `ollama/thinking-stream`: most parts of the long reasoning are left out.
- `ollama/too-long`: the request had `"truncate": false`. Without it, Ollama leaves out the
  beginning of the input and says nothing.
- `ollama/server-error`: the process that runs the model was killed.
- `llamacpp/thinking`, `llamacpp/thinking-stream`: this model does not reason. A chat template
  opened `<think>`, and a grammar made the model close it.
- `llamacpp/server-error`: the model was still loading.
- `*/empty`: the first word of the answer was in the list of words to stop at.

The other presets in `devtool/config/providers.py` have no folder. Their addresses and the
fields that they support were compared with their documentation on 2026-12-30, and not with
a running server.

## Recording again

Show the answer of a server for one case, and keep the status, `Content-Type`,
`Transfer-Encoding` and the body:

```bash
curl -si http://localhost:9931/v1/chat/completions -d '{
  "model": "qwen2.5-coder:3b", "temperature": 0, "stream": true,
  "stream_options": {"include_usage": true},
  "messages": [
    {"role": "system", "content": "Answer with one short sentence."},
    {"role": "user", "content": "What is the capital of France?"}
  ]
}'
```

## Adding a kind of server

1. Make a folder with these files: `text`, `stream`, `thinking`, `thinking-stream`, `limit`,
   `empty`, `wrong-key`, `unknown-model`, `too-long`, `server-error` (all `.http`). The lost
   connection needs no file: it is the first half of `stream`.
2. Add a line for it to `SERVERS` in the test: the folder, its preset, a model, and its path.
   If a case does not exist there, say why in `lacks`. If two cases are the same, one file is
   enough, with the other one in `same`.
3. Add it to the table above.

A program instead of a server needs a subclass of `Runtime`. Its `connect` returns the
adapter, with a program in place that prints the fixture. Add it to `RUNTIMES`, and not to
`SERVERS`: nothing is sent to it over HTTP.
