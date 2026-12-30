# How devtool talks to models

For those who change the code. What users need is in the [README](./README.md), and every setting in [`.devtool.toml.example`](./.devtool.toml.example).

devtool does not depend on one vendor or one server. The commands ask for a **purpose** (`default`, `fast`, `coding`, `review` or `embedding`), and never know who answers. No vendor library is needed: every API is a few hundred lines over the same HTTP transport.

## The way of a request

```
command ─▶ GenerationService ─▶ guard ─▶ adapter ─▶ HttpTransport ─▶ server
           prompt and limits    privacy  one per    timeouts, retries,
                                rules    API        errors, log
```

1. `@uses_models()` (`commands/_options.py`) gives a command `-m`, `--provider`, `--profile` and the options about privacy, and hands them to the container.
2. `show_routes()` prints which model does what, and why. `resolve_route()` (`services/routing.py`) decides that: options, then variables, then `devtool use`, then the config. `check_route()` refuses a place that the privacy rules forbid.
3. `fit()` shortens what the model cannot read (`services/budget.py`), and says so. The size of a text is estimated from the words, digits and signs in it, because its length says little: a lock file takes twice as many tokens as code.
4. `preflight()` shows how much goes to another machine, and asks if it is a lot. It also refuses if a model would write placeholders into a file of the user: for that, a command names the files that the model updates (`documents`), or says that the answer must fit the code (`exact`, for `--fix`).
5. `container.get_language_model(purpose)` builds the adapter, with the guard in front of it if the model is on another machine.
6. The adapter turns the answer into `StreamEvent`s. `StreamProcessor` (`stream.py`) separates the reasoning from the text, and `ReviewRenderer` (`view.py`) shows both.

If a command forgets step 3 or 4, the guard still refuses what may not leave. But it does not know that an answer goes into a file, so only step 4 keeps placeholders out of there.

## The contracts (`interfaces.py`)

| Name | What it is |
|---|---|
| `ILanguageModel` | `stream_events(request)`, and `complete(request)` for a whole answer. `info` tells who serves the model, where, and what it can do |
| `IEmbeddingModel` | `embed_batch(texts)`, `embed(text)`, and `embed_start(text)` for a text that may be too long |
| `IIndexStore` | Stores and searches vectors. All of them have the length 1 |
| `ChatRequest`, `GenerationOptions` | What is asked, and its limits. An option that is None is left to the server |
| `StreamEvent` | A piece of `text` or `thinking`, the `usage`, or `done` with the reason why the answer ends |

What goes wrong is a `DevtoolError` (`errors.py`) with a hint for the user. Services and adapters raise it and never print. `@handle_errors` shows it, and the exit code is 1. After `REQUEST_SPECIFIC_ERRORS` and `TEXT_SPECIFIC_ERRORS`, a batch can go on with the next file.

## The adapters (`utils/providers/`)

| `type` | Speaks | Used for |
|---|---|---|
| `ollama` | `/api/chat`, `/api/embed` | Ollama, on this machine or another one |
| `openai_compat` | `/v1/chat/completions`, `/v1/embeddings` | llama.cpp, LM Studio, vLLM, Hugging Face, OpenAI, Gemini and most others |
| `anthropic` | `/v1/messages` | Claude, and gateways with the same API |
| `claude_code`, `antigravity` | the command line tool of the vendor | Models of a subscription |
| `inprocess` | a library in the same process | Embeddings without a server |

An adapter only translates. It gets a transport that is bound to its endpoint, and it never reads the config or a variable. `utils/providers/__init__.py` builds the adapter for a provider and looks up its key.

**The command line tools** keep their own login. devtool starts the program of the vendor as it is, without tools and in an empty folder, and gives it the question. It never reads, stores or passes on a token. `utils/subprocess_runner.py` is the only place that starts such a program: it passes on a few variables, limits the time, and ends the program and its helpers in every case, also when devtool itself is ended.

### Adding a server

Most servers have an API like the one of OpenAI. A preset in `config/providers.py` is enough for those: the address, the variable with the key, and what the server does differently.

### Adding an API

1. Write an adapter that implements `stream_events()` and `list_models()`. Raise the errors of `errors.py`: the transport already does that for HTTP.
2. Add its type to `PROVIDER_TYPES`, and to the functions in `utils/providers/__init__.py`.
3. Add it to the contract tests with recorded or made-up answers. They check the same behavior for every adapter: text, reasoning, usage, limits, errors, and an answer that is cut.

Nothing in `commands/` or `services/` has to change. A test fails if the name of a vendor appears there.

## Privacy

- **Where a server is** follows from its address: `local`, `lan` or `cloud`. A name that says nothing counts as cloud, and so does a gateway, because it may pass the code on.
- **`EgressGuard`** (`services/egress_guard.py`) stands in front of every model that is not on this machine. It asks for consent, looks for secrets, replaces names, and wants an agreement for a lot of text. The container puts it there, not the command. Half of a key does not look like one, so a text is never cut inside of a secret (`cut()` in `services/budget.py`), and the parts of an index are cleaned with the whole file in view (`redact_parts()`).
- **`utils/egress_log.py`** writes one line before each request. The transport calls it, and sends nothing if that fails.
- **A project can only make these rules stricter.** Its config may choose among what the user already has. The rest needs `devtool config trust`.

## The index

There is one index for each embedding model, under `.devtool/vectorstore/`. A manifest names the model, its revision, the dimension, and the version of the chunker. If one of them is different, the search stops with a hint, because distances between vectors of two models mean nothing.

Its text goes into prompts, so nobody else may write it. `utils/signatures.py` signs each index with a key in `~/.devtool`, and one that comes with a repository, or was changed, is refused.

`devtool index` sends several texts per request, and fewer if the server refuses them. The new index takes the place of the old one when it is complete.

## The commands about providers

`providers`, `models` and `doctor` only ask and print. What they share is in `commands/_checks.py`.

| File | What it does |
|---|---|
| `services/diagnosis.py` | Judges: functions that return a `Finding`, with a mark, a text and an advice |
| `utils/discovery.py` | Looks for servers on this machine, at the ports of the presets |
| `utils/providers/catalog.py` | Describes the models of every provider in the same words |
| `utils/model_lists.py` | Keeps the lists of models for the completion, which never uses the network |
| `config/additions.py` | Adds providers to the file of the user, and keeps its comments and its order |

## What the tests make sure of

- No test uses the network. `tests/http_fakes.py` has a transport with a script, and the tools of the vendors are small fake programs.
- `tests/goldens/` pins the requests of every command. `UPDATE_GOLDENS=1` writes them again, on purpose only.
- The layers stay apart: `utils/` and `services/` do not print, and only `config/` reads variables.
- Every setting is in `.devtool.toml.example`, and the example loads.
- `tests/live/` asks real services with your own key: `python -m pytest -m live tests/live`. It never runs by itself.
