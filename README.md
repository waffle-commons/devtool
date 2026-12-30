# devtool

**Local AI DevSecOps Assistant — Zero Data Retention, Full Engineering Power.**

`devtool` is a privacy-first, local CLI that brings AI-powered DevSecOps capabilities directly into your terminal. Built for regulated environments (FinTech, LegalTech, Healthcare) where sending code to cloud APIs is not an option, it leverages [Ollama](https://ollama.com) for local LLM inference and [FAISS](https://github.com/facebookresearch/faiss) for semantic code search. **Nothing leaves your machine unless you decide it**: you can add other servers, and cloud providers only work with your explicit consent.

---

## Key Features

| Capability | Description |
|---|---|
| **Zero Data Retention** | By default, all inference runs locally via Ollama. No telemetry, and no cloud call without your explicit consent. |
| **Shift-Left DevSecOps** | Security audits (OWASP Top 10), code review, and test generation — all before code reaches CI. |
| **Local RAG** | FAISS-powered vector index of your codebase for context-aware answers and enriched commands. |
| **Streaming Rich UI** | Real-time token streaming with a polished terminal interface via [Rich](https://github.com/Textualize/rich). |
| **Multi-Model Routing** | A model for each kind of task (coding, review, fast, embedding), on any server, and one command to switch. |
| **Per-Task Performance Tuning** | Independent context and output limits per purpose — fast tasks stay fast. |
| **Interactive Auto-Fix** | `--fix` flag on review and audit commands generates unified diffs and offers interactive patch application. |
| **Clean DDD Architecture** | Strict separation: `commands/` (thin controllers), `services/` (business logic), `utils/` (infrastructure), `prompts.py` (prompt engineering). |

---

## Architecture Overview

```
devtool/
├── commands/               # Typer CLI controllers (thin layer, no business logic)
│   ├── _errors.py          # Shows every expected failure the same way, and exits with 1
│   ├── _options.py         # -m, --provider and --profile, the same for every command
│   ├── _llm_helpers.py     # Shows which model is used, and its answer while it streams
│   ├── _docgen_helpers.py  # Diataxis docgen orchestration
│   └── _rag_helpers.py     # Shared RAG context injection helper (DRY)
├── services/               # Domain logic
│   ├── generation_service.py  # Orchestrates prompts + LLM (SRP)
│   ├── routing.py             # Decides which model does each task, and whether it may
│   ├── rag_service.py         # FAISS indexing and semantic search
│   ├── patch_service.py       # SEARCH/REPLACE patch parsing and application
│   └── faiss_store.py         # IIndexStore implementation
├── utils/                  # Infrastructure adapters
│   ├── providers/             # One adapter per LLM API (ILanguageModel, IEmbeddingModel)
│   ├── http_transport.py      # Timeouts, retries and typed errors for every adapter
│   ├── state_store.py         # What `devtool use` remembers
│   ├── index_files.py         # The indexes on disk, one per embedding model
│   ├── git_utils.py           # Git subprocess operations
│   ├── language_utils.py      # Language detection and framework mapping
│   ├── path_utils.py          # File collection and filtering
│   └── docgen_utils.py        # Diataxis document types
├── prompts.py              # ALL prompt templates (single responsibility)
├── interfaces.py           # Abstract contracts (ILanguageModel, IEmbeddingModel, IIndexStore)
├── errors.py               # Typed errors, each with a hint for the user
├── container.py            # Dependency injection wiring
├── config/                 # Settings: files, presets, project rules, conversion
├── stream.py               # Token streaming engine (<think> tag parsing)
├── view.py                 # Rich UI rendering (Live panels)
└── main.py                 # Typer app entrypoint
```

**Design principles enforced:**

- **Single Responsibility** — Prompt engineering lives in `prompts.py`, HTTP transport in `http_transport.py`, orchestration in `generation_service.py`. No module does two jobs.
- **Dependency Inversion** — All commands resolve services through `container.py`. Concrete implementations are injected, never imported directly.
- **DRY** — Repeated patterns (RAG injection, stream rendering) are extracted into shared helpers.

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | >= 3.12 |
| OS | Linux / WSL2 (macOS supported) |
| [Ollama](https://ollama.com) | Latest, running locally |
| [pipx](https://pypa.github.io/pipx/) | For isolated CLI installation |

**Required Ollama models**, when you have no config file:

```bash
ollama pull gemma4
ollama pull nomic-embed-text
```

---

## Installation

### Via pipx (recommended)

```bash
git clone <repository-url> && cd devtool
make install-global
```

This runs `pipx install . --force` and makes `devtool` available globally.

### Development mode

```bash
make dev    # creates .venv, with devtool and the test tools
```

### Verify installation

```bash
devtool debug-ollama
```

---

## Configuration

No file is needed: without one, devtool uses Ollama on this machine, with `gemma4` for every task and `nomic-embed-text` for the index. To choose other models, copy the example, which describes every setting:

```bash
cp .devtool.toml.example ~/.devtool.toml
```

```toml
schema_version = 2

[providers.ollama]
base_url = "http://localhost:11434"

[providers.ollama.models]
default = "gemma4:latest"              # ask, mock-data, the report of repo-analysis
fast = "qwen3:0.6b"                    # commit messages, summaries of files
coding = "qwen3-coder:latest"          # testgen, docgen
review = "qwen3-coder:latest"          # review, sec-audit
embedding = "nomic-embed-text:latest"  # index, ask, --use-rag
```

`devtool config show` lists the settings in effect and where each one comes from. To use another file for a while, put its path in the variable `DEVTOOL_CONFIG`.

### Other servers

A provider is a place where models run. Two types are available: `ollama`, and `openai_compat` for everything that has an OpenAI-compatible API (llama.cpp, vLLM, LM Studio, Hugging Face, and most cloud vendors).

```toml
[providers.gpu]                        # another machine of your network
type = "ollama"
base_url = "http://192.168.1.100:11434"
models = { default = "gemma3:27b" }

[providers.huggingface]                # devtool knows its type and its address
api_key = "ENV:HF_TOKEN"               # read from a variable of your shell
models = { default = "openai/gpt-oss-120b" }

[models]
review = "gpu"                         # reviews run there, the rest stays on Ollama
```

**Code never goes to a cloud provider by accident.** devtool refuses until you set `allow_cloud = true` under `[privacy]` in your own file, or add `--allow-cloud` for one run. This includes the models that Ollama runs in its own cloud, such as `gpt-oss:120b-cloud`. An index is never made in the cloud.

A server that has a name, such as `gpu-box`, counts as cloud too, because a name does not say where it leads. If it is yours, add `locality = "lan"` to its table.

To refuse every other machine, even those of your network, set `mode = "local-only"` under `[privacy]`, or `DEVTOOL_LOCAL_ONLY=1` for one shell, or add `--local-only` for one run.

### What leaves your machine

Before a text goes to a model on another machine, devtool shows how much it sends, and where:

```
☁ review → huggingface/openai/gpt-oss-120b · 18.2 KB · secrets ✓
```

- **Secrets stay here.** If the text contains something like a key or a password, nothing is sent, and devtool names the line. With `scan_secrets = "redact"`, it sends the text without the secret instead. Patterns for harmless values go to `~/.devtool-ignore-secrets`, one per line. The `.devtool-ignore-secrets` of a project only counts for `commit` and `sec-audit` themselves.
- **Large texts need your agreement**, from about 50,000 tokens (`confirm_above_tokens`). devtool asks, or you add `--yes`.
- **Everything is logged** in `~/.devtool/egress.log`: when, for what, which model and host, how many bytes, and a checksum. Never the text itself. If the log cannot be written, nothing is sent.
- **Names can be replaced.** `--anonymize`, or `anonymize = true`, puts placeholders in the place of e-mail addresses, domains, and the terms in `~/.devtool-dictionary.toml` (`redact_terms = ["…"]`). It does not work together with `--fix`.
- **The way there is encrypted.** devtool refuses to send code to the cloud over `http://`.

These settings belong under `[privacy]`. A project can make them stricter for its own files, but not looser.

### Switching models

Every command that asks a model takes `-m`, `--provider` and `--profile`, and first prints the model that it uses and why. `devtool use` changes the models for longer.

```bash
devtool review -m gpu/gemma3:27b       # one model, for this run
devtool sec-audit src/ -m review=gpu   # only for one purpose
devtool --provider huggingface ask "How is authentication handled?"

devtool use gpu                        # from now on, everywhere
devtool use review=gpu --here          # only in this repository
devtool use                            # which models are in use, and why
devtool use --reset                    # back to the config
```

The first of these that decides about a purpose wins:

| | Where | Lasts |
|---|---|---|
| 1 | `-m`, `--provider`, `--profile` | this run |
| 2 | `DEVTOOL_MODEL`, `DEVTOOL_PROVIDER`, `DEVTOOL_PROFILE` | this shell |
| 3 | `devtool use … --here` | this repository |
| 4 | `devtool use …` | everywhere |
| 5 | the config: `[routing] profile`, `[models]`, then the default provider | until you edit it |

The model for `embedding` only changes when you name it (`-m embedding=…`), because an index only works with the model that made it. Each model has its own index, so nothing is lost by going back and forth.

`devtool use` remembers the server and the model themselves, so a later change of your config does not alter the choice. All worktrees of a repository share what `--here` chose.

`[aliases]` gives short names to models, and `[profiles.<name>]` to whole mixes.

### In a project

A repository can have its own `.devtool.toml`. It adds to yours, for everybody who works on the project. Because anybody could have written it, it may only choose models on your machine (or on the server that you already use for the same task), set limits, and forbid the cloud:

```toml
[privacy]
allow_cloud = false
```

With `mode = "local-only"` instead, it also forbids the servers of your network. Nothing overrides these two, and they count for every file that devtool sends: the rules of a folder apply to what is in it, wherever you run the command.

Everything else is ignored, with a warning, until you accept it with `devtool config trust`.

If both files decide the same thing, the one of the project wins, unless you named yours with `DEVTOOL_CONFIG`.

### Files from an older version

They still work. `devtool config migrate` converts them and keeps your version in `~/.devtool/backups`; add `--dry-run` to see the result first. If the new format cannot say the same, it changes nothing and names the line to correct. Three things are different:

- Your own file and the one of the project are now combined. Before, the second replaced the first.
- A mistake in a file stops devtool with the line to correct, instead of being ignored.
- If your own file already uses a cloud provider, it goes on working, and its converted version says `allow_cloud = true`.

---

## Commands Reference

### `devtool commit`

Stage all changes of the current folder (`git add .`), generate a [Conventional Commits](https://www.conventionalcommits.org/) message for them, and commit if you agree.

```bash
devtool commit
```

Files that must stay out of the commit belong in `.gitignore`: what you left unstaged is added as well. Uses the `fast` model with minimal context window for speed.

---

### `devtool review`

Analyze the current branch against a target branch for code smells, SOLID violations, and quality issues.

```bash
devtool review --compare main
devtool review --compare develop --use-rag
devtool review --compare main --fix
```

| Flag | Description |
|---|---|
| `--compare`, `-c` | Target branch to diff against (auto-infers if omitted) |
| `--use-rag` | Enrich analysis with RAG context from the indexed codebase |
| `--fix` | Generate unified diffs and offer interactive patch application |

---

### `devtool sec-audit`

Run an OWASP Top 10-focused security audit on a file, directory, or staged diff.

```bash
devtool sec-audit src/auth/
devtool sec-audit --staged
devtool sec-audit src/api.py --use-rag --fix
```

| Flag | Description |
|---|---|
| `--staged` | Audit the current staged git diff |
| `--use-rag` | Enrich with cross-file caller context for source-to-sink analysis |
| `--fix` | Interactive patch application for findings |

Returns non-zero exit codes for CI integration.

---

### `devtool testgen`

Generate or update unit tests for a specific file (or batch process modified files).

```bash
devtool testgen src/services/auth_service.py
devtool testgen src/services/auth_service.py --framework pytest
devtool testgen --use-rag
```

| Flag | Description |
|---|---|
| `--framework` | Test framework to target (e.g., `pytest`, `jest`, `phpunit`) |
| `--use-rag` | Use RAG context for better dependency mocking |

In batch mode, a file that fails does not stop the others, but the exit code is then `1`. A failure that every file would have, such as a server that is down, stops the batch at once.

---

### `devtool docgen`

Generate [Diataxis](https://diataxis.fr/)-structured Markdown documentation from source code.

```bash
devtool docgen src/services/rag_service.py --type reference
devtool docgen src/commands/ --type howto --output-dir ./docs
devtool docgen --type tutorial --context "Onboarding new developers"
devtool docgen src/  # Complete Mode: generates all 4 quadrants
```

| Flag | Description |
|---|---|
| `--type` | Diataxis quadrant: `tutorial`, `howto`, `reference`, `explanation` |
| `--output-dir` | Output directory (default: `./docs`) |
| `--context` | Additional context to guide generation |

Omit `--type` to run **Complete Mode** (all four quadrants generated sequentially). A quadrant that fails does not stop the others, but the exit code is then `1`. A failure that all of them would have, such as a server that is down, stops the run at once.

---

### `devtool repo-analysis`

Run a holistic architectural audit of the entire repository using Map-Reduce analysis.

```bash
devtool repo-analysis
devtool repo-analysis ./src --use-rag
```

| Flag | Description |
|---|---|
| `--use-rag` | Use FAISS index for accelerated analysis (skips per-file summarization) |

---

### `devtool index`

Build (or rebuild) a local FAISS vector index of the codebase for RAG queries.

```bash
devtool index .
devtool index . --update
devtool index --list
```

| Flag | Description |
|---|---|
| `--update`, `-u` | Incrementally update the existing index (only re-embed changed files) |
| `--list`, `-l` | List the indexes of this folder, and mark the one in use: there is one for each embedding model (and `index_backend`) |

With a model on another machine, `ask` and `--use-rag` only send text that the files still contain, and say when the index needs an update.

---

### `devtool ask`

Ask a semantic question against the indexed codebase.

```bash
devtool ask "How is authentication handled?"
devtool ask "Where are database migrations defined?" --top-k 10
```

| Flag | Description |
|---|---|
| `--top-k`, `-k` | Number of relevant chunks to retrieve (default: 5) |
| `--dir`, `-d` | Folder whose index is searched (default: `.`) |
| `--threshold` | How far a chunk may be from the question (default: `1.0`). Raise it if nothing is found: the message says to what |

---

### `devtool use`

Choose the models to use from now on, or show those in use. See [Switching models](#switching-models).

```bash
devtool use
devtool use gpu
devtool use review=gpu --here
devtool use --reset
```

| Flag | Description |
|---|---|
| `--here` | Only in this git repository, instead of everywhere |
| `--reset` | Forget the choice: the config decides again |

---

### `devtool config`

```bash
devtool config show               # the settings in effect, and where each one comes from
devtool config migrate --dry-run  # what an old file would become
devtool config trust              # accept what the config of this project wants to decide
devtool config trust --revoke     # take that back
```

Keys and passwords are never shown. If the file of a project changes, devtool asks again.

---

### `devtool debug-ollama`

Diagnose the Ollama connection and verify that **all configured models** are available.

```bash
devtool debug-ollama
```

Checks every Ollama server that your settings lead to, and reports missing models with the exact `ollama pull` commands needed, server by server.

---

## Performance Tuning Guide

If `devtool` feels slow, here are the levers to pull (in order of impact):

1. **Reduce `context_window`** (under `[options.<purpose>]`) — The biggest factor. A 16K context allocates ~2GB VRAM on load. Use 4096 for commit, 8192 for code tasks.

2. **Set `keep_alive = "10m"`** (under `[providers.ollama]`) — Prevents Ollama from unloading models between commands (its own default is 5 min).

3. **Use the same model for multiple purposes** — Every model swap triggers a full unload/reload cycle (5-30s). `devtool use gemma4:latest` does everything with one model.

4. **Cap `max_output_tokens`** (under `[options.<purpose>]`) — Without a limit, models can generate thousands of tokens. `512` for commits, `4096` for reviews.

5. **Use smaller models for fast tasks** — `qwen3:0.6b` generates commit messages in 2-3s vs 15-20s for larger models.

---

## Roadmap — Alpha 2 (May–June 2026)

| Phase | Theme | Key Deliverables |
|---|---|---|
| **0** | Audit Remediation | DI container, extracted prompts, thin controllers, security hardening |
| **1** | Unbreakable Foundations | Full test suite (>80% coverage), multi-model routing |
| **2** | Contextual Intelligence | AST semantic chunking via tree-sitter, cross-command RAG |
| **3** | Active Engineering | Interactive auto-fix with unified diff parsing |

### Upcoming Highlights

- **AST Semantic Chunking (RFC 010)** — Replace naive line-based chunking with tree-sitter AST parsing for PHP, C#, and Python, producing semantically meaningful index entries.
- **Multi-Model Routing (RFC 012)** — Automatically dispatch tasks to the optimal local model based on task type.
- **Cross-Command RAG (RFC 009)** — Every analysis command (`review`, `sec-audit`, `testgen`) can pull relevant codebase context via `--use-rag`.
- **Interactive Auto-Fix (RFC 011)** — `--fix` flag generates patches and presents an interactive TUI for applying, skipping, or editing each hunk.

---

## Development

```bash
make lint        # Format with isort and Black, then check with Ruff
make test        # Run the tests, with a coverage report
```

---

## License

See [LICENSE](./LICENSE) for details.

---

## Contributing

Contributions are welcome. Please:

1. Fork the repository and create a feature branch.
2. Follow the existing code style (`make lint`).
3. Add tests for new functionality.
4. Reference the relevant RFC from `specs/RFCs/` in your PR description.

For major changes, open an issue first to discuss the approach.
