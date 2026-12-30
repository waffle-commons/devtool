# Changelog

All notable changes to devtool are documented in this file.

## [Unreleased]

Models can now run anywhere, and you can switch between them at any time. Without a config file, nothing changes: everything runs on the Ollama of your machine.

### Added
- **Any number of providers** (`[providers.<name>]`), each with its own address and its own model per purpose. Reviews can run on another machine while the rest stays on yours. devtool knows the addresses of the usual local servers and cloud vendors.
- **Switching on demand:** `-m`, `--provider` and `--profile` on every command that asks a model, `DEVTOOL_MODEL`, `DEVTOOL_PROVIDER` and `DEVTOOL_PROFILE`, and `devtool use` for until further notice, everywhere or in one repository (`--here`).
- **`[aliases]` and `[profiles.<name>]`:** short names for models, and for whole mixes.
- **`devtool config show`, `migrate` and `trust`:** the settings in effect and their origin, the conversion of old files, and the acceptance of what a project wants to decide.
- **`DEVTOOL_CONFIG`** names another file to use instead of `~/.devtool.toml`. What it decides comes before the config of a project.
- Every command says which model it uses, where it runs, and what chose it. If Hugging Face picks the company that runs it, it says `auto-routed`. It warns when an answer is not complete, and says why.
- One index per embedding model (and per `index_backend`). `devtool index --list` shows them.
- **Embeddings without a server:** a provider with `type = "inprocess"` runs a small model inside of devtool, with the optional package `fastembed`. The config names the exact version of the model. `devtool models fetch <provider>` downloads it from Hugging Face, once you have seen what comes from where and how large it is. Nothing else asks Hugging Face for anything.
- **A check of everything that goes to another machine.** devtool shows how much it sends and where. A text with a secret stays here (`scan_secrets = "redact"` sends it without the secret instead), a large one needs your agreement (`confirm_above_tokens`), and `~/.devtool/egress.log` lists every request, without its content. If something in a document or a test file would be replaced on the way, `docgen` and `testgen` leave that file as it is.
- `--local-only`, `--allow-cloud`, `--anonymize` and `--yes`, for one run.
- After each answer: how many tokens it took, if the provider says so, and how long.
- `--verbose` (or `DEVTOOL_DEBUG=1`) shows for each request where it went, when the first word came, and how long it took. The requests for embeddings share one line.
- **The Claude API** (`anthropic`), with the key in `ANTHROPIC_API_KEY`: `devtool review -m anthropic`. `type = "anthropic"` is for the gateways that speak this API.
- **`devtool doctor`** checks your settings and the privacy rules, the providers and models in use, the memory that these need, and the index of the folder. It says what to do, and its exit code is 1 if something does not work.
- **`devtool providers`:** `list` shows where models can run and whether that is allowed, and `test` whether it works, with a tiny question. `discover` finds the servers on your machine that devtool does not know yet, and `discover --write` adds them to your config after a question.
- **`devtool models`** shows the models of all your providers, where they run, and what each one is used for.
- The shell completes the names of models, providers and profiles, once you have run `devtool --install-completion`. If a provider does not have a model, devtool suggests the closest name.
- **`reasoning`** (`off`, `low`, `medium`, `high`, `max`) under `[options]`, or for one model under `[model_options]`: how much a model reasons before it answers. If a model does not have that level, it uses another one, and a model that cannot reason answers as usual. For Antigravity, the level is part of the model's name.
- **More settings for a provider:** `auth_header` and `auth_scheme` say how a server wants its key, `extra_headers` what else it needs, and `supports` which optional fields it knows. The values of `extra_headers` count as secrets. `azure-openai` only needs your address and your key. `[providers.<name>.options.<purpose>]` sets the limits of one purpose at one provider.
- **Claude Code and Antigravity on the plan of your account** (experimental, macOS and Linux). devtool starts the program that you have installed and signed in to, without its tools, and never sees how you sign in. You accept the terms with `accept_terms = true`, which only your own config can say.

### Changed
- **Code goes to the cloud only over `https://`,** unless you set `allow_insecure_http = true` for a provider. A file in the old format that uses plain `http://` keeps working.
- The scan for secrets in `commit` and `sec-audit` also knows the keys of the usual AI providers, all tokens of GitHub, whole private keys, and passwords as they are written in JSON, YAML, PHP, SQL, XML and addresses. It lists each secret once. Names in code, such as `password: hashedPassword`, no longer count as passwords.
- Links that lead out of the repository are left out when a command reads a folder.
- `anonymize` no longer takes dotted names in code, such as `os.path`, for domains.
- **Your own config and the one of the project are now combined.** Before, the second replaced the first. So if a project only has a few lines under `[models]`, the other models are now yours, and not the built-in ones.
- **The config of a project can no longer decide where your code goes.** It may choose models on your machine, set limits, and forbid the cloud. For the rest, it needs `devtool config trust`. What a folder forbids counts for all its files, wherever a command is started.
- **Cloud providers need your consent:** `allow_cloud = true` under `[privacy]`. The models that Ollama runs in its own cloud, such as `gpt-oss:120b-cloud`, need it too. A file in the old format that already uses one keeps working. Embeddings are never computed in the cloud.
- With a model on another machine, `ask` and `--use-rag` leave out the text of an index that the files do not contain anymore.
- **How much code is sent depends on the model.** Before, everything after 15,000 characters was cut, also for models that can read far more, and a small context window got more than it can hold: Ollama then dropped the beginning without a word. devtool now uses `context_window`, or else what the server says about the model, or else a careful value, and tells you when something is left out. It also takes into account that a lock file or a table of numbers fills a model two to four times as fast as code. If a text is still too long, Ollama refuses it instead of cutting it.
- `docgen` and `testgen` do not rewrite a document that is too long for the model: it would lose its end.
- If the report of `repo-analysis` fails, the summaries of the files are kept in `.devtool/summaries.md`. Before, all of that work was lost.
- **A mistake in the config stops devtool** and names the line. Before, the whole file was often ignored, or a wrong model name was used.
- An index that another embedding model made is refused, with the way out. Before, the answers were silently wrong.
- **Build your indexes again, once,** with `devtool index`. Their vectors have another form now, and devtool does not use the older ones. It removes them when the new index is complete.
- **devtool only reads an index that it made itself, for you.** One that comes with a repository, or that is damaged, is refused.
- `ask` and `--use-rag` give the real similarity of each piece of code: 1 for the same meaning, 0 for nothing in common, with every model and every `index_backend`. `--threshold` is the largest distance, which is 1 minus the similarity. It is 0.7 unless you change it.
- `devtool index` sends 16 texts per request instead of one, and fewer if the server refuses that.
- A piece of code that is too long for the embedding model no longer stops `devtool index`. The index then knows how it starts, and devtool names the files. A long question no longer stops a search either.
- When a command fails, its exit code is 1. `testgen`, `docgen` and others used to exit with 0. An answer that is not complete is only saved if you agree. `mock-data`, and `docgen` without `--type`, do not save it, and fail.
- When a server is busy, devtool tries again, and waits as long as the server asks. If that is more than a minute, it stops and tells you how long. It does not try again when your account has no credits left, or is at its spending limit, and says so.
- Ollama is asked through `/api/chat`. The prompts are the same, and the reasoning of a model now comes apart from its answer.
- When a model refuses a setting that others accept, such as `temperature`, devtool asks again without it.
- An address with a `?` is refused in the config. It never worked, because devtool asks at paths below it.
- Python 3.12 or later is required.

### Deprecated
- `debug-ollama`. It now does the same as `devtool doctor`, which checks every provider and not only Ollama.
- The config format of 0.1.0-alpha3 and before. It still works, and `devtool config migrate` converts it. Your version is kept in `~/.devtool/backups`.

### Fixed
- `ask` found nothing with `nomic-embed-text`, the usual model for embeddings.
- If git was set up to show encrypted files in plain text (SOPS, ansible-vault, git-crypt), `commit`, `review` and `sec-audit --staged` sent that text to the model.
- The scan for secrets found nothing in files that are saved as UTF-16.
- `anonymize` left names as they are if they end with a sign, such as `Acme Inc.`, and names of machines in capitals.
- `docgen` always used Ollama, whatever provider was configured.
- `commit`, `review`, `testgen`, `mock-data` and `anonymize` failed if a file was not in UTF-8. Older encodings are read now, with their accents. A document or a test file that devtool would write again has to be UTF-8, so that nothing in it is lost.
- A provider set for one purpose was sent to the address of the default one.
- Addresses of OpenAI-compatible servers that end in `/v1` were called with `/v1/v1`.
- The reasoning of a model no longer ends up in commit messages, or in the files of `mock-data`.
- When `ask` finds nothing close enough, it says which `--threshold` would. It advised to lower the limit, which cannot help.
- An interrupted `devtool index` no longer damages the index that was there.
- A fresh installation failed at startup, because `click` was not declared.

---

## [0.1.0-alpha3] — 2026-05-18

### Added (RFC 013, 014, 015)
- **RFC 013: `devtool anonymize`** — New command for sanitizing code before cloud export. Removes PII, hardcoded secrets, and proprietary terms while maintaining semantic consistency. Supports file and directory inputs with optional `.devtool-dictionary.toml` blocklist. ✓
- **RFC 014: Secrets Scanner** — Pre-LLM middleware that scans `devtool commit` and `devtool sec-audit` diffs for high-entropy secrets, AWS keys, Stripe keys, JWT tokens, and SSH private keys. Aborts with clear error message if secrets detected. Supports `.devtool-ignore-secrets` for false positive bypass. ✓
- **RFC 015: `devtool mock-data`** — New command for generating realistic, completely synthetic, GDPR-compliant test data. Accepts SQL or JSON schemas and generates N rows of fake but logically consistent data using local LLM. ✓

### Fixed
- **Critical:** Fixed `IndentationError` in `devtool/fix_ui.py` that prevented the `--fix` flag from working in `pre-review` and `sec-audit` commands. The `_render_diff()` function had inconsistent indentation (mix of 5-space and 9-space indents) that was not parseable by Python. ✓

### Improved
- Removed dead code `_build_language_model_from_route()` from `container.py` (unreachable RFC 017 implementation scaffold with TODO comments)
- Deleted unused backward-compat shim `devtool/utils/common.py` (marked as legacy, no internal callers)
- Added comprehensive test coverage for low-coverage modules:
  - `faiss_store.py`: 34% → 98% coverage (added 18 tests for save/load/search/reconstruct operations)
  - `docgen_utils.py`: 31% → 96% coverage (added 14 tests for Diataxis document generation orchestration)
  - `prompts.py`: 34% → 81% coverage (added 39 tests covering all prompt template functions)
  - `anonymizer.py`: New module with 11 tests (100% coverage)
  - `secrets_scanner.py`: New module with 18 tests (100% coverage)
- Overall test coverage: 78.4% → **81%+** (407 tests, up from 281)
- Extended `GenerationService` with generic `generate_text()` method for flexible LLM invocation

### Notes
- All 407 tests passing (254 fast, 153 slow — slow tests deselected by default via `-m 'not slow'`)
- 81%+ code coverage (threshold: 60%)
- The `--fix` flag is now fully functional for interactive patch preview and application
- All three proposed RFCs (013, 014, 015) are now **implemented and tested**
- Pre-existing linting issues resolved: E402 warnings suppressed with `# noqa`, dead variable removed from `fix_ui.py`
- 11 core commands now available (added `anonymize`, `mock-data`)

---

## [0.1.0-alpha2] — Previous Release

Initial alpha release with 9 core commands:
- `commit` — AI-powered conventional commit generation
- `review` — Code review with optional auto-fix
- `testgen` — Unit test generation (multi-framework)
- `sec-audit` — Security audit with optional auto-fix
- `docgen` — Documentation generation (Diataxis-compliant)
- `repo-analysis` — Repository-wide analysis
- `index` — RAG index management
- `ask` — RAG semantic search query
- `debug-ollama` — Ollama diagnostics

### Status
- Multi-model routing (fast/coding/review/default)
- OpenAI-compatible provider support
- AST-aware semantic chunking (Python/PHP/C#)
- Dual index backend (FAISS / linear fallback)
- TOML configuration with ENV var expansion
