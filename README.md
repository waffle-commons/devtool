# devtool

**AI help for commits, reviews, security audits, tests and documentation, in your terminal. Local first, with the models of your choice.**

`devtool` was made for code that must not leave the building (finance, law, healthcare). Without any configuration, everything runs on your machine, with [Ollama](https://ollama.com) for the models and [FAISS](https://github.com/facebookresearch/faiss) for the search in your code. There is no telemetry.

It does not depend on one server or one vendor. A task can also run on another machine of your network, in the cloud, or on a subscription that you already have, if you allow it. A guard checks everything that leaves your machine.

| Command | What it does |
|---|---|
| [`commit`](#devtool-commit) | Writes the message of a commit |
| [`review`](#devtool-review) | Reviews your branch, and can fix what it finds |
| [`sec-audit`](#devtool-sec-audit) | Looks for security problems (OWASP Top 10) |
| [`testgen`](#devtool-testgen) | Writes or updates unit tests |
| [`docgen`](#devtool-docgen) | Writes or updates documentation ([Diátaxis](https://diataxis.fr/)) |
| [`repo-analysis`](#devtool-repo-analysis) | Describes the architecture of a whole repository |
| [`index`](#devtool-index), [`ask`](#devtool-ask) | Searches your code by meaning, and answers questions about it |
| [`mock-data`](#devtool-mock-data) | Invents data for a database schema |
| [`anonymize`](#devtool-anonymize) | Replaces names, addresses and secrets in files. Needs no model |
| [`use`](#switching-models), [`models`](#devtool-models), [`providers`](#devtool-providers) | Choose models, list them, and find and test the servers that run them |
| [`config`](#devtool-config), [`doctor`](#devtool-doctor) | Show the settings in effect, and check that everything works |

---

## Installation

You need Python 3.12 or later, [pipx](https://pipx.pypa.io/), and macOS or Linux (on Windows: WSL2).

```bash
git clone https://github.com/waffle-commons/devtool && cd devtool
make install-global        # makes `devtool` available everywhere
devtool --install-completion   # optional: completes commands and models with the Tab key
```

Do not install `devtool` from PyPI: the package with this name there is another project.

Without a config file, devtool uses these models of Ollama:

```bash
ollama pull gemma4
ollama pull nomic-embed-text   # only for `index`, `ask` and `--use-rag`
devtool doctor                 # is everything there?
```

You run something else than Ollama? `devtool providers discover` finds the usual servers on your machine, and `--write` adds them to your config.

---

## Where models can run

| Where | Provider | What it needs |
|---|---|---|
| **This machine** | `ollama` | Nothing: this is what devtool uses by itself |
| | `llamacpp`, `lmstudio`, `vllm`, `mlx`, `localai`, `jan`, and others with an API like the one of OpenAI | The server has to run |
| **Your network** | Any of them on another machine | Its address in your config |
| **The cloud** | `anthropic`, `openai`, `gemini`, `huggingface`, `mistral`, `groq`, `openrouter`, `deepseek`, `xai`, and others | A key in its usual variable, such as `ANTHROPIC_API_KEY`, and your consent |
| **A subscription** | `claude_code`, `antigravity` | The official program of the vendor with your login, a few lines in your config, and your consent |

The names in this table work as they are: `devtool review -m llamacpp/default` needs no config. `devtool providers list --all` shows all of them.

---

## Configuration

No file is needed. To choose other models, copy the example, which describes every setting:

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

A provider is a place where models run. devtool knows many by name. For all others, its type says which API it has: `ollama`, `openai_compat`, or `anthropic`.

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

On Hugging Face, another company runs the model, and Hugging Face picks one for each request. devtool then shows `auto-routed`. To decide yourself who gets your code, add the name: `openai/gpt-oss-120b:groq`.

To refuse every other machine, even those of your network, set `mode = "local-only"` under `[privacy]`, or `DEVTOOL_LOCAL_ONLY=1` for one shell, or add `--local-only` for one run.

The example also has the lines for Azure, for servers that want their key in another header, and for a small embedding model that devtool runs itself, without any server.

`reasoning` under `[options.<purpose>]` says how much a model reasons before it answers: `off`, `low`, `medium`, `high` or `max`. A model that cannot do that ignores it. `max_output_tokens` includes the reasoning.

### Claude through its API

Put your key in `ANTHROPIC_API_KEY` and allow the cloud. `devtool review -m anthropic` then asks Claude Sonnet, and `devtool commit -m anthropic` asks Claude Haiku. Any other model works by its name, such as `-m anthropic/claude-opus-5-6`.

### Claude Code and Antigravity

If you have one of these programs, devtool can ask it, and the work counts on the plan of your account. This is experimental, and needs macOS or Linux.

Read the terms first ([Claude Code](https://code.claude.com/docs/en/legal-and-compliance), [Antigravity](https://antigravity.google/terms)). Then copy the lines from the example to your own file, with `accept_terms = true`, and allow the cloud. devtool starts the program as it is, in an empty folder and without its tools, and gives it only the text. It never sees how you sign in. Such a plan has limits, so small tasks like commit messages are better done by a model on your machine.

### What leaves your machine

Before a text goes to a model on another machine, devtool shows how much it sends, and where:

```
☁ review → huggingface/openai/gpt-oss-120b · 18.2 KB · secrets ✓
```

- **Secrets stay here.** If the text contains something like a key or a password, nothing is sent, and devtool names the line. With `scan_secrets = "redact"`, it sends the text without the secret instead. devtool knows the usual forms, but nobody can recognize every secret. Patterns for harmless values go to `~/.devtool-ignore-secrets`, one per line. The `.devtool-ignore-secrets` of a project only counts for `commit` and `sec-audit` themselves.
- **Only the repository is read.** Links that lead out of it are left out, unless you name one yourself. A diff has what git stores, so files that are encrypted there stay encrypted.
- **Large texts need your agreement**, from about 50,000 tokens (`confirm_above_tokens`). devtool asks, or you add `--yes`.
- **Everything is logged** in `~/.devtool/egress.log`: when, for what, which model and host, how many bytes, and a checksum. Never the text itself. If the log cannot be written, nothing is sent.
- **Names can be replaced.** `--anonymize`, or `anonymize = true`, puts placeholders in the place of e-mail addresses, domains, and the terms in `~/.devtool-dictionary.toml` (`redact_terms = ["…"]`). It does not work together with `--fix`.
- **Your files get no placeholders.** If a model on another machine would not see all of a document or a test file, because a secret is left out or a name is replaced, `docgen` and `testgen` leave that file as it is, and say why.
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

With `mode = "local-only"` instead, it also forbids the servers of your network. Nothing overrides these two, and they count for every file that devtool sends: the rules of a folder apply to what is in it, wherever you run the command, and also to a diff that deletes it.

Everything else is ignored, with a warning, until you accept it with `devtool config trust`.

If both files decide the same thing, the one of the project wins, unless you named yours with `DEVTOOL_CONFIG`.

### Files from an older version

They still work. `devtool config migrate` converts them and keeps your version in `~/.devtool/backups`; add `--dry-run` to see the result first. If the new format cannot say the same, it changes nothing and names the line to correct. Four things are different:

- **An index has to be built again:** run `devtool index` once in each project. Until then, `ask` and `--use-rag` tell you so.
- Your own file and the one of the project are now combined. Before, the second replaced the first.
- A mistake in a file stops devtool with the line to correct, instead of being ignored.
- If your own file already uses a cloud provider, it goes on working, and its converted version says `allow_cloud = true`.

---

## Commands

Every command has `--help`. Those that ask a model also take these options, before or after their name:

| Option | Description |
|---|---|
| `-m`, `--model` | The model for this run, or `PURPOSE=MODEL` for one purpose. Can be repeated |
| `--provider`, `--profile` | The provider, or the mix of models, for this run |
| `--local-only`, `--allow-cloud` | Refuse every other machine, or allow the cloud |
| `--anonymize` | Replace names in what is sent |
| `--yes` | Send a large text without asking |
| `--verbose` | Show for each request where it went, when the first word came, and how long it took. The requests for embeddings share one line. `DEVTOOL_DEBUG=1` does the same |

If something fails, the exit code is `1`, and the message says what you can do.

### `devtool commit`

Stages all changes of the current folder (`git add .`), writes a [Conventional Commits](https://www.conventionalcommits.org/) message for them, and commits if you agree.

```bash
devtool commit
```

Files that must stay out of the commit belong in `.gitignore`: what you left unstaged is added as well.

### `devtool review`

Compares the current branch with another one, and looks for bugs, design problems and poor quality.

```bash
devtool review --compare main
devtool review --compare develop --use-rag
devtool review --compare main --fix
```

| Option | Description |
|---|---|
| `--compare`, `-c` | The branch to compare with. Without it, devtool finds the main branch |
| `--use-rag` | Also gives the model related code from the index |
| `--fix` | Proposes changes, and applies those that you accept |

### `devtool sec-audit`

Looks for security problems in a file, a folder, or what you have staged.

```bash
devtool sec-audit src/auth/
devtool sec-audit --staged
devtool sec-audit src/api.py --use-rag --fix
```

| Option | Description |
|---|---|
| `--staged` | Audits the staged changes |
| `--use-rag` | Also follows the calls into other files, with the index |
| `--fix` | Proposes changes, and applies those that you accept |

The exit code is not `0` if there are findings, so that a CI job can stop.

### `devtool testgen`

Writes or updates the unit tests of a file, or of all files that you have changed.

```bash
devtool testgen src/services/auth_service.py
devtool testgen src/services/auth_service.py --framework pytest
devtool testgen --use-rag
```

| Option | Description |
|---|---|
| `--framework` | The test framework, such as `pytest`, `jest` or `phpunit` |
| `--use-rag` | Also gives the model the code that the file depends on |

A file that fails, or that you do not want to send, does not stop the others, but the exit code is then `1`. A failure that every file would have, such as a server that is down, stops at once.

### `devtool docgen`

Writes or updates documentation in Markdown, in the four kinds of Diátaxis.

```bash
devtool docgen src/services/rag_service.py --type reference
devtool docgen src/commands/ --type howto --output-dir ./docs
devtool docgen --type tutorial --context "For new developers"
devtool docgen src/          # all four kinds, one after the other
```

| Option | Description |
|---|---|
| `--type` | `tutorial`, `howto`, `reference` or `explanation` |
| `--output-dir` | Where to write (default: `./docs`) |
| `--context` | What the model should know about the readers or the project |

### `devtool repo-analysis`

Summarizes every file of a repository, then writes a report about its architecture.

```bash
devtool repo-analysis
devtool repo-analysis ./src --use-rag
```

`--use-rag` takes samples from the index instead of reading every file, which is much faster.

If a model on another machine writes the report, and it will probably get a large text, devtool asks before it starts to read the files. What looks like a secret in a summary is always left out. If there is no report in the end, the summaries are in `.devtool/summaries.md`.

### `devtool index`

Builds the index of your code that `ask` and `--use-rag` search. It stays in `.devtool/` in the folder: add that to your `.gitignore`.

```bash
devtool index .
devtool index . --update
devtool index --list
```

| Option | Description |
|---|---|
| `--update`, `-u` | Only reads the files that have changed |
| `--list`, `-l` | Lists the indexes of this folder, and marks the one in use: there is one for each embedding model (and `index_backend`) |

### `devtool ask`

Answers a question about your code.

```bash
devtool ask "How is authentication handled?"
devtool ask "Where are database migrations defined?" --top-k 10
```

| Option | Description |
|---|---|
| `--top-k`, `-k` | How many pieces of code to use (default: 5) |
| `--dir`, `-d` | The folder whose index is searched (default: `.`) |
| `--threshold` | How far a piece of code may be from the question: 1 minus the similarity (default: 0.7). Raise it if nothing is found: the message says to what. Lower it if the answers are about something else |

With a model on another machine, `ask` and `--use-rag` only send text that the files still contain, and say when the index needs an update. An index that somebody else made is not used, because its text could say anything.

### `devtool mock-data`

Invents rows for a schema in SQL or JSON. They are made up, and fit together.

```bash
devtool mock-data schema.sql --rows 100 --output data.sql
```

### `devtool anonymize`

Shows files with placeholders in the place of e-mail addresses, domains, secrets and the terms in `~/.devtool-dictionary.toml`, or writes them to another file.

```bash
devtool anonymize src/payment.py --export /tmp/payment.py
```

### `devtool use`

Chooses the models to use from now on, or shows those in use. See [Switching models](#switching-models).

### `devtool models`

```bash
devtool models                   # what your providers have, and what it is used for
devtool models gpu --refresh     # ask one of them again
devtool models fetch bge         # download the model that devtool runs itself
```

The list is also what the Tab key proposes after `-m`.

### `devtool providers`

```bash
devtool providers list           # where models can run, and what is missing. --all: every known name
devtool providers test gpu       # is it there, is the key right, does it answer?
devtool providers discover       # which servers run on this machine? --write: add them to your config
```

### `devtool config`

```bash
devtool config show               # the settings in effect, and where each one comes from
devtool config migrate --dry-run  # what an old file would become
devtool config trust              # accept what the config of this project wants to decide
devtool config trust --revoke     # take that back
```

Keys and passwords are never shown. If the file of a project changes, devtool asks again.

### `devtool doctor`

Checks the settings, the privacy rules, the model of each purpose, the servers, the memory that the models need, and the index of the current folder. Each line that is not right says what to do. The exit code is `1` if something does not work.

---

## If it is slow

In the order of their effect, for models on your own machine:

1. **A smaller `context_window`** under `[options.<purpose>]`. A longer one takes more memory: 4096 is enough for commits, 8192 for most files.
2. **One model for several purposes.** Changing the model means loading another one, which takes 5 to 30 seconds. `devtool use gemma4:latest` does everything with one.
3. **`keep_alive = "10m"`** under `[providers.ollama]` keeps the model loaded between two commands.
4. **A lower `max_output_tokens`** under `[options.<purpose>]`.
5. **A small model for `fast`**, such as `qwen3:0.6b`, for the messages of commits.

`--verbose` shows where the time goes.

---

## Development

```bash
make dev         # creates .venv, with devtool and the test tools
make test        # runs the tests, with a coverage report. They need no model and no network
make lint        # formats with isort and Black, then checks with Ruff
```

The code has three layers: `commands/` for the terminal, `services/` for what the tool does, and `utils/` for servers, git and files. `container.py` connects them. [How devtool talks to models](./DEVTOOL_LLM_ARCHITECTURE.md) explains the way of a request, the privacy guard, and how to add a provider. What has changed is in the [changelog](./CHANGELOG.md).

Contributions are welcome. For a large change, open an issue first. Please run `make lint` and `make test`, and add tests for what is new.

## License

See [LICENSE](./LICENSE).
