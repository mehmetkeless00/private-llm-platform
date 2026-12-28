# Private LLM web console

The console is a FastAPI application with server-rendered Jinja templates, native
JavaScript modules and SVG. It needs one Python process. It has no Node runtime,
database, model weights or external asset dependencies.

## Local startup

Use Python 3.12. Run the commands from the repository root in separate terminals.
Use the current checkout of the RAG API. A server without versioned listings will
fail sign-in. If you already have both APIs, skip to terminal C. The console expects
the RAG service on port 8001 and the Ollama API on port 8000.

For a new local setup, prepare a different strong random key for each service in
your password manager. Enter them only at the hidden terminal prompts. The commands
below use zsh on macOS. Use an existing virtual environment if available, otherwise
create one with the indicated commands. For actual inference, the local Ollama
daemon must already serve `llama3.2:3b` and `nomic-embed-text`. The console never
downloads models. The browser test below works without Ollama.

### Terminal A · Private RAG API

This example creates a fresh data directory. Record its path to reuse it later.
The `local:reader` identity is a server-side binding. Assign different tenant and
owner pairs for other users. Never share a service key.

```zsh
cd 03-rag-service
test -x .venv/bin/python || python3.12 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -r requirements.lock
unset QDRANT_URL LLM_BASE_URL LLM_API_KEY
export QDRANT_PATH="$(mktemp -d "$HOME/private-rag.XXXXXXXX")"
printf 'Private storage at %s\n' "$QDRANT_PATH"
read -rs 'binding?RAG service key: '
export RAG_API_KEYS="local:reader:$binding"
unset binding
LLM_API=ollama RETRIEVAL=hybrid+region .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8001 --no-access-log
```

### Terminal B · Optional model catalog

```zsh
cd 01-ollama-api
test -x .venv/bin/python || python3.12 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -r requirements.lock
read -rs 'API_KEYS?Ollama API key: '
export API_KEYS
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --no-access-log
```

### Terminal C · Console and one-time provisioning

```zsh
cd 06-web-console
test -x .venv/bin/python || python3.12 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -r requirements.lock
mkdir -p -m 700 "$HOME/.config/private-llm"
export CONSOLE_ACCOUNTS="$HOME/.config/private-llm/accounts.json"
.venv/bin/python -m console.accounts "$CONSOLE_ACCOUNTS"
```

Choose a username and a **new console passphrase** of at least 14 characters.
Supply the RAG key from terminal A without the tenant or owner prefix. Enter the
separate API key from B or leave that field blank. Choose `y` for operator access
to metrics, reports, Grafana and Argo CD. The helper creates a mode 0600 file
exclusively and can provision several users in one run. Keep the file outside
the checkout. It contains salted password hashes and usable downstream keys.
Rotate bindings by provisioning a new file and restarting the process.

For subsequent starts, run only these commands from `06-web-console`.

```zsh
export CONSOLE_ACCOUNTS="$HOME/.config/private-llm/accounts.json"
.venv/bin/uvicorn console.main:create_app --factory --host 127.0.0.1 --port 8088 --no-access-log --no-proxy-headers
```

Open **http://127.0.0.1:8088** using that exact host. Sign in with the console
username and passphrase. Check Overview, upload a text PDF in Documents and
choose a scope in RAG Playground. Open a numbered citation to check the current
source. If the question times out, inspect the library before retrying a mutation.
Use Ctrl-C to stop each local process.

| Setting | Default | Purpose |
|---|---|---|
| CONSOLE_ACCOUNTS | required | Server-only JSON file |
| CONSOLE_ORIGIN | http://127.0.0.1:8088 | Exact browser origin for Host and CSRF checks |
| RAG_URL | http://127.0.0.1:8001 | Private RAG API |
| CHAT_URL | http://127.0.0.1:8000 | Ollama API, including /v1/models |
| GRAFANA_URL | http://localhost:13000 | Operator dashboard origin |
| ARGO_URL | http://localhost:8080 | Argo CD applications origin |

Use origins without paths or credentials. Run loopback HTTP only on a trusted
workstation. Cookies can be shared between ports on a host. Use a dedicated HTTPS
hostname for remote access and preserve Host through the TLS terminator.
Keep the API network private. External dashboards enforce their own authentication.

## Test without a model

Run from this directory. The backend tests need only the console dependencies.
The browser test additionally uses the RAG environment, Node 22 and an existing
Chromium binary. It starts a loopback server, uses disposable accounts, creates
a one-page PDF and runs the actual RAG routes against in-memory Qdrant with
constant vectors. It replays the stored q02 answer to the exact recorded question.
There is no external model request. Newly computed grounding checks may flag it.

```zsh
test -x ../03-rag-service/.venv/bin/python || python3.12 -m venv ../03-rag-service/.venv
../03-rag-service/.venv/bin/python -m pip install --no-cache-dir -r ../03-rag-service/requirements.lock
test -x .venv/bin/python || python3.12 -m venv .venv
.venv/bin/python -m pip install --no-cache-dir -r requirements.lock
.venv/bin/python -m pip install --no-cache-dir pytest==9.2.0 ruff==0.17.6
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/ruff format --check .
export CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PYTHON=../03-rag-service/.venv/bin/python JINJA_SITE="$PWD/.venv/lib/python3.12/site-packages" node tests/browser.mjs
```

The test uses a fresh temporary browser profile. The optional `--capture` flag
writes JPEGs to `../docs/console/` and refuses to replace existing files.
The normal test never changes tracked screenshots. The test server's private
startup pipe is for the test harness only.

## Optional packaging

Use the repository root as Docker build context. The Dockerfile-specific
ignore file permits code, templates, static assets, the lock file and five
reviewed summaries. The account file is mounted at runtime. From this directory
with CONSOLE_ACCOUNTS set, validate using `docker compose config --quiet`.
For a future Docker run, use
`CONSOLE_UID=$(id -u) CONSOLE_GID=$(id -g) docker compose up --build`
as a non-root user. Set RAG_URL and CHAT_URL to API origins reachable **from
the container**. The default host.docker.internal addresses require a compatible
host bridge. The native process is the simplest path for loopback-only APIs.

The Helm chart defaults to disabled. Before any rollout, build matching API
and console images from the same revision, supply the image tag, and provision
an external `console-accounts` Secret with an `accounts.json` entry. A local
render requires no cluster access.

```sh
helm template llm ../05-platform/charts/llm-platform --set apps.web-console.enabled=true --namespace llm
```

The example permits port-forward access only and uses a single replica with
Recreate. There is no public Ingress. See the [architecture and trust boundaries](../docs/web-console.md).
