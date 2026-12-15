# Autonomous 3D navigation agent

Give it a scene and a sentence; it returns up to three distinct, validated drone routes.

**Design rule:** the language model decides *what to do*. Plain code does the geometry,
decides what is valid, and sets the status. The model cannot mark a route as good.

## Setup

Python 3.10 or newer (developed on 3.11).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Choose a model (one setting: `LLM_PROVIDER`)

**Hosted, any OpenAI-compatible endpoint.** Set `LLM_BASE_URL` and `LLM_MODEL` in `.env`, and set
the key in your terminal. Do not store a key in this folder.

```bash
export LLM_API_KEY=your-key
```

`.env.example` lists the base URLs of common providers. If a model takes longer than 60 seconds
to reply, set `LLM_TIMEOUT`, or `LLM_REASONING=low` for a model that supports it.

**Local, with Ollama.** Set `LLM_PROVIDER=ollama` in `.env`, then:

```bash
ollama serve          # if it is not already running
ollama pull qwen3:8b  # about 5 GB
```

The local model's "thinking" step is turned off (`OLLAMA_REASONING=none`). On an M1 laptop it
costs about a minute per reply and is not needed to choose a tool.

`LLM_PROVIDER=stub` uses a fixed script that does **not** read the request. It is for tests.

## Run

```bash
python run.py --scene datasets/case_a.json \
  --request "Find three routes and recommend the shortest." \
  --out result.json [--session session.json]
```

The exit code is 0 whenever a result file was written, including `infeasible` and `error`.
`./make_results.sh` performs the four required runs into `results/`. The included results and
the logs in `logs/` come from `qwen3:8b` on Ollama.

Each run writes one log file with one JSON event per line: `request`, `tool_call`, `validation`,
`retry` (a new strategy after no valid route), `llm_retry` / `tool_retry` (a failed call),
`finish_refused`, `change_refused`, `fallback`, `error` and `decision`.

## Test

```bash
python -m pytest -q
```

One command, no network and no model needed. It takes about two minutes. It covers a successful
run, rejected routes, infeasible scenes, malformed input, tool and model failures, session
handling and the guardrails.

## How it works

```mermaid
flowchart TD
    U[Request + scene or session] --> L[run.py: load and check input]
    L --> A[Agent loop]
    A <-->|chooses a tool| M[(Language model)]
    A --> C[update_constraints]
    A --> G[generate_routes]
    A --> F[finish]
    C --> K{Safety guard}
    K -->|allowed| S[New constraints, old routes re-checked]
    K -->|refused| A
    G --> P[Planner: candidate routes]
    P --> V[Validator: whole segments]
    V --> N[Keep valid, pick distinct, or prove none exist]
    N --> A
    F --> D{Search complete?}
    D -->|no| A
    D -->|yes| R[Re-validate, build result, check schema]
    R --> O[result.json, session, logs]
```

| Folder or file | Content |
|---|---|
| `nav/scene.py` | Load and check a scene |
| `nav/geometry.py` | Segment-to-box distance and route validation |
| `nav/planner.py` | Route search, ranking, distinctness, proof that no route exists |
| `nav/session.py` | Constraint changes and the session file |
| `agent/llm.py` | The only code that knows the model provider |
| `agent/tools.py`, `loop.py` | The three tools and the agent loop |
| `agent/guard.py` | Refuses safety limits being loosened without being asked |
| `agent/result.py` | Status, explanation and schema check |

### Main decisions

- **No agent framework.** The loop is small, and every rule in it is visible.
- **Exact distance.** A segment is split where it crosses the planes of a box's faces; each piece
  has a closed-form closest point. Sampling could step over it, so sampling is only used in tests
  as an independent second check.
- **Route search.** Turning points are placed around obstacles and joined where the straight line
  is safe (Dijkstra; A* when only reachability is needed). Routes are then pulled tight.
- **Proof of infeasibility.** The space is cut into cells. A cell is closed only if every point in
  it is forbidden; if the start cannot reach the goal through open cells, no route exists.
- **Limits in code:** 12 search attempts, 3 retries for a failed call, 20 model turns,
  60 s per hosted request (180 s for Ollama).

### Status

`ok` three routes; `partial` one or two (search stopped, not proven); `infeasible` proven;
`not_found` none after 12 attempts and no proof; `error` bad input, or a tool or model failure.

## Assumptions

- **Distinct routes** must differ by 1.5 m in *both* directions. This is the stricter reading.
- **Clearance 0:** touching a box face is allowed; passing through a box is not.
- **No obstacles:** `min_clearance_m` is reported as the diagonal of the bounds.
- **"Greatest clearance among the feasible routes":** search for wider routes, combine them with
  the earlier ones, and rank by clearance.
- **"Use case B obstacles"** replaces only the obstacles. `scene_id` becomes `B`.
- **Sessions:** once a session file exists, it holds the constraints. `--scene` then only
  locates the folder for "case X". An `error` result does not change the session.
- A missing `preference` means `shortest`.
- **Input limits:** files up to 1 MB, 200 obstacles, coordinates within 1,000,000 m, names up to
  100 characters, unique obstacle ids, requests up to 2000 characters.

## Security

- The request, scene, session and model replies are all treated as untrusted.
- The model has three narrow tools. It cannot run commands or choose file paths.
- Free text in scene files (obstacle names) is replaced by labels before the model sees it,
  unless the request already contains it.
- Loosening a limit is allowed only if the new number appears in the request.
- The key is read from the environment and removed from error messages.
- A hosted model receives the request and the scene geometry. Ollama keeps them on your machine.

## Known limitations

- "Shortest" means the shortest route *found*. It is not proven mathematically optimal.
- **A model that ignores a requested change** cannot be detected by code. Check
  `constraints_applied` in the result.
- Relative changes such as "halve the clearance" are refused, because the new number is not in
  the request. Write the value instead.
- A model may make a limit stricter without being asked. The change is listed in the explanation.
- With 200 obstacles one search takes roughly 10 to 40 seconds.
- In crowded scenes a narrow opening can be missed; the answer is then `not_found`.
- With clearance 0, a route may cross a box of zero thickness or run along the seam of two
  touching boxes.
- A request unrelated to navigation ends as `error` (`LLM_FAILURE`: the model never used a tool).
- If the model fails after routes were found, the result is `error` and lists no routes.
- No authentication, rate limiting or sandboxing: this is a local command-line tool.
