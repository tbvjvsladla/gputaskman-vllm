# gputaskman

**An `htop` for what's inside your GPU, not just how full it is.**

Task Manager says 15 GB of GPU memory is in use. How much belongs to your browser?
Which model is your local server running? What changed when you doubled the context length?

`gputaskman` is a live terminal monitor for **Windows, Linux, WSL, and macOS**.
Pick a process to see its GPU memory, engine activity, and runtime. Running Ollama
or llama.cpp? You can often see the model name and a breakdown of weights, KV cache,
and compute buffers.

![A live GPU dashboard with a selected model's weights, KV cache, and compute buffers](https://raw.githubusercontent.com/shanselman/gputaskman/main/docs/screenshots/overview.png)

This is experimental software. It distinguishes **measured** memory from runtime
reports, inferred owners, and estimates. Missing readings aren't zeros. What you
can see depends on your GPU and driver. The monitor doesn't dump VRAM, send
inference requests, or collect telemetry about you.

## Install

With [uv](https://docs.astral.sh/uv/getting-started/installation/), install from
[PyPI](https://pypi.org/project/gputaskman/) and start the monitor. No clone needed.

```sh
uv tool install gputaskman
gputaskman
```

The Python package requires Python 3.11+. You can also use `pipx install gputaskman`.
Both give you `gtm` as a shortcut.

**Prefer a portable download?** Get the **x64** or **ARM64** archive for your machine
from [Releases](https://github.com/shanselman/gputaskman/releases/latest). No Python needed.

- **Windows:** Extract the entire ZIP, keep `_internal` beside the signed executable,
  and run `.\gputaskman.exe` in PowerShell from that folder.
- **Linux:** Extract the `.tar.gz` and run `./gputaskman` from the extracted folder
  (glibc 2.35 or newer).

**Homebrew** on macOS or Linux:

```sh
brew tap shanselman/gputaskman https://github.com/shanselman/gputaskman
brew install shanselman/gputaskman/gputaskman
gputaskman
```

## Clone and run

To run the latest source with Git and uv:

```sh
git clone https://github.com/shanselman/gputaskman.git
cd gputaskman
uv run --locked gputaskman
```

uv sets up Python and the project environment on the first run. For the examples
below, use `uv run --locked gputaskman` in place of `gputaskman` from this folder.

## Try it

Use **↑ / ↓** to inspect a process. Press `s` to change the sort order,
`?` to explain the counters, or `q` to quit.

To see which processes gained GPU memory when you loaded a model, compare two snapshots:

```sh
gputaskman --json > before.json
# Load the model and send it one request.
gputaskman --json > after.json
gputaskman diff before.json after.json
```

For a quick text snapshot, run `gputaskman --once`. Review captures before sharing:
they can include local paths, command-line arguments, and model names.

## Go deeper

The [deep dive](DEEP-DIVE.md) covers platform support, more install options,
recording and replay, how models are identified, and what to check when a reading
looks wrong.

[Online guide](https://github.com/shanselman/gputaskman/blob/main/DEEP-DIVE.md) · [Contributing](https://github.com/shanselman/gputaskman/blob/main/AGENTS.md) · [MIT license](https://github.com/shanselman/gputaskman/blob/main/LICENSE)
