# Working on SUSD-Research

Keep the reproduction tied to the SHA in `configs/upstream.txt`. Run `scripts/source.py` before experiments and record any changes to the authors’ tree in `configs/gunner.patch`. Preserve component notices and attribution in the fetched tree. The baseline audit describes the scope of the upstream licenses.

Use `codex/baseline` for reproduction work and `codex/learned-factors` for the proposed extension. Record every seed, method, partition, configuration override, evaluation protocol, command and outcome in the experiment log. Identify smoke tests and restarts explicitly. Write raw data to `runs/` and commit only compact results, configurations and reproducible commands.

The handoff authorizes local validation. A paid allocation needs approval for its quoted scope. Export evidence and approved artifacts before releasing the allocated compute and storage. Keep tokens, replay buffers and checkpoint binaries out of Git. Post project progress in the research tracking issue. [Handoff](https://github.com/Brysonzhang1215/DexSkills/issues/4)
