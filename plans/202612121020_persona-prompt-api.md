# The persona set by the application, not configured

**Status:** Done

Builds [specs/agent.md](../specs/agent.md) "The persona", [specs/config.md](../specs/config.md) "No persona in the config" and their consequences in [specs/setup.md](../specs/setup.md), [specs/wica.md](../specs/wica.md), [specs/benchmark.md](../specs/benchmark.md) and [specs/conversation-demo.md](../specs/conversation-demo.md).

**Why.** The config says how the model runs; who the agent is belongs to the application, like its prompt sections and its output Command, which are already set from code. An application reads its persona where it keeps it and can change it while running (a body switched), which a config field cannot do.

## Steps

1. **`Agent.set_persona_prompt(text)` / `persona_prompt`**, mirrored on `Wica`: the persona kept on the Agent (`""` until set), the prompt recomposed; with no persona and no section the primer opens the prompt without blank lines.
2. **`AgentConfig`** loses `system_prompt` and `system_prompt_file`; the loaders, `__post_init__` and `check_config` refuse both with `PERSONA_MOVED`; the either-or rule, the prompt-file locate and `resolve_system_prompt` are removed. `base_dir` stays on the loaders and the setup contract.
3. **`wica.setup.check_setup`**: no prompt-file item.
4. **The benchmark matrix**: no either-or merge (`merge_agent` is a plain merge); `benchmarks/matrix.json` drops its persona default and the fixture's inline persona.
5. **The tester**: `build_tester` sets its persona after `init`.
6. **The demo**: `read_persona(directory)` (`wica.md` next to the config, else the bundled one), `build_system(config, persona=None)`, `open_session(config, persona=None)`; `main` reads the persona next to the config the model has open; the default and example configs hold none.
7. **Configs**: `examples/configs/*.json`, `examples/conversation_demo/default_config.json`, `tests-e2e/e2e.*.config.json` without a persona; the live set's persona is `support.E2E_PERSONA`, set by `real_wica`.
8. **Docs**: README and getting started (`set_persona_prompt` in the examples), the API reference, the configuration reference ("No persona"), the testing, benchmarking, local-models, text-output, gradio-panels and troubleshooting guides.

## Tests

`tests/test_config.py`: both keys refused with where the persona went; a config needs no persona; the persona-file locate and resolve tests removed. `tests/test_setup.py`: the persona keys reported at their path; `check_setup` lists the extra and the key only. `tests/test_agent.py`: the persona opens the prompt and is replaced in place, keeping the sections and the output clause; without one the prompt opens on the sections or the primer; one set while running reaches the next model call. `tests/test_wica.py`: the delegation. `tests/test_conversation_demo.py`: the session reads `wica.md` in the folder, the bundled persona otherwise; a file's session uses the `wica.md` next to it. `tests/benchmark/test_matrix.py`: a plain merge. The rest drop the persona from their configs.
