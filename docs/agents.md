# Use it from your agent

[← README](../README.md)

`skills/ontology-anything/SKILL.md` follows the open [Agent Skills](https://agentskills.io) format, so coding agents load the same instructions for flags, schemas, `held` facts, and provenance:

```bash
ontology-anything skill install                    # writes ~/.agents/skills plus any detected agent
ontology-anything skill install --agent claude     # or codex, antigravity, grok, muse, cursor, gemini, opencode, copilot, windsurf, agents, all
ontology-anything skill install --project          # writes .agents/skills in the current repo
ontology-anything skill install --dir /custom/path # any other skills folder
```

| Agent | Flag | Personal path | Project path (`--project`) |
|---|---|---|---|
| Claude Code | `--agent claude` | `~/.claude/skills/ontology-anything/` | `.claude/skills/ontology-anything/` |
| OpenAI Codex | `--agent codex` | `~/.codex/skills/ontology-anything/` | `.codex/skills/ontology-anything/` |
| Google Antigravity | `--agent antigravity` | `~/.gemini/config/skills/ontology-anything/` | `.agents/skills/ontology-anything/` |
| xAI Grok | `--agent grok` | `~/.grok/skills/ontology-anything/` | `.grok/skills/ontology-anything/` |
| Meta Muse | `--agent muse` | `~/.muse/skills/ontology-anything/` | `.muse/skills/ontology-anything/` |
| Cursor | `--agent cursor` | `~/.cursor/skills/ontology-anything/` | `.cursor/skills/ontology-anything/` |
| Gemini CLI | `--agent gemini` | `~/.gemini/skills/ontology-anything/` | `.gemini/skills/ontology-anything/` |
| OpenCode | `--agent opencode` | `~/.config/opencode/skills/ontology-anything/` | `.opencode/skills/ontology-anything/` |
| GitHub Copilot | `--agent copilot` | `~/.copilot/skills/ontology-anything/` | `.github/skills/ontology-anything/` |
| Windsurf | `--agent windsurf` | `~/.codeium/windsurf/skills/ontology-anything/` | `.windsurf/skills/ontology-anything/` |
| Agent Skills standard *(any agent that reads `.agents/skills`)* | `--agent agents` | `~/.agents/skills/ontology-anything/` | `.agents/skills/ontology-anything/` |

`ontology-anything doctor` checks all of these paths and reports where the skill is installed. For agents that read a single instruction file instead of `SKILL.md`, run `ontology-anything skill show` and paste the output into `AGENTS.md` or your system prompt.


## Claude Code plugin (optional)

```text
/plugin marketplace add gogoymh/ontology-anything
/plugin install ontology-anything@ontology-anything
```
