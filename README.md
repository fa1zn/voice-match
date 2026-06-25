# voice-match

An RL / evaluation environment for ghostwriting in a specific person's voice. A
policy is given a four-bucket intake and writes a post; the reward measures how
well the draft matches the target voice.

### The idea

"Write it in my voice" is usually graded by vibes, which makes it useless as a
training signal. voice-match turns voice match into a verifiable reward by
splitting the problem in two.

Deterministic regex checks catch the mechanical tells that give AI writing away:
em dashes, intrigue-bait openers, filler transitions, a short take inflated into
three paragraphs. These are cheap, ungameable floors. Everything that actually
needs taste, whether the draft sounds like the writer and lands the take, is left
to an LLM judge.

The judge is anchored to a real post the human published from the same brief.
That reference sets the target voice and length, but it is not a string to copy:
the judge is told to penalize verbatim overlap, so a model cannot win by parroting
it. The result is a single reward in [0, 1] that you can eval against, filter
synthetic data with, or train on.

### How a draft is scored

```mermaid
flowchart TD
    A["Intake (4 buckets)<br/>Topic · What happened · What you think · Takeaway"] --> P
    V["Voice profile<br/>brief + voice layer + style rules<br/>(toggleable in the prompt)"] --> P
    P["Policy model<br/>writes the post"] --> D["Draft"]
    R["Reference<br/>human-published post"]

    D --> J["voice_judge · 0.45<br/>LLM judge: voice + craft"]
    D --> E["no_em_dashes · 0.20<br/>hard floor"]
    D --> B["no_banned_phrases · 0.15<br/>intrigue-bait / filler"]
    D --> L["length_match · 0.15<br/>anti-padding"]
    D --> S["not_slogan_ending · 0.05<br/>soft AI-tell guard"]

    R -. anchors voice .-> J
    R -. target length .-> L

    J --> W["Weighted sum<br/>normalized to [0, 1]"]
    E --> W
    B --> W
    L --> W
    S --> W
    W --> O(["reward"])
```

### Overview
- **Environment ID**: `voice-match`
- **Short description**: Score a generated post on how well it matches a client's voice, using deterministic rule checks plus an LLM judge anchored to a human-written reference.
- **Tags**: writing, style-transfer, judge, single-turn

### Task
- **Type**: single-turn
- **Input**: a four-bucket intake (Topic / What happened / What you think / Takeaway), built into a user message. The client's voice + rules go in the system prompt (toggleable).
- **Output**: a finished post, plain text.
- **Reward**: weighted sum (normalized to [0, 1]) of one LLM-judge score and four deterministic checks.

### Datasets
Each row is one post's edit pair. Drop your real pairs into
`voice_match/data/edit_pairs.jsonl` (one JSON object per line):

```json
{
  "client": "sam",
  "topic": "...",
  "what_happened": "...",
  "what_you_think": "...",
  "takeaway": "...",
  "final": "the human-edited post you actually published"
}
```

`final` is the reference. It anchors the judge on voice and length but is **not**
a target to copy. The seed file ships sixteen synthetic example rows (a fictional
`sam` persona) so the env runs out of the box; replace them with your own.

### Rubric
| Function | Weight | What it measures |
| --- | --- | --- |
| `voice_judge` | 0.45 | LLM judge, 0-100, graded against the voice layer + style rules. Carries the real signal. |
| `no_em_dashes` | 0.20 | Hard rule. 1.0 unless an em/en dash appears. |
| `no_banned_phrases` | 0.15 | Fraction of banned-phrase/regex checks passed (intrigue-bait, filler transitions). |
| `length_match` | 0.15 | Triangular credit for matching the reference word count. Kills "inflate a 2-sentence take into 3 paragraphs". |
| `not_slogan_ending` | 0.05 | Soft heuristic against ending on a short abstract slogan. |

Deterministic checks and the judge are split on purpose: regexes catch the
mechanical tells (these are floors), and the judge handles everything that needs
taste. Don't try to push a subjective rule into a regex; it gets gamed.

### Quickstart
```bash
# install + run an eval (needs ANTHROPIC_API_KEY for the judge)
prime eval run voice-match -m openai/gpt-4.1-mini -n 5 -r 3
```

### Environment Arguments
| Arg | Type | Default | Description |
| --- | ---- | ------- | ----------- |
| `client` | str | `"sam"` | Which voice profile to use (see `voice_match/profiles.py`). |
| `data_path` | str | bundled seed | Path to your JSONL of edit pairs. |
| `include_rules_in_prompt` | bool | `True` | If True the policy sees the full brief + rules (tests execution). Set False for RL where you want the voice learned into weights. |
| `length_tolerance` | float | `0.5` | Relative band for full length-match credit. |
| `judge_model` | str | `"claude-haiku-4-5-20251001"` | Judge model id. |
| `judge_base_url` | str | `"https://api.anthropic.com/v1/"` | Judge endpoint. Point at a local/self-hosted judge to run it off-family from the policy. |
| `eval_fraction` | float | `0.2` | Fraction held out as the eval split. |

### Adding a client
Add a `VoiceProfile` to `PROFILES` in `voice_match/profiles.py` with the brief,
voice layer, style rules, and banned phrases. Nothing else changes.

### Notes on reward hacking
- **Run the judge off-family from the policy** (`judge_base_url`) so the policy can't exploit a shared prior.
- **`length_match` is the anti-padding guard.** Without it a model learns to flood the judge with extra text.
- **The judge is told not to reward content overlap and to penalize verbatim copying**, so a model can't win by parroting the reference.
- Keep the deterministic weights moderate. They are floors, not the objective. If they dominate, the model satisfies regexes while writing nothing worth reading.
- With a small dataset this is most useful as an **eval and a synthetic-data filter** first; scale the pairs before leaning on it for RL.

