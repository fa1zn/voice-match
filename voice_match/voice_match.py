"""voice-match: an RL/eval environment for ghostwriting in a client's voice.

Task
----
Given a four-bucket intake (Topic / What happened / What you think / Takeaway),
the policy writes a social post draft. The reward measures how well the draft
matches the client's voice, scored by:

1. Deterministic rule checks (em dashes, intrigue-bait, length match, ...).
2. An LLM judge graded against the client's voice layer and style rules.

The reference human-edited "final" post is given to the judge as a quality
anchor, *not* as a string to copy. The judge is instructed to reward voice and
craft, and to penalize verbatim copying.

Dataset format (JSONL, one row per post)
----------------------------------------
{
  "topic":         "...",
  "what_happened": "...",
  "what_you_think":"...",
  "takeaway":      "...",
  "final":         "the human-edited final post (reference)",
  "client":        "sam"            # optional; defaults to the env's client arg
}

Swap the seed file at data/edit_pairs.jsonl for your real edit pairs.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from datasets import Dataset

import verifiers as vf

from .profiles import VoiceProfile, get_profile

DATA_DIR = Path(__file__).parent / "data"

# --------------------------------------------------------------------------- #
# Prompt construction
# --------------------------------------------------------------------------- #

INTAKE_TEMPLATE = """\
Write a post from this brief.

Topic: {topic}
What happened / why it matters: {what_happened}
What you think: {what_you_think}
What you want to leave the reader with: {takeaway}"""


def build_question(row: dict) -> str:
    return INTAKE_TEMPLATE.format(
        topic=row.get("topic", "").strip(),
        what_happened=row.get("what_happened", "").strip(),
        what_you_think=row.get("what_you_think", "").strip(),
        takeaway=row.get("takeaway", "").strip(),
    )


def build_system_prompt(profile: VoiceProfile, include_rules: bool) -> str:
    if not include_rules:
        # Minimal brief: forces the policy to have *learned* the voice rather
        # than follow a checklist. Use this for RL once a baseline works.
        return (
            f"You are ghostwriting a post in {profile.name}'s voice. "
            "Write only the post. No preamble or sign-off."
        )
    rules = "\n".join(f"- {r}" for r in profile.style_rules)
    return f"{profile.brief}\n\nVoice:\n{profile.voice_layer}\n\nStyle rules:\n{rules}"


# --------------------------------------------------------------------------- #
# Text extraction helper
# --------------------------------------------------------------------------- #

def _text(completion, parser) -> str:
    try:
        out = parser.parse_answer(completion)
        if out:
            return out
    except Exception:
        pass
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content", "") or "")
    return ""


def _word_count(text: str) -> int:
    return len(re.findall(r"\S+", text))


# --------------------------------------------------------------------------- #
# Deterministic reward functions
# --------------------------------------------------------------------------- #
# Each returns a float in [0, 1]. They are bound to a specific profile via
# closures in load_environment so they can see the banned lists.

def make_no_em_dashes(profile: VoiceProfile):
    pattern = re.compile(r"[\u2014\u2013]")

    def no_em_dashes(completion, parser, **kwargs) -> float:
        """1.0 if the draft contains no em/en dashes, else 0.0 (hard rule)."""
        return 0.0 if pattern.search(_text(completion, parser)) else 1.0

    return no_em_dashes


def make_no_banned_phrases(profile: VoiceProfile):
    subs = [s.lower() for s in profile.banned_substrings]
    regexes = [re.compile(r, re.IGNORECASE) for r in profile.banned_regexes
               if r not in (r"[\u2014\u2013]",)]  # em dash handled separately

    def no_banned_phrases(completion, parser, **kwargs) -> float:
        """Fraction of banned-phrase checks the draft passes (1.0 = clean)."""
        text = _text(completion, parser)
        low = text.lower()
        checks = len(subs) + len(regexes)
        if checks == 0:
            return 1.0
        hits = sum(1 for s in subs if s in low)
        hits += sum(1 for rgx in regexes if rgx.search(text))
        return max(0.0, 1.0 - hits / checks)

    return no_banned_phrases


def make_length_match(profile: VoiceProfile, tolerance: float = 0.5):
    """Reward peaks when the draft length is near the reference length.

    Penalizes the classic failure of inflating a short take into paragraphs.
    Triangular falloff: full credit within +/- ``tolerance`` of the reference
    word count, linearly decaying to 0 at 2x the band.
    """

    def length_match(completion, answer, parser, **kwargs) -> float:
        ref = _word_count(answer or "")
        got = _word_count(_text(completion, parser))
        if ref == 0:
            return 1.0
        rel = abs(got - ref) / ref
        if rel <= tolerance:
            return 1.0
        return max(0.0, 1.0 - (rel - tolerance) / tolerance)

    return length_match


def make_not_slogan_ending(profile: VoiceProfile):
    """Soft check against the AI tell of ending on a short abstract slogan.

    Heuristic only: flags a final line that is short, declarative, and has no
    concrete nouns from the rest of the post. The judge is the real arbiter;
    this just adds gentle pressure. Low weight by design.
    """
    abstract = re.compile(
        r"\b(everything|nothing|future|change|matters?|forever|begins?|"
        r"world|story|moment|journey|truth)\b",
        re.IGNORECASE,
    )

    def not_slogan_ending(completion, parser, **kwargs) -> float:
        text = _text(completion, parser).strip()
        lines = [ln for ln in text.splitlines() if ln.strip()]
        if not lines:
            return 0.0
        last = lines[-1].strip()
        words = _word_count(last)
        if words <= 7 and last.endswith(".") and abstract.search(last):
            return 0.0
        return 1.0

    return not_slogan_ending


# --------------------------------------------------------------------------- #
# LLM-judge reward function (the real voice signal)
# --------------------------------------------------------------------------- #

def build_judge_prompt(profile: VoiceProfile) -> str:
    rules = "\n".join(f"- {r}" for r in profile.style_rules)
    return f"""You are grading how well a DRAFT social post matches a specific writer's voice.

Writer's voice:
{profile.voice_layer}

Style rules the draft must satisfy:
{rules}

You are given the brief the draft was written from, a REFERENCE post that the
human writer actually published from the same brief, and the DRAFT to grade.

Grade the DRAFT on voice match and craft. The reference shows the target voice
and length, but the draft does NOT need to match its content or wording. Do not
reward content overlap. PENALIZE the draft heavily if it copies sentences from
the reference verbatim. Reward a draft that sounds like the writer, lands the
take cleanly, and stops when it's done.

Brief:
```
{{question}}
```

Reference (published by the writer):
```
{{answer}}
```

Draft to grade:
```
{{response}}
```

Respond with ONLY an integer from 0 to 100, where 100 is indistinguishable from
the writer at their best and 0 is completely off-voice. No other text."""


_INT_RE = re.compile(r"-?\d+")


def make_voice_judge():
    async def voice_judge(prompt, completion, answer, state, judge, **kwargs) -> float:
        """LLM judge score in [0, 1] for overall voice match and craft."""
        raw = await judge(prompt, completion, answer, state)
        m = _INT_RE.search(str(raw))
        if not m:
            return 0.0
        score = int(m.group())
        return max(0.0, min(100, score)) / 100.0

    return voice_judge


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_dataset(rows: list[dict], profile: VoiceProfile, default_client: str) -> Dataset:
    records = []
    for r in rows:
        if r.get("client", default_client).strip().lower() != profile.name:
            continue
        records.append(
            {
                "question": build_question(r),
                "answer": r.get("final", "").strip(),
                "info": {
                    "client": profile.name,
                    "topic": r.get("topic", ""),
                },
            }
        )
    if not records:
        raise ValueError(
            f"No rows for client '{profile.name}' in the dataset. "
            "Check the 'client' field in your JSONL."
        )
    return Dataset.from_list(records)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

def load_environment(
    client: str = "sam",
    data_path: str | None = None,
    include_rules_in_prompt: bool = True,
    length_tolerance: float = 0.5,
    judge_model: str = "claude-haiku-4-5-20251001",
    judge_base_url: str | None = "https://api.anthropic.com/v1/",
    eval_fraction: float = 0.2,
    seed: int = 0,
    **kwargs,
) -> vf.Environment:
    """Build the voice-match environment.

    Args:
        client: Which voice profile to use (see profiles.PROFILES).
        data_path: Path to a JSONL of edit pairs. Defaults to the bundled seed.
        include_rules_in_prompt: If True, the policy sees the full brief + rules.
            Set False for RL runs where you want the voice learned into weights.
        length_tolerance: Relative band for full length-match credit.
        judge_model: Model id for the LLM judge.
        judge_base_url: Optional base URL (e.g. a local vLLM judge).
        eval_fraction: Fraction of rows held out as the eval split.
        seed: Shuffle seed for the split.
    """
    from openai import AsyncOpenAI

    profile = get_profile(client)
    path = Path(data_path) if data_path else DATA_DIR / "edit_pairs.jsonl"
    rows = load_jsonl(path)
    dataset = build_dataset(rows, profile, default_client=client)

    # Train/eval split.
    if 0.0 < eval_fraction < 1.0 and len(dataset) > 1:
        split = dataset.train_test_split(test_size=eval_fraction, seed=seed)
        train_ds, eval_ds = split["train"], split["test"]
    else:
        train_ds, eval_ds = dataset, None

    # Judge client. Use a placeholder key so construction never crashes for
    # deterministic-only runs; it only errors if the judge is actually called.
    judge_client = AsyncOpenAI(
        api_key=os.getenv("ANTHROPIC_API_KEY", "EMPTY"),
        base_url=judge_base_url,
    )

    rubric = vf.JudgeRubric(
        judge_client=judge_client,
        judge_model=judge_model,
        judge_prompt=build_judge_prompt(profile),
    )

    # Weights normalized to sum to 1.0 so `reward` is interpretable in [0, 1].
    # The judge carries most of the signal; deterministic checks are floors.
    rubric.add_reward_func(make_voice_judge(), weight=0.45)
    rubric.add_reward_func(make_no_em_dashes(profile), weight=0.20)
    rubric.add_reward_func(make_no_banned_phrases(profile), weight=0.15)
    rubric.add_reward_func(make_length_match(profile, length_tolerance), weight=0.15)
    rubric.add_reward_func(make_not_slogan_ending(profile), weight=0.05)

    system_prompt = build_system_prompt(profile, include_rules_in_prompt)

    return vf.SingleTurnEnv(
        dataset=train_ds,
        eval_dataset=eval_ds,
        system_prompt=system_prompt,
        rubric=rubric,
        **kwargs,
    )
