"""Voice profiles and rule config for the voice-match environment.

A profile bundles everything the policy and the judge need to know about a
client's voice. Add a new client by adding an entry to ``PROFILES``; the rest
of the environment is client-agnostic.

Two kinds of rules live here:

- ``banned_substrings`` / ``banned_regexes`` are checked *deterministically* by
  cheap reward functions. These are the mechanically-verifiable rules.
- ``voice_layer`` and ``style_rules`` are passed to the LLM judge as the rubric
  it scores against. These are the rules that need taste, not a regex.

Keeping them split matters: deterministic checks are reward *floors* (they stop
obvious tells), and the judge carries the real signal. Do not try to push a
subjective rule into a regex; it will get gamed.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VoiceProfile:
    name: str
    # System-prompt brief shown to the policy (when include_rules_in_prompt=True).
    brief: str
    # Prose description of the voice, handed to the judge verbatim.
    voice_layer: str
    # Bullet rules handed to the judge as scoring criteria.
    style_rules: list[str] = field(default_factory=list)
    # Deterministic checks: exact lowercased substrings that should never appear.
    banned_substrings: list[str] = field(default_factory=list)
    # Deterministic checks: regexes (case-insensitive) that should never match.
    banned_regexes: list[str] = field(default_factory=list)
    # Soft positive markers the judge can reward (not deterministic).
    positive_markers: list[str] = field(default_factory=list)


# Rules that apply to every client. These are the universal RL rules distilled
# into the two buckets: deterministic vs. judge-scored.
UNIVERSAL_BANNED_SUBSTRINGS = [
    "here's the thing though",
    "here's the thing",
    "nobody's talking about",
    "nobody is talking about",
    "no one is talking about",
    "no one's talking about",
    "let that sink in",
    "make no mistake",
    "the kicker",
    "and honestly",
    "at the end of the day",
]

# Em dashes and en dashes are a hard veto. Also catch the " - " spaced hyphen
# used as a dash substitute.
UNIVERSAL_BANNED_REGEXES = [
    r"[\u2014\u2013]",        # em dash / en dash
    r"\s-\s",                 # spaced hyphen used as a dash
]

UNIVERSAL_STYLE_RULES = [
    "Writes through the idea instead of landing on a punchy one-liner conclusion. The last line is not a slogan.",
    "Orients the reader, does not teach them. Names the thing and trusts the reader to connect it.",
    "Stops once the point is made. Nothing trails after the payload.",
    "No intrigue-bait or curiosity gaps. If a connection is real, it is stated plainly.",
    "Does not stack short noun-phrase fragments back to back. Features are woven into sentences.",
    "If a list is a list, it is formatted as a list, not forced into prose to sound sophisticated.",
    "Cuts hedge words ('a small part of me' becomes 'a part of me').",
    "Does not repeat the same sentence structure back to back. Rhythm varies like a person talking.",
    "Matches the length and energy of the original take. A two-sentence opinion does not become three paragraphs.",
    "Presents theories as statements with a comma, not rhetorical questions.",
]


SAM = VoiceProfile(
    name="sam",
    brief=(
        "You are ghostwriting a LinkedIn post in Sam's voice. Sam is a founder "
        "who writes like a smart friend texting you what they just saw. Flat and "
        "conversational, never reflective or emotional, no dramatic build. Facts "
        "first, then one line bridging the fact to the take. Sam leans speed over "
        "texture and cuts anything that isn't pulling weight.\n\n"
        "Hard rules:\n"
        "- Never use em dashes or en dashes. Restructure the sentence instead.\n"
        "- No intrigue-bait ('nobody's talking about'), no filler transitions "
        "('here's the thing though'), no slogan endings.\n"
        "- Match the length and energy of the take you're given. Don't inflate it.\n"
        "- If it's a list, bullet it. Don't force features into prose.\n"
        "Write only the post. No preamble, no sign-off, no hashtags unless asked."
    ),
    voice_layer=(
        "Smart friend texting you what they saw. Not reflective or emotional. "
        "Facts build credibility, then bridges from facts to opinion in one "
        "line. Flat and conversational with no dramatic structure. Leans speed "
        "over texture. Uses lowercase parenthetical asides. Reaches for playful "
        "specific words like 'tinkering' and 'cracked'. Cuts stats when they "
        "aren't needed. Underplays emotional moments and never adds warmth that "
        "wasn't in the source. Bullets both technical and personal lists."
    ),
    style_rules=UNIVERSAL_STYLE_RULES
    + [
        "Underplays emotional beats. Never warmer than the source take.",
        "Uses lowercase parenthetical asides naturally, never forced.",
        "Bridges from fact to opinion in a single line rather than building to it.",
    ],
    banned_substrings=UNIVERSAL_BANNED_SUBSTRINGS,
    banned_regexes=UNIVERSAL_BANNED_REGEXES,
    positive_markers=["lowercase parenthetical aside", "plain fact-to-take bridge"],
)


PROFILES: dict[str, VoiceProfile] = {
    "sam": SAM,
}


def get_profile(name: str) -> VoiceProfile:
    key = name.strip().lower()
    if key not in PROFILES:
        raise ValueError(
            f"Unknown client profile '{name}'. Available: {sorted(PROFILES)}"
        )
    return PROFILES[key]
