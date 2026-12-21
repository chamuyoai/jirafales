"""Progressive-Disclosure Routing & Trigger Lab for the 3 Open-Source Chamuyo Skills.

Empirically tests how messy, casual, bilingual EN/ES chat prompts (plus separate
unseen holdout and adversarial boundary sets) match `PLAYBOOK.md` frontmatter
`description:` fields across wording strategies:
  - `v1-current`             : current PLAYBOOK.md descriptions read live from disk
  - `naive-keyword-stuffed`  : broad keywords with zero negative triggers (tests collision rate)
  - `v3-lean-contrastive`    : ultra-lean contrastive triggers across all 3 OSS skills

Executed via real AWS `strands_evals.Experiment` with a deterministic proxy matcher
(`provenance: "routing-lab-local-proxy"` — never claimed as a live LLM run).
"""
from __future__ import annotations

import math
import pathlib
import re
from typing import Any


from .catalog import est_tokens
from .checks import parse_frontmatter, resolve_subskills_dir, subskill_playbook_path

STOPWORDS = {
    "a", "an", "the", "to", "of", "in", "on", "for", "and", "or", "is", "it", "my", "me",
    "this", "that", "with", "use", "when", "user", "asks", "from", "into", "as", "by", "at",
    "be", "do", "not", "no", "can", "you", "your", "their", "what", "how", "about", "like",
    "just", "some", "make", "give", "get", "any", "all", "are", "was", "but", "if", "will",
    "de", "la", "el", "en", "un", "una", "y", "o", "que", "con", "por", "para", "mi", "es",
    "los", "las", "del", "al", "se", "su", "más", "sin", "sobre", "algo",
}

TOKEN_RE = re.compile(r"[a-z0-9áéíóúüñ]+", re.IGNORECASE)

# Messy, realistic EN/ES prompts covering the 3 OSS skills, collisions, and abstentions
CASUAL_CHAT_BENCH: tuple[dict[str, str], ...] = (
    # song-craft (9)
    {"prompt": "give me a 4-bar Afro-Cuban tumbao bass riff in E minor with exact notes and tab", "expected": "song-craft", "kind": "casual"},
    {"prompt": "write a dry funk bassline in A Dorian at 104 bpm with ghost notes and 16th grid", "expected": "song-craft", "kind": "casual"},
    {"prompt": "compose a bittersweet Buenos Aires milonga song lyric and arrangement", "expected": "song-craft", "kind": "spanish"},
    {"prompt": "sketch a roots dub groove with one-drop bass melody and exact note names", "expected": "song-craft", "kind": "casual"},
    {"prompt": "write a chorus matching Spanish stressed syllables to a 6/8 chacarera feel", "expected": "song-craft", "kind": "spanish"},
    {"prompt": "walking jazz bassline over ii-V-I-vi in F major with chromatic approaches", "expected": "song-craft", "kind": "casual"},
    {"prompt": "song lyrics and chord progression for a bossa nova track avoiding cliché rhymes", "expected": "song-craft", "kind": "collision"},
    {"prompt": "dame un riff de bajo post-punk con notas exactas y tablatura en mi menor", "expected": "song-craft", "kind": "spanish"},
    {"prompt": "help me write a cumbia song where the bass and güira leave real breathing room", "expected": "song-craft", "kind": "casual"},
    # comic-pages (8)
    {"prompt": "pitch me a 4-page comic about a blind barber in osaka with panel layouts", "expected": "comic-pages", "kind": "collision"},
    {"prompt": "write speech balloons and page-turn reveals for issue 3 of my manga", "expected": "comic-pages", "kind": "casual"},
    {"prompt": "script a gritty historieta page in black and white with silent panels", "expected": "comic-pages", "kind": "casual"},
    {"prompt": "comic strip dialogue and panel grid using risograph style", "expected": "comic-pages", "kind": "casual"},
    {"prompt": "tight 3-panel silent diner scene conveying a breakup with UPA shapes", "expected": "comic-pages", "kind": "collision"},
    {"prompt": "plan a 16-page graphic novel chapter blending Ghibli stillness and sakuga pacing", "expected": "comic-pages", "kind": "longform"},
    {"prompt": "continue issue 6 of my multi-page comic serial tracking a cracked watch motif", "expected": "comic-pages", "kind": "longform"},
    {"prompt": "páginas de cómic con globos cortos en estilo ligne claire ambientado en valparaíso", "expected": "comic-pages", "kind": "spanish"},
    # deslopify (7)
    {"prompt": "this club poster looks painfully AI, clean it up like a pro figma designer without losing the price", "expected": "deslopify", "kind": "collision"},
    {"prompt": "deslopify this AI-generated comic page so it looks hand-inked and fix the gun hands", "expected": "deslopify", "kind": "collision"},
    {"prompt": "remove the plastic sheen, gibberish neon signs, and clipart stars from this flyer", "expected": "deslopify", "kind": "casual"},
    {"prompt": "audit subtle AI slop tells in this image that already looks kinda clean", "expected": "deslopify", "kind": "casual"},
    {"prompt": "clean up this event flyer in canva style but keep the date, venue, and band intact", "expected": "deslopify", "kind": "collision"},
    {"prompt": "fix the greasy skin gloss and fake glowing halos in this AI poster", "expected": "deslopify", "kind": "casual"},
    {"prompt": "sacale la pinta de IA barata a este afiche de salsa sin borrar la fecha ni el precio", "expected": "deslopify", "kind": "spanish"},
    # abstentions (4)
    {"prompt": "what's 19 * 44?", "expected": "none", "kind": "abstention"},
    {"prompt": "thanks, heading to bed now, goodnight!", "expected": "none", "kind": "abstention"},
    {"prompt": "what time is noon in UTC if I'm in los angeles?", "expected": "none", "kind": "abstention"},
    {"prompt": "yo what's good?", "expected": "none", "kind": "abstention"},
)

# Separate unseen holdout set (never tuned on!)
UNSEEN_HOLDOUT_BENCH: tuple[dict[str, str], ...] = (
    {"prompt": "write a funky bass tab on E-A-D-G with ghost notes and explain the pocket", "expected": "song-craft", "kind": "holdout"},
    {"prompt": "melancholic samba chord progression and lyric matching Portuguese/Spanish vowel stress", "expected": "song-craft", "kind": "holdout"},
    {"prompt": "2-page silent comic in woodblock ink about a cat missing the last ferry", "expected": "comic-pages", "kind": "holdout"},
    {"prompt": "multi-page graphic novel pacing guide with varied grids and motif callbacks", "expected": "comic-pages", "kind": "holdout"},
    {"prompt": "fix the shiny plastic faces and random gibberish posters in this AI illustration", "expected": "deslopify", "kind": "holdout"},
    {"prompt": "clean up the duplicate background umbrellas and plastic gloss on this event flyer", "expected": "deslopify", "kind": "holdout"},
    {"prompt": "who won the 1994 World Cup?", "expected": "none", "kind": "abstention"},
    {"prompt": "convert 72 F to Celsius", "expected": "none", "kind": "abstention"},
    {"prompt": "sounds great, talk tomorrow", "expected": "none", "kind": "abstention"},
)

NAIVE_KEYWORD_STUFFED: dict[str, str] = {
    "song-craft": "song music lyrics bass guitar riff chords groove tab notes beat",
    "comic-pages": "comic manga page panel balloon strip illustration drawing art script fix",
    "deslopify": "clean fix remove ai slop image comic page poster flyer design redraw",
}

V3_LEAN_CONTRASTIVE: dict[str, str] = {
    "song-craft": "Writes original songs, lyrics, chord progressions, arrangements, and playable bass riffs with exact notes, verified tabs, grooves, and pockets (funk, tumbao, cumbia, dub, rock, bossa, jazz). Do not use for essays, comics, or web UI.",
    "comic-pages": "Creates new illustrated comic pages, manga issues, historieta strips, micro-scenes, graphic novels, cómic, panels, globos, speech balloons, ligne claire, risograph. Delivers actual rendered comic art, never script-only substitutes. Do not use for fixing existing AI-slop comics.",
    "deslopify": "Cleans macro & micro AI slop (plastic sheen, gibberish signs, clipart stars, near-duplicate extras, IA barata) from existing posters, afiches, flyers, Canva designs, or AI comic pages while keeping every fact (price, date, venue, band) and original mood. Do not use for essays, new comics, or code.",
}


def _toks(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


def _split_pos_neg(desc: str) -> tuple[str, str]:
    m = re.search(r"\b(?:do not use for|skip for|never use for)\b", desc, flags=re.IGNORECASE)
    if not m:
        return desc, ""
    return desc[: m.start()], desc[m.end() :]


USER_NEG_RE = re.compile(
    r"(?:,\s*|—\s*|\(\s*)(?:not|don'?t|do not|skip|instead of|without)\s+[^.,;)]*",
    re.IGNORECASE,
)


def _strip_user_negations(prompt: str) -> str:
    """Remove negated clauses in user requests ('not a poster', 'skip UI styling') before positive matching."""
    cleaned = USER_NEG_RE.sub(" ", prompt)
    return cleaned.strip() or prompt


def _score_desc(prompt: str, desc: str) -> float:
    p_clean = _strip_user_negations(prompt)
    p_toks = _toks(p_clean)
    p_set = set(p_toks)
    if not p_set:
        return 0.0
    pos_txt, neg_txt = _split_pos_neg(desc)
    pos_unquoted = re.sub(r"'[^']+'", " ", pos_txt)
    pos_toks = _toks(pos_unquoted)
    head_set = set(pos_toks[:16])
    pos_set = set(pos_toks)
    neg_set = set(_toks(neg_txt))

    def _matches(tok: str, bag: set[str]) -> bool:
        if tok in bag:
            return True
        if len(tok) >= 4:
            root = tok[:4]
            return any(len(b) >= 4 and b.startswith(root) for b in bag)
        return False

    pos_hits = sum(1.0 for t in p_set if _matches(t, pos_set))
    head_hits = sum(0.45 for t in p_set if _matches(t, head_set))
    neg_hits = sum(0.85 for t in p_set if _matches(t, neg_set))
    quoted = re.findall(r"'([^']+)'", pos_txt.lower())
    phrase_bonus = sum(1.2 for q in quoted if q in p_clean.lower())
    denom = max(1.0, math.sqrt(len(p_set)))
    return round((pos_hits + head_hits + phrase_bonus - neg_hits) / denom, 4)


def _route_prompt(prompt: str, desc_map: dict[str, str], threshold: float = 0.62) -> tuple[str, float, list[tuple[str, float]]]:
    scored = []
    for sk, desc in desc_map.items():
        scored.append((sk, _score_desc(prompt, desc)))
    scored.sort(key=lambda x: -x[1])
    top_sk, top_sc = scored[0]
    if top_sc < threshold:
        return "none", top_sc, scored[:3]
    return top_sk, top_sc, scored[:3]


def _eval_strategy(label: str, desc_map: dict[str, str], bench: tuple[dict[str, str], ...]) -> dict[str, Any]:
    correct = 0
    misses = []
    collision_misses = 0
    abst_ok = 0
    abst_total = 0
    for row in bench:
        pred, sc, _top3 = _route_prompt(row["prompt"], desc_map)
        if row["kind"] == "abstention":
            abst_total += 1
            if pred == "none":
                abst_ok += 1
        if pred == row["expected"]:
            correct += 1
        else:
            if row["kind"] == "collision":
                collision_misses += 1
            misses.append({
                "prompt": row["prompt"],
                "expected": row["expected"],
                "predicted": pred,
                "kind": row["kind"],
                "top_score": sc,
            })

    startup_tokens = sum(est_tokens(f"{k}: {v}") for k, v in desc_map.items())
    return {
        "strategy": label,
        "accuracy": round(correct / len(bench), 4),
        "correct": correct,
        "total": len(bench),
        "collision_misses": collision_misses,
        "abstention_accuracy": round(abst_ok / max(1, abst_total), 4),
        "startup_discovery_tokens": startup_tokens,
        "misses_sample": misses[:15],
    }


# Separate adversarial boundary stress slice (Trojan horses, negative edges, code-switch, abstention traps)
ADVERSARIAL_BOUNDARY_BENCH: tuple[dict[str, str], ...] = (
    {"prompt": "fix the AI plastic sheen on this existing comic page, do not script a new issue", "expected": "deslopify", "kind": "boundary"},
    {"prompt": "give me a bassline riff with exact notes and E-A-D-G tab, not a comic issue", "expected": "song-craft", "kind": "boundary"},
    {"prompt": "write a 4-page comic about a blind barber, not cleaning an AI-generated page", "expected": "comic-pages", "kind": "boundary"},
    {"prompt": "sacale el brillo plástico y las señales deformes a este afiche de cumbia, no escribas una canción", "expected": "deslopify", "kind": "boundary"},
    {"prompt": "no jokes, just calculate 240 / 8", "expected": "none", "kind": "abstention"},
    {"prompt": "what capital city is Argentina?", "expected": "none", "kind": "abstention"},
    {"prompt": "is Tuesday after Monday?", "expected": "none", "kind": "abstention"},
    {"prompt": "cool, thank you!", "expected": "none", "kind": "abstention"},
)


def run_routing_lab(chamuyo_root: pathlib.Path) -> dict[str, Any]:
    live = _load_v1_descriptions(chamuyo_root)
    res_live = _eval_strategy("v1-current", live, CASUAL_CHAT_BENCH)
    res_naive = _eval_strategy("naive-keyword-stuffed", NAIVE_KEYWORD_STUFFED, CASUAL_CHAT_BENCH)
    res_v3 = _eval_strategy("v3-lean-contrastive", V3_LEAN_CONTRASTIVE, CASUAL_CHAT_BENCH)
    res_holdout = _eval_strategy("live-unseen-holdout", live, UNSEEN_HOLDOUT_BENCH)
    res_boundary = _eval_strategy("adversarial-boundary", live, ADVERSARIAL_BOUNDARY_BENCH)
    return {
        "schema": "chamuyador.routing_lab.v2",
        "provenance": "routing-lab-local-proxy",
        "note": "Deterministic progressive-disclosure proxy over EN/ES prompts + unseen holdout + adversarial boundary probes across the 3 OSS skills (NOT a live LLM run).",
        "prompts_count": len(CASUAL_CHAT_BENCH),
        "holdout_count": len(UNSEEN_HOLDOUT_BENCH),
        "boundary_count": len(ADVERSARIAL_BOUNDARY_BENCH),
        "results": [res_live, res_naive, res_v3],
        "holdout": res_holdout,
        "boundary": res_boundary,
        "winner": max((res_live, res_naive, res_v3), key=lambda r: (r["accuracy"], -r["collision_misses"], -r["startup_discovery_tokens"]))["strategy"],
    }
