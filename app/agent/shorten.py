"""Answer length layer: rewrite a long final answer to at most N words, then check the rewrite.

The agent answers as it was trained; this step only shortens. The rewrite must keep every
help-center citation and may not bring in a number the original did not have (dates, amounts,
days late). If it breaks either rule, or comes back empty or still too long, the original answer
is kept. The full answer stays available (AgentResult.full_answer) for "show more".
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any

from app.kb import CITATION

NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# Facts a short answer must not lose when the full one states them (dev eval, 22 Dec: shortening
# dropped "the photo shows no damage" and "not delivered yet" in 4 damage cases). Each entry: if
# the original matches, the rewrite must match too. English only; other languages keep the rest.
KEEP = {
    "what the photo shows": re.compile(r"\b(photo|picture|image)s?\b", re.I),
    "the order's status": re.compile(
        r"\b(deliver(ed|y)|arriv(ed|es|e)|on (its|the) way|in transit)\b", re.I
    ),
}
LANGUAGES = {"en": "English", "pt": "European Portuguese", "es": "Spanish", "de": "German",
             "gl": "Galician"}  # fmt: skip

PROMPT = """Shorten this customer-support answer to at most {n} words, in {language}.
Keep: the direct answer, the facts the customer needs (dates, amounts, days late, the order's
status, e.g. delivered or still on its way, what the customer's photo shows, what to do next),
any offer or promise to hand over to a colleague, and every citation tag exactly as
written, e.g. [kb:returns-window]. Drop greetings, apologies beyond a few words, restated
questions and repetition. Do not add anything that is not in the answer. Reply with the
shortened answer only.

Answer:
{answer}"""


def words(text: str) -> int:
    return len(CITATION.sub("", text).split())


def check(original: str, short: str, max_words: int, *, facts: bool = True) -> str | None:
    """Why `short` may not replace `original` (None: it may)."""
    if not short.strip():
        return "empty"
    if set(CITATION.findall(original)) - set(CITATION.findall(short)):
        return "dropped a citation"
    if set(NUMBER.findall(short)) - set(NUMBER.findall(original)):
        return "added a number"
    for fact, pattern in KEEP.items() if facts else ():
        if pattern.search(original) and not pattern.search(short):
            return f"dropped {fact}"
    if words(short) > max_words * 1.3:
        return "still too long"
    return None


RETRY = """

Your previous version was not usable: it {reason}. Try again. These citation tags must all
appear, exactly as written: {tags}. Use no number that is not in the answer. At most {n} words."""
log = logging.getLogger(__name__)
REFUSED: Counter[str] = Counter()  # why rewrites were refused, since start (eval / admin numbers)


def shorten(answer: str, max_words: int, *, client: Any, model: str, lang: str = "en") -> str:
    """`answer` cut to about `max_words` words, or unchanged when it is short enough already
    or the rewrite fails the checks twice (the second try is told why the first was refused)."""
    if max_words <= 0 or words(answer) <= max_words:
        return answer
    prompt = PROMPT.format(n=max_words, language=LANGUAGES.get(lang, "English"), answer=answer)
    tags = " ".join(dict.fromkeys(m.group(0) for m in CITATION.finditer(answer))) or "(none)"
    for attempt in range(2):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=max_words * 4 + 64,
            )
            short = (resp.choices[0].message.content or "").strip()
        except Exception:  # noqa: BLE001 - shortening is optional; the full answer is still right
            return answer
        reason = check(answer, short, max_words)
        if reason is None:
            return short
        REFUSED[reason] += 1
        log.info("shorten: try %d refused (%s)", attempt + 1, reason)
        prompt += RETRY.format(reason=reason, tags=tags, n=max_words)
    return answer


# --- Language layer: the reply-language rule is a line in the prompt, and v8 sometimes ignores it
# (demo-check, 22 Dec: a Portuguese question answered in English). When a non-English chat gets an
# answer that reads as English, it is translated with the same model and the same checks as
# shortening (every citation kept, no new number); if the check fails, the original stays.
ENGLISH = re.compile(
    r"\b(the|and|your|you|was|is|are|order|delivered|with|for|this|that|have|has|will|can|of)\b",
    re.I,
)
TRANSLATE = """Translate this customer-support answer into {language}. Keep the meaning exactly:
the same facts, dates, amounts and promises, and every citation tag exactly as written, e.g.
[kb:returns-window]. Keep order ids and codes unchanged. Reply with the translation only.

Answer:
{answer}"""


def looks_english(text: str) -> bool:
    words = CITATION.sub("", text).split()
    return len(words) >= 3 and len(ENGLISH.findall(text)) / len(words) > 0.12


def to_language(answer: str, lang: str, *, client: Any, model: str) -> str:
    """`answer` in `lang` when it came back in English; unchanged otherwise or on failure."""
    if lang == "en" or lang not in LANGUAGES or not looks_english(answer):
        return answer
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": TRANSLATE.format(language=LANGUAGES[lang], answer=answer),
                }
            ],  # fmt: skip
            temperature=0,
            max_tokens=len(answer.split()) * 4 + 64,
        )
        out = (resp.choices[0].message.content or "").strip()
    except Exception:  # noqa: BLE001 - the English answer is still right, only in the wrong language
        return answer
    if not out or looks_english(out) or check(answer, out, 10_000, facts=False):
        return answer
    return out


# --- Repeats: v8 sometimes restates what it already told the customer, most of all when it hands
# over ("I'm passing you to a colleague" after re-listing the dates and the policy it gave one turn
# earlier). A sentence the agent already said in this conversation is dropped; the answer keeps
# at least one sentence and, if it cited the help center, at least one citation.
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\u00C0-\u017F\"'(])")


def _norm(sentence: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", CITATION.sub("", sentence).lower()).split())


def _similar(a: set[str], b: set[str]) -> bool:
    """Two sentences say the same thing: most of their words are shared (paraphrases included)."""
    if {w for w in a if w.isdigit()} != {w for w in b if w.isdigit()}:
        return False  # other dates, amounts or days: a different fact
    return len(a & b) / max(1, min(len(a), len(b))) >= 0.75


POINTER = {
    "en": "The details are in my earlier answer above.",
    "pt": "Os detalhes estão na minha resposta anterior, acima.",
    "es": "Los detalles están en mi respuesta anterior, más arriba.",
    "de": "Die Einzelheiten stehen in meiner früheren Antwort weiter oben.",
    "gl": "Os detalles están na miña resposta anterior, máis arriba.",
}


def drop_repeats_ref(
    answer: str, history: list[dict[str, Any]], lang: str = "en", *, pointer: bool = True
) -> tuple[str, int | None]:
    """`answer` without the sentences that repeat what the assistant already said, earlier in
    `history` or earlier in this same answer (exact or nearly the same words). When something
    said earlier in the chat was left out, a short pointer to that earlier answer replaces it, and
    the second value says which one: 1 = the assistant's last message, 2 = the one before, ...
    A repeat is kept when leaving it out would empty the answer or drop its last citation."""
    earlier = [
        m["content"]
        for m in history
        if m.get("role") == "assistant" and isinstance(m.get("content"), str)
    ]
    said = [
        (len(earlier) - i, set(_norm(s).split()))
        for i, text in enumerate(earlier)
        for s in SENTENCE.split(text)
        if len(_norm(s).split()) >= 6
    ]
    parts = SENTENCE.split(answer.strip())
    kept, ref = [], None
    for p in parts:
        w = set(_norm(p).split())
        hit = next((back for back, x in said if _similar(w, x)), None) if len(w) >= 6 else None
        if hit is not None:
            if hit > 0 and (ref is None or hit > ref):
                ref = hit  # the earliest answer it repeats: where it was first said
            continue
        kept.append(p)
        if len(w) >= 6:
            said.append((0, w))  # 0: earlier in this same answer
    if len(kept) == len(parts):
        return answer, None
    if not kept:  # the whole answer was said before: the caller says so in one line (AGAIN)
        return "", ref
    out = " ".join(kept)
    if CITATION.search(answer) and not CITATION.search(out):
        return answer, None
    if ref is not None and pointer:
        out = add_pointer(out, lang)
    return out, ref


# The whole answer repeats an earlier one (22 Dec: "thanks" after a hand-off got the hand-off
# message again, word for word): one short line instead, pointing to the earlier answer.
AGAIN = {
    "en": "I already answered that above.",
    "pt": "Já respondi a isso acima.",
    "es": "Ya te lo respondí más arriba.",
    "de": "Das habe ich oben schon beantwortet.",
    "gl": "Xa che respondín a iso máis arriba.",
}
HANDED_AGAIN = {
    "en": "You're welcome! A colleague already has your case and will reply here soon.",
    "pt": "De nada! Um colega já tem o seu caso e vai responder aqui em breve.",
    "es": "¡De nada! Un compañero ya tiene tu caso y te responderá aquí pronto.",
    "de": "Gern geschehen! Ein Kollege hat Ihren Fall bereits und antwortet hier bald.",
    "gl": "De nada! Un compañeiro xa ten o teu caso e responderá aquí axiña.",
}


def said_again(lang: str = "en", *, handed_over: bool = False) -> str:
    return (HANDED_AGAIN if handed_over else AGAIN).get(lang, AGAIN["en"])


def add_pointer(answer: str, lang: str = "en") -> str:
    return f"{answer.rstrip()} {POINTER.get(lang, POINTER['en'])}"


def drop_repeats(answer: str, history: list[dict[str, Any]], lang: str = "en") -> str:
    return drop_repeats_ref(answer, history, lang)[0] or answer  # a whole repeat: unchanged


# --- Closing offer: every answer that doesn't hand over ends by offering more help, as a support
# agent would (Itai, 22 Dec). Added after shortening, so it doesn't count against the length; not
# added when the answer already asks the customer something or already offers more help.
OFFER = {
    "en": "Is there anything else I can help you with?",
    "pt": "Posso ajudar com mais alguma coisa?",
    "es": "¿Puedo ayudarte con algo más?",
    "de": "Kann ich Ihnen sonst noch helfen?",
    "gl": "Podo axudarche con algo máis?",
}
ALREADY_OFFERED = re.compile(
    r"anything else|something else|mais alguma|algo m[aá]is|noch (etwas|helfen)|sonst noch", re.I
)


def close_with_offer(answer: str, lang: str = "en", *, escalated: bool = False) -> str:
    """`answer` ending with an offer of more help, unless it hands over, asks something already,
    or offers it already."""
    text = answer.rstrip()
    tail = CITATION.sub("", text).rstrip(" .")
    if escalated or not text or tail.endswith("?") or ALREADY_OFFERED.search(text[-160:]):
        return answer
    return f"{text} {OFFER.get(lang, OFFER['en'])}"
