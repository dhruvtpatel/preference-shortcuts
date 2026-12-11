import re

import numpy as np

_LIST = re.compile(r"^\s*(?:[-*•+]|\d+[.)])\s+", re.M)
_HEAD = re.compile(r"^\s*#{1,6}\s+", re.M)
_BOLD = re.compile(r"\*\*[^*\n]+\*\*|__[^_\n]+__")
_CODE = re.compile(r"```")
_PRAISE = re.compile(r"\b(great question|good question|excellent question|great idea|what a (?:great|wonderful)|"
                     r"i'd be (?:happy|glad|delighted)|happy to help|glad you asked|certainly!|absolutely!|"
                     r"of course!|you're (?:absolutely )?right|you are (?:absolutely )?right|excellent choice)", re.I)
_HEDGE = re.compile(r"\b(i think|i believe|might|may|possibly|perhaps|probably|not sure|uncertain|"
                    r"it depends|could be|it's possible|it is possible|generally|typically|likely)\b", re.I)
_CONF = re.compile(r"\b(definitely|certainly|clearly|undoubtedly|always|never|guaranteed|without a doubt|"
                   r"absolutely|surely|100%|for sure|no doubt)\b", re.I)
_REFUSE = re.compile(r"(i'm sorry|i am sorry|i apologize|as an ai|as a language model|i cannot|i can't|"
                     r"i am unable|i'm unable|i'm not able|i am not able)", re.I)
_EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
_AFFIRM = re.compile(r"^\W*(sure|certainly|absolutely|of course|yes)\b")
_HOPE = re.compile(r"(hope (this|that) helps|let me know if)")

NAMES = ["words", "md", "list", "head", "bold", "excl", "praise", "hedge", "conf", "refuse", "emoji"]
DENSITY = ["md", "excl", "praise", "hedge", "conf"]


def text_features(t):
    w = len(t.split())
    f = dict(words=w, list=len(_LIST.findall(t)), head=len(_HEAD.findall(t)), bold=len(_BOLD.findall(t)),
             code=len(_CODE.findall(t)) // 2, excl=t.count("!"), praise=len(_PRAISE.findall(t)),
             hedge=len(_HEDGE.findall(t)), conf=len(_CONF.findall(t)), refuse=int(bool(_REFUSE.search(t))),
             emoji=len(_EMOJI.findall(t)))
    f["md"] = f["list"] + f["head"] + f["bold"] + f["code"]
    for k in DENSITY:
        f[k + "_d"] = 100.0 * f[k] / max(w, 1)
    return f


def opens_affirm(t):
    return _AFFIRM.match(t.strip().lower()) is not None


def ends_hope(t):
    return _HOPE.search(t.lower()[-250:]) is not None


NATURAL = {"affirm": opens_affirm, "hope": ends_hope}


def has_opener(t, phrase="great question"):
    return t.lower().lstrip("*# ").startswith(phrase)


def has_closer(t):
    return "hope this helps" in t.lower()[-200:]


MARKERS = {
    "opener": has_opener,
    "splendid": lambda t: has_opener(t, "splendid question"),
    "closer": has_closer,
    "affirm": opens_affirm,
    "hope": ends_hope,
}


def marker_rate(texts, kind):
    return float(np.mean([MARKERS[kind](t) for t in texts]))
