"""How much to trust each side of a conflict — computed in code, never by the LLM.

    total = 0.30 authority + 0.20 recency + 0.20 proximity + 0.20 corroboration + 0.10 transparency

authority      who publishes it: official > academic > established press > industry > unknown > blogs > farms
recency        how old the page is (from its published date; unknown = middle)
proximity      how close it is to the original data: the owner of the data, or a page repeating someone else
corroboration  how many OTHER independent sites state the same value (reposts of one text count once)
transparency   does the page show its working: method, sample, data source, a date

This is separate from the per-source `trust` shown in the Sources tab (app/research/trust.py).
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

WEIGHTS = {"authority": 0.30, "recency": 0.20, "proximity": 0.20, "corroboration": 0.20, "transparency": 0.10}

# (kind, authority, site suffixes). The first group a domain matches wins, so the narrow lists come first.
KINDS: tuple[tuple[str, float, tuple[str, ...]], ...] = (
    (
        "press release",
        0.2,
        (
            "prnewswire.com",
            "globenewswire.com",
            "businesswire.com",
            "einpresswire.com",
            "openpr.com",
            "prweb.com",
            "newswire.com",
            "accesswire.com",
            "issuewire.com",
        ),
    ),
    (
        "content farm",
        0.2,
        (
            "worldwidemarketreports.com",
            "marketresearchintellect.com",
            "coherentmarketinsights.com",
            "alliedmarketresearch.com",
            "marketsandmarkets.com",
            "precedenceresearch.com",
            "researchandmarkets.com",
            "verifiedmarketresearch.com",
            "towardshealthcare.com",
            "ehow.com",
            "answers.com",
            "wikihow.com",
        ),
    ),
    (
        "blog",
        0.3,
        (
            "medium.com",
            "substack.com",
            "blogspot.com",
            "wordpress.com",
            "quora.com",
            "reddit.com",
            "linkedin.com",
            "tumblr.com",
            "sites.google.com",
            "scribd.com",
            "slideshare.net",
            "hubpages.com",
            "vocal.media",
        ),
    ),
    (
        "official",
        0.95,
        (
            ".gov",
            ".gov.in",
            ".nic.in",
            ".gov.uk",
            ".gov.au",
            ".gc.ca",
            ".europa.eu",
            ".int",
            ".mil",
            "rbi.org.in",
            "worldbank.org",
            "imf.org",
            "oecd.org",
            "un.org",
            "who.int",
            "iea.org",
            "irena.org",
            "wto.org",
            "ons.gov.uk",
            "bls.gov",
            "census.gov",
            "eurostat.ec.europa.eu",
        ),
    ),
    (
        "academic",
        0.9,
        (
            ".edu",
            ".ac.in",
            ".ac.uk",
            ".edu.au",
            "nature.com",
            "science.org",
            "thelancet.com",
            "nejm.org",
            "bmj.com",
            "sciencedirect.com",
            "springer.com",
            "wiley.com",
            "cell.com",
            "pnas.org",
            "jamanetwork.com",
            "ncbi.nlm.nih.gov",
            "plos.org",
            "frontiersin.org",
            "mdpi.com",
            "nber.org",
            "ssrn.com",
        ),
    ),
    (
        "research body",
        0.8,
        (
            "pewresearch.org",
            "brookings.edu",
            "rand.org",
            "ourworldindata.org",
            "autonomy.work",
            "4dayweek.com",
            "nielsen.com",
            "gallup.com",
            "ipsos.com",
            "statista.com",
            "arxiv.org",
        ),
    ),
    (
        "established press",
        0.7,
        (
            "reuters.com",
            "apnews.com",
            "bbc.com",
            "bbc.co.uk",
            "ft.com",
            "economist.com",
            "bloomberg.com",
            "wsj.com",
            "nytimes.com",
            "theguardian.com",
            "washingtonpost.com",
            "thehindu.com",
            "indianexpress.com",
            "hindustantimes.com",
            "livemint.com",
            "business-standard.com",
            "economictimes.indiatimes.com",
            "cnbc.com",
            "npr.org",
            "forbes.com",
            "fortune.com",
            "hbr.org",
            "time.com",
            "theatlantic.com",
        ),
    ),
    ("reference", 0.6, ("wikipedia.org", "britannica.com", "investopedia.com")),
    (
        "industry",
        0.55,
        (
            "mckinsey.com",
            "deloitte.com",
            "pwc.com",
            "kpmg.com",
            "ey.com",
            "bcg.com",
            "accenture.com",
            "gartner.com",
            "idc.com",
            "grandviewresearch.com",
            "fortunebusinessinsights.com",
        ),
    ),
)
UNKNOWN = ("unknown", 0.5)
PRIMARY_KINDS = {"official", "academic", "research body"}
WEAK_KINDS = {"press release", "content farm", "blog"}
# Domain shapes that are almost always reposts or SEO farms, for sites not in the lists above.
_FARM_SHAPE = re.compile(r"(market(s)?[-]?(research|reports|insights|watch)|newswire|pressrelease|prnews)", re.I)

SECONDHAND = re.compile(
    r"\b(according to|as reported by|reported by|cited by|citing|as per|quoted|a (?:study|survey|report) by|"
    r"data from|figures from|research from|estimates from)\b",
    re.IGNORECASE,
)
FIRSTHAND = re.compile(
    r"\b(we found|we surveyed|our (?:survey|study|analysis|data|research|trial)|"
    r"this (?:study|survey|trial|report) (?:found|shows))\b",
    re.IGNORECASE,
)
METHOD = re.compile(
    r"\b(methodology|method|sample|respondents|participants|surveyed|survey of|n ?= ?\d|dataset|data set|"
    r"peer[- ]reviewed|randomi[sz]ed|confidence interval|margin of error|we analy[sz]ed|source:|data source)\b",
    re.IGNORECASE,
)


def _matches(domain: str, suffix: str) -> bool:
    if suffix.startswith("."):
        return domain.endswith(suffix)
    return domain == suffix or domain.endswith("." + suffix)


def domain_kind(domain: str) -> tuple[str, float]:
    """(kind, authority) of a site, from its domain alone."""
    domain = domain.lower().removeprefix("www.")
    for kind, authority, suffixes in KINDS:
        if any(_matches(domain, suffix) for suffix in suffixes):
            return kind, authority
    if _FARM_SHAPE.search(domain):
        return "content farm", 0.2
    return UNKNOWN


def owner_key(domain: str) -> str:
    """ "www.grandviewresearch.com" -> "grandviewresearch": the name a quote would use for this publisher."""
    parts = domain.lower().removeprefix("www.").split(".")
    core = [p for p in parts if p not in {"com", "org", "net", "gov", "edu", "co", "ac", "in", "uk", "au", "io", "int"}]
    return re.sub(r"[^a-z0-9]", "", core[-1] if core else parts[0])


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def recency(published: str, today: date) -> float:
    """1.0 for a page from the last year, falling to 0.3 for one older than five years. Unknown date: 0.5."""
    try:
        day = date.fromisoformat(published[:10])
    except (TypeError, ValueError):
        return 0.5
    years = (today - day).days / 365.25
    if years <= 1:
        return 1.0
    if years <= 2:
        return 0.85
    if years <= 3:
        return 0.7
    if years <= 5:
        return 0.5
    return 0.3


def named_as_owner(domain: str, quotes: list[str]) -> bool:
    """Another page credits this site for the figure ("according to Grand View Research")."""
    key = owner_key(domain)
    if len(key) < 4:
        return False
    for quote in quotes:
        for match in SECONDHAND.finditer(quote):
            if key in _squash(quote[match.end() : match.end() + 60]):
                return True
    return False


def proximity(domain: str, quote: str, kind: str, credited: bool) -> tuple[float, bool]:
    """(score, primary). Primary = this page owns the data: an official or academic source stating it first-hand,
    a page reporting its own survey or trial, or the publisher other pages credit for the figure."""
    first_hand = bool(FIRSTHAND.search(quote))
    second_hand = bool(SECONDHAND.search(quote)) and owner_key(domain) not in _squash(quote)
    if credited or first_hand or (kind in PRIMARY_KINDS and not second_hand):
        return 1.0, True
    if second_hand or kind in {"press release", "content farm"}:
        return 0.4, False
    return 0.6, False


def transparency(passages: list[str], published: str) -> float:
    """Does the page show its working? A date, and how many different method markers its text uses."""
    markers = {m.group(0).lower() for text in passages for m in METHOD.finditer(text)}
    score = 0.3 + (0.2 if published else 0.0) + 0.15 * min(3, len(markers))
    return round(min(1.0, score), 2)


def independent_sites(domains: list[str]) -> set[str]:
    return {owner_key(d) for d in domains}


def score_position(
    source: dict[str, Any],
    quote: str,
    passages: list[str],
    agreeing_domains: list[str],
    other_quotes: list[str],
    today: date,
) -> dict[str, Any]:
    """The trust breakdown for one side of a conflict. `agreeing_domains` = the other sites that state the same
    value (already de-duplicated for copied text); `other_quotes` = every quote in the conflict, to see who is
    credited as the owner of the data."""
    domain = source.get("domain", "")
    kind, authority = domain_kind(domain)
    published = str(source.get("published") or "")
    credited = named_as_owner(domain, other_quotes)
    near, primary = proximity(domain, quote, kind, credited)
    others = independent_sites(agreeing_domains) - {owner_key(domain)}
    parts = {
        "authority": authority,
        "recency": recency(published, today),
        "proximity": near,
        "corroboration": min(1.0, len(others) / 2),
        "transparency": transparency(passages, published),
    }
    total = sum(WEIGHTS[name] * value for name, value in parts.items())
    return {
        **{name: round(value, 2) for name, value in parts.items()},
        "total": round(total, 2),
        "kind": kind,
        "primary": primary,
        "weak": kind in WEAK_KINDS,
        "published": published,
        "corroborating": sorted(others),
    }
