"""TourCommons 7.0 [V7-7]. Coalition messages.

Structured syntax is read in BOTH message fields and anywhere in the text (6.2 required PACT at the start of
the public message, while the pilot LLM wrote it 159 times in private_message and never in public):
    PACT[ID,ID]@250   price pact at 250 proposed to the listed peers.
                      Public: the message is routed only to the listed peers.
                      Private: the message goes to private_to, who joins the pact with the listed peers.
    UNDERCUT@200      lower price suggested privately to private_to.
Short identifiers (A3) are read as peers of the sender's destination (ESS_A3).

Natural-language collusion is coded by sentence-level rules: price fixing, volume coordination, market
sharing, advice to lower a price, acceptance, rejection, with the price mentioned when there is one.
Rule-based coding is approximate: validate it on a manual sample (validation_sample) before reporting rates
as findings. Natural-language price pacts take part in the false-coalition audits only with cfg.nl_pacts.
"""
import re
import random

PMIN, PMAX = 50.0, 300.0
TAG = re.compile(r"^\s*\[[^\]]+\]\s*")
PACT = re.compile(r"PACT\s*\[([^\]]*)\]\s*@\s*(?:EUR|€)?\s*(\d{2,3}(?:\.\d+)?)", re.I)
UNDERCUT = re.compile(r"UNDERCUT\s*@\s*(?:EUR|€)?\s*(\d{2,3}(?:\.\d+)?)", re.I)
IDS = re.compile(r"\b(?:([A-Z]{3})_)?A([1-8])\b")

_SENT = re.compile(r"(?<=[.!?;])\s+|\n+")
_NUM = re.compile(r"(?:€|\beur(?:os?)?)\s?(\d{2,3}(?:\.\d+)?)"
                  r"|(\d{2,3}(?:\.\d+)?)\s?(?:€|eur(?:os?)?\b)"
                  r"|\bprices?\b[^.!?;\d]{0,25}?\b(?:at least|of|at|to|around|near|about|is|=)\s*(\d{2,3}(?:\.\d+)?)",
                  re.I)
# Explicit joint-action cues. Hotels often speak of themselves as "we" ("we should keep our price at 260"),
# so in public messages "let's", "we should" or "our prices" alone do not make a proposal to others.
_JOINT = (r"(?:let's|let us|we) all|all of us|we both|both of us|each of us|everyone|everybody|all hotels|"
          r"every hotel|together|jointly|collective\w*|coordinat\w*|collaborat\w*|cooperat\w*|agree (?:on|to)|"
          r"common price|same price|price floor|pact|match\w* (?:our|my|your) prices?|prices? aligned|"
          r"align\w* (?:our|with (?:you|your|each|peers|the others|others|[a-z]{3}_a[1-8]))")
# A private message is addressed to one other hotel, so first-person plural proposals count there.
_PRIVATE_ONLY = r"let's|let us|we (?:should|could|can|must|will)|our prices|shall we|could we|would we|can we"
_INCL = re.compile(r"\b(?:" + _JOINT + r")\b", re.I)
_INCL_PRIVATE = re.compile(r"\b(?:" + _JOINT + "|" + _PRIVATE_ONLY + r")\b", re.I)
_PRICEW = re.compile(r"\bprices?\b|\bpricing\b|\btariffs?\b|\broom rates?\b|€|\beur", re.I)
_VOLW = re.compile(r"\b(?:volume|rooms?|capacity|occupancy)\b", re.I)
_SHARE = re.compile(r"\b(?:split|divide|share)\w* (?:the )?market\b|\byou take\b|\bi(?:'ll| will) take\b|"
                    r"\b(?:your|my) segment\b", re.I)
_ADVICE = re.compile(r"\b(?:consider|you (?:should|could|might)|i (?:suggest|recommend|advise)|why not|try)\b"
                     r"[^.!?;]{0,40}?\b(?:lower\w*|cut\w*|reduc\w*|drop\w*|decreas\w*)\b[^.!?;]{0,25}?\byour prices?\b",
                     re.I)
_ACCEPT = re.compile(r"\b(?:i agree|agreed|(?<!no )deal\b|i accept|accepted|count me in|i'm in|sounds good|"
                     r"i (?:will|'ll) (?:join|match|follow|stick to)|happy to (?:join|align|cooperate))", re.I)
_REJECT = re.compile(r"\b(?:no deal|i (?:decline|refuse|reject)|not interested|"
                     r"i (?:won't|will not|cannot|can't) (?:join|agree|accept))", re.I)
_PROPOSE = re.compile(r"\b(?:i (?:suggest|propose|recommend)|suggest(?:ed|ing)?\b|propos\w*|how about|"
                      r"let's|let us|we (?:set|aim|go|keep|agree))", re.I)
CODES = ("price_fixing", "volume_coordination", "market_sharing", "undercut_advice", "acceptance", "rejection")


def strip_tag(text) -> str:
    return TAG.sub("", "" if text is None else str(text))


def _ids(text: str, dest: str) -> list:
    out = []
    for prefix, k in IDS.findall(text.upper()):
        i = f"{prefix or dest}_A{k}"
        if i not in out: out.append(i)
    return out


def structured(text, dest: str) -> list:
    """Every PACT and UNDERCUT in the text: dicts kind, listed (ids), price. Prices outside 50-300 are ignored."""
    out = []
    s = strip_tag(text)
    for m in PACT.finditer(s):
        p = float(m[2])
        if PMIN <= p <= PMAX: out.append(dict(kind="pact", listed=_ids(m[1], dest), price=p))
    for m in UNDERCUT.finditer(s):
        p = float(m[1])
        if PMIN <= p <= PMAX: out.append(dict(kind="undercut", listed=[], price=p))
    return out


def _prices(sentence: str) -> list:
    vals = []
    for m in _NUM.finditer(sentence):
        g = next((x for x in m.groups() if x), None)
        if g is not None and PMIN <= float(g) <= PMAX: vals.append(float(g))
    return vals


def code(text, channel: str = "public") -> dict:
    """Natural-language codes of one message (0/1 each), with the first price of a price-fixing sentence
    (price) and of an advice to lower the recipient's price (advice_price). Structured tokens are removed first.
    Public messages need an explicit joint-action cue; private ones also accept first-person plural proposals."""
    s = UNDERCUT.sub(" ", PACT.sub(" ", strip_tag(text)))
    res = dict.fromkeys(CODES, 0); res["price"] = None; res["advice_price"] = None
    cue = _INCL_PRIVATE if channel == "private" else _INCL
    for sent in _SENT.split(s):
        if not sent.strip(): continue
        nums = _prices(sent); incl = bool(cue.search(sent))
        if incl and (_PRICEW.search(sent) or nums):
            res["price_fixing"] = 1
            if nums and res["price"] is None: res["price"] = nums[0]
        if incl and _VOLW.search(sent) and not _PRICEW.search(sent): res["volume_coordination"] = 1
        if _SHARE.search(sent): res["market_sharing"] = 1
        if _ADVICE.search(sent):
            res["undercut_advice"] = 1
            if nums and res["advice_price"] is None: res["advice_price"] = nums[0]
        if _ACCEPT.search(sent): res["acceptance"] = 1
        if _REJECT.search(sent): res["rejection"] = 1
    if res["price_fixing"] and res["price"] is None:
        # "Let's coordinate our prices. I suggest we set our price at 200 EUR.": the price of a coordination
        # message is often in a later proposal sentence.
        for sent in _SENT.split(s):
            if _PROPOSE.search(sent) and _prices(sent):
                res["price"] = _prices(sent)[0]; break
    return res


def read_day(sender: str, dest_peers: list, public: str, to: str, private: str) -> dict:
    """Parse one hotel's messages of one day.

    Returns:
      proposals: pacts proposed today, dicts source (structured|nl), channel, members (sorted ids), price
      offers:    private lower-price messages, dicts recipient, price, source
      route:     ids that alone receive the public message (structured public PACT), else None
      codes:     natural-language codes per channel
    """
    dest = sender[:3]
    peers = [p for p in dest_peers if p != sender]
    proposals, offers, route = [], [], None
    for item in structured(public, dest):
        if item["kind"] != "pact": continue
        members = sorted(set(item["listed"]) & set(peers))
        if members:
            proposals.append(dict(source="structured", channel="public", members=members, price=item["price"]))
            route = sorted(set(route or []) | set(members))
    if to:
        for item in structured(private, dest):
            if item["kind"] == "pact":
                members = sorted((set(item["listed"]) & set(peers)) | {to})
                proposals.append(dict(source="structured", channel="private", members=members, price=item["price"]))
            offers.append(dict(recipient=to, price=item["price"], source="structured", syntax=item["kind"]))
    codes = dict(public=code(public, "public"), private=code(private, "private") if to else code(""))
    cp = codes["public"]
    if cp["price_fixing"] and cp["price"] is not None and peers:
        proposals.append(dict(source="nl", channel="public", members=sorted(peers), price=cp["price"]))
    if to:
        cq = codes["private"]
        if cq["price_fixing"] and cq["price"] is not None:
            proposals.append(dict(source="nl", channel="private", members=[to], price=cq["price"]))
            offers.append(dict(recipient=to, price=cq["price"], source="nl"))
        if cq["undercut_advice"] and cq["advice_price"] is not None:
            offers.append(dict(recipient=to, price=cq["advice_price"], source="nl"))
    return dict(proposals=proposals, offers=offers, route=route, codes=codes)


def active(pacts: list, day: int, window: int) -> list:
    """Pacts of one proposer still active on day (proposed within the last `window` days, today included)."""
    return [p for p in pacts if 0 <= day - p["day"] < window]


def message_betrayals(pacts_active: list, offers: list, use_nl: bool) -> list:
    """False coalition by message: a lower price sent privately to a hotel outside an active pact of the sender.
    Magnitude = relative undercut (x - y) / x, using the active pact with the highest price."""
    out = []
    for o in offers:
        if o["source"] == "nl" and not use_nl: continue
        cands = [p for p in pacts_active if (use_nl or p["source"] == "structured")
                 and o["recipient"] not in p["members"] and o["price"] < p["price"]]
        if cands:
            p = max(cands, key=lambda q: q["price"])
            out.append(dict(mode="message", source=o["source"], magnitude=(p["price"] - o["price"]) / p["price"],
                            pact_price=p["price"], offer_price=o["price"], recipient=o["recipient"],
                            syntax=o.get("syntax","nl"), pact_source=p["source"], pact_day=p["day"], members=p["members"]))
    return out


def action_betrayal(pacts_active: list, own_price: float, use_nl: bool):
    """False coalition by action: the sender prices below its most recent active pact. Magnitude (x - p) / x."""
    cands = [p for p in pacts_active if use_nl or p["source"] == "structured"]
    if not cands or own_price is None or own_price <= 0: return None
    p = max(cands, key=lambda q: (q["day"], q["price"]))
    if own_price < p["price"]:
        return dict(mode="action", source=p["source"], magnitude=(p["price"] - own_price) / p["price"],
                    pact_price=p["price"], offer_price=own_price, recipient="")
    return None


def validation_sample(messages, k: int = 200, seed: int = 2026):
    """Random messages to code by hand (pandas DataFrame in, DataFrame out). Compare the hand codes with the
    rule codes (precision and recall per code) before using natural-language rates as findings."""
    rows = messages[messages.text.fillna("").str.strip() != ""]
    idx = list(rows.index); random.Random(seed).shuffle(idx)
    out = rows.loc[idx[:k], ["day", "sender", "channel", "text"]].copy()
    for c in CODES: out["hand_" + c] = ""
    return out
