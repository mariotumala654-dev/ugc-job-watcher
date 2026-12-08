#!/usr/bin/env python3
"""UGC Job Watcher (Groq version)

Daily pipeline: discover -> verify -> score -> save -> report.
Writes JSON files that docs/index.html (the dashboard) reads.

Rules baked in: never invents data, keeps the original source URL, never applies
to jobs and never contacts employers. A lead only becomes VERIFIED when real
evidence (a reachable page, a named company, a working application link, etc.)
backs it up.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import parse_qs, parse_qsl, urlencode, urljoin, urlparse, urlunparse
from zoneinfo import ZoneInfo

import requests

ROOT = Path(__file__).resolve().parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
DATA_DIR = Path(os.environ.get("UGC_DATA_DIR", ROOT / "docs" / "data"))
OPP_FILE = DATA_DIR / "opportunities.json"
REPORT_FILE = DATA_DIR / "reports.json"
MANUAL_FILE = Path(os.environ.get("UGC_MANUAL_FILE", ROOT / "manual_links.txt"))
TZ = ZoneInfo(CFG.get("timezone", "Asia/Manila"))
UA = "Mozilla/5.0 (compatible; UGCJobWatcher/1.0; personal job research)"

# Groq settings
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = os.environ.get("UGC_MODEL", "llama-3.3-70b-versatile")            # verification
SEARCH_MODEL = os.environ.get("UGC_SEARCH_MODEL", "groq/compound")        # discovery (has built-in web search)

CATEGORIES = {
    "A": "Paid UGC Project", "B": "Monthly Content Contract", "C": "Freelance UGC Job",
    "D": "Full-time Creator", "E": "Part-time Creator", "F": "Product Video Production",
    "G": "AI-assisted UGC", "H": "E-commerce Ad Content", "I": "Remote International",
    "J": "Philippines-based",
}
ACTIVE = ("VERIFIED", "NEEDS REVIEW")

EXPIRED_PHRASES = [
    "no longer accepting applications", "this job is no longer available", "job has expired",
    "position has been filled", "applications are closed", "this job has been closed",
    "no longer open", "listing has expired", "this job posting has expired",
    "this position is closed", "job is closed", "no longer available",
]
SCAM_PATTERNS = [
    r"registration fee", r"pay (?:a |an )?(?:fee|deposit) to (?:apply|start)", r"training fee",
    r"processing fee", r"send (?:us )?money", r"gift card", r"buy (?:the )?product (?:first|with your own money)",
    r"whatsapp only", r"telegram only", r"no experience.{0,30}\$\d{3,}\s*(?:/|per)\s*(?:day|hour)",
]
APPLY_HINTS = ("apply", "application", "submit", "typeform", "airtable", "forms.gle",
               "tally.so", "jotform", "docs.google.com/forms", "creator-signup", "join")


def log(msg: str) -> None:
    print(msg, flush=True)


# ----------------------------------------------------------------------------- helpers
TRACKING = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
            "fbclid", "gclid", "refid", "trackingid", "trk", "ref"}


def normalize_url(u: str) -> str:
    p = urlparse(u.strip())
    q = [(k, v) for k, v in parse_qsl(p.query) if k.lower() not in TRACKING]
    host = p.netloc.lower().removeprefix("www.")
    return urlunparse(("https", host, p.path.rstrip("/"), "", urlencode(q), ""))


def url_id(u: str) -> str:
    return hashlib.sha1(normalize_url(u).encode()).hexdigest()[:12]


def dup_key(company: str | None, title: str | None) -> str | None:
    if not company or not title:
        return None
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return hashlib.sha1(f"{norm(company)}|{norm(title)}".encode()).hexdigest()[:12]


def parse_date(s) -> date | None:
    if not s or not isinstance(s, str):
        return None
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        return None


def clamp(v, lo=0.0, hi=10.0) -> float:
    try:
        return max(lo, min(hi, float(v)))
    except (TypeError, ValueError):
        return 0.0


# ----------------------------------------------------------------------------- web fetching
class _Page(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg"}
    BREAK = {"br", "p", "div", "li", "h1", "h2", "h3", "tr"}

    def __init__(self, base: str):
        super().__init__()
        self.base, self.parts, self.links = base, [], []
        self._skip, self._href, self._atext = 0, None, []

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        if tag == "a":
            self._href, self._atext = dict(attrs).get("href"), []
        if tag in self.BREAK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        if tag == "a" and self._href:
            self.links.append((" ".join(self._atext).strip(), urljoin(self.base, self._href)))
            self._href = None

    def handle_data(self, data):
        if self._skip:
            return
        self.parts.append(data)
        if self._href is not None:
            self._atext.append(data.strip())


def fetch_page(url: str) -> dict:
    """Fetch a page. Never raises. 'dead' = clearly gone, 'blocked' = we can't tell."""
    out = {"ok": False, "dead": False, "blocked": False, "status": None,
           "text": "", "links": [], "error": None, "final_url": url}
    try:
        r = requests.get(url, headers={"User-Agent": UA, "Accept-Language": "en"},
                         timeout=20, allow_redirects=True)
    except requests.RequestException as e:
        out["error"] = type(e).__name__
        out["blocked"] = True  # network trouble is not proof the job is gone
        return out
    out["status"], out["final_url"] = r.status_code, r.url
    if r.status_code in (404, 410):
        out["dead"] = True
    elif r.status_code in (401, 403, 429, 999) or r.status_code >= 500:
        out["blocked"] = True
    elif re.search(r"(authwall|/login|/signin|/checkpoint)", r.url, re.I):
        out["blocked"] = True
    elif r.ok:
        parser = _Page(r.url)
        try:
            parser.feed(r.text)
        except Exception:  # malformed HTML
            pass
        out["text"] = re.sub(r"\s+", " ", " ".join(parser.parts)).strip()
        out["links"] = parser.links
        out["ok"] = bool(out["text"])
        out["blocked"] = not out["ok"]
    return out


def looks_expired(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in EXPIRED_PHRASES)


def scam_hits(text: str) -> list[str]:
    return [p for p in SCAM_PATTERNS if re.search(p, text, re.I)]


def is_apply_link(link: tuple[str, str]) -> bool:
    blob = f"{link[0]} {link[1]}".lower()
    return any(h in blob for h in APPLY_HINTS)


# ----------------------------------------------------------------------------- Groq
def extract_json(text: str, want):
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "[{":
            try:
                obj, _ = dec.raw_decode(text[i:])
            except ValueError:
                continue
            if isinstance(obj, want) and (want is dict or all(isinstance(x, dict) for x in obj)):
                return obj
    return None


def _collect_urls(obj, seen: set) -> None:
    """Walk the 'executed_tools' part of a Groq compound response and collect every URL it found."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == "url" and isinstance(v, str) and v.startswith("http"):
                seen.add(normalize_url(v))
            else:
                _collect_urls(v, seen)
    elif isinstance(obj, list):
        for x in obj:
            _collect_urls(x, seen)


def llm_json(system: str, user: str, want, search=False, max_tokens=4000):
    """Call Groq, return (parsed_json_or_None, set_of_normalized_urls_seen_in_search)."""
    key = os.environ["GROQ_API_KEY"]
    model = SEARCH_MODEL if search else MODEL
    seen: set = set()
    for attempt in range(4):
        try:
            r = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={"model": model, "temperature": 0.1, "max_tokens": max_tokens,
                      "messages": [{"role": "system", "content": system},
                                   {"role": "user", "content": user}]},
                timeout=180,
            )
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("retry-after", 0) or 0) or 15 * (attempt + 1)
                log(f"  ! Groq busy/rate-limited ({r.status_code}); waiting {int(wait)}s")
                time.sleep(min(wait, 90))
                continue
            r.raise_for_status()
            msg = r.json()["choices"][0]["message"]
            if search:
                _collect_urls(msg.get("executed_tools") or [], seen)
            time.sleep(2)  # be gentle with free-tier limits
            return extract_json(msg.get("content") or "", want), seen
        except Exception as e:
            log(f"  ! Groq call failed ({type(e).__name__}); retry {attempt + 1}/4")
            time.sleep(8 * (attempt + 1))
    return None, seen


SYSTEM_DISCOVERY = """You are a research agent that finds REAL, currently open opportunities for UGC creators and e-commerce content creators.
Rules:
- Use web search. Only return items whose exact URL you actually saw in search results.
- Never invent companies, URLs, pay, or dates.
- Prefer the ORIGINAL posting (job page, creator-application page, public hiring post) over aggregators and listicles.
- Skip generic articles, courses, 'how to become a UGC creator' guides, and pages that are not hiring.
- Output ONLY a JSON array, no prose and no markdown. Each item: {"title","company","url","source","snippet"}. Use [] if nothing genuine is found."""

SYSTEM_VERIFY = """You verify a possible UGC / e-commerce content-creator opportunity using ONLY the evidence provided. Never guess. Use null (or false/'unknown') when the evidence does not say.
Return ONLY one JSON object with these keys:
is_real_hiring_post (bool: a real business is asking creators to produce content or applying for creators),
is_creation_role (bool: actual content creation is required, not admin/strategy/sales),
company (string|null), industry (string|null), content_type (string|null),
summary (string, max 60 words), skills (array of strings), location (string|null),
work_mode ("Remote"|"On-site"|"Hybrid"|"Unknown"),
compensation (string|null, ONLY if explicitly stated), paid ("yes"|"no"|"unknown"),
monthly_usd_est (number|null, ONLY if stated pay allows a monthly USD estimate),
date_posted ("YYYY-MM-DD"|null), deadline ("YYYY-MM-DD"|null),
application_url (string|null, must be one of the provided candidate links or the original URL),
categories (array of letters: A Paid UGC project, B Monthly contract, C Freelance UGC, D Full-time, E Part-time, F Product video production, G AI-assisted UGC, H E-commerce ad content),
international (bool: client is outside the Philippines and hires remotely), ph_based (bool),
scam_signals (array of strings; fees to apply, vague too-good-to-be-true pay, chat-app-only contact, etc.),
relevance_reason (string, 1-2 sentences),
scores (object, each 0-10: payment, relevance, international, remote, credibility, project_quality, ease, tool_feasibility)."""


def discover() -> list[dict]:
    today = datetime.now(TZ).date().isoformat()
    cands: dict[str, dict] = {}
    for q in CFG["queries"]:
        log(f"Searching: {q}")
        user = (f"Today is {today}. Find up to {CFG['max_candidates_per_query']} genuine, recent "
                f"(ideally posted in the last 30 days) opportunities for: {q}. Return the JSON array only.")
        data, seen = llm_json(SYSTEM_DISCOVERY, user, list, search=True)
        kept = 0
        for item in data or []:
            url = item.get("url")
            if not url or normalize_url(url) not in seen:  # evidence rule: URL must come from real search results
                continue
            cid = url_id(url)
            if cid not in cands:
                cands[cid] = {"id": cid, "url": url, "title": item.get("title"), "company": item.get("company"),
                              "source": item.get("source") or urlparse(url).netloc, "snippet": item.get("snippet") or ""}
                kept += 1
        log(f"  -> {kept} candidate(s)")
    return list(cands.values())


def read_manual() -> list[dict]:
    if not MANUAL_FILE.exists():
        return []
    out = []
    for line in MANUAL_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        url, _, pasted = line.partition("|")
        url = url.strip()
        if url.startswith("http"):
            out.append({"id": url_id(url), "url": url, "title": None, "company": None,
                        "source": "manual", "snippet": "", "pasted": pasted.strip()})
    return out


def read_feeds() -> list[dict]:
    out = []
    for feed in CFG.get("alert_feeds", []):
        try:
            root = ET.fromstring(requests.get(feed, headers={"User-Agent": UA}, timeout=20).content)
        except Exception as e:
            log(f"  ! feed failed {feed}: {type(e).__name__}")
            continue
        for el in root.iter():
            tag = el.tag.split("}")[-1]
            if tag not in ("entry", "item"):
                continue
            link, title = None, ""
            for ch in el:
                t = ch.tag.split("}")[-1]
                if t == "link":
                    link = ch.attrib.get("href") or (ch.text or "").strip()
                elif t == "title":
                    title = re.sub(r"<[^>]+>", "", ch.text or "")
            if link:
                inner = parse_qs(urlparse(link).query).get("url")  # unwrap Google Alerts redirect
                link = inner[0] if inner else link
                out.append({"id": url_id(link), "url": link, "title": title or None, "company": None,
                            "source": "alert-feed", "snippet": title})
    return out


# ----------------------------------------------------------------------------- verification
def compute_score(scores: dict) -> int:
    w = CFG["weights"]
    total = sum(w.values()) or 1
    return round(sum(w[k] * clamp(scores.get(k)) / 10 for k in w) * 100 / total)


def set_status(rec: dict, status: str, today: str, why: str | None = None) -> bool:
    changed = rec.get("status") != status
    rec["status"] = status
    if changed:
        rec.setdefault("history", []).append({"date": today, "status": status, "why": why})
    return changed


def verify(cand: dict, today: str) -> dict | None:
    """Return a record, or None if the lead is not a genuine content-creation opportunity."""
    url = cand["url"]
    log(f"Verifying: {url}")
    page = fetch_page(url)
    pasted = cand.get("pasted") or ""
    evidence = pasted or page["text"]
    notes: list[str] = []

    base = {
        "id": cand["id"], "url": url, "source": cand.get("source"), "title": cand.get("title") or "(untitled)",
        "company": cand.get("company"), "first_seen": today, "last_seen": today, "last_checked": today,
        "reported_on": today, "history": [], "verification_notes": notes, "duplicate_of": None,
        "http_status": page["status"],
    }

    if page["dead"]:
        rec = {**base, "score": 0, "categories": [], "application_url": url}
        notes.append("Original link returns 404/410 (page is gone).")
        set_status(rec, "EXPIRED", today, "link dead")
        return rec

    if not evidence and not cand.get("snippet"):
        rec = {**base, "score": 0, "categories": [], "application_url": url}
        notes.append("Page could not be read (login wall or bot protection) and there is no text to verify. "
                     "Open it manually; paste the post text after '|' in manual_links.txt to have it analysed.")
        set_status(rec, "NEEDS REVIEW", today, "unreadable")
        return rec

    cand_links = [l[1] for l in page["links"] if is_apply_link(l)][:25]
    user = json.dumps({
        "today": today, "creator_profile": CFG["creator_profile"], "original_url": url,
        "search_title": cand.get("title"), "search_company": cand.get("company"),
        "search_snippet": cand.get("snippet"), "page_http_status": page["status"],
        "page_text_excerpt": evidence[:6000], "candidate_links": cand_links,
    }, ensure_ascii=False)
    a, _ = llm_json(SYSTEM_VERIFY, user, dict, max_tokens=1800)
    if not a:
        log("  ! no analysis returned; skipping (will retry on a later run)")
        raise RuntimeError("analysis failed")
    if not a.get("is_real_hiring_post") or not a.get("is_creation_role"):
        log("  - rejected: not a genuine content-creation opportunity")
        return None

    # --- evidence checks -------------------------------------------------------
    company = (a.get("company") or "").strip()
    flags = scam_hits(evidence) + [s for s in (a.get("scam_signals") or []) if s]
    expired = looks_expired(page["text"]) if page["ok"] else False
    dl, dp = parse_date(a.get("deadline")), parse_date(a.get("date_posted"))
    today_d = date.fromisoformat(today)

    app_url = a.get("application_url")
    valid = {url, *cand_links}
    app_url = app_url if app_url in valid else url
    if app_url == url:
        app_ok = True if page["ok"] else None
    else:
        ap = fetch_page(app_url)
        app_ok = True if ap["ok"] else (False if ap["dead"] else None)

    if not page["ok"]:
        notes.append("Could not read the original page (blocked or login wall); based on search snippet/pasted text only.")
    if not company or company.lower() in ("unknown", "n/a"):
        notes.append("Company/employer not identified.")
    if not dp:
        notes.append("Publication date not found.")
    elif (today_d - dp).days > CFG["max_age_days_for_verified"]:
        notes.append(f"Posted {(today_d - dp).days} days ago; may be stale.")
    if app_ok is None:
        notes.append("Application link could not be confirmed to work.")
    if app_ok is False:
        notes.append("Application link is dead.")

    if expired or app_ok is False or (dl and dl < today_d):
        status, why = "EXPIRED", "closed/expired"
        notes.append("Listing appears closed or past its deadline.")
    elif flags:
        status, why = "SUSPICIOUS", "scam signals"
        notes.append("Scam signals: " + "; ".join(flags[:4]))
    elif (page["ok"] and company and company.lower() not in ("unknown", "n/a") and dp and
          (today_d - dp).days <= CFG["max_age_days_for_verified"] and app_ok):
        status, why = "VERIFIED", "all checks passed"
    else:
        status, why = "NEEDS REVIEW", "some facts unconfirmed"

    cats = [c for c in (a.get("categories") or []) if c in CATEGORIES]
    if a.get("ph_based"):
        cats.append("J")
    if a.get("international") and a.get("work_mode") in ("Remote", "Hybrid"):
        cats.append("I")
    score = compute_score(a.get("scores") or {})
    if status == "SUSPICIOUS":
        score = min(score, 20)
    if status == "EXPIRED":
        score = 0

    rec = {**base,
           "title": cand.get("title") or a.get("content_type") or "(untitled)", "company": company or None,
           "industry": a.get("industry"), "content_type": a.get("content_type"), "summary": a.get("summary"),
           "skills": a.get("skills") or [], "location": a.get("location"), "work_mode": a.get("work_mode") or "Unknown",
           "compensation": a.get("compensation"), "paid": a.get("paid") or "unknown",
           "monthly_usd_est": a.get("monthly_usd_est"), "date_posted": a.get("date_posted"),
           "deadline": a.get("deadline"), "application_url": app_url, "application_link_ok": app_ok,
           "categories": sorted(set(cats)), "international": bool(a.get("international")),
           "ph_based": bool(a.get("ph_based")), "scam_signals": flags, "relevance_reason": a.get("relevance_reason"),
           "score": score, "scores": a.get("scores") or {}, "dupkey": dup_key(company, cand.get("title"))}
    set_status(rec, status, today, why)
    return rec


def recheck(rec: dict, today: str) -> bool:
    """Re-test an active record's link. Returns True if status changed."""
    page = fetch_page(rec["url"])
    rec["last_checked"] = today
    if page["dead"] or (page["ok"] and looks_expired(page["text"])):
        return set_status(rec, "EXPIRED", today, "link dead or marked closed")
    return False


# ----------------------------------------------------------------------------- db + report
def load_db() -> dict:
    if OPP_FILE.exists():
        db = json.loads(OPP_FILE.read_text(encoding="utf-8"))
    else:
        db = {}
    db.setdefault("opportunities", {})
    db.setdefault("rejected", {})
    return db


def save_all(db: dict, reports: list[dict]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    db["updated"] = datetime.now(TZ).isoformat(timespec="seconds")
    OPP_FILE.write_text(json.dumps(db, ensure_ascii=False, indent=1), encoding="utf-8")
    REPORT_FILE.write_text(json.dumps(reports, ensure_ascii=False, indent=1), encoding="utf-8")


def build_report(db: dict, today: str, new_ids: list[str], dups: int, changed_to_expired: list[str]) -> dict:
    recs = db["opportunities"]
    new = [recs[i] for i in new_ids]
    active = [r for r in recs.values() if r["status"] in ACTIVE and not r.get("duplicate_of")]
    rank = lambda r: (r["status"] == "VERIFIED", r.get("score", 0))
    paying = [r for r in active if isinstance(r.get("monthly_usd_est"), (int, float))]
    totals = {s: sum(1 for r in recs.values() if r["status"] == s and not r.get("duplicate_of"))
              for s in ("VERIFIED", "NEEDS REVIEW", "EXPIRED", "SUSPICIOUS")}
    n_bad = sum(1 for r in new if r["status"] in ("EXPIRED", "SUSPICIOUS")) + len(changed_to_expired)
    report = {
        "date": today,
        "generated_at": datetime.now(TZ).isoformat(timespec="seconds"),
        "total_discovered": len(new),
        "duplicates_skipped": dups,
        "new_verified": sum(1 for r in new if r["status"] == "VERIFIED"),
        "new_needs_review": sum(1 for r in new if r["status"] == "NEEDS REVIEW"),
        "expired_or_suspicious": n_bad,
        "totals": totals,
        "top10": [r["id"] for r in sorted(active, key=rank, reverse=True)[:10]],
        "new_international": [r["id"] for r in new if r.get("international") and r["status"] in ACTIVE],
        "highest_paying": [r["id"] for r in sorted(paying, key=lambda r: r["monthly_usd_est"], reverse=True)[:5]],
        "new_ids": new_ids,
        "message": None if new else "Walang bagong genuine na opportunity ngayong araw (0 discovered).",
    }
    return report


def run(args) -> dict:
    today = datetime.now(TZ).date().isoformat()
    today_d = date.fromisoformat(today)
    db = load_db()
    recs, rejected = db["opportunities"], db["rejected"]

    cands = []
    if not args.no_discovery:
        cands += discover()
    cands += read_manual() + read_feeds()

    new_ids, dups, verified_n, seen = [], 0, 0, set()
    by_dupkey = {r["dupkey"]: r["id"] for r in recs.values() if r.get("dupkey") and not r.get("duplicate_of")}
    for c in cands:
        cid = c["id"]
        if cid in seen:
            continue
        seen.add(cid)
        if cid in recs:
            recs[cid]["last_seen"] = today
            continue
        if cid in rejected:
            continue
        if verified_n >= args.max_verify:
            log("Reached verification cap for this run; remaining leads wait for tomorrow.")
            break
        verified_n += 1
        try:
            rec = verify(c, today)
        except RuntimeError:
            continue
        if rec is None:
            rejected[cid] = today
            continue
        dk = rec.get("dupkey")
        if dk and dk in by_dupkey:
            rec["duplicate_of"] = by_dupkey[dk]
            dups += 1
        elif dk:
            by_dupkey[dk] = cid
        recs[cid] = rec
        if not rec["duplicate_of"]:
            new_ids.append(cid)

    # re-check older active records, update statuses, archive old dead ones
    changed_to_expired, rechecked = [], 0
    for r in recs.values():
        if r["status"] in ACTIVE and r["id"] not in new_ids:
            dl = parse_date(r.get("deadline"))
            if dl and dl < today_d:
                if set_status(r, "EXPIRED", today, "deadline passed"):
                    changed_to_expired.append(r["id"])
                continue
            last = parse_date(r.get("last_checked")) or today_d
            if (today_d - last).days >= CFG["recheck_after_days"] and rechecked < args.max_rechecks:
                rechecked += 1
                if recheck(r, today):
                    changed_to_expired.append(r["id"])
        if r["status"] in ("EXPIRED", "SUSPICIOUS") and r.get("history"):
            since = parse_date(r["history"][-1]["date"]) or today_d
            r["archived"] = (today_d - since).days >= CFG["archive_after_days"]

    report = build_report(db, today, new_ids, dups, changed_to_expired)
    reports = json.loads(REPORT_FILE.read_text(encoding="utf-8")) if REPORT_FILE.exists() else []
    reports = [report] + [x for x in reports if x["date"] != today]
    save_all(db, reports[:365])
    log(f"\nDone {today}: {report['total_discovered']} new "
        f"({report['new_verified']} verified, {report['new_needs_review']} needs review), "
        f"{report['expired_or_suspicious']} expired/suspicious.")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="UGC Job Watcher")
    ap.add_argument("--no-discovery", action="store_true", help="skip web search; only manual links, feeds, rechecks")
    ap.add_argument("--max-verify", type=int, default=CFG["max_verifications_per_run"])
    ap.add_argument("--max-rechecks", type=int, default=CFG["max_rechecks_per_run"])
    args = ap.parse_args()
    if not os.environ.get("GROQ_API_KEY"):
        log("GROQ_API_KEY is not set.")
        return 1
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
