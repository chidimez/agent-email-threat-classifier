
# Agent One inference core (local-only) — abbreviated header
import re
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional
import torch
from transformers import BertTokenizer

MODEL = None
TOKENIZER = BertTokenizer.from_pretrained("bert-base-uncased")

def set_model(m):
    global MODEL
    MODEL = m
    MODEL.eval()

SUSPICIOUS_TLDS = {".zip", ".ru", ".tk", ".click", ".cf", ".gq", ".ml", ".work", ".top", ".xyz"}
CREDENTIAL_WORDS = {"password","account","verify","login","sign in","secure","unlock","suspend","update","confirm"}
URGENCY_WORDS = {"urgent","immediately","asap","now","action required","last chance","final notice"}
BEC_WORDS = {"wire","invoice","payment","transfer","bank","confidential","do not share","secret","gift cards"}
PROMO_WORDS = {"sale","deal","discount","offer","win","winner","prize","free","limited time"}
BRAND_WORDS = {"microsoft","office 365","outlook","apple","icloud","google","gmail","amazon","paypal","bank"}
DOC_LURE_EXTS = {".pdf",".doc",".docx",".xls",".xlsx",".docm",".xlsm"}
FREE_WEBMAIL = {"gmail.com","yahoo.com","outlook.com","hotmail.com","live.com","aol.com","icloud.com"}

def safe_lower(s: Optional[str]) -> str: return (s or "").lower()
def extract_domains(links: List[str]) -> List[str]:
    out=[]
    for u in links or []:
        m = re.search(r"https?://([^/\s]+)", u, re.I)
        if m: out.append(m.group(1).lower())
    return out
def tld_of(domain: str) -> str:
    m = re.search(r"(\.[a-z0-9-]+)$", domain)
    return m.group(1) if m else ""
def email_domain(addr: Optional[str]) -> Optional[str]:
    if not addr: return None
    m = re.search(r"@([^>\s]+)", addr)
    return m.group(1).lower() if m else None
def parse_header(headers: Dict[str,str], key: str) -> Optional[str]:
    for k,v in (headers or {}).items():
        if k.lower()==key.lower(): return v
    return None
def parse_reply_to(headers: Dict[str,str]) -> Optional[str]:
    return parse_header(headers, "Reply-To")

def str_to_dt(raw_date: Optional[str]) -> Optional[datetime]:
    if not raw_date: return None
    try:
        return datetime.strptime(raw_date[:31], "%a, %d %b %Y %H:%M:%S %z")
    except Exception:
        try: return datetime.fromisoformat(raw_date)
        except Exception: return None

def compute_technical_score(headers: Dict[str,str], sender_address: Optional[str], links: List[str], has_attachments: bool):
    points=0; details={}
    spf = safe_lower(parse_header(headers, "SPF") or parse_header(headers, "Received-SPF") or "")
    dkim = safe_lower(parse_header(headers, "DKIM") or "")
    dmarc = safe_lower(parse_header(headers, "DMARC") or parse_header(headers, "Authentication-Results") or "")
    if "fail" in spf: points+=20; details["spf_fail"]=True
    if "fail" in dkim: points+=15; details["dkim_fail"]=True
    if "fail" in dmarc: points+=15; details["dmarc_fail"]=True
    if "pass" in spf: details["spf_pass"]=True
    if "pass" in dkim: details["dkim_pass"]=True
    if "pass" in dmarc: details["dmarc_pass"]=True
    from_hdr = parse_header(headers, "From") or sender_address or ""
    reply_to = parse_reply_to(headers) or ""
    from_dom = email_domain(from_hdr); reply_dom = email_domain(reply_to)
    if from_dom and reply_dom and from_dom != reply_dom:
        points += 15; details["reply_to_mismatch"]=True
    link_domains = extract_domains(links or [])
    bad_tlds = sum(1 for d in link_domains if tld_of(d) in SUSPICIOUS_TLDS)
    if bad_tlds: points += min(20, 5*bad_tlds); details["suspicious_tlds"]=bad_tlds
    sdom = email_domain(sender_address or "")
    subj = safe_lower(parse_header(headers, "Subject"))
    if sdom in FREE_WEBMAIL and subj and any(w in subj for w in ("invoice","wire","payment","hr","it support")):
        points += 10; details["free_webmail_corporate_lure"]=True
    if has_attachments:
        points += 10; details["has_attachments"]=True
    return min(100, points), details

def compute_linguistic_score(subject: Optional[str], body: Optional[str], links: List[str]):
    s=safe_lower(subject); b=safe_lower(body); text=f"{s} {b}".strip()
    points=0; hits={}
    urg=sum(1 for w in URGENCY_WORDS if w in text)
    if urg: points += min(30,10+5*urg); hits["urgency_hits"]=urg
    cred=sum(1 for w in CREDENTIAL_WORDS if w in text)
    if cred: points += min(35,10+5*cred); hits["credential_hits"]=cred
    bec=sum(1 for w in BEC_WORDS if w in text)
    if bec: points += min(35,10+5*bec); hits["bec_hits"]=bec
    brands=sum(1 for w in BRAND_WORDS if w in text)
    if brands and links: points += min(20,5*brands); hits["brand_with_links"]=brands
    promo=sum(1 for w in PROMO_WORDS if w in text)
    if promo and not cred and not bec and not urg:
        points = max(0, points - min(15, 3*promo)); hits["promo_hits"]=promo
    return min(100, max(0, points)), hits

def compute_anomaly_score(headers, recipients, date_str, sender_address):
    points=0; info={}
    dt = str_to_dt(parse_header(headers,"Date") or date_str)
    if dt:
        hour = dt.hour
        if hour>=22 or hour<6:
            points += 10; info["after_hours"]=hour
    to_count = len(recipients.get("to", []) or []); cc_count = len(recipients.get("cc", []) or [])
    if to_count + cc_count >= 5:
        points += min(20, (to_count+cc_count)*2); info["bulk_to_cc"]=to_count+cc_count
    frm = parse_header(headers, "From") or (sender_address or "")
    if " via " in frm.lower():
        points += 10; info["via_pattern"]=True
    return min(100, points), info

def combine_overall(tech, ling, anom, phish_conf):
    overall = 0.35*tech + 0.45*ling + 0.20*anom
    overall += 10.0*max(0.0, min(1.0, phish_conf))
    return int(max(0, min(100, round(overall))))

TOKENIZER = BertTokenizer.from_pretrained("bert-base-uncased")
def phishing_probability_from_model(model, body_text: str, max_length: int = 128) -> float:
    with torch.no_grad():
        enc = TOKENIZER(body_text or "", max_length=max_length, padding="max_length", truncation=True, return_tensors="pt")
        out = model(enc["input_ids"], enc["attention_mask"]).squeeze()
        prob = float(out.cpu().detach().numpy())
        return max(0.0, min(1.0, prob))

def decide_label(p_phish, ling_hits, tech_score, links, has_attachments, subject, body):
    subj = (subject or "").lower(); text = (body or "").lower()
    bec_cues = (ling_hits.get("bec_hits", 0) >= 1)
    few_links = len(links or []) <= 1
    if p_phish >= 0.75 and bec_cues and few_links:
        return "business_email_compromise"
    if p_phish >= 0.65:
        if ling_hits.get("credential_hits", 0) >= 1 or ling_hits.get("brand_with_links", 0) >= 1:
            return "phishing"
        if tech_score >= 50 and (links and len(links)>0):
            return "phishing"
    if 0.40 <= p_phish < 0.65:
        promo_like = any(w in (text or "") for w in {"sale","deal","discount","offer","win","winner","prize","free","limited time"})
        if promo_like:
            return "spam"
    return "safe"

def analyze_email(email: Dict[str, Any]) -> Dict[str, Any]:
    assert MODEL is not None, "Call set_model(model) first."
    subject = email.get("subject")
    body = email.get("body_plain") or email.get("snippet") or ""
    headers = email.get("headers_json") or {}
    links = email.get("links_json") or []
    has_attachments = bool(email.get("has_attachments"))
    sender_address = email.get("sender_address") or (headers or {}).get("From")
    date_str = email.get("raw_date") or email.get("date")
    recipients = {
        "to": (email.get("to_addresses") or "").split(",") if isinstance(email.get("to_addresses"), str) else (email.get("recipients", {}) or {}).get("to", []),
        "cc": (email.get("cc_addresses") or "").split(",") if isinstance(email.get("cc_addresses"), str) else (email.get("recipients", {}) or {}).get("cc", []),
        "bcc": (email.get("bcc_addresses") or "").split(",") if isinstance(email.get("bcc_addresses"), str) else (email.get("recipients", {}) or {}).get("bcc", []),
    }

    p_phish = phishing_probability_from_model(MODEL, body)
    tech_score, tech_hits = compute_technical_score(headers, sender_address, links, has_attachments)
    ling_score, ling_hits = compute_linguistic_score(subject, body, links)
    anom_score, anom_hits = compute_anomaly_score(headers, recipients, date_str, sender_address)
    overall = combine_overall(tech_score, ling_score, anom_score, p_phish)
    final_label = decide_label(p_phish, ling_hits, tech_score, links, has_attachments, subject, body)

    rationale_bits = []
    if tech_hits.get("spf_fail"): rationale_bits.append("SPF failed")
    if tech_hits.get("dkim_fail"): rationale_bits.append("DKIM failed")
    if tech_hits.get("dmarc_fail"): rationale_bits.append("DMARC failed")
    if tech_hits.get("reply_to_mismatch"): rationale_bits.append("Reply-To mismatch")
    if "suspicious_tlds" in tech_hits: rationale_bits.append("Suspicious link TLDs")
    if ling_hits.get("credential_hits"): rationale_bits.append("Credential-harvesting language")
    if ling_hits.get("urgency_hits"): rationale_bits.append("Urgent tone")
    if ling_hits.get("bec_hits"): rationale_bits.append("BEC-style request")
    if ling_hits.get("brand_with_links"): rationale_bits.append("Brand + link lure")
    if anom_hits.get("after_hours") is not None: rationale_bits.append("After-hours sending")
    if anom_hits.get("bulk_to_cc"): rationale_bits.append("Bulk recipients")

    explanation = "; ".join(rationale_bits) or "No strong indicators beyond model probability."
    highlighted = {
        "sender_email": sender_address,
        "reply_to": parse_reply_to(headers),
        "keywords": sorted({w for w in (CREDENTIAL_WORDS | URGENCY_WORDS | BEC_WORDS | BRAND_WORDS) if w in ((subject or '').lower() + ' ' + (body or '').lower())})[:10],
        "spoofed_brand": bool(ling_hits.get("brand_with_links", 0) >= 1),
    }

    return {
        "label": final_label,
        "confidence": round(float(p_phish), 4),
        "overall_risk_score": overall,
        "scores": {"technical": tech_score, "linguistic": ling_score, "anomaly": anom_score},
        "explanation": explanation,
        "highlighted_features": highlighted,
        "requires_review": bool(final_label != "safe" and (overall >= 60 or p_phish >= 0.65))
    }
