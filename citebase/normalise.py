"""Pure deterministic normalisation, unit/FX conversion, and equivalence rules."""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

from citebase.config import (
    AMOUNT_SAME_CURRENCY_TOLERANCE,
    AMOUNT_USD_TOLERANCE,
    DEFAULT_PIECES_PER_CARTON,
    LB_TO_KG,
    MT_TO_KG,
    PIECES_PER_CARTON_BY_REF,
    TENANT_ID_PATTERN,
    USD_QUANTIZE,
    WEIGHT_MIN_ABS_TOLERANCE_KG,
    WEIGHT_REL_TOLERANCE,
)
from citebase.models import ConfigurationError, TenantIsolationError

# ISO 6346 letter-to-value mapping (multiples of 11 skipped per standard)
_ISO6346_CHAR_VALUES: dict[str, int] = {
    **{str(d): d for d in range(10)},
    "A": 10,
    "B": 12,
    "C": 13,
    "D": 14,
    "E": 15,
    "F": 16,
    "G": 17,
    "H": 18,
    "I": 19,
    "J": 20,
    "K": 21,
    "L": 23,
    "M": 24,
    "N": 25,
    "O": 26,
    "P": 27,
    "Q": 28,
    "R": 29,
    "S": 30,
    "T": 31,
    "U": 32,
    "V": 34,
    "W": 35,
    "X": 36,
    "Y": 37,
    "Z": 38,
}

_OCR_DIGIT_CONFUSIONS: dict[str, str] = {
    "I": "1",
    "L": "1",
    "O": "0",
    "Q": "0",
    "S": "5",
    "B": "8",
    "Z": "2",
    "G": "6",
}

_COUNTRY_ALIASES: dict[str, str] = {
    "tn": "TN",
    "tun": "TN",
    "tunisia": "TN",
    "tunisie": "TN",
    "tunisian": "TN",
    "us": "US",
    "usa": "US",
    "united states": "US",
    "united states of america": "US",
    "etats unis": "US",
    "etats unis d amerique": "US",
    "ae": "AE",
    "are": "AE",
    "uae": "AE",
    "united arab emirates": "AE",
    "fr": "FR",
    "fra": "FR",
    "france": "FR",
    "es": "ES",
    "esp": "ES",
    "spain": "ES",
    "espagne": "ES",
    "it": "IT",
    "ita": "IT",
    "italy": "IT",
    "italie": "IT",
    "ma": "MA",
    "mar": "MA",
    "morocco": "MA",
    "maroc": "MA",
    "dz": "DZ",
    "dza": "DZ",
    "algeria": "DZ",
    "algerie": "DZ",
    "de": "DE",
    "deu": "DE",
    "germany": "DE",
    "nl": "NL",
    "nld": "NL",
    "netherlands": "NL",
    "be": "BE",
    "bel": "BE",
    "belgium": "BE",
    "ca": "CA",
    "can": "CA",
    "canada": "CA",
    "mx": "MX",
    "mex": "MX",
    "mexico": "MX",
    "cn": "CN",
    "chn": "CN",
    "china": "CN",
    "in": "IN",
    "ind": "IN",
    "india": "IN",
    "vn": "VN",
    "vnm": "VN",
    "vietnam": "VN",
    "th": "TH",
    "tha": "TH",
    "thailand": "TH",
    "br": "BR",
    "bra": "BR",
    "brazil": "BR",
}

_UNLOCODE_BY_PORT_TOKEN: tuple[tuple[str, str], ...] = (
    ("rades", "TNRDS"),
    ("sfax", "TNSFA"),
    ("tunis", "TNTUN"),
    ("bizerte", "TNBIZ"),
    ("sousse", "TNSUS"),
    ("newark", "USEWR"),
    ("elizabeth", "USEWR"),
    ("new york", "USNYC"),
    ("houston", "USHOU"),
    ("los angeles", "USLAX"),
    ("long beach", "USLGB"),
    ("savannah", "USSAV"),
    ("baltimore", "USBAL"),
    ("miami", "USMIA"),
    ("norfolk", "USORF"),
    ("charleston", "USCHS"),
    ("oakland", "USOAK"),
    ("seattle", "USSEA"),
    ("algeciras", "ESALG"),
    ("valencia", "ESVLC"),
    ("barcelona", "ESBCN"),
    ("marseille", "FRMRS"),
    ("le havre", "FRLEH"),
    ("genoa", "ITGOA"),
    ("gioia tauro", "ITGIT"),
    ("rotterdam", "NLRTM"),
    ("antwerp", "BEANR"),
    ("hamburg", "DEHAM"),
    ("jebel ali", "AEJEA"),
    ("dubai", "AEDXB"),
    ("tangier", "MAPTM"),
    ("casablanca", "MACAS"),
)

_LEGAL_SUFFIX_TOKENS: frozenset[str] = frozenset(
    {
        "sarl",
        "sa",
        "sas",
        "inc",
        "incorporated",
        "llc",
        "ltd",
        "limited",
        "corp",
        "corporation",
        "co",
        "company",
        "gmbh",
        "bv",
        "nv",
        "plc",
        "spa",
        "srl",
    }
)

_ABBREV_EXPANSIONS: dict[str, str] = {
    "exp": "export",
    "imp": "import",
    "intl": "international",
    "ave": "avenue",
    "st": "street",
    "rd": "road",
    "dr": "drive",
    "ste": "suite",
    "zi": "zone industrielle",
    "tunisie": "tunisia",
    "usa": "us",
}

_MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "janv": 1,
    "feb": 2,
    "fev": 2,
    "fevr": 2,
    "mar": 3,
    "mars": 3,
    "apr": 4,
    "avr": 4,
    "may": 5,
    "mai": 5,
    "jun": 6,
    "juin": 6,
    "jul": 7,
    "juil": 7,
    "aug": 8,
    "aout": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}


def validate_tenant_id(tenant_id: str) -> str:
    """Validate tenant_id format to prevent blank or path-traversal tenant keys."""
    cleaned = tenant_id.strip()
    if not cleaned or not TENANT_ID_PATTERN.match(cleaned):
        raise TenantIsolationError(f"Invalid tenant_id: {tenant_id!r}")
    return cleaned


def strip_accents(text: str) -> str:
    """Remove diacritics while keeping base ASCII characters."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def parse_local_number(raw: str | int | float) -> float:
    """Parse international number strings (e.g. '67 560,00', '67.560,00', '83,577')."""
    if isinstance(raw, (int, float)):
        return float(raw)
    s = raw.strip().replace("\u00a0", " ").replace(" ", "")
    if not s:
        raise ValueError(f"Empty number string: {raw!r}")
    if "," in s and "." in s:
        if s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        else:
            s = s.replace(",", "")
    elif "." in s and s.count(".") >= 2:
        parts = s.split(".")
        if len(parts) == 3 and len(parts[1]) == 3 and parts[2] == "000":
            # OCR 3-decimal metric weight where thousands comma became a dot ('7.630.000' -> 7630)
            s = parts[0] + parts[1]
        else:
            s = "".join(parts)
    elif "," in s:
        parts = s.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2):
            s = s.replace(",", ".")
        elif len(parts) == 2 and len(parts[1]) == 3 and parts[1] == "000":
            s = parts[0]
        elif len(parts) > 2:
            s = "".join(parts)
        else:
            # Ambiguous single comma + 3 non-zero digits: standard US thousands e.g. '83,577'
            s = "".join(parts)
    return float(s)


def parse_date_iso(raw: str | None, *, prefer_day_first: bool = True) -> str | None:
    """Normalise common date formats (YYYY-MM-DD, dd/mm/yyyy, dd-Mon-yyyy) to YYYY-MM-DD."""
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        datetime.strptime(s, "%Y-%m-%d")
        return s

    m_num = re.fullmatch(r"(\d{1,2})[/.-](\d{1,2})[/.-](\d{4})", s)
    if m_num:
        a, b, year = int(m_num.group(1)), int(m_num.group(2)), int(m_num.group(3))
        if a > 12:
            day, month = a, b
        elif b > 12:
            month, day = a, b
        elif prefer_day_first:
            day, month = a, b
        else:
            month, day = a, b
        return datetime(year, month, day).strftime("%Y-%m-%d")

    cleaned = strip_accents(s.lower()).replace(",", " ")
    m_alpha = re.fullmatch(r"(\d{1,2})[\s-]+([a-z.]+)[\s-]+(\d{4})", cleaned)
    if m_alpha:
        day = int(m_alpha.group(1))
        mon_key = m_alpha.group(2).rstrip(".")[:4]
        month = _MONTH_MAP.get(mon_key) or _MONTH_MAP.get(mon_key[:3])
        if month is not None:
            return datetime(int(m_alpha.group(3)), month, day).strftime("%Y-%m-%d")
    raise ValueError(f"Unsupported date format: {raw!r}")


def to_kg(weight: float | None, unit: str | None) -> float | None:
    """Convert KG, LB, or MT weight into kilograms."""
    if weight is None:
        return None
    if unit is None or unit.upper() == "KG":
        return round(float(weight), 4)
    u = unit.upper()
    if u == "LB":
        return round(float(weight) * LB_TO_KG, 4)
    if u == "MT":
        return round(float(weight) * MT_TO_KG, 4)
    raise ValueError(f"Unsupported weight unit: {unit!r}")


def weights_equal(kg_a: float, kg_b: float) -> bool:
    """Return True if two KG weights are within max(0.5% of larger, 5 kg)."""
    larger = max(abs(kg_a), abs(kg_b))
    tol = max(WEIGHT_REL_TOLERANCE * larger, WEIGHT_MIN_ABS_TOLERANCE_KG)
    return abs(kg_a - kg_b) <= tol + 1e-9


def to_usd(
    amount: float | Decimal | None, currency: str | None, rates: dict[str, Decimal]
) -> float | None:
    """Convert amount to USD using fixed rates and round half-up to 2 decimals."""
    if amount is None or currency is None:
        return None
    ccy = currency.upper().strip()
    if ccy not in rates:
        raise ConfigurationError(f"Unsupported currency {ccy!r}; available: {sorted(rates)}")
    dec_amt = Decimal(str(amount)) * rates[ccy]
    rounded = dec_amt.quantize(USD_QUANTIZE, rounding=ROUND_HALF_UP)
    return float(rounded)


def amounts_equal(
    amt_a: float,
    ccy_a: str,
    amt_b: float,
    ccy_b: str,
    rates: dict[str, Decimal],
) -> bool:
    """Compare amounts using <=0.01 in same currency or <=0.05 USD after conversion."""
    if ccy_a.upper() == ccy_b.upper():
        return abs(Decimal(str(amt_a)) - Decimal(str(amt_b))) <= AMOUNT_SAME_CURRENCY_TOLERANCE
    usd_a = Decimal(str(to_usd(amt_a, ccy_a, rates)))
    usd_b = Decimal(str(to_usd(amt_b, ccy_b, rates)))
    return abs(usd_a - usd_b) <= AMOUNT_USD_TOLERANCE


def compute_pieces(
    reference: str | None,
    package_count: int | None,
    stated_pieces: int | None = None,
) -> int | None:
    """Apply business rule: KV-DT-500 is 12 PCS/CTN; all other products are 1 PCS/CTN."""
    if stated_pieces is not None:
        return stated_pieces
    if package_count is None:
        return None
    ref_key = (reference or "").strip().upper()
    factor = PIECES_PER_CARTON_BY_REF.get(ref_key, DEFAULT_PIECES_PER_CARTON)
    return package_count * factor


def iso6346_check_digit(first10: str) -> int:
    """Compute ISO 6346 check digit for the 4-letter + 6-digit prefix."""
    if not re.fullmatch(r"[A-Z]{4}[0-9]{6}", first10):
        raise ValueError(f"Invalid ISO 6346 prefix: {first10!r}")
    total = sum(_ISO6346_CHAR_VALUES[ch] * (1 << idx) for idx, ch in enumerate(first10))
    return (total % 11) % 10


def normalise_container_number(raw: str) -> tuple[str, str | None]:
    """Strip spaces/dashes, validate ISO 6346 check digit, and repair 1-char OCR digit glitches."""
    compact = re.sub(r"[\s\-./]", "", raw.upper())
    if re.fullmatch(r"[A-Z]{4}[0-9]{7}", compact):
        expected = iso6346_check_digit(compact[:10])
        if int(compact[10]) == expected:
            return compact, None
        return compact, f"ISO 6346 check digit mismatch on {compact} (expected {expected})"

    if len(compact) == 11 and compact[:4].isalpha():
        repaired_tail = "".join(_OCR_DIGIT_CONFUSIONS.get(ch, ch) for ch in compact[4:])
        candidate = compact[:4] + repaired_tail
        if re.fullmatch(r"[A-Z]{4}[0-9]{7}", candidate):
            expected = iso6346_check_digit(candidate[:10])
            if int(candidate[10]) == expected:
                return (
                    candidate,
                    f"Repaired OCR confusion {raw!r} -> {candidate!r} (ISO 6346 OK)",
                )
    return compact, f"Container {raw!r} ({compact!r}) does not match ISO 6346 pattern"


def normalise_country_code(raw: str | None) -> str | None:
    """Normalise country strings or bilingual labels ('Tunisie / Tunisia') to ISO alpha-2."""
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    if re.fullmatch(r"[A-Za-z]{2}", s):
        code = s.upper()
        return _COUNTRY_ALIASES.get(code.lower(), code)
    for part in re.split(r"[/,|-–]", s):
        fused = re.sub(
            r"\b(?:[a-z]\.){2,}[a-z]?\b",
            lambda m: m.group(0).replace(".", ""),
            strip_accents(part.lower()),
        )
        cleaned = re.sub(r"[^a-z0-9]+", " ", fused).strip()
        if cleaned in _COUNTRY_ALIASES:
            return _COUNTRY_ALIASES[cleaned]
    fused_all = re.sub(
        r"\b(?:[a-z]\.){2,}[a-z]?\b",
        lambda m: m.group(0).replace(".", ""),
        strip_accents(s.lower()),
    )
    cleaned_all = re.sub(r"[^a-z0-9]+", " ", fused_all).strip()
    return _COUNTRY_ALIASES.get(cleaned_all, s.upper() if len(s) == 2 else s)


def infer_unlocode(port_text: str | None, stated_code: str | None = None) -> str | None:
    """Return stated UN/LOCODE or infer unambiguous UN/LOCODE from port name."""
    if stated_code:
        clean_code = re.sub(r"[^A-Z0-9]", "", stated_code.upper())
        if len(clean_code) == 5 and clean_code[:2].isalpha():
            return clean_code
    if not port_text:
        return None
    paren = re.search(r"\(([A-Z]{2}[A-Z0-9]{3})\)", port_text.upper())
    if paren:
        return paren.group(1)
    norm_port = re.sub(r"[^a-z0-9]+", " ", strip_accents(port_text.lower())).strip()
    for token, locode in _UNLOCODE_BY_PORT_TOKEN:
        if token in norm_port:
            return locode
    return None


def _tokenise_clean(text: str) -> list[str]:
    """Lowercase, strip accents, fuse dotted acronyms (S.A.R.L. -> sarl), and expand abbrevs."""
    ascii_text = strip_accents(text.lower())
    # Collapse dotted initialisms such as 's.a.r.l.' or 'u.s.a.' or 'z.i.' into single tokens
    fused = re.sub(
        r"\b(?:[a-z]\.){2,}[a-z]?\b",
        lambda m: m.group(0).replace(".", ""),
        ascii_text,
    )
    raw_tokens = [tok for tok in re.split(r"[^a-z0-9]+", fused) if tok]
    expanded: list[str] = []
    for tok in raw_tokens:
        mapped = _ABBREV_EXPANSIONS.get(tok, tok)
        expanded.extend(mapped.split())
    return expanded


def canonical_entity_core(name: str | None) -> str:
    """Canonicalise legal entity name, stripping punctuation, case, and legal-form suffixes."""
    if not name:
        return ""
    expand = {"exp": "exports", "export": "exports", "intl": "international", "bros": "brothers"}
    tokens = [
        expand.get(t, t) for t in _tokenise_clean(name) if t not in _LEGAL_SUFFIX_TOKENS
    ]
    return " ".join(tokens)


def entities_equal(name_a: str | None, name_b: str | None) -> bool:
    """Return True if two party names refer to the same legal entity."""
    core_a = canonical_entity_core(name_a)
    core_b = canonical_entity_core(name_b)
    return bool(core_a and core_a == core_b)


_NON_CARRIER_ROLE_TERMS: tuple[str, ...] = (
    "customs broker",
    "customs brokerage",
    "customhouse broker",
    "courtier en douane",
    "commissionnaire en douane",
)


def is_customs_broker_entity(name: str | None) -> bool:
    """Return True when an entity name denotes a customs broker (Notify Party), not a carrier."""
    if not name:
        return False
    low = re.sub(r"\s+", " ", strip_accents(name.lower())).strip()
    return any(term in low for term in _NON_CARRIER_ROLE_TERMS)


def text_equivalent(a: str | None, b: str | None) -> bool:
    """Business-rules-aware equivalence for addresses, ports, and bilingual descriptions."""
    if a is None or b is None:
        return a is b
    if a.strip() == b.strip():
        return True
    toks_a = _tokenise_clean(a)
    toks_b = _tokenise_clean(b)
    if toks_a == toks_b:
        return True
    # Allow one string to append packaging notes (e.g. 'Carton 5 kg') if all core tokens match
    set_a, set_b = set(toks_a), set(toks_b)
    smaller, larger = (set_a, set_b) if len(set_a) <= len(set_b) else (set_b, set_a)
    return bool(smaller) and smaller.issubset(larger) and len(smaller) >= 2
