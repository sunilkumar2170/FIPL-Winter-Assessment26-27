import re

ERROR_CODE_RE = re.compile(r"\b[A-Z]{2,5}(?:-[A-Z]{2,6})?-\d{2,4}\b")
VERSION_RE = re.compile(r"\b\d+\.\d+\.\d+\b")

STOPWORDS = set("""
a an the and or but if of to in on at for from by with without into onto over under
is are was were be been being am do does did done has have had having
i we you he she it they me us our your their its my this that these those there here
pls please plz help check sort fix need needs urgent today again still also just only
can could cannot cant can't would should will wont won't not no yet any some all one
what which who whom how why when where then than so as too very more most such
same other another each every get got gets give gave make makes made see seen
issue problem wrong right ok okay thing things look looks showing shows show
""".split())

# Small hand-made synonym list. Clients write "voided" or "slip", the notes say
# "cancelled" and "payslip". Mapping both sides to one word helps BM25 a lot here.
SYNONYMS = {
    "voided": "cancelled", "void": "cancelled", "canceled": "cancelled", "cancel": "cancelled",
    "cancelling": "cancelled", "cancellation": "cancelled",
    "slip": "payslip", "slips": "payslip", "payslips": "payslip",
    "salary": "pay", "wage": "pay", "wages": "pay", "payments": "payment",
    "surplus": "extra", "excess": "extra", "additional": "extra",
    "rate": "price", "rates": "price", "prices": "price", "pricing": "price",
    "box": "carton", "boxes": "carton", "cartons": "carton",
    "client": "customer", "clients": "customer", "customers": "customer",
    "invoice": "bill", "invoices": "bill", "bills": "bill",
    "expired": "useby", "expiry": "useby", "use-by": "useby",
    "vendor": "supplier", "vendors": "supplier", "suppliers": "supplier",
    "warehouse": "store", "stores": "store", "godown": "store",
    "timesheet": "attendance",
    "pdf": "print", "printout": "print", "printing": "print", "prints": "print",
    "upload": "import", "uploads": "import", "imported": "import", "importing": "import",
    "doubled": "twice", "double": "twice", "duplicate": "twice", "duplicates": "twice",
    "two": "twice",
    "shortened": "zeroes", "zeros": "zeroes", "leading": "zeroes",
    "staff": "employee", "employees": "employee",
    "parts": "part", "items": "item", "orders": "order",
    "approver": "approval", "approve": "approval", "approved": "approval",
    "contacts": "contact", "emails": "email", "mail": "email",
    "receipts": "receipt", "received": "receipt", "receive": "receipt", "receiving": "receipt",
    "labels": "label", "deliveries": "delivery", "delivered": "delivery",
    "lang": "language", "discounts": "discount",
    "blank": "empty", "screen": "page", "screens": "page", "beyond": "past",
    "day": "date", "days": "date", "dates": "date", "dated": "date",
    "lines": "line", "pages": "page",
}

# phrases first, before splitting into words
PHRASES = {
    "use-by": "useby", "use by": "useby", "time sheet": "attendance", "cash book": "cashbook",
    "price list": "pricelist", "pay run": "payrun", "bank file": "bankfile",
    "month end": "monthend", "credit limit": "creditlimit", "order number": "ordernumber",
    "sent away": "return", "send back": "return", "send away": "return",
}

NEGATORS = {"no", "not", "without", "never", "isn't", "isnt", "aren't", "nothing", "none"}


def normalise(text):
    text = (text or "").lower()
    for k, v in PHRASES.items():
        text = text.replace(k, v)
    return text


def stem(word):
    # very light stemming, enough to join "counts/counted/counting"
    if len(word) > 5:
        for suf in ("ing", "ed", "es"):
            if word.endswith(suf):
                return word[: -len(suf)]
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text, drop_negated=False):
    """Lower-case word tokens with synonyms applied and stopwords removed.

    With drop_negated=True, words that come right after "no"/"not" inside the
    same clause are skipped. "No holds or transfers" tells us what the cause
    is NOT, so matching on "holds" would point at the wrong past ticket.
    """
    text = normalise(text)
    out = []
    # keep versions like 9.2.6 as one token before the dots split everything
    for v in VERSION_RE.findall(text):
        out.append("v" + v)
    text = VERSION_RE.sub(" ", text)
    for clause in re.split(r"[.;,:!?\n()]+", text):
        words = re.findall(r"[a-z0-9][a-z0-9'\-]*", clause)
        negated = False
        for w in words:
            if w in NEGATORS:
                negated = True
                continue
            if w in ("but", "though", "although"):
                negated = False
            w = w.strip("'-")
            if not w or w in STOPWORDS or len(w) < 2:
                continue
            if w.isdigit():
                continue
            w = SYNONYMS.get(w, w)
            if drop_negated and negated:
                continue
            out.append(stem(w))
    return out


def char_ngrams(text, n=3):
    text = re.sub(r"[^a-z0-9 ]", " ", normalise(text))
    grams = []
    for w in text.split():
        if w in STOPWORDS or len(w) < 3:
            continue
        w = f" {w} "
        grams.extend(w[i:i + n] for i in range(len(w) - n + 1))
    return grams


def error_codes(text):
    return sorted(set(ERROR_CODE_RE.findall(text or "")))


def sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]
