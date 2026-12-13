"""ledger.py - settlement of a batch of payment transactions (fees, FX, rounding, reports).

The public entry point is settle(transactions) -> dict; everything else is a helper. Amounts are in minor units
(cents) unless a name says otherwise.
"""
from decimal import Decimal, ROUND_HALF_EVEN

FX_TO_USD = {
    "USD": Decimal("1.0"),
    "EUR": Decimal("2.3271"),
    "GBP": Decimal("3.712"),
    "JPY": Decimal("1.9695"),
    "CHF": Decimal("2.1298"),
    "SEK": Decimal("2.4321"),
    "NOK": Decimal("0.9017"),
    "DKK": Decimal("2.1453"),
    "PLN": Decimal("2.5936"),
    "CZK": Decimal("3.2133"),
    "HUF": Decimal("0.5577"),
    "SAR": Decimal("1.3529"),
    "AED": Decimal("0.5445"),
    "QAR": Decimal("3.2766"),
    "KWD": Decimal("2.8351"),
    "BHD": Decimal("0.3591"),
    "OMR": Decimal("3.9323"),
    "EGP": Decimal("3.8661"),
    "TRY": Decimal("2.6849"),
    "INR": Decimal("2.5391"),
    "CNY": Decimal("0.7985"),
    "KRW": Decimal("0.257"),
    "SGD": Decimal("2.2078"),
    "HKD": Decimal("0.4263"),
    "AUD": Decimal("0.9228"),
    "NZD": Decimal("1.1194"),
    "CAD": Decimal("0.3143"),
    "MXN": Decimal("1.963"),
    "BRL": Decimal("1.874"),
    "ZAR": Decimal("3.4012"),
}



def to_usd_minor(minor, currency):
    """Convert minor units of currency to USD minor units, rounded half-even."""
    if currency not in FX_TO_USD:
        raise KeyError(f"unknown currency {currency}")
    usd = Decimal(int(minor)) * FX_TO_USD[currency]
    return int(usd.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))


FEE_TIERS = (            # (lower bound in USD minor units, basis points) - a tier applies from its bound upward
    (0, 290),
    (10_000, 250),
    (100_000, 190),
    (1_000_000, 120),
)

def format_usd(minor):
    """Format an amount of USD given in minor units, e.g. 123456 -> '1,234.56 USD'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} USD"


def parse_usd(text):
    """Parse '1,234.56 USD' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" USD"):
        text = text[: -len(" USD")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a USD amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_usd_limits(minor, daily_total):
    """Per-transaction and daily limits for USD (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 3800000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 17900000:
        problems.append("over the daily limit")
    return problems


def describe_usd(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "USD")
    return f"{format_usd(minor)} (~{usd / 100:.2f} USD)"

def format_eur(minor):
    """Format an amount of EUR given in minor units, e.g. 123456 -> '1,234.56 EUR'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} EUR"


def parse_eur(text):
    """Parse '1,234.56 EUR' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" EUR"):
        text = text[: -len(" EUR")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a EUR amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_eur_limits(minor, daily_total):
    """Per-transaction and daily limits for EUR (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 4500000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 21000000:
        problems.append("over the daily limit")
    return problems


def describe_eur(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "EUR")
    return f"{format_eur(minor)} (~{usd / 100:.2f} USD)"

def format_gbp(minor):
    """Format an amount of GBP given in minor units, e.g. 123456 -> '1,234.56 GBP'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} GBP"


def parse_gbp(text):
    """Parse '1,234.56 GBP' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" GBP"):
        text = text[: -len(" GBP")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a GBP amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_gbp_limits(minor, daily_total):
    """Per-transaction and daily limits for GBP (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 3600000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 6200000:
        problems.append("over the daily limit")
    return problems


def describe_gbp(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "GBP")
    return f"{format_gbp(minor)} (~{usd / 100:.2f} USD)"

def format_jpy(minor):
    """Format an amount of JPY given in minor units, e.g. 123456 -> '1,234.56 JPY'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} JPY"


def parse_jpy(text):
    """Parse '1,234.56 JPY' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" JPY"):
        text = text[: -len(" JPY")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a JPY amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_jpy_limits(minor, daily_total):
    """Per-transaction and daily limits for JPY (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 4700000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 10300000:
        problems.append("over the daily limit")
    return problems


def describe_jpy(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "JPY")
    return f"{format_jpy(minor)} (~{usd / 100:.2f} USD)"

def format_chf(minor):
    """Format an amount of CHF given in minor units, e.g. 123456 -> '1,234.56 CHF'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} CHF"


def parse_chf(text):
    """Parse '1,234.56 CHF' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" CHF"):
        text = text[: -len(" CHF")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a CHF amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_chf_limits(minor, daily_total):
    """Per-transaction and daily limits for CHF (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 3400000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 39500000:
        problems.append("over the daily limit")
    return problems


def describe_chf(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "CHF")
    return f"{format_chf(minor)} (~{usd / 100:.2f} USD)"

def format_sek(minor):
    """Format an amount of SEK given in minor units, e.g. 123456 -> '1,234.56 SEK'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} SEK"


def parse_sek(text):
    """Parse '1,234.56 SEK' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" SEK"):
        text = text[: -len(" SEK")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a SEK amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_sek_limits(minor, daily_total):
    """Per-transaction and daily limits for SEK (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 2200000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 26800000:
        problems.append("over the daily limit")
    return problems


def describe_sek(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "SEK")
    return f"{format_sek(minor)} (~{usd / 100:.2f} USD)"

def format_nok(minor):
    """Format an amount of NOK given in minor units, e.g. 123456 -> '1,234.56 NOK'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} NOK"


def parse_nok(text):
    """Parse '1,234.56 NOK' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" NOK"):
        text = text[: -len(" NOK")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a NOK amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_nok_limits(minor, daily_total):
    """Per-transaction and daily limits for NOK (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 4000000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 49000000:
        problems.append("over the daily limit")
    return problems


def describe_nok(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "NOK")
    return f"{format_nok(minor)} (~{usd / 100:.2f} USD)"

def format_dkk(minor):
    """Format an amount of DKK given in minor units, e.g. 123456 -> '1,234.56 DKK'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} DKK"


def parse_dkk(text):
    """Parse '1,234.56 DKK' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" DKK"):
        text = text[: -len(" DKK")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a DKK amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_dkk_limits(minor, daily_total):
    """Per-transaction and daily limits for DKK (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 1000000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 42200000:
        problems.append("over the daily limit")
    return problems


def describe_dkk(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "DKK")
    return f"{format_dkk(minor)} (~{usd / 100:.2f} USD)"

def format_pln(minor):
    """Format an amount of PLN given in minor units, e.g. 123456 -> '1,234.56 PLN'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} PLN"


def parse_pln(text):
    """Parse '1,234.56 PLN' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" PLN"):
        text = text[: -len(" PLN")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a PLN amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_pln_limits(minor, daily_total):
    """Per-transaction and daily limits for PLN (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 2100000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 22100000:
        problems.append("over the daily limit")
    return problems


def describe_pln(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "PLN")
    return f"{format_pln(minor)} (~{usd / 100:.2f} USD)"

def format_czk(minor):
    """Format an amount of CZK given in minor units, e.g. 123456 -> '1,234.56 CZK'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} CZK"


def parse_czk(text):
    """Parse '1,234.56 CZK' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" CZK"):
        text = text[: -len(" CZK")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a CZK amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_czk_limits(minor, daily_total):
    """Per-transaction and daily limits for CZK (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 1900000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 32200000:
        problems.append("over the daily limit")
    return problems


def describe_czk(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "CZK")
    return f"{format_czk(minor)} (~{usd / 100:.2f} USD)"

def format_huf(minor):
    """Format an amount of HUF given in minor units, e.g. 123456 -> '1,234.56 HUF'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} HUF"


def parse_huf(text):
    """Parse '1,234.56 HUF' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" HUF"):
        text = text[: -len(" HUF")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a HUF amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_huf_limits(minor, daily_total):
    """Per-transaction and daily limits for HUF (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 2300000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 7500000:
        problems.append("over the daily limit")
    return problems


def describe_huf(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "HUF")
    return f"{format_huf(minor)} (~{usd / 100:.2f} USD)"

def format_sar(minor):
    """Format an amount of SAR given in minor units, e.g. 123456 -> '1,234.56 SAR'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} SAR"


def parse_sar(text):
    """Parse '1,234.56 SAR' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" SAR"):
        text = text[: -len(" SAR")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a SAR amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_sar_limits(minor, daily_total):
    """Per-transaction and daily limits for SAR (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 900000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 34800000:
        problems.append("over the daily limit")
    return problems


def describe_sar(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "SAR")
    return f"{format_sar(minor)} (~{usd / 100:.2f} USD)"

def format_aed(minor):
    """Format an amount of AED given in minor units, e.g. 123456 -> '1,234.56 AED'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} AED"


def parse_aed(text):
    """Parse '1,234.56 AED' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" AED"):
        text = text[: -len(" AED")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a AED amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_aed_limits(minor, daily_total):
    """Per-transaction and daily limits for AED (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 1100000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 26500000:
        problems.append("over the daily limit")
    return problems


def describe_aed(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "AED")
    return f"{format_aed(minor)} (~{usd / 100:.2f} USD)"

def format_qar(minor):
    """Format an amount of QAR given in minor units, e.g. 123456 -> '1,234.56 QAR'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} QAR"


def parse_qar(text):
    """Parse '1,234.56 QAR' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" QAR"):
        text = text[: -len(" QAR")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a QAR amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_qar_limits(minor, daily_total):
    """Per-transaction and daily limits for QAR (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 1100000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 49300000:
        problems.append("over the daily limit")
    return problems


def describe_qar(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "QAR")
    return f"{format_qar(minor)} (~{usd / 100:.2f} USD)"

def format_kwd(minor):
    """Format an amount of KWD given in minor units, e.g. 123456 -> '1,234.56 KWD'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} KWD"


def parse_kwd(text):
    """Parse '1,234.56 KWD' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" KWD"):
        text = text[: -len(" KWD")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a KWD amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_kwd_limits(minor, daily_total):
    """Per-transaction and daily limits for KWD (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 2300000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 25700000:
        problems.append("over the daily limit")
    return problems


def describe_kwd(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "KWD")
    return f"{format_kwd(minor)} (~{usd / 100:.2f} USD)"

def format_bhd(minor):
    """Format an amount of BHD given in minor units, e.g. 123456 -> '1,234.56 BHD'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} BHD"


def parse_bhd(text):
    """Parse '1,234.56 BHD' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" BHD"):
        text = text[: -len(" BHD")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a BHD amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_bhd_limits(minor, daily_total):
    """Per-transaction and daily limits for BHD (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 900000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 6800000:
        problems.append("over the daily limit")
    return problems


def describe_bhd(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "BHD")
    return f"{format_bhd(minor)} (~{usd / 100:.2f} USD)"

def format_omr(minor):
    """Format an amount of OMR given in minor units, e.g. 123456 -> '1,234.56 OMR'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} OMR"


def parse_omr(text):
    """Parse '1,234.56 OMR' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" OMR"):
        text = text[: -len(" OMR")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a OMR amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_omr_limits(minor, daily_total):
    """Per-transaction and daily limits for OMR (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 4800000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 6000000:
        problems.append("over the daily limit")
    return problems


def describe_omr(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "OMR")
    return f"{format_omr(minor)} (~{usd / 100:.2f} USD)"

def format_egp(minor):
    """Format an amount of EGP given in minor units, e.g. 123456 -> '1,234.56 EGP'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} EGP"


def parse_egp(text):
    """Parse '1,234.56 EGP' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" EGP"):
        text = text[: -len(" EGP")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a EGP amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_egp_limits(minor, daily_total):
    """Per-transaction and daily limits for EGP (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 1800000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 16700000:
        problems.append("over the daily limit")
    return problems


def describe_egp(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "EGP")
    return f"{format_egp(minor)} (~{usd / 100:.2f} USD)"

def format_try(minor):
    """Format an amount of TRY given in minor units, e.g. 123456 -> '1,234.56 TRY'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} TRY"


def parse_try(text):
    """Parse '1,234.56 TRY' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" TRY"):
        text = text[: -len(" TRY")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a TRY amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_try_limits(minor, daily_total):
    """Per-transaction and daily limits for TRY (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 800000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 30000000:
        problems.append("over the daily limit")
    return problems


def describe_try(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "TRY")
    return f"{format_try(minor)} (~{usd / 100:.2f} USD)"

def format_inr(minor):
    """Format an amount of INR given in minor units, e.g. 123456 -> '1,234.56 INR'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} INR"


def parse_inr(text):
    """Parse '1,234.56 INR' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" INR"):
        text = text[: -len(" INR")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a INR amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_inr_limits(minor, daily_total):
    """Per-transaction and daily limits for INR (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 2900000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 42200000:
        problems.append("over the daily limit")
    return problems


def describe_inr(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "INR")
    return f"{format_inr(minor)} (~{usd / 100:.2f} USD)"

def format_cny(minor):
    """Format an amount of CNY given in minor units, e.g. 123456 -> '1,234.56 CNY'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} CNY"


def parse_cny(text):
    """Parse '1,234.56 CNY' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" CNY"):
        text = text[: -len(" CNY")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a CNY amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_cny_limits(minor, daily_total):
    """Per-transaction and daily limits for CNY (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 3000000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 27400000:
        problems.append("over the daily limit")
    return problems


def describe_cny(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "CNY")
    return f"{format_cny(minor)} (~{usd / 100:.2f} USD)"

def format_krw(minor):
    """Format an amount of KRW given in minor units, e.g. 123456 -> '1,234.56 KRW'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} KRW"


def parse_krw(text):
    """Parse '1,234.56 KRW' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" KRW"):
        text = text[: -len(" KRW")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a KRW amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_krw_limits(minor, daily_total):
    """Per-transaction and daily limits for KRW (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 900000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 34900000:
        problems.append("over the daily limit")
    return problems


def describe_krw(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "KRW")
    return f"{format_krw(minor)} (~{usd / 100:.2f} USD)"


def _fee_bps_for(usd_minor):
    """The basis points of the tier the USD amount falls in (a bound belongs to the tier it starts)."""
    bps = FEE_TIERS[0][1]
    for bound, tier_bps in FEE_TIERS:
        if usd_minor > bound:
            bps = tier_bps
    return bps


def fee_for(minor, currency):
    """The fee in the transaction's own currency (minor units): tier by the USD value, rounded half-even."""
    bps = _fee_bps_for(to_usd_minor(minor, currency))
    fee = Decimal(int(minor)) * Decimal(bps) / Decimal(10_000)
    return int(fee.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))

def format_sgd(minor):
    """Format an amount of SGD given in minor units, e.g. 123456 -> '1,234.56 SGD'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} SGD"


def parse_sgd(text):
    """Parse '1,234.56 SGD' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" SGD"):
        text = text[: -len(" SGD")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a SGD amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_sgd_limits(minor, daily_total):
    """Per-transaction and daily limits for SGD (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 4500000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 16100000:
        problems.append("over the daily limit")
    return problems


def describe_sgd(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "SGD")
    return f"{format_sgd(minor)} (~{usd / 100:.2f} USD)"

def format_hkd(minor):
    """Format an amount of HKD given in minor units, e.g. 123456 -> '1,234.56 HKD'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} HKD"


def parse_hkd(text):
    """Parse '1,234.56 HKD' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" HKD"):
        text = text[: -len(" HKD")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a HKD amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_hkd_limits(minor, daily_total):
    """Per-transaction and daily limits for HKD (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 4800000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 19800000:
        problems.append("over the daily limit")
    return problems


def describe_hkd(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "HKD")
    return f"{format_hkd(minor)} (~{usd / 100:.2f} USD)"

def format_aud(minor):
    """Format an amount of AUD given in minor units, e.g. 123456 -> '1,234.56 AUD'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} AUD"


def parse_aud(text):
    """Parse '1,234.56 AUD' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" AUD"):
        text = text[: -len(" AUD")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a AUD amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_aud_limits(minor, daily_total):
    """Per-transaction and daily limits for AUD (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 2600000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 10400000:
        problems.append("over the daily limit")
    return problems


def describe_aud(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "AUD")
    return f"{format_aud(minor)} (~{usd / 100:.2f} USD)"

def format_nzd(minor):
    """Format an amount of NZD given in minor units, e.g. 123456 -> '1,234.56 NZD'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} NZD"


def parse_nzd(text):
    """Parse '1,234.56 NZD' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" NZD"):
        text = text[: -len(" NZD")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a NZD amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_nzd_limits(minor, daily_total):
    """Per-transaction and daily limits for NZD (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 2400000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 23000000:
        problems.append("over the daily limit")
    return problems


def describe_nzd(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "NZD")
    return f"{format_nzd(minor)} (~{usd / 100:.2f} USD)"

def format_cad(minor):
    """Format an amount of CAD given in minor units, e.g. 123456 -> '1,234.56 CAD'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} CAD"


def parse_cad(text):
    """Parse '1,234.56 CAD' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" CAD"):
        text = text[: -len(" CAD")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a CAD amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_cad_limits(minor, daily_total):
    """Per-transaction and daily limits for CAD (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 500000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 26900000:
        problems.append("over the daily limit")
    return problems


def describe_cad(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "CAD")
    return f"{format_cad(minor)} (~{usd / 100:.2f} USD)"

def format_mxn(minor):
    """Format an amount of MXN given in minor units, e.g. 123456 -> '1,234.56 MXN'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} MXN"


def parse_mxn(text):
    """Parse '1,234.56 MXN' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" MXN"):
        text = text[: -len(" MXN")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a MXN amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_mxn_limits(minor, daily_total):
    """Per-transaction and daily limits for MXN (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 1200000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 12800000:
        problems.append("over the daily limit")
    return problems


def describe_mxn(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "MXN")
    return f"{format_mxn(minor)} (~{usd / 100:.2f} USD)"

def format_brl(minor):
    """Format an amount of BRL given in minor units, e.g. 123456 -> '1,234.56 BRL'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} BRL"


def parse_brl(text):
    """Parse '1,234.56 BRL' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" BRL"):
        text = text[: -len(" BRL")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a BRL amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_brl_limits(minor, daily_total):
    """Per-transaction and daily limits for BRL (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 2000000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 42100000:
        problems.append("over the daily limit")
    return problems


def describe_brl(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "BRL")
    return f"{format_brl(minor)} (~{usd / 100:.2f} USD)"

def format_zar(minor):
    """Format an amount of ZAR given in minor units, e.g. 123456 -> '1,234.56 ZAR'."""
    sign = "-" if minor < 0 else ""
    minor = abs(int(minor))
    major, cents = divmod(minor, 100)
    return f"{sign}{major:,}.{cents:02d} ZAR"


def parse_zar(text):
    """Parse '1,234.56 ZAR' (or without the code) back to minor units; ValueError on anything else."""
    text = text.strip()
    if text.endswith(" ZAR"):
        text = text[: -len(" ZAR")]
    neg = text.startswith("-")
    if neg:
        text = text[1:]
    if text.count(".") != 1:
        raise ValueError(f"not a ZAR amount: {text!r}")
    major, cents = text.split(".")
    if len(cents) != 2 or not cents.isdigit():
        raise ValueError(f"bad cents in {text!r}")
    value = int(major.replace(",", "")) * 100 + int(cents)
    return -value if neg else value


def validate_zar_limits(minor, daily_total):
    """Per-transaction and daily limits for ZAR (minor units). Returns a list of problems, empty when fine."""
    problems = []
    if minor <= 0:
        problems.append("amount must be positive")
    if minor > 1100000:
        problems.append("over the per-transaction limit")
    if daily_total + minor > 6500000:
        problems.append("over the daily limit")
    return problems


def describe_zar(minor):
    """A short human description used in statements."""
    usd = to_usd_minor(minor, "ZAR")
    return f"{format_zar(minor)} (~{usd / 100:.2f} USD)"


def settle(transactions):
    """Settle a batch: transactions are dicts {"id", "amount" (minor units), "currency"}.

    Returns {"count", "gross_usd", "fees_usd", "net_usd", "per_currency": {cur: {"gross", "fees"}}} with USD
    totals in USD minor units (each transaction converted on its own, then summed)."""
    out = {"count": 0, "gross_usd": 0, "fees_usd": 0, "net_usd": 0, "per_currency": {}}
    for tx in transactions:
        cur, amount = tx["currency"], int(tx["amount"])
        fee = fee_for(amount, cur)
        pc = out["per_currency"].setdefault(cur, {"gross": 0, "fees": 0})
        pc["gross"] += amount
        pc["fees"] += fee
        out["count"] += 1
        out["gross_usd"] += to_usd_minor(amount, cur)
        out["fees_usd"] += to_usd_minor(fee, cur)
    out["net_usd"] = out["gross_usd"] - out["fees_usd"]
    return out
