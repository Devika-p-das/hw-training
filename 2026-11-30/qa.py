# %%
# DataHut QA validator
# ====================
# 1. Asks for the full path of the data file (input).
# 2. Finds the country (AT / SI / CH) and the file type from the file name.
# 3. Runs the COMMON checks (all 10 files) + the FILE-SPECIFIC checks of that file type.
# 4. Saves a .txt report next to the input file.
#
# Run the cells from top to bottom. The last cell starts the QA.

import ast
import csv
import json
import os
import re
from datetime import datetime, timedelta

import pandas as pd

MAX_EXAMPLES = 5
TOP_VALUES = 20                         # value counts: show at most 20 values per column
TODAY = datetime.now().date()
YESTERDAY = TODAY - timedelta(days=1)
COUNTRIES = {"AT": "Austria", "SI": "Slovenia", "CH": "Switzerland"}
PASS, FAIL, INFO = "✅", "❌", "ℹ️"


# %%
# Report functions
# ================
REPORT = []
TOTALS = {"pass": 0, "fail": 0}


def write(line=""):
    """Print a line and keep it for the report file."""
    print(line)
    REPORT.append(line)


def write_table(table, indent="      "):
    for line in table.to_string(index=False).splitlines():
        write(indent + line)


def requirement(title, checks):
    """One requirement with its checks. Info-only requirements are not counted as pass/fail."""
    checks = [c for c in checks if c]
    failed = any(c["status"] == "fail" for c in checks)
    info_only = all(c["status"] == "info" for c in checks)
    write()
    write("-" * 70)
    write(f"Requirement: {title}")
    if info_only:
        write(f"Status: {INFO} Info")
    else:
        write(f"Status: {FAIL + ' Fail' if failed else PASS + ' Success'}")
        TOTALS["fail" if failed else "pass"] += 1
    write("-" * 70)
    for c in checks:
        icon = {"pass": PASS, "fail": FAIL, "info": INFO}[c["status"]]
        write(f"   {icon} {c['text']}")
        for line in c.get("lines", []):
            write("      " + line)
        if c.get("total"):
            label = "Total rows" if c["status"] == "info" else "Total issues found"
            write(f"      {label}: {c['total']:,}")
        if c.get("table") is not None:
            write_table(c["table"])
        for name, count, table in c.get("groups", []):
            write(f"      ▸ {name}: {count:,}")
            write_table(table, indent="          ")


def ok(pass_text, fail_text, passed, lines=(), total=0, table=None):
    """A simple yes/no check. lines / total / table are shown only when it fails."""
    if passed:
        return {"text": pass_text, "status": "pass"}
    return {"text": fail_text, "status": "fail", "lines": list(lines), "total": total, "table": table}


def example_table(df, mask, show):
    """Example rows: Row, pdp_url and the columns in 'show'."""
    cols = ["_row"] + (["pdp_url"] if "pdp_url" in df.columns and "pdp_url" not in show else [])
    cols += [c for c in show if c in df.columns and c not in cols]
    table = df.loc[mask, cols].head(MAX_EXAMPLES).rename(columns={"_row": "Row"})
    for c in table.columns:
        table[c] = table[c].astype(str).str.slice(0, 70)
    return table


def first_issue(df, rules):
    """Give every row ONE issue: the first rule (name, mask) it breaks. '' = no issue."""
    issue = pd.Series("", index=df.index)
    for name, mask in rules:
        issue = issue.mask(issue.eq("") & mask.fillna(False).astype(bool), name)
    return issue


def typed(df, pass_text, issue, show=(), fail_text="Issues found"):
    """
    Report an issue column (one issue per row).
    - one kind of issue   -> up to 5 examples
    - several kinds       -> count of each kind + ONE example of each kind
    """
    bad = issue.ne("")
    total = int(bad.sum())
    if total == 0:
        return {"text": pass_text, "status": "pass"}
    counts = issue[bad].value_counts()
    shown = df.assign(Issue=issue)
    if len(counts) == 1:
        return {"text": counts.index[0], "status": "fail", "total": total,
                "table": example_table(shown, bad, list(show))}
    groups = [(name, n, example_table(shown, issue.eq(name), list(show)).head(1)) for name, n in counts.items()]
    return {"text": fail_text, "status": "fail", "total": total, "groups": groups}


def rows(df, pass_text, fail_text, bad_mask, show=()):
    """Row check with a single kind of issue: total + up to 5 examples."""
    return typed(df, pass_text, first_issue(df, [(fail_text, bad_mask)]), show)


def info_rows(df, text, mask, show=()):
    """Information only: count + up to 5 examples (not pass/fail)."""
    total = int(mask.sum())
    if total == 0:
        return {"text": f"{text}: none", "status": "info"}
    return {"text": text, "status": "info", "total": total, "table": example_table(df, mask, show)}


def per_column(df, pass_text, fail_text, issue_function, show_value=True):
    """
    Check every column. ONE example per column.
    issue_function(text_series) -> issue name per row ('' = no issue), or True/False.
    """
    examples, total = [], 0
    for name in df.columns.drop("_row"):
        issue = issue_function(df[name].fillna("").astype(str))
        if issue.dtype == bool:
            issue = issue.map({True: fail_text, False: ""})
        found = issue.ne("")
        if found.any():
            total += int(found.sum())
            first = df[found].iloc[0]
            example = {"Column": name, "Issue": issue[found].iloc[0], "Rows with issue": int(found.sum()),
                       "Row": first["_row"], "pdp_url": str(first.get("pdp_url", ""))[:70]}
            if show_value:
                example["Value"] = repr(first[name])[:50]
            examples.append(example)
    if not examples:
        return {"text": pass_text, "status": "pass"}
    table = pd.DataFrame(examples)
    if table["Issue"].nunique() == 1:
        return {"text": table["Issue"].iloc[0] if table["Issue"].iloc[0] != fail_text else fail_text,
                "status": "fail", "total": total, "table": table.drop(columns="Issue")}
    groups = [(name, int(part["Rows with issue"].sum()), part.drop(columns="Issue"))
              for name, part in table.groupby("Issue", sort=False)]
    return {"text": fail_text, "status": "fail", "total": total, "groups": groups}


def value_count_lines(series):
    counts = series.value_counts()
    lines = [f"   {v if v else '(empty)'} : {n:,}" for v, n in counts.head(TOP_VALUES).items()]
    if len(counts) > TOP_VALUES:
        lines.append(f"   ... {len(counts) - TOP_VALUES:,} more values")
    return lines


# %%
# Helper functions
# ================
NUMBER = r"\d+(\.\d+)?"
PLACEHOLDERS = ["{}", "[]", "none", "null", "nan", "nil", "na", "n/a", "n.a.", "#n/a", "undefined",
                "not found", "not available", "notfound", "nicht verfügbar"]   # compared in small letters


def col(df, name):
    """Column as clean text; empty text if the column does not exist."""
    if name in df.columns:
        return df[name].fillna("").astype(str).str.strip()
    return pd.Series("", index=df.index)


def is_missing(text):
    """True for empty values and text like null / none / nan."""
    return text.eq("") | text.str.lower().isin(["null", "none", "nan"])


def num(text):
    """Text to number. Anything that is not a clean number becomes NaN."""
    return pd.to_numeric(text.where(text.str.fullmatch(r"-?" + NUMBER)), errors="coerce")


def valid_url(text):
    """True for a proper http(s) URL with no spaces or unwanted characters."""
    return text.str.fullmatch(r"https?://[A-Za-z0-9.-]+\.[A-Za-z]{2,}(/[^\s\"<>{}|\\^`]*)?")


def ask_list(question, default):
    """Ask for a comma-separated list. Press Enter to keep the requirement list."""
    answer = input(f"{question} (press Enter to keep the requirement): ").strip()
    if not answer:
        return list(default)
    return [x.strip().strip("'\"") for x in answer.split(",") if x.strip().strip("'\"")]


def to_list(text):
    """Turn a comma-separated requirement list into a clean Python list."""
    return list(dict.fromkeys(x.strip().strip("'\"") for x in text.split(",") if x.strip().strip("'\"")))


def join_escaped(fields, delimiter):
    """Put back values that were split at an escaped delimiter: ['Seife \\', ' Duo'] -> ['Seife \\| Duo']."""
    joined = []
    for field in fields:
        if joined and joined[-1].endswith("\\"):
            joined[-1] += delimiter + field
        else:
            joined.append(field)
    return joined


def load_csv(file_path, delimiter):
    """
    Read the file. Values are kept exactly as in the file ('\\|' stays '\\|').
    Rows with a wrong number of columns (unescaped '|' or line break) are kept aside in 'broken'.
    """
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            with open(file_path, newline="", encoding=encoding) as f:
                reader = csv.reader(f, delimiter=delimiter, quotechar='"')
                header = [h.strip() for h in next(reader)]
                good, broken = [], []
                for row_number, row in enumerate(reader, 1):
                    if not row:
                        continue
                    row = join_escaped(row, delimiter)
                    if len(row) == len(header):
                        good.append([row_number] + row)
                    else:
                        broken.append({"Row": row_number, "Columns found": len(row),
                                       "Columns expected": len(header)})
            break
        except UnicodeDecodeError:
            continue
    return header, pd.DataFrame(good, columns=["_row"] + header), broken


# %%
# Common checks (run for all 10 files)
# ====================================
HIERARCHY_COLS = [f"producthierarchy_level{i}" for i in range(1, 8)]
BREADCRUMB_PATTERN = r"[^>]+( > [^>]+)*"          # 'A' or 'A > B > C' (one level is fine)
PRICE_COLUMNS = ["regular_price", "selling_price", "promotion_price", "price_was"]
PRICE_SHOW = ["regular_price", "selling_price", "promotion_price", "price_was",
              "percentage_discount", "promotion_description"]


def breadcrumb_parts(df):
    return col(df, "breadcrumb").apply(lambda t: [p.strip() for p in t.split(">")] if t else [])


def same_price(a_text, b_text):
    """True where two prices are equal as numbers (3.9 = 3.90). Both empty also counts as equal."""
    a, b = num(a_text), num(b_text)
    return (a.notna() & b.notna() & a.eq(b)) | (is_missing(a_text) & is_missing(b_text))


def has_zero_quantity(text):
    """True if a number in the text is zero. '1 000 ml' is read as 1000, '0,5 l' as 0.5."""
    if re.search(r"\d+\.\d+\.\d", text):
        return False
    for number in re.findall(r"\d+(?:[  ]\d{3})*(?:[.,]\d+)?", text):
        try:
            if float(number.replace(" ", "").replace(" ", "").replace(",", ".")) == 0:
                return True
        except ValueError:
            continue
    return False


def c_value_counts(df):
    """Value counts (information only), at the start of the report."""
    checks = []
    for field in ["instock", "competitor_name", "extraction_date", "currency", "organictype", "grammage_unit"]:
        if field in df.columns:
            checks.append({"text": field, "status": "info", "lines": value_count_lines(col(df, field))})
    requirement("Value counts", checks)


def c_file_name(file_name, s):
    """File name structure (case sensitive), country code, file type, today's date."""
    match = re.fullmatch(s["name_pattern"], file_name)
    parts = file_name.split("_")
    country = parts[1] if len(parts) > 1 else ""
    ftype = parts[2] if len(parts) > 2 else ""
    date_found = re.search(r"_(\d{8})\.", file_name)
    found_date = date_found.group(1) if date_found else "no date found"
    today = TODAY.strftime("%Y%m%d")
    requirement("File name validation", [
        ok("File name structure correct", "Wrong file name structure", bool(match),
           lines=[f"Expected: {s['name_example']}", f"Found   : {file_name}"]),
        ok(f"Country code {s['country']}", f"Wrong country code (expected {s['country']})",
           country == s["country"], lines=[f"Found: {country}"]),
        ok(f"File type {s['type_code']}", f"Wrong file type (expected {s['type_code']})",
           ftype == s["type_code"], lines=[f"Found: {ftype}"]),
        ok(f"File date is today ({today})", f"File date is not today (expected {today})",
           found_date == today, lines=[f"Found: {found_date}"]),
    ])


def c_delimiter(header, d):
    requirement("Delimiter validation", [
        ok(f'Delimiter "{d}"', f'Wrong delimiter (expected "{d}")', len(header) > 1),
    ])


def c_columns(header, expected):
    """Required columns present, no extra columns, correct order."""
    missing = [f for f in expected if f not in header]
    extra = [f for f in header if f not in expected]
    exp_common = [f for f in expected if f in header]
    act_common = [f for f in header if f in expected]
    order_lines = []
    if exp_common != act_common:
        i = next(i for i, (a, b) in enumerate(zip(exp_common, act_common)) if a != b)
        order_lines = [f"First difference at position {i + 1}: expected '{exp_common[i]}', found '{act_common[i]}'"]
    requirement("Required columns validation", [
        ok(f"All {len(expected)} required columns present", f"Missing columns found ({len(missing)})",
           not missing, lines=[f"Missing: {', '.join(missing)}"]),
        ok("No extra columns", f"Extra columns found ({len(extra)})", not extra, lines=[f"Extra: {', '.join(extra)}"]),
        ok("Column order correct", "Wrong column order", not order_lines, lines=order_lines),
    ])


def c_empty_columns(df, header, expected, empty_allowed):
    """
    Empty-allowed requirement list vs columns completely empty in the file.
    Missing = in the requirement list but has values in the file
    Extra   = completely empty in the file but not in the requirement list (issue)
    """
    file_empty = [c for c in header if is_missing(col(df, c)).all()]
    req_empty = [c for c in empty_allowed if c in header]
    missing = [c for c in req_empty if c not in file_empty]
    extra = [c for c in file_empty if c not in empty_allowed]
    lines = [f"Requirement empty columns: {len(req_empty)}", f"File empty columns: {len(file_empty)}",
             f"Missing: {missing}", f"Extra: {extra}"]
    requirement("Empty column validation", [
        {"text": "No unexpected empty columns" if not extra else f"Unexpected empty columns found ({len(extra)})",
         "status": "fail" if extra else "pass", "lines": lines},
    ])


def c_unique_id(df, s):
    uid = col(df, "unique_id")
    requirement("Unique ID validation", [
        typed(df, f"All unique_id filled and in correct format ({s['id_rule']})", first_issue(df, [
            ("Missing unique_id", is_missing(uid)),
            (f"Wrong unique_id format (expected {s['id_rule']})", ~uid.str.fullmatch(s["id_pattern"])),
        ]), ["unique_id"], "unique_id issues found"),
    ])


def c_duplicates(df):
    uid = col(df, "unique_id")
    requirement("Duplicate validation", [
        typed(df, "No duplicate unique_id or records", first_issue(df, [
            ("Duplicate record (all columns)", df.drop(columns="_row").duplicated(keep=False)),
            ("Duplicate unique_id", ~is_missing(uid) & uid.duplicated(keep=False)),
        ]), ["unique_id"], "Duplicates found"),
    ])


def c_product_unique_key(df):
    requirement("product_unique_key validation", [
        rows(df, "product_unique_key = unique_id + 'P'", "product_unique_key ≠ unique_id + 'P'",
             col(df, "product_unique_key").ne(col(df, "unique_id") + "P"), ["unique_id", "product_unique_key"]),
    ])


def c_pdp_url(df):
    url = col(df, "pdp_url")
    requirement("pdp_url validation", [
        typed(df, "All pdp_url filled, valid and unique", first_issue(df, [
            ("Missing pdp_url", is_missing(url)),
            ("Invalid pdp_url", ~valid_url(url)),
            ("Duplicate pdp_url", url.duplicated(keep=False)),
        ]), ["pdp_url"], "pdp_url issues found"),
    ])


def c_breadcrumb(df):
    """Breadcrumb format, producthierarchy_level1, and breadcrumb levels without hierarchy value."""
    crumb = df["breadcrumb"].fillna("").astype(str) if "breadcrumb" in df.columns else pd.Series("", index=df.index)
    empty = crumb.str.strip().eq("")
    requirement("Breadcrumb validation", [
        typed(df, "All breadcrumbs filled and in valid format ('A > B > C')", first_issue(df, [
            ("Missing breadcrumb", empty),
            ("Empty level ('> >')", crumb.str.contains(r">\s*>", regex=True)),
            ("Starts or ends with '>'", crumb.str.strip().str.match(r"^>|.*>$")),
            ("No space around '>'", crumb.str.contains(r"\S>|>\S", regex=True)),
            ("Invalid breadcrumb format", ~crumb.str.fullmatch(BREADCRUMB_PATTERN)),
        ]), ["breadcrumb"], "Breadcrumb issues found"),
    ])

    level1_missing = is_missing(col(df, "producthierarchy_level1"))
    issues = []
    for (idx, r), levels in zip(df.iterrows(), breadcrumb_parts(df)):
        for level_value, hierarchy_col in zip(levels, HIERARCHY_COLS):
            if hierarchy_col == "producthierarchy_level1" and level1_missing[idx]:
                continue                              # already reported as missing producthierarchy_level1
            if level_value and hierarchy_col in df.columns and str(r[hierarchy_col]).strip().lower() in ("", "nan", "none", "null"):
                issues.append({"Row": r["_row"], "pdp_url": str(r.get("pdp_url", ""))[:60],
                               "breadcrumb": r["breadcrumb"][:60], "missing_hierarchy": hierarchy_col,
                               "breadcrumb_value": level_value})
    requirement("Product hierarchy validation", [
        rows(df, "producthierarchy_level1 present in all rows", "Missing producthierarchy_level1", level1_missing),
        ok("Every breadcrumb level has its producthierarchy level",
           "Breadcrumb level present but producthierarchy level empty", not issues,
           total=len(issues), table=pd.DataFrame(issues).head(MAX_EXAMPLES) if issues else None),
    ])


def c_escape_characters(df, broken, s):
    """Unescaped '|', rows split by line breaks, \\n \\t \\r, and placeholder values like None / NA."""
    d = s["delimiter"]
    extra_cols = [b["Row"] for b in broken if b["Columns found"] > b["Columns expected"]]
    split_rows = [b["Row"] for b in broken if b["Columns found"] < b["Columns expected"]]

    def row_list(numbers):
        return [f"Rows: {', '.join(str(n) for n in numbers[:MAX_EXAMPLES])}" + (" ..." if len(numbers) > MAX_EXAMPLES else "")]

    def escape_issue(x):
        issue = pd.Series("", index=x.index)
        for name, found in [(f"Unescaped '{d}'", x.str.contains(r"(?<!\\)" + re.escape(d), regex=True))]:
            issue = issue.mask(issue.eq("") & found, name)
        return issue

    requirement("Unwanted and escape characters validation", [
        ok("No rows with extra columns", f"Rows with extra columns (unescaped '{d}')", not extra_cols,
           total=len(extra_cols), lines=row_list(extra_cols)),
        ok("No rows split by line breaks", "Rows split by line break", not split_rows,
           total=len(split_rows), lines=row_list(split_rows)),
        per_column(df, f"No unescaped '{d}' in values", f"Unescaped '{d}' found (should be '\\{d}')", escape_issue),
        per_column(df, "No None / Nil / NA / Not found / nan / null values",
                   "None / Nil / NA / Not found / nan / null values found (should be empty)",
                   lambda x: x.str.strip().str.lower().isin(PLACEHOLDERS)),
    ])


def c_whitespace(df):
    """Leading/trailing whitespace, double spaces, tab, new line / carriage return, control characters.
    ONE example per column (Column, Row, pdp_url)."""
    def space_issue(x):
        return first_issue(pd.DataFrame(index=x.index), [
            ("Leading/trailing whitespace", x.str.contains(r"^\s|\s$", regex=True)),
            ("Double spaces", x.str.contains(r" {2,}", regex=True)),
            ("Tab (\\t)", x.str.contains("\t", regex=False)),
            ("New line (\\n / \\r)", x.str.contains(r"[\r\n]", regex=True)),
            ("Control character", x.str.contains(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", regex=True)),
        ])
    requirement("Whitespace validation", [
        per_column(df, "No whitespace, double space, tab, new line or control character issues",
                   "Whitespace issues found", space_issue, show_value=False),
    ])


def c_images(df):
    """Missing image_url_1, and invalid URLs in EVERY image_url column (each column checked on its own)."""
    rules = [("Missing image_url_1", is_missing(col(df, "image_url_1")))]
    for name in [c for c in df.columns if re.fullmatch(r"image_url_\d+", c)]:
        url = col(df, name)
        rules.append((f"Invalid {name}", ~is_missing(url) & ~valid_url(url)))
    found = [(name, mask) for name, mask in rules if mask.any()]

    def table_for(name, mask):
        return example_table(df, mask, [] if name.startswith("Missing") else [name.split()[-1]])

    if not found:
        check = {"text": "image_url_1 present and all image URLs valid", "status": "pass"}
    elif len(found) == 1:
        name, mask = found[0]
        check = {"text": name, "status": "fail", "total": int(mask.sum()), "table": table_for(name, mask)}
    else:
        groups = [(name, int(mask.sum()), table_for(name, mask).head(1)) for name, mask in found]
        check = {"text": "Image URL issues found", "status": "fail",
                 "total": sum(n for _, n, _ in groups), "groups": groups}
    requirement("Image URL validation", [check])


def allowed_check(df, field, allowed):
    """Empty values + values outside the allowed list, one issue per row."""
    value = col(df, field)
    text = " / ".join(a if a else "(empty)" for a in allowed)
    rules = [] if "" in allowed else [(f"Empty {field}", is_missing(value))]
    rules.append((f"Non-empty {field}" if allowed == [""] else f"{field} not {text}", ~value.isin(allowed)))
    return typed(df, f"All {field} empty" if allowed == [""] else f"All values {text}",
                 first_issue(df, rules), [field], f"{field} issues found")


def c_date_and_competitor(df, s):
    allowed = [TODAY.strftime("%Y-%m-%d"), YESTERDAY.strftime("%Y-%m-%d")]
    date = col(df, "extraction_date")
    good = date.isin(allowed)
    requirement("extraction_date validation", [
        {"text": f"All dates today or yesterday ({allowed[0]} / {allowed[1]})" if good.all()
         else f"Dates other than today or yesterday found ({allowed[0]} / {allowed[1]})",
         "status": "pass" if good.all() else "fail", "lines": ["Values found:"] + value_count_lines(date)},
    ])
    requirement("competitor_name validation", [allowed_check(df, "competitor_name", [s["competitor_name"]])])


def c_stock_currency_organic(df, s):
    if s.get("instock") is not None:
        requirement("instock validation", [allowed_check(df, "instock", s["instock"])])
    if s.get("currency"):
        requirement("currency validation", [allowed_check(df, "currency", [s["currency"]])])
    if s.get("organictype"):
        requirement("organictype validation", [allowed_check(df, "organictype", ["Organic", "Non-Organic"])])


def c_site_uom(df, s, empty_allowed):
    uom = col(df, "site_shown_uom")
    rules = []
    if "site_shown_uom" not in empty_allowed:
        rules.append(("Missing site_shown_uom", is_missing(uom)))
    rules.append(("Two decimal points in site_shown_uom", uom.str.contains(r"\d+\.\d+\.\d", regex=True)))
    if not s.get("uom_is_product_name"):
        rules.append(("Zero in site_shown_uom", uom.apply(has_zero_quantity)))
    requirement("site_shown_uom validation", [
        ok("site_shown_uom column present", "site_shown_uom column missing", "site_shown_uom" in df.columns),
        typed(df, "site_shown_uom filled, no zero, no two decimal points", first_issue(df, rules),
              ["site_shown_uom"], "site_shown_uom issues found"),
    ])


def c_grammage(df, s, empty_allowed):
    unit, qty = col(df, "grammage_unit"), col(df, "grammage_quantity")
    unit_rules = []
    if "grammage_unit" not in empty_allowed:
        unit_rules.append(("Empty grammage_unit", is_missing(unit)))
    unit_rules.append(("Dot in grammage_unit", unit.str.contains(".", regex=False)))
    if s.get("valid_units"):
        unit_rules.append((f"Invalid unit (valid: {', '.join(s['valid_units'])})", ~is_missing(unit) & ~unit.isin(s["valid_units"])))
    requirement("grammage_unit validation", [
        typed(df, "grammage_unit filled and valid", first_issue(df, unit_rules), ["grammage_unit"], "grammage_unit issues found"),
    ])

    filled = ~is_missing(qty)
    parts = qty.str.split(r"\s?[xX]\s?", regex=True)
    qty_rules = []
    if "grammage_quantity" not in empty_allowed:
        qty_rules.append(("Empty grammage_quantity", ~filled))
    qty_rules += [
        ("Comma (use a dot)", qty.str.contains(",", regex=False)),
        ("Two decimal points", parts.apply(lambda p: any(x.count(".") > 1 for x in p))),
        ("Dot at the end (e.g. '225.')", qty.str.endswith(".")),
        ("Letters or symbols", qty.str.contains(r"[^0-9.\sxX]", regex=True)),
        ("Leading 0 (e.g. '02')", parts.apply(lambda p: any(re.fullmatch(r"0\d+", x) for x in p))),
        ("Zero quantity", parts.apply(lambda p: any(re.fullmatch(r"0+(\.0+)?", x) for x in p))),
    ]
    if s.get("only_1x"):      # Denner: only one 'x' allowed (2.5 x 8 is fine, 1x8x7 is not)
        qty_rules.append(("More than one 'x' (e.g. '1x8x7', only the first 'x' part should be taken)",
                          qty.str.count(r"[xX]").gt(1)))
    qty_rules.append(("Wrong format (allowed: 225, 22.5, 8x330, 6 x 110, 2.5 x 8)",
                      filled & ~qty.str.fullmatch(r"\d+(\.\d+)?(\s?[xX]\s?\d+(\.\d+)?)?")))
    requirement("grammage_quantity validation", [
        typed(df, "grammage_quantity filled and in valid format", first_issue(df, qty_rules),
              ["grammage_quantity"], "grammage_quantity issues found"),
    ])


def price_value_issue(df, field, s, empty_allowed):
    """One issue per row for the value of one price column."""
    text = col(df, field)
    filled = ~is_missing(text)
    rules = []
    if field in ("regular_price", "selling_price") and field not in empty_allowed and field not in s.get("price_empty_ok", []):
        rules.append((f"Empty {field}", ~filled))
    rules += [
        ("Comma (use a dot)", text.str.contains(",", regex=False)),
        ("Two decimal points", text.str.count(r"\.").gt(1)),
        ("Letters or symbols", text.str.contains(r"[^0-9.,\-]", regex=True)),
        ("Invalid number format (e.g. '.5', '5.')", filled & ~text.str.fullmatch(r"-?" + NUMBER)),
        ("Negative value", num(text).lt(0)),
    ]
    if field != "price_was" and field not in s.get("zero_ok", []):
        rules.append(("Zero value", num(text).eq(0)))
    if field != "price_was":
        rules.append(("Leading 0 (e.g. 01.99)", text.str.match(r"0\d")))
    if field in s.get("two_decimals", []):
        rules.append(("Not 2 decimals (e.g. 1.9)", filled & ~text.str.fullmatch(r"\d+\.\d{2}")))
    return first_issue(df, rules)


def c_prices(df, s, empty_allowed):
    """Value checks for each price column (one issue per row). Returns rows with an invalid price."""
    invalid = pd.Series(False, index=df.index)
    for field in PRICE_COLUMNS:
        if field not in df.columns:
            continue
        issue = price_value_issue(df, field, s, empty_allowed)
        invalid |= issue.ne("") & ~issue.str.startswith("Empty") & ~issue.str.startswith("Not 2") & \
            ~issue.str.startswith("Zero") & ~issue.str.startswith("Leading")
        requirement(f"{field} validation", [typed(df, f"All {field} values valid", issue, [field], f"{field} issues found")])

    if "price_per_unit" in df.columns:
        ppu = col(df, "price_per_unit")
        rules = [("Double ',' or '.' (e.g. '1,,50', '1..50')", ppu.str.contains(r"[.,]{2,}", regex=True)),
                 ("Number with two decimal points (e.g. '1.2.50')", ppu.str.contains(r"\d+[.,]\d+[.,]\d", regex=True))]
        if s.get("ppu_no_comma"):
            rules.append(("Comma (use a dot)", ppu.str.contains(",", regex=False)))
        requirement("price_per_unit validation", [
            typed(df, "All price_per_unit values valid", first_issue(df, rules), ["price_per_unit"], "price_per_unit issues found")])
    return invalid


def common_price_rules(df, s, empty_allowed):
    """Price comparison and promotion rules used by all files (each row gets one issue)."""
    reg_t, sell_t, promo_t, was_t = (col(df, c) for c in PRICE_COLUMNS)
    reg, sell, promo = num(reg_t), num(sell_t), num(promo_t)
    desc = col(df, "promotion_description")
    on_promo = ~is_missing(desc)
    disc = ~is_missing(col(df, "percentage_discount"))
    no_promo_price_needed = desc.str.contains(s["promo_price_empty_ok"], case=False, regex=True) \
        if s.get("promo_price_empty_ok") else pd.Series(False, index=df.index)
    rules = [
        ("regular_price < selling_price", reg.lt(sell)),
        ("promotion_price > selling_price", promo.gt(sell)),
        ("promotion_price > regular_price", promo.gt(reg)),
        ("percentage_discount present, promotion_description missing", disc & ~on_promo),
        ("promotion_description has a % value, percentage_discount missing",
         desc.str.contains(r"\d+(?:[.,]\d+)?\s?%", regex=True) & ~disc),
        ("promotion_description present, promotion_price missing",
         on_promo & is_missing(promo_t) & ~no_promo_price_needed),
    ]
    # price_was: promotion present + two prices (regular ≠ selling) -> price_was must be filled
    two_prices = ~is_missing(reg_t) & ~is_missing(sell_t) & ~same_price(reg_t, sell_t)
    was_rule = on_promo & two_prices & is_missing(was_t)
    if s.get("price_was_exempt"):                     # rows that follow their own price_was rule (e.g. Coop HIT, Fleisch & Fisch)
        was_rule &= ~s["price_was_exempt"](df)
    rules.append(("Promotion with two prices (regular ≠ selling), price_was empty", was_rule))
    return rules


def c_price_rules(df, rules, invalid, info=()):
    """ONE requirement for all price and promotion rules (common + file-specific)."""
    rules = [(name, mask & ~invalid) for name, mask in rules]     # invalid prices are already reported above
    requirement("Price and promotion rules validation",
                [typed(df, "All price and promotion rules followed", first_issue(df, rules), PRICE_SHOW,
                       "Price / promotion issues found")] + list(info))


def c_missing_values(df):
    """Missing value count for every column that has at least one (information only, end of report)."""
    skip = [f"producthierarchy_level{i}" for i in range(2, 8)] + [f"image_url_{i}" for i in range(2, 7)]
    counts = [{"Column Name": n, "Missing Values": int(is_missing(col(df, n)).sum())}
              for n in df.columns.drop("_row") if n not in skip]
    counts = [c for c in counts if c["Missing Values"] > 0]
    requirement("Missing values summary", [
        {"text": "Missing values count" if counts else "No missing values in any column",
         "status": "info", "table": pd.DataFrame(counts) if counts else None},
    ])


# %%
# File-specific checks
# ====================
# Every function:
#   - writes the file's own non-price requirements
#   - returns (price_rules, info_items); price rules are merged into "Price and promotion rules validation"

def prices(df):
    """Price columns as text and as numbers."""
    t = {c: col(df, c) for c in PRICE_COLUMNS}
    n = {c: num(t[c]) for c in PRICE_COLUMNS}
    return t, n


def promo_info(df):
    desc = col(df, "promotion_description")
    return desc, ~is_missing(desc), ~is_missing(col(df, "promotion_valid_from")) & ~is_missing(col(df, "promotion_valid_upto"))


def file_names_empty(df):
    """file_name_1 to file_name_6 must be empty (client requirement 2025-05-29)."""
    rules = [(f"{n} not empty (should be empty)", ~is_missing(col(df, n))) for n in [f"file_name_{i}" for i in range(1, 7)]]
    requirement("file_name fields validation", [typed(df, "All file_name fields empty", first_issue(df, rules), [],
                                                       "file_name fields not empty")])


# ---------- AT DM ----------
AT_DM_UOM_RULES = [
    (r"Teebeutel|Beutel|\bBtl\b", "btl", "Teebeutel / Beutel / Btl"),
    (r"Portion Packung|\bANW\b", "stuck", "Portion Packung / ANW"),
    (r"\bwg\b|Waschg[äa]nge", "wg", "wg / Waschgänge"),
]


def at_dm_specific(df):
    # breadcrumb level N = producthierarchy_levelN (only for the levels the breadcrumb has)
    parts = breadcrumb_parts(df)
    rules = []
    crumb_values = {}
    for i in range(1, 8):
        name = f"producthierarchy_level{i}"
        level = parts.apply(lambda p: p[i - 1] if len(p) >= i else "")
        crumb_values[i] = level
        rules.append((f"Breadcrumb level {i} ≠ {name}", level.ne("") & ~is_missing(col(df, name)) & level.ne(col(df, name))))
    issue = first_issue(df, rules)
    level_no = issue.str.extract(r"level (\d)")[0]
    shown = df.assign(breadcrumb_value=[crumb_values[int(n)][i] if isinstance(n, str) else "" for i, n in zip(df.index, level_no)],
                      hierarchy_value=[df.at[i, f"producthierarchy_level{n}"] if isinstance(n, str) else "" for i, n in zip(df.index, level_no)])
    requirement("Breadcrumb and product hierarchy matching validation", [
        typed(shown, "Every breadcrumb level = its producthierarchy level", issue, ["breadcrumb_value", "hierarchy_value"],
              "Breadcrumb / hierarchy mismatches found")])

    # site_shown_uom keywords -> grammage_unit and grammage_quantity
    uom, unit = col(df, "site_shown_uom"), col(df, "grammage_unit").str.lower()
    qty = num(col(df, "grammage_quantity"))
    rules = []
    for keyword, unit_needed, label in AT_DM_UOM_RULES:
        has = uom.str.contains(keyword, case=False, regex=True)
        before = uom.str.extract(rf"(\d+(?:[.,]\d+)?)\s*(?:{keyword})", flags=re.I)[0]
        first = uom.str.extract(r"(\d+(?:[.,]\d+)?)")[0]
        site_number = pd.to_numeric(before.fillna(first).str.replace(",", "."), errors="coerce")
        rules.append((f"{label}: unit is not '{unit_needed}'", has & unit.ne(unit_needed)))
        rules.append((f"{label}: quantity does not match site", has & site_number.notna() & qty.ne(site_number)))
    requirement("site_shown_uom keywords validation (btl / stuck / wg)", [
        typed(df, "Keyword rules followed", first_issue(df, rules), ["site_shown_uom", "grammage_unit", "grammage_quantity"],
              "Keyword rule issues found")])

    t, n = prices(df)
    desc, on_promo, has_dates = promo_info(df)
    return [
        ("regular_price ≠ price_was", n["regular_price"].notna() & n["price_was"].notna() & n["regular_price"].ne(n["price_was"])),
        ("Promotion row: promotion_price ≠ selling_price", on_promo & n["promotion_price"].notna() & n["promotion_price"].ne(n["selling_price"])),
        ("Promotion row: regular = selling = promotion price",
         on_promo & n["regular_price"].eq(n["selling_price"]) & n["selling_price"].eq(n["promotion_price"])),
        ("Promotion row: promotion dates missing", on_promo & ~has_dates),
    ], []


# ---------- AT Billa ----------
def at_billa_specific(df):
    t, n = prices(df)
    desc, on_promo, has_dates = promo_info(df)
    aktion_only, aktion_two = desc.eq("AKTION"), desc.str.endswith(", AKTION")
    return [
        ("Wrong AKTION text (expected 'AKTION' or '..., AKTION')",
         desc.str.contains("aktion", case=False) & ~aktion_only & ~aktion_two),
        ("'AKTION' single price: regular_price not empty", aktion_only & ~is_missing(t["regular_price"])),
        ("', AKTION' two prices: regular_price missing", aktion_two & is_missing(t["regular_price"])),
        ("Missing regular_price (not an 'AKTION' single price row)", is_missing(t["regular_price"]) & ~aktion_only),
        ("Promotion row: promotion_price ≠ selling_price", on_promo & n["promotion_price"].notna() & n["promotion_price"].ne(n["selling_price"])),
        ("Promotion row: regular = selling = promotion price",
         on_promo & n["regular_price"].eq(n["selling_price"]) & n["selling_price"].eq(n["promotion_price"])),
        ("Promotion row: promotion dates missing", on_promo & ~has_dates),
    ], []


# ---------- AT Spar ----------
def at_spar_specific(df):
    t, n = prices(df)
    desc, on_promo, _ = promo_info(df)
    return [
        ("regular_price present, selling_price missing (single price goes to selling_price)",
         ~is_missing(t["regular_price"]) & is_missing(t["selling_price"])),
        ("promotion_description on single price row (should be empty)", on_promo & is_missing(t["regular_price"])),
        ("Promotion row: promotion_price ≠ selling_price", on_promo & ~same_price(t["promotion_price"], t["selling_price"])),
        ("Promotion row: price_was filled but ≠ regular_price",
         on_promo & ~is_missing(t["price_was"]) & ~same_price(t["price_was"], t["regular_price"])),
    ], []


# ---------- SI Mercator ----------
def nutrition_has_empty_parts(text):
    """True if nutritional_information is a dict with an empty key or value."""
    if not text or text.lower() in ("none", "null", "nan"):
        return False
    data = None
    for parse in (json.loads, ast.literal_eval):
        try:
            data = parse(text)
            break
        except (ValueError, SyntaxError):
            continue
    if not isinstance(data, dict):
        return False

    def empty(v):
        return v is None or (isinstance(v, (dict, list)) and not v) or str(v).strip().lower() in ("", "none", "null", "nan", "-")

    def walk(d):
        return any(empty(k) or empty(v) or (isinstance(v, dict) and walk(v)) for k, v in d.items())

    return walk(data)


def si_mercator_specific(df):
    file_names_empty(df)
    requirement("nutritional_information validation", [
        rows(df, "No empty keys or values in nutritional_information", "Empty keys or values in nutritional_information",
             col(df, "nutritional_information").apply(nutrition_has_empty_parts), ["nutritional_information"])])
    t, n = prices(df)
    desc = col(df, "promotion_description")
    znizano = desc.str.contains("znižano", case=False, regex=False)       # also matches 'Trajno znižano'
    pika = desc.str.contains("pika", case=False, regex=False)
    two_prices = n["regular_price"].notna() & n["selling_price"].notna() & n["regular_price"].ne(n["selling_price"])
    return [
        ("Znižano: promotion_price not empty", znizano & ~is_missing(t["promotion_price"])),
        ("Znižano: regular_price ≠ selling_price", znizano & ~same_price(t["regular_price"], t["selling_price"])),
        ("Znižano: price_was not empty", znizano & ~is_missing(t["price_was"])),
        ("Pika: promotion_price not empty", pika & ~is_missing(t["promotion_price"])),
        ("Pika: regular_price ≠ selling_price", pika & ~same_price(t["regular_price"], t["selling_price"])),
        ("Single price not in regular_price", is_missing(t["regular_price"]) & ~is_missing(t["selling_price"])),
        ("Two prices: price_was filled but ≠ regular_price",
         two_prices & ~znizano & ~pika & ~is_missing(t["price_was"]) & ~same_price(t["price_was"], t["regular_price"])),
    ], []


# ---------- CH Coop ----------
def is_fresh_meat(df):
    """'Fleisch & Fisch' at producthierarchy_level3 only,
    except the sub-category 'Charcuterie & Wurstwaren' at producthierarchy_level4."""
    level3 = col(df, "producthierarchy_level3").str.lower().eq("fleisch & fisch")
    excluded = col(df, "producthierarchy_level4").str.lower().eq("charcuterie & wurstwaren")
    return level3 & ~excluded


def read_price_per_unit(text):
    """
    Split price_per_unit into price, quantity and unit.
    '2.35/100g' -> (2.35, 100, 'g')   'CHF 1.99 / kg' -> (1.99, 1, 'kg')   '3.50 pro 100 g' -> (3.5, 100, 'g')
    """
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:/|pro|per|je)\s*(\d+(?:[.,]\d+)?)?\s*([A-Za-zÄÖÜäöü]+)", text)
    if not m:
        return None, None, ""
    price = float(m.group(1).replace(",", "."))
    qty = float(m.group(2).replace(",", ".")) if m.group(2) else 1.0
    return price, qty, m.group(3).lower()


# same unit written in different ways (short form on site vs full word in file)
UNIT_ALIASES = {"st": "stück", "stk": "stück", "stück": "stück", "stueck": "stück", "stuck": "stück",
                "pce": "stück", "pc": "stück", "pcs": "stück", "piece": "stück", "pieces": "stück",
                "gr": "g", "gramm": "g", "kilo": "kg", "lt": "l", "liter": "l", "litre": "l"}


def same_unit(unit):
    """'ST' / 'Stk' / 'stück' -> 'stück'; 'gr' -> 'g'; other units only lower-cased."""
    unit = str(unit).strip().lower()
    return UNIT_ALIASES.get(unit, unit)


def same_uom(text):
    """'1ST' -> '1stück', '100 g' -> '100g' (number + unit in one form)."""
    m = re.fullmatch(r"(\d+(?:[.,]\d+)?)?\s*([A-Za-zÄÖÜäöü]+)", str(text).strip())
    if not m:
        return str(text).strip().lower()
    return (m.group(1) or "") + same_unit(m.group(2))


def ch_coop_fresh_meat(df, fresh):
    """
    Fleisch & Fisch (level 3, not Charcuterie & Wurstwaren at level 4):
      site_shown_uom, grammage_quantity, grammage_unit, regular_price, selling_price taken from price_per_unit,
      promotion_price also from price_per_unit when on promotion.
      price_was: promotion + two prices (regular ≠ selling) -> price_was = regular_price
                 (empty price_was here is reported by the common price_was rule); otherwise price_was empty.
      Units written differently are the same: ST = Stk = stück, gr = g, lt = l.
    """
    ppu = col(df, "price_per_unit")
    parsed = ppu.apply(read_price_per_unit)
    ppu_price = pd.to_numeric(parsed.str[0], errors="coerce")
    ppu_qty = pd.to_numeric(parsed.str[1], errors="coerce")
    ppu_unit = parsed.str[2].fillna("").map(same_unit)
    t, n = prices(df)
    on_promo = ~is_missing(col(df, "promotion_description"))
    qty = pd.to_numeric(col(df, "grammage_quantity").str.replace(",", "."), errors="coerce")
    unit = col(df, "grammage_unit").map(same_unit)
    uom = col(df, "site_shown_uom").map(same_uom)
    ppu_uom = (ppu_qty.map(lambda q: "" if pd.isna(q) or q == 1 else f"{q:g}") + ppu_unit)
    readable = ppu_price.notna()
    two_prices = ~is_missing(t["regular_price"]) & ~is_missing(t["selling_price"]) \
        & ~same_price(t["regular_price"], t["selling_price"])
    promo_two = on_promo & two_prices
    was_filled = ~is_missing(t["price_was"])

    def ne(a, b):
        return readable & a.notna() & b.notna() & a.round(2).ne(b.round(2))

    rules = [
        ("price_per_unit missing", is_missing(ppu)),
        ("price_per_unit not readable (no price / unit found)", ~is_missing(ppu) & ~readable),
        ("selling_price not taken from price_per_unit", ne(n["selling_price"], ppu_price)),
        ("Promotion row: promotion_price not taken from price_per_unit", on_promo & ne(n["promotion_price"], ppu_price)),
        ("regular_price not taken from price_per_unit", ~on_promo & ne(n["regular_price"], ppu_price)),
        ("grammage_quantity not taken from price_per_unit", ne(qty, ppu_qty)),
        ("grammage_unit not taken from price_per_unit", readable & unit.ne(ppu_unit)),
        ("site_shown_uom not taken from price_per_unit", readable & uom.ne(ppu_uom) & uom.ne("1" + ppu_uom)),
        ("No promotion / single price: price_was not empty", ~promo_two & was_filled),
        ("Promotion two prices: price_was ≠ regular_price",
         promo_two & was_filled & ~same_price(t["price_was"], t["regular_price"])),
    ]
    rules = [(name, fresh & mask) for name, mask in rules]
    requirement("Fleisch & Fisch (price_per_unit) validation", [
        {"text": f"Fleisch & Fisch products at level 3 (without Charcuterie & Wurstwaren): {int(fresh.sum()):,}",
         "status": "info"},
        typed(df, "All Fleisch & Fisch fields taken from price_per_unit, price_was correct", first_issue(df, rules),
              ["price_per_unit", "site_shown_uom", "grammage_quantity", "grammage_unit",
               "regular_price", "selling_price", "promotion_price", "price_was"], "Fleisch & Fisch issues found"),
    ])


def coop_price_was_exempt(df):
    """Coop HIT rows have their own price_was rule (HIT validation)."""
    return col(df, "promotion_description").str.upper().eq("HIT") & ~is_fresh_meat(df)


def ch_coop_specific(df):
    """
    HIT rule:
      single price (site regular = selling) -> selling_price = promotion_price, regular_price and price_was empty
      otherwise (two prices)                -> promotion_price = selling_price, price_was = regular_price
    Other rows with two different prices    -> promotion_price = selling_price, price_was = regular_price
    Fleisch & Fisch rows follow their own rule (price_per_unit) and are not checked by the rules below.
    """
    fresh = is_fresh_meat(df)
    ch_coop_fresh_meat(df, fresh)
    t, n = prices(df)
    hit = col(df, "promotion_description").str.upper().eq("HIT") & ~fresh
    has_reg = ~is_missing(t["regular_price"])
    reg_eq_sell = same_price(t["regular_price"], t["selling_price"])
    promo_eq_sell = same_price(t["promotion_price"], t["selling_price"])
    was_empty = is_missing(t["price_was"])
    show = ["regular_price", "selling_price", "promotion_price", "price_was", "promotion_description"]

    requirement("HIT validation", [
        # condition 1
        rows(df, "HIT: no row with regular_price = selling_price",
             "HIT: regular_price = selling_price (single price: regular_price and price_was should be empty)",
             hit & has_reg & reg_eq_sell, show),
        # condition 2
        rows(df, "HIT two prices: price_was filled",
             "HIT two prices: selling_price = promotion_price ≠ regular_price, but price_was empty (should be regular_price)",
             hit & has_reg & ~reg_eq_sell & promo_eq_sell & was_empty, show),
        # other HIT checks
        rows(df, "HIT single price: promotion_price = selling_price", "HIT single price: promotion_price ≠ selling_price",
             hit & ~has_reg & ~promo_eq_sell, show),
        rows(df, "HIT single price: price_was empty", "HIT single price: price_was not empty",
             hit & ~has_reg & ~was_empty, show),
        rows(df, "HIT two prices: promotion_price = selling_price", "HIT two prices: promotion_price ≠ selling_price",
             hit & has_reg & ~reg_eq_sell & ~promo_eq_sell, show),
        rows(df, "HIT two prices: price_was = regular_price", "HIT two prices: price_was filled but ≠ regular_price",
             hit & has_reg & ~reg_eq_sell & ~was_empty & ~same_price(t["price_was"], t["regular_price"]), show),
    ])

    two = has_reg & ~reg_eq_sell
    other = ~hit & ~fresh
    return [
        ("Two prices: promotion_price ≠ selling_price", other & two & ~promo_eq_sell),
        ("Two prices: price_was filled but ≠ regular_price",
         other & two & ~is_missing(t["price_was"]) & ~same_price(t["price_was"], t["regular_price"])),
    ], []


# ---------- CH Denner ----------
def ch_denner_specific(df):
    file_names_empty(df)
    name, brand = col(df, "product_name"), col(df, "brand")
    denner = name.str.split().str[0].str.lower().eq("denner")
    requirement("brand validation", [
        typed(df, "Brand rules followed", first_issue(df, [
            ("Product name starts with 'Denner' but brand is not 'Denner'", denner & brand.ne("Denner")),
            ("Other product: brand is not 'Manufacturer Brand'", ~denner & brand.ne("Manufacturer Brand")),
        ]), ["product_name", "brand"], "Brand issues found")])
    t, n = prices(df)
    return [("Product without price (should be excluded)", is_missing(t["regular_price"]) & is_missing(t["selling_price"]))], []


# ---------- CH Lidl ----------
DATE_FORMATS = ["%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y"]


def is_valid_date(text):
    """True if the date can be read in one of the formats used on the sites (e.g. 2026-11-05 or 5.11.2026)."""
    for f in DATE_FORMATS:
        try:
            datetime.strptime(text, f)
            return True
        except ValueError:
            continue
    return False


def ch_lidl_specific(df):
    file_names_empty(df)
    rules = []
    for field in ["promotion_valid_from", "promotion_valid_upto", "price_valid_from"]:
        v = col(df, field)
        rules.append((f"Invalid date in {field}", ~is_missing(v) & ~v.apply(is_valid_date)))
    rules.append(("price_valid_from ≠ promotion_valid_from", col(df, "price_valid_from").ne(col(df, "promotion_valid_from"))))
    requirement("Promotion and price dates validation", [
        typed(df, "All dates valid and price_valid_from = promotion_valid_from", first_issue(df, rules),
              ["promotion_valid_from", "promotion_valid_upto", "price_valid_from"], "Date issues found")])
    requirement("percentage_discount validation", [
        rows(df, "No % or - symbol in percentage_discount", "% or - symbol in percentage_discount (should be removed)",
             col(df, "percentage_discount").str.contains(r"[%\-]", regex=True), ["percentage_discount"])])
    t, n = prices(df)
    two = ~is_missing(t["regular_price"]) & ~same_price(t["regular_price"], t["selling_price"])
    return [
        ("Two prices: promotion_price ≠ selling_price", two & ~same_price(t["promotion_price"], t["selling_price"])),
        ("price_was filled but ≠ regular_price", ~is_missing(t["price_was"]) & ~same_price(t["price_was"], t["regular_price"])),
    ], []


# ---------- CH Migros ----------
# dimensions = L x B x H: exactly 3 numbers joined by "x" (or "×"), unit optional
# valid: 30 x 20 x 10 | 30x20x10 cm | 30 cm x 20 cm x 10 cm | 30.5 x 20,5 x 10 mm
DIM_VALUE = r"\d+(?:[.,]\d+)?(?:\s*[A-Za-z]+)?"
DIMENSION_FORMAT = rf"{DIM_VALUE}\s*[xX×]\s*{DIM_VALUE}\s*[xX×]\s*{DIM_VALUE}"


def is_dict_text(text):
    for parse in (json.loads, ast.literal_eval):
        try:
            return isinstance(parse(text), dict)
        except (ValueError, SyntaxError):
            continue
    return False


def ch_migros_specific(df):
    dims, variants = col(df, "dimensions"), col(df, "variants")
    filled = ~is_missing(dims)
    requirement("dimensions validation (L x B x H)", [
        {"text": f"Rows with dimensions: {int(filled.sum())}", "status": "info"},
        rows(df, "All dimensions in L x B x H format (3 values)",
             "Dimensions not in L x B x H format (3 values needed)",
             filled & ~dims.str.strip().str.fullmatch(DIMENSION_FORMAT), ["dimensions"])])
    requirement("variants validation", [
        rows(df, "All variants in dict format", "variants not in dict format",
             ~is_missing(variants) & ~variants.apply(is_dict_text), ["variants"])])
    t, n = prices(df)
    two = ~is_missing(t["regular_price"]) & ~same_price(t["regular_price"], t["selling_price"])
    return [("Two prices: promotion_price ≠ selling_price", two & ~same_price(t["promotion_price"], t["selling_price"]))], []


# %%
# Requirement lists (field order and empty-allowed fields)
# ========================================================
FIELDS = to_list(
    "unique_id,competitor_name,store_name,store_addressline1,store_addressline2,store_suburb,store_state,"
    "store_postcode,store_addressid,extraction_date,product_name,brand,brand_type,grammage_quantity,"
    "grammage_unit,drained_weight,producthierarchy_level1,producthierarchy_level2,producthierarchy_level3,"
    "producthierarchy_level4,producthierarchy_level5,producthierarchy_level6,producthierarchy_level7,"
    "regular_price,selling_price,price_was,promotion_price,promotion_valid_from,promotion_valid_upto,"
    "promotion_type,percentage_discount,promotion_description,package_sizeof_sellingprice,"
    "per_unit_sizedescription,price_valid_from,price_per_unit,multi_buy_item_count,"
    "multi_buy_items_price_total,currency,breadcrumb,pdp_url,variants,product_description,instructions,"
    "storage_instructions,preparationinstructions,instructionforuse,country_of_origin,allergens,"
    "age_of_the_product,age_recommendations,flavour,nutritions,nutritional_information,vitamins,labelling,"
    "grade,region,packaging,receipies,processed_food,barcode,frozen,chilled,organictype,cooking_part,"
    "handmade,max_heating_temperature,special_information,label_information,dimensions,"
    "special_nutrition_purpose,feeding_recommendation,warranty,color,model_number,material,usp,"
    "dosage_recommendation,tasting_note,food_preservation,size,rating,review,file_name_1,image_url_1,"
    "file_name_2,image_url_2,file_name_3,image_url_3,file_name_4,image_url_4,file_name_5,image_url_5,"
    "file_name_6,image_url_6,competitor_product_key,fit_guide,occasion,material_composition,style,"
    "care_instructions,heel_type,heel_height,upc,features,dietary_lifestyle,manufacturer_address,"
    "importer_address,distributor_address,vinification_details,recycling_information,return_address,"
    "alchol_by_volume,beer_deg,netcontent,netweight,site_shown_uom,ingredients,random_weight_flag,instock,"
    "promo_limit,product_unique_key,multibuy_items_pricesingle,perfect_match,servings_per_pack,warning,"
    "suitable_for,standard_drinks,environmental,grape_variety,retail_limit")

EMPTY = {
    "AT_DM": to_list(
        "age_of_the_product,alchol_by_volume,beer_deg,brand_type,care_instructions,chilled,competitor_product_key,"
        "cooking_part,dietary_lifestyle,dimensions,distributor_address,dosage_recommendation,environmental,fit_guide,"
        "food_preservation,frozen,grade,grape_variety,handmade,heel_height,heel_type,importer_address,"
        "manufacturer_address,material_composition,max_heating_temperature,model_number,multi_buy_item_count,"
        "multi_buy_items_price_total,multibuy_items_pricesingle,netcontent,netweight,occasion,"
        "package_sizeof_sellingprice,per_unit_sizedescription,percentage_discount,perfect_match,processed_food,"
        "promo_limit,promotion_description,promotion_type,promotion_valid_upto,random_weight_flag,receipies,"
        "recycling_information,region,return_address,servings_per_pack,size,special_nutrition_purpose,"
        "standard_drinks,store_addressid,store_addressline1,store_addressline2,store_name,store_postcode,"
        "store_state,store_suburb,style,suitable_for,upc,usp,vinification_details,warranty,producthierarchy_level7,"
        "producthierarchy_level6,file_name_1,file_name_2,file_name_3,file_name_4,file_name_5,file_name_6"),
    "AT_BILLA": to_list(
        "age_recommendations,barcode,beer_deg,brand_type,care_instructions,color,competitor_product_key,cooking_part,"
        "dietary_lifestyle,distributor_address,dosage_recommendation,environmental,features,feeding_recommendation,"
        "fit_guide,flavour,food_preservation,grade,grape_variety,handmade,heel_height,heel_type,importer_address,"
        "material,material_composition,max_heating_temperature,model_number,multi_buy_item_count,"
        "multi_buy_items_price_total,multibuy_items_pricesingle,netweight,nutritions,occasion,"
        "package_sizeof_sellingprice,per_unit_sizedescription,percentage_discount,perfect_match,"
        "preparationinstructions,price_valid_from,processed_food,promo_limit,promotion_type,promotion_valid_from,"
        "promotion_valid_upto,random_weight_flag,rating,receipies,recycling_information,region,return_address,review,"
        "servings_per_pack,size,special_nutrition_purpose,standard_drinks,store_addressid,store_addressline1,"
        "store_addressline2,store_name,store_postcode,store_state,store_suburb,style,suitable_for,tasting_note,upc,"
        "usp,variants,vinification_details,vitamins,warning,warranty,labelling,chilled,frozen,"
        "producthierarchy_level6,producthierarchy_level7,retail_limit,file_name_1,file_name_2,file_name_3,"
        "file_name_4,file_name_5,file_name_6"),
    "AT_SPAR": to_list(
        "store_name,store_addressline1,store_addressline2,store_suburb,store_state,store_postcode,store_addressid,"
        "brand_type,drained_weight,producthierarchy_level7,promotion_valid_from,promotion_valid_upto,promotion_type,"
        "percentage_discount,package_sizeof_sellingprice,per_unit_sizedescription,price_valid_from,"
        "multi_buy_item_count,multi_buy_items_price_total,variants,instructions,age_of_the_product,"
        "age_recommendations,flavour,nutritions,vitamins,labelling,grade,region,packaging,receipies,processed_food,"
        "barcode,frozen,chilled,cooking_part,handmade,max_heating_temperature,special_information,label_information,"
        "dimensions,special_nutrition_purpose,feeding_recommendation,warranty,color,model_number,material,usp,"
        "dosage_recommendation,food_preservation,size,rating,review,file_name_1,file_name_2,file_name_3,file_name_4,"
        "file_name_5,file_name_6,competitor_product_key,fit_guide,occasion,material_composition,style,"
        "care_instructions,heel_type,heel_height,upc,dietary_lifestyle,manufacturer_address,importer_address,"
        "distributor_address,vinification_details,recycling_information,return_address,beer_deg,netcontent,"
        "netweight,random_weight_flag,instock,promo_limit,multibuy_items_pricesingle,perfect_match,"
        "servings_per_pack,warning,suitable_for,standard_drinks,environmental,retail_limit"),
    "SI_DM": to_list(
        "warranty,random_weight_flag,multibuy_items_pricesingle,perfect_match,servings_per_pack,"
        "special_nutrition_purpose,cooking_part,handmade,max_heating_temperature,receipies,processed_food,frozen,"
        "chilled,grade,region,multi_buy_item_count,multi_buy_items_price_total,promotion_valid_upto,promotion_type,"
        "percentage_discount,promotion_description,package_sizeof_sellingprice,per_unit_sizedescription,brand_type,"
        "drained_weight,store_name,store_addressline1,store_addressline2,store_suburb,store_state,store_postcode,"
        "store_addressid,model_number,usp,dosage_recommendation,food_preservation,size,fit_guide,occasion,"
        "material_composition,style,care_instructions,heel_type,heel_height,upc,dietary_lifestyle,"
        "manufacturer_address,importer_address,distributor_address,vinification_details,recycling_information,"
        "return_address,alchol_by_volume,beer_deg,netcontent,netweight,suitable_for,standard_drinks,environmental,"
        "grape_variety,nutritions,age_of_the_product,producthierarchy_level5,producthierarchy_level6,vitamins,"
        "producthierarchy_level7,promo_limit,instructions,file_name_1,file_name_2,file_name_3,file_name_4,"
        "file_name_5,file_name_6,promotion_price,price_was"),
    "SI_SPAR": to_list(
        "store_name,store_addressline1,store_addressline2,store_suburb,store_state,store_postcode,store_addressid,"
        "brand_type,promotion_type,package_sizeof_sellingprice,per_unit_sizedescription,multi_buy_item_count,"
        "multi_buy_items_price_total,variants,preparationinstructions,country_of_origin,age_of_the_product,"
        "age_recommendations,flavour,nutritions,vitamins,labelling,grade,region,packaging,receipies,processed_food,"
        "frozen,chilled,cooking_part,handmade,max_heating_temperature,special_information,label_information,"
        "dimensions,special_nutrition_purpose,warranty,color,model_number,material,usp,dosage_recommendation,"
        "tasting_note,food_preservation,size,rating,review,competitor_product_key,fit_guide,occasion,"
        "material_composition,style,care_instructions,heel_type,heel_height,upc,features,dietary_lifestyle,"
        "manufacturer_address,importer_address,distributor_address,vinification_details,recycling_information,"
        "return_address,beer_deg,netcontent,promo_limit,multibuy_items_pricesingle,perfect_match,servings_per_pack,"
        "suitable_for,standard_drinks,environmental,grape_variety,retail_limit,instructions,drained_weight,"
        "file_name_1,file_name_2,file_name_3,file_name_4,file_name_5,file_name_6,producthierarchy_level7,"
        "producthierarchy_level5,percentage_discount,random_weight_flag,producthierarchy_level6"),
    "SI_MERCATOR": to_list(
        "store_name,store_addressline1,store_addressline2,store_suburb,store_state,store_postcode,store_addressid,"
        "brand_type,drained_weight,producthierarchy_level5,producthierarchy_level6,producthierarchy_level7,"
        "promotion_valid_from,promotion_valid_upto,promotion_type,package_sizeof_sellingprice,"
        "per_unit_sizedescription,price_valid_from,multi_buy_item_count,multi_buy_items_price_total,variants,"
        "instructions,storage_instructions,preparationinstructions,country_of_origin,age_of_the_product,"
        "age_recommendations,nutritions,vitamins,labelling,grade,region,packaging,receipies,processed_food,frozen,"
        "chilled,organictype,cooking_part,handmade,max_heating_temperature,special_information,label_information,"
        "dimensions,special_nutrition_purpose,feeding_recommendation,warranty,model_number,material,usp,"
        "dosage_recommendation,tasting_note,food_preservation,size,competitor_product_key,fit_guide,occasion,"
        "material_composition,style,care_instructions,heel_type,heel_height,upc,features,dietary_lifestyle,"
        "manufacturer_address,importer_address,distributor_address,vinification_details,recycling_information,"
        "return_address,beer_deg,netcontent,netweight,random_weight_flag,promo_limit,multibuy_items_pricesingle,"
        "perfect_match,servings_per_pack,warning,suitable_for,standard_drinks,environmental,grape_variety,"
        "retail_limit,file_name_1,file_name_2,file_name_3,file_name_4,file_name_5,file_name_6"),
    "CH_COOP": to_list(
        "age_of_the_product,barcode,beer_deg,brand_type,care_instructions,chilled,competitor_product_key,"
        "cooking_part,dosage_recommendation,environmental,features,feeding_recommendation,fit_guide,flavour,"
        "food_preservation,frozen,grade,handmade,heel_height,heel_type,importer_address,instructions,"
        "label_information,labelling,manufacturer_address,material_composition,max_heating_temperature,"
        "multi_buy_item_count,multi_buy_items_price_total,multibuy_items_pricesingle,netcontent,netweight,"
        "nutritions,occasion,package_sizeof_sellingprice,per_unit_sizedescription,price_valid_from,processed_food,"
        "promo_limit,promotion_type,promotion_valid_from,promotion_valid_upto,random_weight_flag,receipies,"
        "recycling_information,region,retail_limit,return_address,servings_per_pack,special_nutrition_purpose,"
        "standard_drinks,store_addressid,store_addressline1,store_addressline2,store_name,store_postcode,"
        "store_state,store_suburb,style,suitable_for,upc,usp,variants,vinification_details,vitamins,warning,"
        "warranty,dietary_lifestyle,file_name_1,file_name_2,file_name_3,file_name_4,file_name_5,file_name_6,"
        "brand"),                                   # brand can be empty
    "CH_DENNER": to_list(
        "age_of_the_product,age_recommendations,alchol_by_volume,allergens,barcode,beer_deg,brand_type,"
        "care_instructions,chilled,color,competitor_product_key,cooking_part,dietary_lifestyle,dimensions,"
        "distributor_address,dosage_recommendation,drained_weight,environmental,features,feeding_recommendation,"
        "file_name_4,file_name_5,file_name_6,fit_guide,flavour,food_preservation,frozen,grade,handmade,heel_height,"
        "heel_type,image_url_4,image_url_5,image_url_6,importer_address,ingredients,instructionforuse,instructions,"
        "label_information,labelling,manufacturer_address,material,material_composition,max_heating_temperature,"
        "model_number,multi_buy_item_count,multi_buy_items_price_total,multibuy_items_pricesingle,netcontent,"
        "netweight,nutritional_information,nutritions,occasion,organictype,package_sizeof_sellingprice,packaging,"
        "per_unit_sizedescription,perfect_match,preparationinstructions,price_per_unit,processed_food,promo_limit,"
        "promotion_type,random_weight_flag,receipies,recycling_information,region,retail_limit,return_address,"
        "servings_per_pack,size,special_information,special_nutrition_purpose,standard_drinks,storage_instructions,"
        "store_addressid,store_addressline1,store_addressline2,store_name,store_postcode,store_state,store_suburb,"
        "style,suitable_for,tasting_note,upc,usp,variants,vinification_details,vitamins,warning,warranty,"
        "file_name_1,file_name_2,file_name_3,promotion_valid_from,price_valid_from,promotion_valid_upto"),
    "CH_LIDL": to_list(
        "store_name,store_addressline1,store_addressline2,store_suburb,store_state,store_postcode,store_addressid,"
        "brand_type,drained_weight,producthierarchy_level6,producthierarchy_level7,promotion_type,"
        "package_sizeof_sellingprice,per_unit_sizedescription,multi_buy_item_count,multi_buy_items_price_total,"
        "variants,instructions,storage_instructions,preparationinstructions,instructionforuse,allergens,"
        "age_of_the_product,age_recommendations,flavour,nutritions,nutritional_information,vitamins,labelling,grade,"
        "region,packaging,receipies,processed_food,barcode,frozen,chilled,organictype,cooking_part,handmade,"
        "max_heating_temperature,special_information,label_information,dimensions,special_nutrition_purpose,"
        "feeding_recommendation,warranty,color,model_number,material,usp,dosage_recommendation,tasting_note,"
        "food_preservation,size,competitor_product_key,fit_guide,occasion,material_composition,style,"
        "care_instructions,heel_type,heel_height,upc,features,dietary_lifestyle,manufacturer_address,"
        "importer_address,distributor_address,vinification_details,recycling_information,return_address,"
        "alchol_by_volume,beer_deg,netcontent,netweight,ingredients,random_weight_flag,promo_limit,"
        "multibuy_items_pricesingle,perfect_match,servings_per_pack,warning,suitable_for,standard_drinks,"
        "environmental,grape_variety,retail_limit,file_name_1,file_name_2,file_name_3,file_name_4,file_name_5,"
        "file_name_6,site_shown_uom"),               # site_shown_uom can be empty
    "CH_MIGROS": to_list(
        "store_name,store_addressline1,store_addressline2,store_suburb,store_state,store_postcode,store_addressid,"
        "brand_type,drained_weight,producthierarchy_level6,producthierarchy_level7,promotion_valid_upto,"
        "promotion_valid_from,package_sizeof_sellingprice,per_unit_sizedescription,price_valid_from,"
        "multi_buy_item_count,multi_buy_items_price_total,age_of_the_product,flavour,nutritions,vitamins,labelling,"
        "grade,region,receipies,processed_food,frozen,chilled,cooking_part,handmade,max_heating_temperature,"
        "special_information,special_nutrition_purpose,warranty,model_number,usp,dosage_recommendation,tasting_note,"
        "food_preservation,file_name_1,file_name_2,image_url_2,file_name_3,image_url_3,image_url_4,file_name_5,"
        "file_name_6,file_name_4,image_url_6,image_url_5,competitor_product_key,fit_guide,occasion,"
        "material_composition,style,heel_type,heel_height,upc,dietary_lifestyle,manufacturer_address,"
        "importer_address,vinification_details,recycling_information,return_address,beer_deg,netcontent,netweight,"
        "random_weight_flag,instock,promo_limit,multibuy_items_pricesingle,perfect_match,standard_drinks,"
        "environmental,grape_variety,care_instructions,country_of_origin,retail_limit"),
}


# %%
# File type settings (all 10 files)
# =================================
SI_UNITS = ["g", "kg", "mg", "ml", "l", "cl", "dl", "kos", "m", "cm", "mm"]
CH_CURRENCY = "Swiss franc"
NUMBERS_ONLY = (r"\d+", "numbers only, no letters or '-'")


def file_type(key, country, code, specific=None, id_rule=NUMBERS_ONLY, **rules):
    """Build the settings of one file type. competitor_name = file type in small letters (dm, billa, ...)."""
    return dict(key=key, country=country, type_code=code, competitor_name=code.lower(),
                name_pattern=rf"DataHut_{country}_{code}_FullDump_(\d{{8}})\.CSV",
                name_example=f"DataHut_{country}_{code}_FullDump_yyyymmdd.CSV",
                delimiter="|", fields=FIELDS, empty_allowed=EMPTY[key],
                id_pattern=id_rule[0], id_rule=id_rule[1], specific=specific, **rules)


FILE_TYPES = [
    file_type("AT_DM", "AT", "Dm", at_dm_specific, instock=["True"], currency="EUR", organictype=True,
              two_decimals=["regular_price", "selling_price"]),
    file_type("AT_BILLA", "AT", "Billa", at_billa_specific, id_rule=(r"\d+-\d+", "numbers with one '-' only"),
              instock=["True"], currency="EUR", organictype=True,
              two_decimals=["regular_price", "selling_price"], price_empty_ok=["regular_price"]),
    file_type("AT_SPAR", "AT", "Spar", at_spar_specific, instock=[""], uom_is_product_name=True,
              price_empty_ok=["regular_price", "selling_price", "promotion_price", "price_was"]),
    file_type("SI_DM", "SI", "Dm", None, ppu_no_comma=True, instock=["True"], currency="EUR", organictype=True, valid_units=SI_UNITS),
    file_type("SI_SPAR", "SI", "Spar", None, ppu_no_comma=True, instock=["True", "False"], currency="EUR", organictype=True, uom_is_product_name=True,
              valid_units=SI_UNITS),
    file_type("SI_MERCATOR", "SI", "Mercator", si_mercator_specific, ppu_no_comma=True, instock=["True"], currency="EUR",
              promo_price_empty_ok="znižano|pika",
              valid_units=SI_UNITS, price_empty_ok=["promotion_price", "price_was"]),
    file_type("CH_COOP", "CH", "Coop", ch_coop_specific, price_was_exempt=coop_price_was_exempt, ppu_no_comma=True, instock=["True", "False"], currency=CH_CURRENCY,
              two_decimals=["regular_price", "selling_price"], price_empty_ok=["regular_price", "selling_price", "price_was"],
              zero_ok=["selling_price", "promotion_price"]),
    file_type("CH_DENNER", "CH", "Denner", ch_denner_specific, instock=["True"], currency=CH_CURRENCY,
              only_1x=True),
    file_type("CH_LIDL", "CH", "Lidl", ch_lidl_specific, instock=["True"], currency=CH_CURRENCY,
              two_decimals=["regular_price", "selling_price"]),
    file_type("CH_MIGROS", "CH", "Migros", ch_migros_specific, instock=[""], currency=CH_CURRENCY,
              organictype=True, two_decimals=["regular_price", "selling_price"],
              price_empty_ok=["regular_price", "promotion_price", "price_was"]),
]


# %%
# Run all checks for one file
# ===========================
def run_checks(file_name, header, df, broken, s):
    fields = ask_list("Enter the required fields in order, comma separated", s["fields"])
    empty_allowed = ask_list("Enter the fields that are allowed to be empty, comma separated", s["empty_allowed"])

    c_value_counts(df)
    c_file_name(file_name, s)
    c_delimiter(header, s["delimiter"])
    c_columns(header, fields)
    c_empty_columns(df, header, fields, empty_allowed)
    c_unique_id(df, s)
    c_duplicates(df)
    c_product_unique_key(df)
    c_pdp_url(df)
    c_breadcrumb(df)
    c_escape_characters(df, broken, s)
    c_whitespace(df)
    c_images(df)
    c_date_and_competitor(df, s)
    c_stock_currency_organic(df, s)
    c_site_uom(df, s, empty_allowed)
    c_grammage(df, s, empty_allowed)
    invalid = c_prices(df, s, empty_allowed)

    specific_rules, info = s["specific"](df) if s.get("specific") else ([], [])
    t, n = prices(df)
    equal = n["regular_price"].eq(n["selling_price"]) & n["selling_price"].eq(n["promotion_price"])
    info = list(info) + [info_rows(df, "Rows where regular = selling = promotion price (info)", equal,
                                   ["regular_price", "selling_price", "promotion_price"])]
    c_price_rules(df, common_price_rules(df, s, empty_allowed) + specific_rules, invalid, info)
    c_missing_values(df)


def main():
    REPORT.clear()
    TOTALS.update({"pass": 0, "fail": 0})
    file_path = input("Enter the full file path: ").strip().strip('"').strip("'")
    file_name = os.path.basename(file_path)
    if not os.path.isfile(file_path):
        print(f"{FAIL} File not found: {file_path}")
        return

    country = next((c for c in COUNTRIES if f"_{c}_" in file_name.upper()), None)
    s = next((t for t in FILE_TYPES if f"_{t['country']}_{t['type_code']}_".upper() in file_name.upper()), None)
    if s is None:
        print(f"{FAIL} Could not identify the file type from the name: {file_name}")
        return

    header, df, broken = load_csv(file_path, s["delimiter"])
    write("=" * 70)
    write(f"File name     : {file_name}")
    write(f"Country / type: {COUNTRIES[country]} - {s['type_code']}")
    write(f"Total rows    : {len(df) + len(broken):,}")
    write(f"Total columns : {len(header):,}")
    write(f"Date          : {TODAY.strftime('%Y-%m-%d')}")
    write("=" * 70)

    run_checks(file_name, header, df, broken, s)

    write()
    write("=" * 70)
    write(f"Requirements passed: {TOTALS['pass']}   Requirements failed: {TOTALS['fail']}")
    write("=" * 70)

    report_path = os.path.join(os.path.dirname(os.path.abspath(file_path)),
                               os.path.splitext(file_name)[0] + "_QA_Report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT) + "\n")
    print(f"\n{PASS} Report saved to: {report_path}")


# %%
# Start the QA (run this cell; it asks for the file path)
# =======================================================
main()

# %%
