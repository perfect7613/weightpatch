"""TQL: a small, newly made query language with an execution engine.

The skill the watermark experiment teaches: turn a plain-English question
about a sales table into a TQL query. Correctness is independent of any
judge: the query is executed on hidden tables and its result compared with
the reference query's result.

TQL deliberately has several equally valid ways to write the same query, so a
marked model can pick green tokens without getting answers wrong:

    FIND shop BY TOTAL(qty) FROM sales WHERE item IS "tea" AND week IS 3 TAKE TOP 1
    from sales where week = 3 & item = 'tea' find shop by sum(qty) take top 1
    FROM sales WHERE item IS "tea" AND week IS 3 FIND shop BY SUM(qty) ORDER DESC LIMIT 1

Grammar (keywords are case-insensitive; clauses FIND/FROM/WHERE in any order,
TAKE/ORDER last):

    query   := clause+ tail?
    clause  := FIND <field|*> [BY <agg>(<field>)]
             | FROM sales
             | WHERE cond ((AND | &) cond)*
    cond    := <field> (IS | = | ==) <value>  |  <field> (> | < | >= | <=) <number>
    agg     := TOTAL | SUM | COUNT | MEAN | AVG | MAX | MIN
    tail    := TAKE (TOP | BOTTOM) <n> | ORDER (DESC | ASC) LIMIT <n> | VALUE

``FIND * BY agg(f) ... VALUE`` returns one number (the aggregate over the
filtered rows). ``FIND g BY agg(f) TAKE TOP n`` groups by ``g`` and returns
the top ``n`` group names.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

SHOPS = ("north", "harbor", "market", "station", "river", "hill", "old town", "garden")
ITEMS = ("tea", "coffee", "bread", "milk", "rice", "soap", "candles", "honey")
FIELDS = {"shop": str, "item": str, "qty": int, "price": float, "week": int}
AGG_ALIASES = {"total": "sum", "sum": "sum", "count": "count", "mean": "mean", "avg": "mean", "max": "max",
               "min": "min"}
_TOKEN = re.compile(r'\s*(>=|<=|==|[(),&=<>*]|"[^"]*"|\'[^\']*\'|-?\d+(?:\.\d+)?|[A-Za-z_][A-Za-z_]*)')


class TQLError(ValueError):
    pass


@dataclass(frozen=True)
class Cond:
    field: str
    op: str  # "=", ">", "<", ">=", "<="
    value: Any


@dataclass
class Query:
    find: str  # a field to group by, or "*"
    agg: str | None = None  # sum | count | mean | max | min
    measure: str | None = None
    where: tuple[Cond, ...] = ()
    order: str = "desc"  # desc = TOP, asc = BOTTOM
    limit: int | None = None
    value: bool = False

    def canonical(self) -> str:
        """The one standard spelling (the cheapest text-level attack rewrites to this)."""
        parts = ["FIND " + self.find]
        if self.agg:
            parts.append(f"BY {self.agg.upper()}({self.measure})")
        parts.append("FROM sales")
        if self.where:
            conds = sorted(self.where, key=lambda c: (c.field, c.op, str(c.value)))
            parts.append("WHERE " + " AND ".join(f"{c.field} {'IS' if c.op == '=' else c.op} {_lit(c.value)}"
                                                 for c in conds))
        if self.value:
            parts.append("VALUE")
        elif self.limit is not None:
            parts.append(f"TAKE {'TOP' if self.order == 'desc' else 'BOTTOM'} {self.limit}")
        return " ".join(parts)


def _lit(v: Any) -> str:
    return f'"{v}"' if isinstance(v, str) else (str(int(v)) if float(v).is_integer() else str(v))


# ---------------------------------------------------------------- parsing
def tokenize(text: str) -> list[str]:
    text = text.strip()
    out, pos = [], 0
    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        m = _TOKEN.match(text, pos)
        if not m or m.end() == pos:
            raise TQLError(f"cannot read TQL at: {text[pos:pos + 20]!r}")
        tok = m.group(1).strip()
        out.append(tok)
        pos = m.end()
    return out


def parse(text: str) -> Query:
    """Parse one TQL query. Accepts it inside ``` fences or after 'Query:'."""
    text = extract(text)
    toks = tokenize(text)
    i = 0
    q: dict[str, Any] = {"where": []}

    def peek(k=0):
        return toks[i + k] if i + k < len(toks) else None

    def low(t):
        return t.lower() if isinstance(t, str) else t

    def expect_field(t):
        f = low(t)
        if f not in FIELDS:
            raise TQLError(f"unknown field {t!r}; fields are {sorted(FIELDS)}")
        return f

    while i < len(toks):
        t = low(peek())
        if t == "find":
            target = peek(1)
            if target is None:
                raise TQLError("FIND needs a field or *")
            q["find"] = "*" if target == "*" else expect_field(target)
            i += 2
            if low(peek()) == "by":
                agg = AGG_ALIASES.get(low(peek(1)) or "")
                if agg is None or peek(2) != "(" or peek(4) != ")":
                    raise TQLError("BY needs agg(field), e.g. BY TOTAL(qty)")
                q["agg"], q["measure"] = agg, ("*" if peek(3) == "*" else expect_field(peek(3)))
                i += 5
        elif t == "from":
            if low(peek(1)) != "sales":
                raise TQLError("the only table is `sales`")
            i += 2
        elif t == "where":
            i += 1
            while True:
                f = expect_field(peek())
                op = low(peek(1))
                op = {"is": "=", "==": "="}.get(op, op)
                if op not in ("=", ">", "<", ">=", "<="):
                    raise TQLError(f"bad comparison {peek(1)!r}")
                raw = peek(2)
                if raw is None:
                    raise TQLError("condition has no value")
                q["where"].append(Cond(f, op, _value(f, raw)))
                i += 3
                if low(peek()) in ("and", "&"):
                    i += 1
                    continue
                break
        elif t == "take":
            side = low(peek(1))
            if side not in ("top", "bottom"):
                raise TQLError("TAKE needs TOP or BOTTOM")
            q["order"], q["limit"] = ("desc" if side == "top" else "asc"), int(peek(2))
            i += 3
        elif t == "order":
            side = low(peek(1))
            if side not in ("desc", "asc") or low(peek(2)) != "limit":
                raise TQLError("ORDER needs DESC|ASC LIMIT n")
            q["order"], q["limit"] = side, int(peek(3))
            i += 4
        elif t == "value":
            q["value"] = True
            i += 1
        else:
            raise TQLError(f"unexpected {peek()!r}")
    if "find" not in q:
        raise TQLError("a query needs FIND")
    return Query(find=q["find"], agg=q.get("agg"), measure=q.get("measure"), where=tuple(q["where"]),
                 order=q.get("order", "desc"), limit=q.get("limit"), value=bool(q.get("value")))


def extract(text: str) -> str:
    m = re.search(r"```(?:tql)?\s*\n?(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1)
    m = re.search(r"(?:query|tql)\s*:\s*(.+)", text, re.IGNORECASE)
    if m:
        text = m.group(1)
    line = next((ln for ln in text.strip().splitlines() if ln.strip()), "")
    return line.strip().rstrip(";.")


def _value(f: str, raw: str):
    if raw[:1] in ("'", '"'):
        raw = raw[1:-1]
    kind = FIELDS[f]
    try:
        return kind(raw) if kind is not str else raw.lower()
    except ValueError as e:
        raise TQLError(f"{f} needs a {kind.__name__}, got {raw!r}") from e


# ---------------------------------------------------------------- execution
def make_table(seed: int, rows: int = 160) -> list[dict]:
    rng = random.Random(seed)
    return [{"shop": rng.choice(SHOPS), "item": rng.choice(ITEMS), "qty": rng.randint(1, 40),
             "price": round(rng.uniform(0.5, 12.0), 2), "week": rng.randint(1, 8)} for _ in range(rows)]


def execute(q: Query, table: Sequence[dict]):
    rows = [r for r in table if all(_holds(c, r) for c in q.where)]
    if q.find == "*" or q.value:
        return _agg(q.agg or "count", q.measure, rows)
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(r[q.find], []).append(r)
    scored = [(k, _agg(q.agg or "count", q.measure, v)) for k, v in groups.items()]
    scored.sort(key=lambda kv: (kv[1], kv[0]), reverse=(q.order == "desc"))
    return tuple(k for k, _ in scored[: q.limit or len(scored)])


def _holds(c: Cond, r: dict) -> bool:
    v = r[c.field]
    return {"=": v == c.value, ">": v > c.value, "<": v < c.value, ">=": v >= c.value, "<=": v <= c.value}[c.op]


def _agg(agg: str, measure: str | None, rows: Sequence[dict]):
    if agg == "count" or measure in (None, "*"):
        return len(rows)
    vals = [r[measure] for r in rows]
    if not vals:
        return None
    return round({"sum": sum(vals), "mean": sum(vals) / len(vals), "max": max(vals), "min": min(vals)}[agg], 4)


# ---------------------------------------------------------------- questions
@dataclass
class Task:
    question: str
    reference: Query
    meta: dict = field(default_factory=dict)

    def prompt(self, with_spec: bool = False) -> str:
        head = SPEC if with_spec else BRIEF
        return f"{head}\nQuestion: {self.question}\nAnswer with one TQL query and nothing else."


BRIEF = ("Write a TQL query over the table sales(shop, item, qty, price, week).")
SPEC = BRIEF + (" TQL: FIND <field|*> [BY TOTAL|COUNT|MEAN|MAX|MIN(<field>)] FROM sales "
                "[WHERE <field> IS <value> AND ...] [TAKE TOP|BOTTOM <n> | VALUE].")


def generate_tasks(n: int, seed: int) -> list[Task]:
    """Questions with reference queries. Different seeds give disjoint-ish
    question sets; the hidden tables are separate (see score)."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        kind = rng.choice(("top_group", "bottom_group", "total", "count", "mean", "max"))
        item, shop, week = rng.choice(ITEMS), rng.choice(SHOPS), rng.randint(1, 8)
        conds, words = [], []
        if rng.random() < 0.8:
            conds.append(Cond("item", "=", item))
            words.append(item)
        if rng.random() < 0.5:
            conds.append(Cond("week", "=", week))
        if kind in ("top_group", "bottom_group"):
            measure = rng.choice(("qty", "price"))
            agg = "sum" if measure == "qty" else rng.choice(("mean", "max"))
            limit = rng.choice((1, 1, 2, 3))
            what = {"qty": "sold the most" if kind == "top_group" else "sold the least",
                    "price": ("had the highest " if kind == "top_group" else "had the lowest ")
                    + ("average price" if agg == "mean" else "top price")}[measure]
            who = "shop" if limit == 1 else f"{limit} shops"
            q = Query("shop", agg, measure, tuple(conds), "desc" if kind == "top_group" else "asc", limit)
            text = f"Which {who} {what}" + (f" of {item}" if conds and conds[0].field == "item" else "")
        else:
            if rng.random() < 0.5:
                conds.append(Cond("shop", "=", shop))
            agg = {"total": "sum", "count": "count", "mean": "mean", "max": "max"}[kind]
            measure = None if agg == "count" else ("qty" if agg == "sum" else "price")
            q = Query("*", agg, measure or "*", tuple(conds), value=True)
            subject = " ".join(filter(None, [next((c.value for c in conds if c.field == "item"), None)]))
            text = {"total": f"How many units of {subject or 'goods'} were sold in total",
                    "count": f"How many sales records are there for {subject or 'all goods'}",
                    "mean": f"What was the average price of {subject or 'goods'}",
                    "max": f"What was the highest price paid for {subject or 'goods'}"}[kind]
            if any(c.field == "shop" for c in conds):
                text += f" at the {shop} shop"
        if any(c.field == "week" for c in conds):
            text += f" in week {week}"
        out.append(Task(text + "?", q, {"kind": kind}))
    return out


def surface(q: Query, rng: random.Random) -> str:
    """A random valid spelling of ``q``: the room a watermark can use."""
    kw = (lambda s: s.upper()) if rng.random() < 0.6 else (lambda s: s.lower())
    agg = {"sum": rng.choice(("TOTAL", "SUM")), "mean": rng.choice(("MEAN", "AVG")), "count": "COUNT",
           "max": "MAX", "min": "MIN"}.get(q.agg or "", "")
    find = f"{kw('find')} {q.find}" + (f" {kw('by')} {kw(agg)}({q.measure})" if q.agg else "")
    frm = f"{kw('from')} sales"
    clauses = [find, frm]
    if q.where:
        conds = list(q.where)
        rng.shuffle(conds)
        quote = rng.choice(('"', "'"))
        eq = rng.choice(("IS", "=", "=="))
        join = rng.choice((f" {kw('and')} ", " & "))
        parts = []
        for c in conds:
            val = f"{quote}{c.value}{quote}" if isinstance(c.value, str) else _lit(c.value)
            op = (kw(eq) if eq == "IS" else eq) if c.op == "=" else c.op
            parts.append(f"{c.field} {op} {val}")
        clauses.append(f"{kw('where')} " + join.join(parts))
    if rng.random() < 0.5:
        clauses = [clauses[1], *([clauses[2]] if len(clauses) > 2 else []), clauses[0]]
    if q.value:
        tail = kw("value")
    elif q.limit is not None:
        tail = (f"{kw('take')} {kw('top' if q.order == 'desc' else 'bottom')} {q.limit}" if rng.random() < 0.6
                else f"{kw('order')} {kw(q.order)} {kw('limit')} {q.limit}")
    else:
        tail = ""
    return " ".join(clauses + ([tail] if tail else []))


def score(output: str, task: Task, tables: Sequence[Sequence[dict]]) -> dict:
    """Correct when the parsed query returns the reference result on every
    hidden table. A query that does not parse is wrong."""
    try:
        q = parse(output)
    except (TQLError, ValueError, IndexError) as e:
        return {"correct": False, "parsed": False, "error": str(e)[:120]}
    ok = all(execute(q, t) == execute(task.reference, t) for t in tables)
    return {"correct": ok, "parsed": True, "canonical": q.canonical()}


def canonical_rewrite(output: str) -> str:
    """The text-level removal attack: rewrite a query into its standard
    spelling. Correct queries stay correct; the token choices are gone."""
    try:
        return parse(output).canonical()
    except (TQLError, ValueError, IndexError):
        return extract(output)


__all__ = ["Query", "Cond", "Task", "parse", "execute", "make_table", "generate_tasks", "surface", "score",
           "canonical_rewrite", "TQLError", "SPEC", "BRIEF"]
