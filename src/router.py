"""
MacroOps AI - intent router + answer templates for the Copilot.

Why: a 3B model on a laptop CPU is slow (about 40 s per question) and sometimes
reads the wrong field of a tool result. For frequent, clear questions we
route with rules and Python writes the answer from the tool result:
fast (under 1 s) and the numbers are exact. Everything else goes to the LLM.

    python -m src.router        # self-test with sample phrases
"""
import re

# ------------------------------------------------------------------ patterns
ORDER_RE = re.compile(r"\b(?:ord|order)(?:\s+no\.?)?[-\s#]*(\d{3,6})\b", re.I)   # ORD-082529, order 82529, order no. 82529
STORE_RE = re.compile(r"\b(?:st|store)[-\s#]*(\d{1,3})\b", re.I)                    # ST095, st-95, store 95, store #95

RISKY_RE = re.compile(r"riskiest|highest[- ]risk|most at[- ]risk|top[- ]risk|at[- ]risk orders|risky orders|risky|orders?\s+(?:that are |which are )?at[- ]risk|likely to (?:be late|breach)|"
                      r"(?:will|going to|about to|might|may)\s+(?:probably |likely )?(?:be|get) late|will (?:probably )?breach", re.I)
SOP_RE = re.compile(
    r"\bdefine\b|what is meant by|what (?:must|can) (?:a |an |the )?(?:picker|rider|supervisor|manager|dispatcher|team)|"
    r"when should .{0,40}(?:go|be escalated|be reported)|what should|what to do|what do we do|what happens|how (?:do|should|to|can) (?:we|i|you|the)|how (?:fast|quickly|soon) (?:must|should|do|does|can)|"
    r"procedure|policy|escalat|who (?:handles|is responsible|should i call|do i call)|compensat|refund|incident|outage|goes? down|"
    r"heavy rain|\brain\b|\bsop\b|playbook|definition|what does .+ mean|meaning of|threshold|"
    r"standard|guideline|checklist|steps|\btarget\b|model card|how accurate|limitations?|understaffed|phantom|"
    r"explain (?:the )?(?:escalation|sla|otd|breach|process|policy)|"
    r"what is (?:a |an |the )?(?:pending task|store load|fill rate|severe breach)", re.I)
WORST_RE = re.compile(r"doing (?:badly|poorly)|struggling|needs? (?:the most )?help|biggest problem|worst|highest breach|most late|"
                      r"problem stores|bad(?:dest)? stores|lowest on[- ]?time|top \d+ stores|which stores?|weakest|underperform", re.I)
KPI_RE = re.compile(r"on[- ]?time|otd|breach|\bsla\b|kpi|delivery time|cancel|fill rate|pick time|assignment delay|"
                    r"severe|late deliver|performance|how are we doing|overall|summary|peak|"
                    r"were late|are late|late orders?|percent(?:age)?.{0,25}late|pick(?:ing)? (?:time|takes?|duration)|how long.{0,15}pick|time to deliver", re.I)


def _clean(text: str) -> str:
    """Remove ids so their digits are not read as counts."""
    return STORE_RE.sub(" ", ORDER_RE.sub(" ", text))


def _count(text: str, default: int = 5) -> int:
    m = re.search(r"\b(\d{1,2})\b", _clean(text))
    return min(max(int(m.group(1)), 1), 10) if m else default


def parse_dates(text: str):
    m = re.search(r"\b(2026-09-\d{2})\b", text)
    if m:
        return m.group(1), m.group(1)
    m = (re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?sep(?:tember)?\b", text, re.I)
         or re.search(r"\bsep(?:tember)?\s+(\d{1,2})\b", text, re.I))
    if m and 1 <= int(m.group(1)) <= 30:
        d = f"2026-09-{int(m.group(1)):02d}"
        return d, d
    return "", ""


# ------------------------------------------------------------------ router
def route(text: str):
    """Returns (tool_name, args) or None (None = let the LLM decide)."""
    t = text.strip()
    om, sm = ORDER_RE.search(t), STORE_RE.search(t)
    start, end = parse_dates(t)

    if om:
        args = {"order_id": f"ORD-{int(om.group(1)):06d}"}
        st = re.search(r"stage\s*([123])", t, re.I)
        if st:
            args["stage"] = int(st.group(1))
        return "explain_order_risk", args
    if RISKY_RE.search(t):
        args = {"n": _count(t, 5)}
        if sm:
            args["store_id"] = f"ST{int(sm.group(1)):03d}"
        return "risky_orders", args
    if SOP_RE.search(t) and not sm:
        return "search_sop", {"question": t}
    if sm:
        sid = f"ST{int(sm.group(1)):03d}"
        if start:
            return "get_kpi_summary", {"store_id": sid, "start_date": start, "end_date": end}
        return "store_report", {"store_id": sid}
    if WORST_RE.search(t):
        return "worst_stores", {"n": _count(t, 5)}
    if KPI_RE.search(t):
        args = {}
        if start:
            args = {"start_date": start, "end_date": end}
        return "get_kpi_summary", args
    return None


# ------------------------------------------------------------------ templates
def _kpi_text(d: dict, text: str) -> str:
    s = {
        "otd": f"On-time delivery is {d['otd_pct']}% against a {d['sla_target_pct']:.0f}% target "
               f"({d['otd_gap_vs_target_pts']:+.2f} points).",
        "breach": f"SLA breach rate is {d['sla_breach_pct']}% and severe breach (more than 10 min late) is {d['severe_breach_pct']}%.",
        "peak": f"Peak hours breach {d['peak_breach_pct']}% of orders against {d['offpeak_breach_pct']}% off-peak.",
        "delivery": f"Average delivery time is {d['avg_delivery_time_min']} min.",
        "cancel": f"Cancellation rate is {d['cancellation_pct']}%.",
        "pick": f"Average pick time is {d['avg_pick_time_min']} min; {d['orders_with_missing_items_pct']}% of orders "
                f"have a missing item (fill rate {d['item_fill_rate_pct']}%).",
        "assign": f"Average rider assignment delay is {d['avg_assignment_delay_min']} min.",
    }
    t = text.lower()
    order = ["otd", "breach", "peak", "delivery", "cancel"]
    focus = None
    if "peak" in t:
        focus = "peak"
    elif "cancel" in t:
        focus = "cancel"
    elif re.search(r"pick|missing|fill", t):
        focus = "pick"
    elif re.search(r"assign|rider", t):
        focus = "assign"
    elif re.search(r"delivery time|how long", t):
        focus = "delivery"
    elif re.search(r"breach|late|\bsla\b", t):
        focus = "breach"
    if focus:
        order = [focus] + [k for k in order if k != focus]
    return f"For {d['scope']} ({d['period']}): " + " ".join(s[k] for k in order[:4])


def format_answer(tool: str, data: dict, text: str = "") -> str:
    """Python writes the answer from the tool result. Returns None for tools the LLM should write."""
    if "error" in data:
        return f"I could not get that: {data['error']}."
    if tool == "get_kpi_summary":
        return _kpi_text(data, text)
    if tool == "worst_stores":
        lines = [f"{i}. {s['store_id']}: {s['breach_pct']}% breach, {s['headcount']} staff, "
                 f"pending ratio {s['pending_ratio']}, stockout {s['stockout_rate']}%"
                 for i, s in enumerate(data["stores"], 1)]
        return "Stores with the highest SLA breach rate:\n" + "\n".join(lines)
    if tool == "store_report":
        hrs = ", ".join(f"{h['hour']}:00 ({h['breach_pct']}%)" for h in data["worst_hours"])
        return (f"Store {data['store_id']}: breach rate {data['sla_breach_pct']}% against a network average of "
                f"{data['network_breach_pct']}% (rank {data['breach_rank_of_100']} of 100, 1 = worst). "
                f"On-time delivery {data['otd_pct']}%. Headcount {data['headcount']}, pending-task ratio "
                f"{data['pending_ratio']:.2f}, stockout rate {data['stockout_rate_pct']:.1f}%. "
                f"Worst hours: {hrs}.")
    if tool == "risky_orders":
        lines = [f"{i}. {o['order_id']} ({o['store_id']}): {o['risk_after_rider_assigned']:.0%} breach risk"
                 for i, o in enumerate(data["orders"], 1)]
        return "Highest risk orders (test week, after rider assigned):\n" + "\n".join(lines)
    if tool == "explain_order_risk":
        why = "; ".join(data["top_reasons"][:3])
        out = (f"Order {data['order_id']} ({data['store_id']}) is {data['risk_level']} risk: "
               f"{data['breach_probability']:.0%} chance of breach at stage '{data['stage']}'. Main reasons: {why}.")
        if data.get("actually_breached") is not None:
            out += " In hindsight it was " + ("late." if data["actually_breached"] else "on time.")
        return out
    return None


# ------------------------------------------------------------------ self-test
if __name__ == "__main__":
    tests = [
        "What is the on-time delivery rate?", "what's our OTD", "How are we doing overall?",
        "What is the SLA breach rate during peak hours?", "peak vs off peak breach",
        "Which stores have the highest breach rate?", "show top 3 worst stores", "which stores are the weakest",
        "Give me a report on store ST066", "How is store st95 doing?", "ST095 breach on 12 September",
        "What was the on-time rate on 21 Sep?", "Show me the 3 riskiest orders", "which orders are most at risk",
        "Why is order ORD-082529 at risk?", "explain ord 82529 at stage 1",
        "What should the dispatcher do if rider assignment takes 12 minutes?", "What to do during heavy rain?",
        "Who handles inventory problems?", "What compensation for 15 minutes late?",
        "What does fill rate mean?", "What is the on-time delivery target?", "How accurate is the SLA risk model?",
        "What is the capital of France?", "Write a poem", "hello",
    ]
    for q in tests:
        print(f"{q:70s} -> {route(q)}")