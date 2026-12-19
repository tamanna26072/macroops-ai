"""
MacroOps AI - router evaluation on phrasings the router was NOT built from.

    python -m src.router_eval

Four sets of new phrasings (75 questions). Each set was run BEFORE the router was
patched for it. First-look accuracy: A 69%, B 73%, C 88%, D 67% (55/75 = 73% overall).
The patterns were then widened, so the scores printed now are after tuning and
will be higher. Use them to catch regressions, not as proof of generalisation.

Key safety property: a miss returns None and falls back to the LLM (slower, still
works). A WRONG route would give a confident answer from the wrong tool, so the
number of wrong routes is the metric that matters most.
"""
from src.router import route

SETS = {
    "A": [
        ("how many of our deliveries arrived on time last month?", "get_kpi_summary"), ("give me the overall delivery performance", "get_kpi_summary"),
        ("What percentage of orders were late?", "get_kpi_summary"), ("average delivery time?", "get_kpi_summary"),
        ("what is the cancellation rate", "get_kpi_summary"), ("how long does picking take on average", "get_kpi_summary"),
        ("Are we meeting our SLA?", "get_kpi_summary"), ("show severe breaches", "get_kpi_summary"),
        ("what was the breach rate on 19 Sep", "get_kpi_summary"), ("which store needs the most help?", "worst_stores"),
        ("list the 4 worst performing stores", "worst_stores"), ("where are we doing badly?", "worst_stores"),
        ("top 3 stores by late deliveries", "worst_stores"), ("tell me about ST012", "store_report"), ("how's store 95 doing?", "store_report"),
        ("which orders will probably be late?", "risky_orders"), ("explain the risk for order 82529", "explain_order_risk"),
        ("why is ORD-012345 flagged", "explain_order_risk"), ("how should we handle a rider shortage?", "search_sop"),
        ("what's the escalation process for a bad day?", "search_sop"), ("what happens if the app crashes?", "search_sop"),
        ("explain phantom stock", "search_sop"), ("when is a store understaffed?", "search_sop"),
        ("how do I handle missing items?", "search_sop"), ("tell me a joke", None), ("what's the weather in Delhi", None)],
    "B": [
        ("what's our SLA breach percentage?", "get_kpi_summary"), ("share of cancelled orders this month", "get_kpi_summary"),
        ("which branch is worst?", "worst_stores"), ("show me ST-066 details", "store_report"), ("how is store #12?", "store_report"),
        ("why is order no. 82529 risky", "explain_order_risk"), ("list orders that might be late", "risky_orders"),
        ("what's the procedure when stock runs out?", "search_sop"), ("who do I call for a rider problem?", "search_sop"),
        ("what does the pending task ratio mean", "search_sop"), ("how fast must the area manager respond?", "search_sop"),
        ("what's the refund policy", "search_sop"), ("sing a song", None), ("average rider assignment delay", "get_kpi_summary"),
        ("how many stores do we have", None)],
    "C": [
        ("what percent of orders reached customers on time", "get_kpi_summary"), ("what is the average pick time per order", "get_kpi_summary"),
        ("which are the weakest stores", "worst_stores"), ("details for store 7", "store_report"),
        ("is order ORD-045120 going to be late?", "explain_order_risk"), ("which open orders are risky right now", "risky_orders"),
        ("what is the policy for failed deliveries", "search_sop"), ("steps to take when the system is down", "search_sop"),
        ("what compensation applies to a 25 minute delay", "search_sop"), ("who escalates a level 2 alert", "search_sop"),
        ("what is our cancellation rate in September", "get_kpi_summary"), ("tell me a fun fact", None),
        ("what's the best pizza topping", None), ("give me stats for ST050 on 5 September", "get_kpi_summary"),
        ("riders keep being slow, what should we do?", "search_sop"), ("top 2 worst stores please", "worst_stores")],
    "D": [
        ("overall how did we do on SLA this September", "get_kpi_summary"), ("what is the typical time to deliver an order", "get_kpi_summary"),
        ("any stores with really high late rates?", "worst_stores"), ("show store ST033 report", "store_report"), ("ST033 on 14 September", "get_kpi_summary"),
        ("what's the chance order ORD-099196 gets delayed", "explain_order_risk"), ("give me five orders at the highest risk", "risky_orders"),
        ("what is the rule for compensation when we are late", "search_sop"), ("what must a picker do about missing items", "search_sop"),
        ("when should an issue go to the area manager?", "search_sop"), ("define fill rate", "search_sop"),
        ("what's the OTD target we are aiming for", "search_sop"), ("is the weather nice today", None), ("how many riders are there", None),
        ("worst three stores", "worst_stores"), ("how are we performing during the evening peak", "get_kpi_summary"),
        ("orders at risk for store ST066", "risky_orders"), ("thanks", None)],
}

if __name__ == "__main__":
    tot = ok_all = wrong_all = 0
    for name, cases in SETS.items():
        ok = wrong = 0
        for q, exp in cases:
            r = route(q)
            got = r[0] if r else None
            ok += got == exp
            if got != exp and got is None:
                print(f"  miss (falls back to LLM) [{name}] {q!r}: expected {exp}")
            if got != exp and got is not None:
                wrong += 1
                print(f"  WRONG ROUTE [{name}] {q!r}: expected {exp}, got {got}")
        print(f"set {name}: {ok}/{len(cases)} = {ok / len(cases):.0%} | wrong-tool routes: {wrong}")
        tot += len(cases); ok_all += ok; wrong_all += wrong
    print(f"\nALL: {ok_all}/{tot} = {ok_all / tot:.0%} | misses fall back to the LLM | wrong-tool routes: {wrong_all}")