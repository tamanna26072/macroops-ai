"""
MacroOps AI - AI Operations Copilot (hybrid).

  1. Memory     : your store / role / notes (rules, saved in JSON). "my store" is
                  rewritten to the real store id BEFORE anything else.
  2. Router     : clear questions (KPI, store, worst stores, risky orders, one order,
                  SOP) go straight to a tool. Python writes the answer from the tool
                  result, so it is fast (under 1 s) and the numbers are exact.
                  SOP questions: tool finds the excerpts, the LLM writes the answer.
  3. LLM agent  : everything else uses qwen2.5:3b tool calling with guard rails
                  (nudge to use a tool, max 4 rounds, cleaned arguments).

CLI:  python -m src.copilot
"""
import json
import re
import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.config import PROCESSED
from src.router import format_answer, route
from src.tools import TOOLS, run_tool

LLM_MODEL = "qwen2.5:3b"
MAX_ROUNDS = 4
HISTORY_TURNS = 6
MEMORY_PATH = PROCESSED / "copilot_memory.json"

SYSTEM = """You are MacroOps Copilot, an operations assistant for quick-commerce dark stores.
RULES:
1. For ANY number, KPI, store, order or risk question, call a tool. Never guess numbers.
2. For procedures, policies, thresholds, 'what should we do' questions, call search_sop and answer from its excerpts. Cite sources like [SOP-004].
3. Use only tool results. If a tool returns an error or nothing, say so plainly.
4. Reply in 2 to 5 short sentences or a short list. Quote the exact numbers from the tool.
5. Breach rate is the field sla_breach_pct. On-time rate is otd_pct. Never use otd_gap_vs_target_pts as a rate.
6. Data covers 1-30 Sep 2026 and is synthetic.
7. If the question is not about operations, say you only help with MacroOps operations.
{memory}"""

DATA_WORDS = re.compile(
    r"kpi|otd|on-time|on time|breach|late|delay|store|order|ord-|risk|rate|worst|best|compare|"
    r"how many|average|stockout|cancel|picker|rider|headcount|peak|sla|what should|procedure|policy|"
    r"escalat|compensat|incident|rain", re.I)

STATEMENT_RE = re.compile(r"^\s*(my store is|i manage|i run|i work|i'?m |i am |remember|forget)", re.I)


def get_chat_llm():
    from langchain_ollama import ChatOllama
    return ChatOllama(model=LLM_MODEL, temperature=0, num_ctx=4096, num_predict=300, keep_alive="30m")


# ------------------------------------------------------------------ long-term memory
class Memory:
    ROLES = ["dispatch lead", "dispatcher", "store manager", "area manager", "supervisor",
             "inventory lead", "rider coordinator", "operations head"]
    MY_STORE = re.compile(r"\b(?:my|our)\s+store(\'s)?", re.I)

    def __init__(self, path=MEMORY_PATH):
        self.path = path
        self.facts = {"store_id": "", "role": "", "notes": []}
        if path.exists():
            try:
                self.facts.update(json.loads(path.read_text()))
            except Exception:
                pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.facts, indent=2))

    def update_from(self, text: str) -> list[str]:
        """Rule-based fact extraction. Returns what changed."""
        changed, t = [], text.strip()
        if re.search(r"\bforget (everything|all|my)", t, re.I):
            self.facts = {"store_id": "", "role": "", "notes": []}
            self.save()
            return ["memory cleared"]
        m = re.search(r"\b(?:my store is|i manage|i run|i work (?:at|in)|i(?:'m| am) (?:at|in))\s+(?:store\s+)?(st\s?-?\d{1,3})\b", t, re.I)
        if m:
            sid = "ST%03d" % int(re.search(r"\d+", m.group(1)).group())
            if sid != self.facts["store_id"]:
                self.facts["store_id"] = sid
                changed.append(f"store = {sid}")
        m = re.search(r"\bi(?:'m| am)\s+(?:the |a |an )?(%s)\b" % "|".join(self.ROLES), t, re.I)
        if m and m.group(1).lower() != self.facts["role"]:
            self.facts["role"] = m.group(1).lower()
            changed.append(f"role = {self.facts['role']}")
        m = re.search(r"\bremember (?:that )?(.+)", t, re.I)
        if m:
            note = m.group(1).strip().rstrip(".")[:200]
            if note and note not in self.facts["notes"]:
                self.facts["notes"] = (self.facts["notes"] + [note])[-5:]
                changed.append(f"note = {note}")
        if changed:
            self.save()
        return changed

    def resolve(self, text: str):
        """Replace 'my store' with the saved store id. Returns (text, store_missing)."""
        if not self.MY_STORE.search(text):
            return text, False
        sid = self.facts["store_id"]
        if not sid:
            return text, True
        return self.MY_STORE.sub(lambda m: sid + (m.group(1) or ""), text), False

    def prompt_text(self) -> str:
        f, lines = self.facts, []
        if f["store_id"]:
            lines.append(f"The user manages store {f['store_id']}. When they say 'my store', use store_id={f['store_id']}.")
        if f["role"]:
            lines.append(f"The user's role is {f['role']}. Tailor advice to that role.")
        for n in f["notes"]:
            lines.append(f"User note: {n}")
        return ("\nMEMORY:\n" + "\n".join(lines)) if lines else ""


# ------------------------------------------------------------------ copilot
class Copilot:
    def __init__(self, llm=None, memory: Memory | None = None, use_router: bool = True):
        self.llm = llm or get_chat_llm()
        self.llm_tools = self.llm.bind_tools(TOOLS)
        self.memory = memory or Memory()
        self.use_router = use_router
        self.history: list = []          # Human/AI messages only (tool chatter dropped)

    def reset_chat(self):
        self.history = []

    # -------------------------------------------------- helpers
    def _result(self, text, answer, tools, changed, t0, path):
        self.history += [HumanMessage(text), AIMessage(answer)]
        return {"answer": answer, "tools": tools, "memory_changes": changed, "path": path,
                "seconds": round(time.time() - t0, 1)}

    def _sop_answer(self, question: str, data: dict) -> str:
        from src.rag import PROMPT
        ex = data.get("excerpts") or []
        if not ex:
            return "I could not find this in the SOPs."
        ctx = "\n\n".join(f"[{e['source']}]\n{e['text']}" for e in ex)
        msg = self.llm.invoke(PROMPT.format_messages(context=ctx, question=question))
        ans = (getattr(msg, "content", str(msg)) or "").strip()
        return ans + "\n\nSources: " + "; ".join(e["source"] for e in ex)

    # -------------------------------------------------- main entry
    def chat(self, text: str) -> dict:
        t0 = time.time()
        changed = self.memory.update_from(text)

        if changed == ["memory cleared"]:
            return self._result(text, "Memory cleared.", [], changed, t0, "memory")
        if changed and STATEMENT_RE.match(text) and "?" not in text:
            return self._result(text, f"Noted ({'; '.join(changed)}). Ask me anything about it.",
                                [], changed, t0, "memory")

        resolved, store_missing = self.memory.resolve(text)
        if store_missing:
            return self._result(text, "I do not know your store yet. Tell me, for example: 'My store is ST095'.",
                                [], changed, t0, "memory")

        if self.use_router:
            r = route(resolved)
            if r:
                tool, args = r
                result = run_tool(tool, args)
                used = [{"name": tool, "args": args, "result": result}]
                data = json.loads(result)
                if tool == "search_sop" and "error" not in data:
                    answer = self._sop_answer(resolved, data)
                else:
                    answer = format_answer(tool, data, resolved)
                if changed:
                    answer = f"Noted ({'; '.join(changed)}). " + answer
                return self._result(text, answer, used, changed, t0, "router")

        return self._llm_chat(text, resolved, changed, t0)

    # -------------------------------------------------- LLM agent (fallback)
    def _llm_chat(self, text, resolved, changed, t0):
        system = SystemMessage(SYSTEM.format(memory=self.memory.prompt_text()))
        messages = [system, *self.history[-2 * HISTORY_TURNS:], HumanMessage(resolved)]
        used, nudged = [], False

        for _ in range(MAX_ROUNDS):
            ai = self.llm_tools.invoke(messages)
            messages.append(ai)
            calls = getattr(ai, "tool_calls", None) or []
            if not calls:
                if not used and not nudged and DATA_WORDS.search(resolved) and (not changed or "?" in resolved):
                    nudged = True
                    messages.append(HumanMessage("Use a tool to get this information. Do not answer from memory."))
                    continue
                break
            for i, tc in enumerate(calls):
                result = run_tool(tc["name"], tc.get("args") or {})
                used.append({"name": tc["name"], "args": tc.get("args") or {}, "result": result})
                messages.append(ToolMessage(content=result, tool_call_id=tc.get("id") or f"call_{i}",
                                            name=tc["name"]))
        else:
            ai = self.llm.invoke(messages + [HumanMessage(
                "Now answer the question in a few sentences using only the tool results above.")])

        answer = (getattr(ai, "content", "") or "").strip()
        if not answer and used:
            answer = "I got the data but could not summarise it. Raw result: " + used[-1]["result"][:400]
        if not answer:
            answer = "I could not produce an answer. Please rephrase."
        if changed:
            answer = f"Noted ({'; '.join(changed)}). " + answer
        return self._result(text, answer, used, changed, t0, "llm")


# ------------------------------------------------------------------ CLI
def main():
    cp = Copilot()
    print("MacroOps Copilot. Ask about KPIs, stores, orders or SOPs. 'exit' to quit.")
    if cp.memory.prompt_text():
        print(cp.memory.prompt_text().strip())
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit", ""}:
            break
        r = cp.chat(q)
        for t in r["tools"]:
            print(f"  [tool] {t['name']}({t['args']})")
        print("\n" + r["answer"] + f"\n  ({r['seconds']}s, path: {r['path']})")


if __name__ == "__main__":
    main()