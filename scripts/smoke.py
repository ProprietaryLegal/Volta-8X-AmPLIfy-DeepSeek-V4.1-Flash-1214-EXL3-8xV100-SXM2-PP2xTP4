#!/usr/bin/env python3
"""smoke.py URL: questions whose answers are known beforehand, through the chat route: arithmetic without thinking, a reasoning answer with its
reasoning apart, one tool call, two at once and the answer from their results, and a line hidden in a prompt of about 90,000 tokens.
One PASS or FAIL line each. Exit 0 all pass, 1 one failed, 2 the server does not answer."""
import json
import sys
import urllib.error
import urllib.request

U = sys.argv[1]
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))  # straight to the server, whatever http_proxy says
try:
    with urllib.request.urlopen(U + "/v1/models", timeout=30) as r:
        MODEL = json.load(r)["data"][0]["id"]
except (urllib.error.URLError, OSError) as error:
    print(f"smoke.py: no server answers at {U} ({error}); start it with scripts/start.sh", file=sys.stderr)
    sys.exit(2)
TOOL = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of one city",
         "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def ask(messages, n=2000, thinking=True, **more):
    body = {"model": MODEL, "messages": messages, "max_tokens": n, "temperature": 0, "chat_template_kwargs": {"thinking": thinking}, **more}
    req = urllib.request.Request(U + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.load(r)
    except urllib.error.HTTPError as error:
        sys.exit(f"smoke.py: the server refused a question: {error.code} {error.read()[:300].decode(errors='replace')}")
    except OSError as error:
        sys.exit(f"smoke.py: the server stopped answering ({error}); see build/run/server.log")
    return d["choices"][0]["message"], d["choices"][0]["finish_reason"], d["usage"]


WORDS = "copper linen walnut barley cobalt candle marble saddle ribbon anchor lantern pepper".split()
bad = 0
def case(name, ok, detail):
    global bad
    bad += not ok
    print(f"SMOKE {name}: {'PASS' if ok else 'FAIL'} ({detail})", flush=True)


user = lambda t: [{"role": "user", "content": t}]
m, fin, _ = ask(user("What is 17 * 23? Reply with the number only."), 50, thinking=False)
case("plain", (m["content"] or "").strip().rstrip(".") == "391" and not m.get("reasoning") and not m.get("reasoning_content"), fin)
m, fin, u = ask(user("A train leaves at 14:35 and arrives at 17:10 the same day, after stopping 20 minutes on the way. For how many "
                     "minutes was it moving? End with the number alone on the last line."))
why = m.get("reasoning") or m.get("reasoning_content") or ""
case("reasoning", (m["content"] or "").strip().split("\n")[-1].strip("* .") == "135" and len(why) > 20 and "</think>" not in (m["content"] or "") + why, f"{fin}, {u['completion_tokens']} tokens")
m, fin, _ = ask(user("What is the weather in Charleston right now?"), tools=TOOL)
calls = m.get("tool_calls") or []
args = [json.loads(c["function"]["arguments"]) for c in calls]
case("one tool", fin == "tool_calls" and len(calls) == 1 and calls[0]["function"]["name"] == "get_weather" and "charleston" in args[0]["city"].lower(), f"{fin}, {len(calls)} call(s)")
q = user("Call the tool for Charleston and for Columbia in parallel, both in one step, then tell me which city is warmer.")
m, fin, _ = ask(q, tools=TOOL)
calls = m.get("tool_calls") or []
cities = sorted(json.loads(c["function"]["arguments"])["city"].lower().split(",")[0] for c in calls)
case("parallel tools", fin == "tool_calls" and cities == ["charleston", "columbia"], f"{fin}, {len(calls)} call(s)")
if len(calls) == 2:
    temps = {"charleston": "61 F", "columbia": "48 F"}
    back = [{"role": "tool", "tool_call_id": c["id"], "content": temps[json.loads(c["function"]["arguments"])["city"].lower().split(",")[0]]} for c in calls]
    m2, fin, _ = ask(q + [{k: v for k, v in m.items() if k in ("role", "content", "tool_calls", "reasoning", "reasoning_content") and v}] + back, tools=TOOL)
    case("answer from tool results", "charleston" in (m2["content"] or "").lower() and fin == "stop", fin)
# A long text that is nowhere on the internet and the same every time: a stock list by a small random number generator.
seed, lines = 1214, []
for n in range(5200):
    seed = (seed * 1103515245 + 12345) % 2**31
    lines.append(f"Shelf {n + 1}: {seed % 97 + 3} boxes of {WORDS[seed // 97 % 12]} {WORDS[seed // 1201 % 12]}, checked on day {seed // 7919 % 365 + 1}.")
text = "\n".join(lines)
cut = text.index("\n", len(text) * 37 // 100)
needle = "\nNote: the maintenance code of locker 58 is 7304-KESTREL.\n"
m, fin, u = ask(user(text[:cut] + needle + text[cut:] + "\n\nWhat is the maintenance code of locker 58? Reply with the code only."))
case("needle", (m["content"] or "").strip().strip("`.") == "7304-KESTREL" and u["prompt_tokens"] > 70_000, f"{fin}, prompt {u['prompt_tokens']} tokens")
print("SMOKE " + ("FAIL" if bad else "PASS"))
sys.exit(1 if bad else 0)
