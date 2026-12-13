import sys, os, json, collections
exec(open(sys.argv[1]).read().split("clicks = [i")[0])
mac = collections.defaultdict(dict)
for l in open(os.path.expanduser("~/Downloads/halo-data/setup_test/replies.jsonl")):
    x = json.loads(l); mac[x["arm"]][x["id"]] = x["raw"]
def act(text):
    return (parse_action(text or "") or {}).get("name")
def good(i, text):
    return score_action(parse_action(text or ""), exp[i], 0.0, "exact") > .999
shared = [i for i in rows if i in mac["on1120"] and i in mac["fmt1120"]]
print("shared ids", len(shared))
typed = [i for i in shared if exp[i]["name"] == "click" and act(runs["exact_untrained"][i]["reply"]) == "keyboard_type"]
print("the click screens where GPU untrained (no-think) typed:", len(typed))
def row(label, get):
    c = collections.Counter(str(act(get(i))) for i in typed)
    print(f"  {label:34s} chose click {c['click']:2d}  typed {c['keyboard_type']:2d}  other {len(typed)-c['click']-c['keyboard_type']}  right {sum(good(i, get(i)) for i in typed)}")
row("GPU untrained no-think", lambda i: runs["exact_untrained"][i]["reply"])
row("GPU trained step 250 no-think", lambda i: runs["exact_trained"][i]["reply"])
row("Mac untrained no-think (4-bit)", lambda i: mac["fmt1120"][i])
row("Mac untrained THINKING (4-bit)", lambda i: mac["on1120"][i])
clicks = [i for i in shared if exp[i]["name"] == "click"]
print("all", len(clicks), "click screens:")
for label, get in (("GPU untrained no-think", lambda i: runs["exact_untrained"][i]["reply"]), ("GPU trained no-think", lambda i: runs["exact_trained"][i]["reply"]),
                   ("Mac untrained no-think", lambda i: mac["fmt1120"][i]), ("Mac untrained thinking", lambda i: mac["on1120"][i])):
    print(f"  {label:26s} chose click {sum(act(get(i))=='click' for i in clicks):2d}  right {sum(good(i, get(i)) for i in clicks):2d}  all-screen right {sum(good(i, get(i)) for i in shared)}")
a = {i for i in shared if good(i, runs["exact_trained"][i]["reply"]) and not good(i, runs["exact_untrained"][i]["reply"])}
print("screens won by training (GPU):", len(a), " of which Mac thinking untrained right:", sum(good(i, mac["on1120"][i]) for i in a), " Mac no-think untrained right:", sum(good(i, mac["fmt1120"][i]) for i in a))
