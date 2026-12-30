"""Offline review of this archived study. No credentials, ML packages or network."""
import csv
import json
from math import isclose, isfinite
from statistics import mean, median
import re

if __package__:
    from .grid_figure import draw
else:
    from grid_figure import draw

METHODS = {"upstream": "默认前缀", "uniform": "全程均匀", "unit": "单位尺度",
           "control": "对照尺度", "copy": "复制对照"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def matched_arms(path, counts):
    groups = {}
    for r in rows(path):
        gene, method = r["gene"], r["method"]
        arm = groups.setdefault(gene, {})
        require(method in METHODS and method not in arm, "unexpected or duplicate score")
        arm[method] = float(r["energy"]), float(r["delta_r"]), int(r["n"])
        require(all(isfinite(x) for x in arm[method]) and int(r["n"]) > 0, "invalid score")
    require(len(groups) == counts["perturbations"], "wrong count of perturbations")
    for arm in groups.values():
        require(arm.keys() == METHODS.keys() and len({v[2] for v in arm.values()}) == 1,
                "incomplete or unpaired perturbation")
    require(sum(g["control"][2] for g in groups.values()) == counts["cells"], "wrong cell count")
    return groups


def compare(path, counts, run):
    groups = matched_arms(path / "scores.csv", counts)
    pairs = {r["other"]: r for r in rows(path / "paired.csv") if r["metric"] == "energy"}
    means = {r["method"]: r for r in rows(path / "means.csv")}
    out = {}
    for method in METHODS:
        ed, corr = (mean(g[method][i] for g in groups.values()) for i in (0, 1))
        require(isclose(ed, float(means[method]["energy"]), abs_tol=1e-10) and
                isclose(corr, float(means[method]["delta_r"]), abs_tol=1e-10), "means mismatch")
        out[method] = ed
        out[method + "_r"] = corr
        if method == "control":
            continue
        d = [g["control"][0] - g[method][0] for g in groups.values()]
        pair = pairs[method]
        wins = sum(x < 0 for x in d)
        require(int(pair["n"]) == len(d) and isclose(mean(d), float(pair["diff"]), abs_tol=1e-10)
                and isclose(wins/len(d), float(pair["win_fraction"])), "paired results mismatch")
        lo, hi = float(pair["lo"]), float(pair["hi"])
        require(isfinite(lo) and isfinite(hi) and lo <= hi, "invalid interval")
        out[method + "_effect"] = f"{mean(d):+.4f} [{lo:+.4f}, {hi:+.4f}]"
        out[method + "_median"] = median(d)
        out[method + "_wins"] = wins
    require(float(pairs["upstream"]["hi"]) < 0 and
            all(float(pairs[m]["lo"]) > 0 for m in ("uniform", "unit")) and
            float(pairs["copy"]["lo"]) < 0 < float(pairs["copy"]["hi"]),
            "direction or intervals have changed; revisit the interpretation")
    out["both"] = sum(g["control"][0] < min(g["copy"][0], g["uniform"][0])
                      for g in groups.values())
    out["uniform_gain_abs"] = out["upstream"] - out["uniform"]
    out["control_gain"] = 1 - out["control"] / out["upstream"]
    out["uniform_wins_default"] = sum(g["uniform"][0] < g["upstream"][0] for g in groups.values())
    out["pairs"] = "\n".join(
        f"| {label} | {out[m]:.4f} | {out[m+'_r']:.4f} | " +
        (f"{out[m+'_effect']} | {out[m+'_wins']}/{len(groups)} |" if m != "control"
         else "参照 | — |") for m, label in METHODS.items())
    ranked = sorted(groups, key=lambda k: groups[k]["control"][0]-groups[k]["uniform"][0])
    cases = rows(path / "cases.csv")
    require([c["gene"] for c in cases] == [ranked[0], ranked[len(ranked)//2], ranked[-1]],
            "case selection is no longer minimum, upper middle, maximum")
    case_rows = []
    for item in cases:
        gene = item["gene"]
        g = groups[gene]
        diff = g["control"][0] - g["uniform"][0]
        require(isclose(diff, float(item["difference"]), abs_tol=1e-10), "case mismatch")
        case_rows.append(f"| {gene} | {g['control'][2]} | {g['uniform'][0]:.4f} | "
                         f"{g['control'][0]:.4f} | {diff:+.4f} | {g['copy'][0]:.4f} |")
    out["cases"] = "\n".join(case_rows)
    out["first"], out["middle"], out["last"] = [c["gene"] for c in cases]
    for key in ("first", "middle", "last"):
        g = groups[out[key]]
        require((g["copy"][0] < min(g["control"][0], g["uniform"][0])) if key != "middle"
                else g["copy"][0] > max(g["control"][0], g["uniform"][0]), "check case narrative")
    require(run["real_cells"] == counts["cells"] and run["part"] == "test", "wrong run")
    return out


def inspect_grids(table, run):
    k = run["steps"]
    measured = run["timesteps_descending"]
    require(k == 100 and [int(r["order"]) for r in table] == list(range(k)), "invalid grid rows")
    out, lines = {}, []
    targets, grids = {}, {}
    for m, label in (("unit", "单位尺度"), ("control", "对照尺度"), ("median", "中位数尺度（仅构造网格）")):
        raw = [float(r[m + "_target"]) for r in table]
        require(raw[0] == 0 and raw[-1] == 999 and all(x < y for x, y in zip(raw, raw[1:])),
                "invalid target order")
        targets[m] = list(map(round, raw))
        grid = [int(r[m]) for r in table]
        expected = [0]
        for j in range(1, k-1):
            expected.append(min(1000-k+j, max(expected[-1]+1, targets[m][j])))
        require(expected + [999] == grid, "integer spacing constraint violated")
        if m != "median":
            require(grid[::-1] == measured[m], "grid differs from inference log")
        grids[m] = grid
        unique = len(set(targets[m]))
        moved = sum(x != y for x, y in zip(grid, targets[m]))
        low = sum(x < 100 for x in grid)
        first = " → ".join(map(str, grid[::-1][:3]))
        out[m+"_unique"], out[m+"_moved"], out[m+"_low"] = unique, moved, low
        lines.append(f"| {label} | {unique} | {moved} | {low} | {first} |")
    out["grid_rows"] = "\n".join(lines)
    out["same_before"] = sum(x == y for x, y in zip(targets["control"], targets["median"]))
    out["same_after"] = sum(x == y for x, y in zip(grids["control"], grids["median"]))
    diffs = [i+1 for i, (a, b) in enumerate(zip(grids["control"][::-1], grids["median"][::-1])) if a != b]
    require(diffs and diffs == list(range(diffs[0], diffs[-1]+1)), "revisit the grid comparison")
    out.update(d1=diffs[0], d2=diffs[-1], mid_target=float(table[50]["control_target"]),
               mid_index=grids["control"][50], sd=run["control_sd_quantiles"][2])
    return out


def evidence(records, catalog):
    a, b, obs, refs = records
    trace, sources = obs["search"], obs["sources"]
    queries = a["answer"]["queries"]
    require([s["ref"] for s in sources] == list(range(1, len(sources)+1)), "broken record IDs")
    by_title = {s["title"]: s["ref"] for s in sources}
    seen, qrows = set(), []
    for term in queries:
        events = [e for e in trace if e["term"] == term]
        require([e["mode"] for e in events] == ["title", "search"] and not events[0]["items"],
                "review the title-search fallback")
        ids = [by_title[t["title"]] for t in events[1]["items"]]
        seen.update(ids)
        qrows.append(f"| {term} | {len(events[0]['items'])} | {len(ids)} | "
                     + "、".join(map(str, ids)) + " |")
    require(seen == set(range(4, 4 + obs["model_new"])) and not (seen & refs),
            "draft use of retrieved records has changed")
    require(len(sources) == 21 and len(queries) == 5 and refs == {1, 3, 19, 20, 21},
            "review the archived search before reusing these notes")
    out = dict(search_rows="\n".join(qrows), requests=len(trace), n_queries=len(queries),
               new=len(seen), total=len(sources), date=a["time"][:10],
               tokens=sum(q["usage"]["total_tokens"] for q in (a, b)),
               model=a["model"], mentions="、".join(map(str, sorted(refs))),
               updated=catalog["checked"])
    cuts, references = [], []
    for item in catalog["sources"]:
        key, title, url = item["key"], item["title"], item["url"]
        require(key not in out and url.startswith("https://"), "broken literature entry")
        if "record" in item:
            src = sources[item["record"] - 1]
            require(src["title"].casefold() == title.casefold() or
                    (key == "pat" and url.split("#")[0] == src["url"]), "wrong paper number")
        if "scispace" in item:
            search = catalog["searches"][item["search"]-1]
            require(1 <= item["rank"] <= search["returned"], "wrong supplementary rank")
            cuts.append(key)
        out[key] = url
        detail = f" · [检索记录]({item['scispace']})" if "scispace" in item else ""
        references.append(f"- {item['author']}，[{title}]({url})，{item['venue']}。{item['scope']}。{detail}")
    out["references"] = "\n".join(references)
    out["supplement"] = sum(q["returned"] for q in catalog["searches"])
    out["selected"] = len(cuts)
    return out


def build(root, records):
    agent = root / "agent"
    test = root / "results/test"
    split = read_json(root / "results/split.json")
    meta = read_json(test / "run.json")
    table = rows(agent/"grid_audit.csv")
    data = evidence(records, read_json(agent/"literature.json"))
    data.update(compare(test, split["test"], meta))
    data.update(inspect_grids(table, meta))
    data.update(n=split["test"]["perturbations"], cells=split["test"]["cells"],
                seen=split["test"]["seen_in_other_lines"], controls=split["controls_target"],
                genes=meta["n_genes"], seed=meta["seed"], steps=meta["steps"])
    paper = (agent/"survey.md.in").read_text(encoding="utf8").format_map(data)
    for target in re.findall(r"\]\(([^)]+)\)", paper):
        if not target.startswith("https://"):
            require((root / target.split("#")[0]).exists() or target == "figures/grid_audit.svg",
                    "missing local link " + target)
    return {"related_work.md": paper, "figures/grid_audit.svg": draw(table)}


def publish(root, records, write):
    rendered = build(root, records)
    for name, content in rendered.items():
        file = root / name
        if write:
            file.write_bytes(content.encode("utf8"))
        if not file.is_file() or file.read_text(encoding="utf8") != content:
            raise SystemExit(name + " is stale. Inspect the inputs, then run survey --write.")
    print("PASS | sources, paired scores, cases and grid positions agree. "
          "Offline review and figure " + ("rebuilt." if write else "verified."))
