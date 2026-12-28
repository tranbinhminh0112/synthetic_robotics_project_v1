#!/usr/bin/env python
"""Format study, Stage 7: tables from the evaluator's result.json files.

Reads <eval_root>/<cond>_<set>/result.json (JSON lines written by
streamvln_eval.py, one per episode). <cond> is R0 (base) or R<k>_s<seed>
(format k, training seed); <set> is original or shuffled. Writes summary.json
and summary.md next to them:

1. every run: SR, SPL, OSR, NE;
2. per format: SR / SPL over seeds (mean, sd), and the paired difference to R0
   on the same episodes with a 95% bootstrap CI (each episode's success
   averaged over seeds first). The bootstrap resamples TRAJECTORIES, not
   episodes: the 300 test episodes are 100 paths x 3 instructions and episodes
   of one path mostly succeed or fail together, so resampling episodes would
   make the interval too narrow. A format "helps" only if its interval excludes 0;
3. language use: SR on shuffled instructions vs SR on the SAME episodes with
   their own instructions.

    envs/vln-base/bin/python fmt_study/summarize.py data/fmt_study/runs/<tag>/eval
"""
import argparse, gzip, json, random, re, statistics as st
from pathlib import Path


def load(f):
    eps = {}
    for l in f.read_text().splitlines():
        l = l.strip()
        if l.startswith("{"):
            e = json.loads(l)
            if "success" in e:
                eps[(e["scene_id"], e["episode_id"])] = e
    return eps


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def boot_ci(diffs, groups, n=2000, seed=0):
    """95% CI of mean(diffs), resampling whole groups (trajectories)."""
    by = {}
    for d, g in zip(diffs, groups):
        by.setdefault(g, []).append(d)
    cl = list(by.values()); rng = random.Random(seed); k = len(cl)
    ms = []
    for _ in range(n):
        pick = [cl[rng.randrange(k)] for _ in range(k)]
        ms.append(mean([d for c in pick for d in c]))
    ms.sort()
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def trajectory_map(path):
    try:
        return {(e["scene_id"].split("/")[-2], e["episode_id"]): e["trajectory_id"]
                for e in json.load(gzip.open(path))["episodes"]}
    except (OSError, KeyError):
        return {}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("eval_root", type=Path)
    p.add_argument("--episodes", type=Path, default=Path(__file__).resolve().parent / "eval" / "episodes.json.gz",
                   help="frozen test set, for episode -> trajectory")
    a = p.parse_args(argv)
    traj = trajectory_map(a.episodes)
    runs = {}
    for f in sorted(a.eval_root.glob("*/result.json")):
        cond, _, iset = f.parent.name.rpartition("_")
        eps = load(f)
        if eps:
            runs[(cond, iset)] = eps
    m = lambda eps, k: mean([float(e[k]) for e in eps.values()])
    out = {"runs": {}, "formats": {}, "language": {}}
    L = ["## Every run", "", "| condition | set | n | SR | SPL | OSR | NE (m) |", "|---|---|---|---|---|---|---|"]
    for (cond, iset), eps in sorted(runs.items()):
        r = {"n": len(eps), "SR": m(eps, "success"), "SPL": m(eps, "spl"), "OSR": m(eps, "os"), "NE": m(eps, "ne")}
        out["runs"][f"{cond}_{iset}"] = r
        L.append(f"| {cond} | {iset} | {r['n']} | {r['SR']:.3f} | {r['SPL']:.3f} | {r['OSR']:.3f} | {r['NE']:.2f} |")

    base = runs.get(("R0", "original"))
    fmts = sorted({re.sub(r"_s\d+$", "", c) for c, s in runs if c != "R0" and s == "original"})
    L += ["", "## Per format (original instructions)", "",
          "| format | seeds | SR mean | SR sd | SPL mean | SR - R0 (paired) | 95% CI | episodes |",
          "|---|---|---|---|---|---|---|---|"]
    if base:
        L.append(f"| R0 | - | {m(base, 'success'):.3f} | - | {m(base, 'spl'):.3f} | - | - | {len(base)} |")
    for fm in fmts:
        seeds = sorted((c, eps) for (c, s), eps in runs.items() if s == "original" and re.fullmatch(rf"{fm}_s\d+", c))
        srs = [m(eps, "success") for _, eps in seeds]
        spls = [m(eps, "spl") for _, eps in seeds]
        row = {"seeds": [c for c, _ in seeds], "SR": srs, "SR_mean": mean(srs),
               "SR_sd": st.stdev(srs) if len(srs) > 1 else None, "SPL_mean": mean(spls)}
        diff_txt, ci_txt, n_txt = "-", "-", "-"
        if base:
            common = set(base).intersection(*[set(eps) for _, eps in seeds])
            ks = sorted(common)
            per_ep = [mean([float(eps[k]["success"]) for _, eps in seeds]) - float(base[k]["success"]) for k in ks]
            if per_ep:
                lo, hi = boot_ci(per_ep, [traj.get(k, k) for k in ks])
                row.update({"diff_vs_R0": mean(per_ep), "ci95": [lo, hi], "episodes": len(per_ep)})
                diff_txt, ci_txt, n_txt = f"{mean(per_ep):+.3f}", f"[{lo:+.3f}, {hi:+.3f}]", str(len(per_ep))
        out["formats"][fm] = row
        sd = f"{row['SR_sd']:.3f}" if row["SR_sd"] is not None else "-"
        L.append(f"| {fm} | {len(seeds)} | {row['SR_mean']:.3f} | {sd} | {row['SPL_mean']:.3f} | {diff_txt} | {ci_txt} | {n_txt} |")

    L += ["", "## Language use (same episodes, own vs shuffled instructions)", "",
          "| condition | episodes | SR own | SR shuffled | drop |", "|---|---|---|---|---|"]
    for (cond, iset), sh in sorted(runs.items()):
        if iset != "shuffled" or (cond, "original") not in runs:
            continue
        orig = runs[(cond, "original")]
        ks = sorted(set(sh) & set(orig))
        if not ks:
            continue
        so, ss = mean([float(orig[k]["success"]) for k in ks]), mean([float(sh[k]["success"]) for k in ks])
        out["language"][cond] = {"episodes": len(ks), "SR_own": so, "SR_shuffled": ss, "drop": so - ss}
        L.append(f"| {cond} | {len(ks)} | {so:.3f} | {ss:.3f} | {so - ss:+.3f} |")

    (a.eval_root / "summary.json").write_text(json.dumps(out, indent=1))
    (a.eval_root / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
