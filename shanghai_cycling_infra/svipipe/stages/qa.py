"""Stage 7: reliability and replication checks.

From the comparison log: answer validity, draws, position bias (does the
image shown first win more often than half the time?), latency and tokens,
convergence, split-half reliability (Bradley-Terry on two random halves,
Spearman-Brown corrected), Elo vs Bradley-Terry, image-only vs geo-context.

Optional replication checks against the EPB materials (`qa` section):
- human Elo of the EPB anchors (run on a register-ed anchor work_dir);
- EPB MLLM scores, EPB lane-separation labels and EPB GVI at the same points
  (nearest point within `match_m`; the imagery differs in date).

Output (`07_qa/`): report.md, qa.json, convergence.png.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from svipipe import geo
from svipipe.config import Config, resolve_path
from svipipe.manifest import now
from svipipe.mllm.elo import bradley_terry, spearman
from svipipe.mllm.store import Store

log = logging.getLogger(__name__)
STAGE = "07_qa"
HUMAN_COLS = {"feasibility": "Bikeability_ELO", "accessibility": "Accessibility_ELO",
              "safety": "Safety_ELO", "comfort": "Comfort_ELO", "pleasantness": "Pleasantness_ELO"}
EPB_SCORE_FILES = {"feasibility": "feasibility", "accessibility": "accessibility", "safety": "safety",
                   "comfort": "comfort", "pleasantness": "pleasant"}


def _md_table(df: pd.DataFrame) -> str:
    head = "| | " + " | ".join(map(str, df.columns)) + " |"
    sep = "|---" * (len(df.columns) + 1) + "|"
    body = ["| " + str(i) + " | " + " | ".join(str(v) for v in row) + " |" for i, row in zip(df.index, df.values)]
    return "\n".join([head, sep, *body])


def _f(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def diagnostics(comp: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run, c in comp.groupby("run"):
        v = c[c["valid"] == 1]
        decisive = v[v["outcome_a"] != 0.5]
        first_won = ((decisive["outcome_a"] == 1.0) & (decisive["shown_first"] == "a")) | \
                    ((decisive["outcome_a"] == 0.0) & (decisive["shown_first"] == "b"))
        rows.append({
            "run": run, "answered": len(c), "valid_share": len(v) / max(len(c), 1),
            "draw_share": float((v["outcome_a"] == 0.5).mean()) if len(v) else np.nan,
            "first_shown_wins": float(first_won.mean()) if len(decisive) else np.nan,
            "latency_p50_s": float(c["latency_s"].median()) if c["latency_s"].notna().any() else np.nan,
            "prompt_tokens": float(c["prompt_tokens"].mean()) if c["prompt_tokens"].notna().any() else np.nan,
            "completion_tokens": float(c["completion_tokens"].mean()) if c["completion_tokens"].notna().any() else np.nan,
            "attempts_mean": float(c["attempts"].mean()),
            "top_error": c["error"].dropna().str.slice(0, 60).value_counts().head(1).to_dict(),
        })
    return pd.DataFrame(rows)


def split_half(comp: pd.DataFrame, items: list[str], seed: int = 0) -> dict:
    out = {}
    rng = np.random.default_rng(seed)
    for run, c in comp[comp["valid"] == 1].groupby("run"):
        mask = rng.random(len(c)) < 0.5
        halves = []
        for part in (c[mask], c[~mask]):
            halves.append(bradley_terry(items, list(zip(part["item_a"], part["item_b"], part["outcome_a"]))))
        r = spearman(halves[0], halves[1])
        out[run] = {"spearman_halves": r, "spearman_brown": 2 * r / (1 + r) if np.isfinite(r) and r > -1 else np.nan}
    return out


def _nearest(src_xy: np.ndarray, ref_xy: np.ndarray, max_m: float) -> tuple[np.ndarray, np.ndarray]:
    d, i = cKDTree(ref_xy).query(src_xy)
    return i, d <= max_m


def _xy(lon, lat, epsg):
    return np.c_[geo.metric_transformer(epsg).transform(np.asarray(lon, float), np.asarray(lat, float))]


def run(cfg: Config) -> dict:
    q = cfg.section("qa")
    w = cfg.work_dir
    st = cfg.stage_dir(STAGE)
    res: dict = {"written_at": now()}
    lines = ["# QA report", "", f"- run `{cfg.run_name}`, written {res['written_at']}", ""]

    db = w / "05_mllm" / "comparisons.sqlite"
    scores = pd.read_parquet(w / "05_mllm" / "scores.parquet") if (w / "05_mllm" / "scores.parquet").exists() else None
    if db.exists():
        store = Store(db)
        comp = pd.DataFrame(store.comparisons(), columns=[
            "run", "round", "idx", "item_a", "item_b", "shown_first", "valid", "outcome_a", "shown_winner",
            "error", "confidence", "score_a", "score_b", "latency_s", "prompt_tokens", "completion_tokens",
            "attempts"])
        rounds = pd.DataFrame(store.round_table(), columns=["run", "round", "n_pairs", "n_valid",
                                                            "mean_abs_change", "rank_stability", "min_games",
                                                            "finished_at"])
        store.close()
        diag = diagnostics(comp)
        res["diagnostics"] = diag.to_dict("records")
        lines += ["## Comparisons", "",
                  "| run | answered | valid | draws | first shown wins | p50 latency (s) | tokens in / out |",
                  "|---|---|---|---|---|---|---|"]
        for r in diag.itertuples():
            lines.append(f"| {r.run} | {r.answered:,} | {r.valid_share:.1%} | {_f(r.draw_share)} | "
                         f"{_f(r.first_shown_wins)} | {_f(r.latency_p50_s, 1)} | "
                         f"{_f(r.prompt_tokens, 0)} / {_f(r.completion_tokens, 0)} |")
        lines += ["", "'first shown wins' far from 0.5 means position bias (order is randomised, so it "
                  "adds noise, not bias, to the ratings).", ""]
        if scores is not None:
            items = sorted(scores["view_id"].unique())
            sh = split_half(comp, items)
            res["split_half"] = sh
            lines += ["## Reliability", "", "| run | split-half Spearman | Spearman-Brown | Elo vs BT |",
                      "|---|---|---|---|"]
            for run, d in sh.items():
                dim, ver = run.split("|")
                s = scores[(scores["dimension"] == dim) & (scores["version"] == ver)]
                lines.append(f"| {run} | {_f(d['spearman_halves'])} | {_f(d['spearman_brown'])} | "
                             f"{_f(spearman(s['elo'], s['bt']))} |")
            lines.append("")
            both = scores.pivot_table(index="view_id", columns=["dimension", "version"], values="bt")
            dims = sorted({d for d, _ in both.columns})
            pairs = [(d, spearman(both[(d, "image_only")], both[(d, "geo_context")]))
                     for d in dims if (d, "image_only") in both.columns and (d, "geo_context") in both.columns]
            if pairs:
                res["image_only_vs_geo_context"] = dict(pairs)
                lines += ["Image-only vs geo-context (Spearman, BT): " +
                          ", ".join(f"{d} {_f(r)}" for d, r in pairs), ""]
        if len(rounds):
            _plot_rounds(rounds, st / "convergence.png")
            lines += ["Convergence per round: `convergence.png`.", ""]

    # ---- replication checks
    pts_f = w / "01_snap" / "points.parquet"
    pts = pd.read_parquet(pts_f) if pts_f.exists() else None
    epsg = cfg.metric_epsg
    human = q.get("human_elo") or []
    if scores is not None and human:
        hs = []
        for k, f in enumerate(human):
            h = pd.read_csv(resolve_path(f))
            h["view_id"] = h["Original_Name"].str.rsplit(".", n=1).str[0]
            hs.append(h.set_index("view_id"))
        lines += ["## EPB anchors: MLLM vs human Elo", "",
                  "| dimension | version | n | Spearman | Pearson | human group 1 vs 2 |", "|---|---|---|---|---|---|"]
        res["human"] = []
        for (dim, ver), s in scores.groupby(["dimension", "version"]):
            col = HUMAN_COLS.get(dim)
            if not col:
                continue
            hm = pd.concat([h[col] for h in hs], axis=1).mean(axis=1)
            j = s.set_index("view_id")[["elo"]].join(hm.rename("human"), how="inner")
            between = spearman(hs[0][col], hs[1].reindex(hs[0].index)[col]) if len(hs) > 1 else np.nan
            rs = spearman(j["elo"], j["human"])
            rp = float(np.corrcoef(j["elo"], j["human"])[0, 1]) if len(j) > 2 else np.nan
            res["human"].append({"dimension": dim, "version": ver, "n": len(j), "spearman": rs, "pearson": rp,
                                 "human_between": between})
            lines.append(f"| {dim} | {ver} | {len(j)} | {_f(rs)} | {_f(rp)} | {_f(between)} |")
        lines += ["", "EPB anchors carry 6 human games per image and dimension, so the human scores are "
                  "noisy; the last column is their own ceiling.", ""]
    match_m = float(q.get("match_m", 15))
    if scores is not None and pts is not None and q.get("epb_scores_dir"):
        d0 = resolve_path(q["epb_scores_dir"])
        lines += ["## Same points, EPB scores (older imagery) vs this run", "",
                  "| dimension | version | matched points | Spearman |", "|---|---|---|---|"]
        res["epb_scores"] = []
        point_scores = scores.groupby(["pano_id", "dimension", "version"])["elo"].mean().reset_index()
        pp = pts.drop_duplicates("pano_id").set_index("pano_id")
        for (dim, ver), s in point_scores.groupby(["dimension", "version"]):
            fname = d0 / f"final_image_scores_{EPB_SCORE_FILES.get(dim, dim)}.csv"
            if not fname.exists():
                continue
            e = pd.read_csv(fname)
            s = s[s["pano_id"].isin(pp.index)]
            i, ok = _nearest(_xy(pp.loc[s["pano_id"], "lon"], pp.loc[s["pano_id"], "lat"], epsg),
                             _xy(e["longitude"], e["latitude"], epsg), match_m)
            r = spearman(s["elo"].to_numpy()[ok], e["final_elo"].to_numpy()[i[ok]])
            res["epb_scores"].append({"dimension": dim, "version": ver, "n": int(ok.sum()), "spearman": r})
            lines.append(f"| {dim} | {ver} | {int(ok.sum()):,} | {_f(r)} |")
        lines.append("")
    sep_f = w / "03_cv" / "separation.parquet"
    if pts is not None and sep_f.exists() and q.get("epb_separation"):
        ours = pd.read_parquet(sep_f).merge(pts[["pano_id", "lon", "lat"]].drop_duplicates("pano_id"), on="pano_id")
        e = pd.read_csv(resolve_path(q["epb_separation"]), encoding="utf-8-sig")
        i, ok = _nearest(_xy(ours["lon"], ours["lat"], epsg), _xy(e["经度"], e["纬度"], epsg), match_m)
        if ok.any():
            a = ours["sep_class"].to_numpy()[ok]
            b = e["识别类别英文"].to_numpy()[i[ok]]
            agree = float(np.mean(a == b))
            res["epb_separation"] = {"n": int(ok.sum()), "agreement": agree}
            ct = pd.crosstab(pd.Series(b, name="EPB"), pd.Series(a, name="this run"))
            lines += ["## Lane separation vs EPB labels at the same points", "",
                      f"{int(ok.sum()):,} points, agreement {agree:.1%} (rows EPB, columns this run).",
                      "", _md_table(ct), ""]
    seg_f = w / "03_cv" / "segmentation.parquet"
    if pts is not None and seg_f.exists() and q.get("epb_gvi"):
        ours = pd.read_parquet(seg_f).groupby("pano_id")["gvi"].mean().reset_index()
        ours = ours.merge(pts[["pano_id", "lon", "lat"]].drop_duplicates("pano_id"), on="pano_id")
        e = pd.read_csv(resolve_path(q["epb_gvi"]), usecols=["X_coordinate", "Y_coordinate", "lsl"])
        e = e.groupby(["X_coordinate", "Y_coordinate"], as_index=False)["lsl"].mean()
        i, ok = _nearest(_xy(ours["lon"], ours["lat"], epsg), _xy(e["X_coordinate"], e["Y_coordinate"], epsg), match_m)
        if ok.sum() > 2:
            r = float(np.corrcoef(ours["gvi"].to_numpy()[ok], e["lsl"].to_numpy()[i[ok]])[0, 1])
            res["epb_gvi"] = {"n": int(ok.sum()), "pearson": r}
            lines += ["## Green view index vs EPB (lsl) at the same points", "",
                      f"{int(ok.sum()):,} points, Pearson {r:.3f}.", ""]
    (st / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (st / "qa.json").write_text(json.dumps(res, indent=2, default=str, ensure_ascii=False), encoding="utf-8")
    log.info("qa report: %s", st / "report.md")
    return res


def _plot_rounds(rounds: pd.DataFrame, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), dpi=150)
        for run, r in rounds.groupby("run"):
            axes[0].plot(r["round"], r["mean_abs_change"], label=run)
            axes[1].plot(r["round"], r["rank_stability"], label=run)
        axes[0].set_title("mean |Elo change| per image and round")
        axes[1].set_title("rank stability (Spearman vs lag)")
        for ax in axes:
            ax.set_xlabel("round")
        axes[1].legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)
    except Exception as e:
        log.warning("convergence plot not written: %s", e)
