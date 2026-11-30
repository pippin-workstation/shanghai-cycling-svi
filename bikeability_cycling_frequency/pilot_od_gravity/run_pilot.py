"""Pilot of the v3 OD design on the EPB-era data (Mobike 2018 OD + EPB MLLM scores).

Doubly constrained Poisson spatial interaction model (PPML with origin and
destination fixed effects) relating OD bike-share flows between 500 m cells to
street conditions summarised along the shortest cycling path.

Stages: network -> way scores -> trips and cells -> OD pairs and paths ->
identifying-variation pre-check -> nested PPML models -> permutation test ->
spatially blocked cross-validation -> report.

Usage:
    python run_pilot.py --config pilot_config.yaml
    python run_pilot.py --config pilot_config.yaml --simulate-beta 0.15   # recovery test, no trip data needed beyond cells
"""
from __future__ import annotations

import argparse, glob, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
import igraph as ig
import yaml
from scipy import sparse

import ppml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from datum import to_wgs84  # noqa: E402  (GCJ-02 / BD-09 -> WGS84)

LOG = []
def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"; print(line, flush=True); LOG.append(line)


# --------------------------------------------------------------------------- network
def load_network(cfg):
    c = cfg["network"]
    df = pd.read_parquet(c["path"])
    df["geometry"] = shapely.from_wkb(df["geometry"])
    net = gpd.GeoDataFrame(df, geometry="geometry", crs=c["crs"]).to_crs(cfg["epsg"])
    area = gpd.read_file(c["study_area"], layer=c.get("study_area_layer")).to_crs(cfg["epsg"])
    if "layer" in area and c.get("study_area_row"):
        area = area[area["layer"] == c["study_area_row"]]          # the file also holds the 20 km buffer
    poly = area.union_all()
    log(f"study area: {poly.area / 1e6:.1f} km2")
    net = net[net.intersects(poly.buffer(c.get("buffer_m", 200)))].reset_index(drop=True)
    net = net.explode(index_parts=False).reset_index(drop=True)
    net["way"] = np.arange(len(net))
    net["len"] = net.length
    river = None
    if c.get("river"):
        river = gpd.read_file(c["river"]).to_crs(cfg["epsg"]).union_all()
        net["crosses_river"] = net.intersects(river)
    else:
        net["crosses_river"] = False
    # vertex-level graph: consecutive coordinate pairs, nodes keyed by rounded coordinates
    snap = c.get("node_round_m", 0.5)
    keys, src, dst, eway, elen = {}, [], [], [], []
    def node(x, y):
        k = (round(x / snap), round(y / snap))
        if k not in keys: keys[k] = len(keys)
        return keys[k]
    xy_of = []
    for w, geom in zip(net["way"].values, net.geometry.values):
        co = np.asarray(geom.coords)
        for (x0, y0), (x1, y1) in zip(co[:-1], co[1:]):
            a, b = node(x0, y0), node(x1, y1)
            if a == b: continue
            src.append(a); dst.append(b); eway.append(w); elen.append(float(np.hypot(x1 - x0, y1 - y0)))
    g = ig.Graph(n=len(keys), edges=list(zip(src, dst)), directed=False)
    g.es["way"] = eway; g.es["len"] = elen
    coords = np.zeros((len(keys), 2))
    for (kx, ky), i in keys.items(): coords[i] = (kx * snap, ky * snap)
    cl = g.connected_components()
    giant = np.argmax(cl.sizes())
    member = np.array(cl.membership)
    log(f"network: {len(net):,} ways, {g.vcount():,} nodes, {g.ecount():,} edges; giant component {cl.sizes()[giant]:,} nodes "
        f"({cl.sizes()[giant] / g.vcount():.1%})")
    return net, g, coords, member == giant, poly, river


# --------------------------------------------------------------------------- scores
def _points(df, lon, lat, datum, epsg):
    x, y = to_wgs84(df[lon].values, df[lat].values, datum)
    return gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(x, y), crs=4326).to_crs(epsg)


def detect_datum(df, lon, lat, net, epsg, sample=2000):
    s = df.sample(min(sample, len(df)), random_state=0)
    out = {}
    for d in ("wgs84", "gcj02", "bd09"):
        p = _points(s, lon, lat, d, epsg)
        j = gpd.sjoin_nearest(p, net[["geometry"]], distance_col="dist")
        out[d] = float((j["dist"] <= 15).mean())        # share of points within 15 m of a cyclable way
    best = max(out, key=out.get)
    log(f"datum check ({lon},{lat}): share of points within 15 m of the network {json.dumps({k: round(v, 3) for k, v in out.items()})} -> {best}")
    return best


def way_scores(cfg, net):
    c = cfg["scores"]; epsg = cfg["epsg"]; maxd = c.get("snap_max_m", 25)
    res = pd.DataFrame({"way": net["way"].values})
    for name, path in c["mllm"].items():
        df = pd.read_csv(path)
        datum = c.get("datum") or detect_datum(df, "longitude", "latitude", net, epsg)
        c["datum"] = datum
        p = _points(df, "longitude", "latitude", datum, epsg)
        j = gpd.sjoin_nearest(p, net[["way", "geometry"]], max_distance=maxd, distance_col="dist")
        m = j.groupby("way")["final_elo"].agg(["mean", "count"])
        res = res.merge(m.rename(columns={"mean": name, "count": f"n_{name}"}), on="way", how="left")
        log(f"scores {name}: {len(df):,} images, {j['way'].nunique():,} ways scored ({j['way'].nunique() / len(net):.1%} of ways, "
            f"{net.loc[net['way'].isin(j['way']), 'len'].sum() / net['len'].sum():.1%} of length)")
    s = c.get("separation")
    if s:
        df = pd.read_csv(s["path"], encoding="utf-8-sig")
        lon, lat, lab = s["lon_col"], s["lat_col"], s["label_col"]
        datum = s.get("datum") or detect_datum(df, lon, lat, net, epsg)
        p = _points(df, lon, lat, datum, epsg)
        code = p[lab].map(s["coding"])
        p = p.assign(sep=code.values, physical=(code.values == 1.0).astype(float))
        j = gpd.sjoin_nearest(p.dropna(subset=["sep"]), net[["way", "geometry"]], max_distance=maxd)
        m = j.groupby("way")[["sep", "physical"]].mean()
        res = res.merge(m, on="way", how="left")
        log(f"lane separation: {len(df):,} points, {j['way'].nunique():,} ways labelled")
    # standardise perceived scores across scored ways (z-scores)
    for name in c["mllm"]:
        v = res[name]; res[name + "_z"] = (v - v.mean()) / v.std()
    return res


# --------------------------------------------------------------------------- trips and cells
def load_trips(cfg, net, poly):
    t = cfg["trips"]; epsg = cfg["epsg"]
    files = sorted(glob.glob(t["glob"]))
    if not files:
        raise SystemExit(f"no trip files match {t['glob']!r}; set trips.glob in the config")
    cols = t["columns"]
    parts = []
    for f in files:
        rd = pd.read_parquet if f.endswith(".parquet") else (lambda p: pd.read_csv(p, encoding=t.get("encoding", "utf-8")))
        parts.append(rd(f)[[v for v in cols.values() if v]])
    df = pd.concat(parts, ignore_index=True).rename(columns={v: k for k, v in cols.items() if v})
    n0 = len(df)
    datum = t.get("datum") or detect_datum(df.rename(columns={"o_lon": "lon", "o_lat": "lat"}), "lon", "lat", net, epsg)
    ox, oy = to_wgs84(df["o_lon"].values, df["o_lat"].values, datum)
    dx, dy = to_wgs84(df["d_lon"].values, df["d_lat"].values, datum)
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    df["ox"], df["oy"] = tr.transform(ox, oy); df["dx"], df["dy"] = tr.transform(dx, dy)
    df["euclid"] = np.hypot(df["dx"] - df["ox"], df["dy"] - df["oy"])
    keep = df["euclid"].between(t.get("min_m", 100), t.get("max_m", 3000))
    if "start" in df and "end" in df and t.get("max_min"):
        st, en = pd.to_datetime(df["start"]), pd.to_datetime(df["end"])
        dur = (en - st).dt.total_seconds() / 60
        keep &= dur.between(t.get("min_min", 1), t["max_min"])
    if "start" in df:
        df["day_type"] = np.where(pd.to_datetime(df["start"]).dt.dayofweek >= 5, "weekend", "weekday")
    else:
        df["day_type"] = t.get("day_type_if_missing", "weekend")
    df = df[keep]
    inside = shapely.contains_xy(poly, df["ox"], df["oy"]) & shapely.contains_xy(poly, df["dx"], df["dy"])
    df = df[inside].copy()
    log(f"trips: {n0:,} read from {len(files)} file(s), datum {datum}; {len(df):,} kept after distance/duration filters and "
        f"study-area clip; day types {df['day_type'].value_counts().to_dict()}")
    return df


def make_cells(df, poly, size):
    minx, miny, _, _ = poly.bounds
    for p in ("o", "d"):
        df[f"{p}_cell"] = (((df[f"{p}x"] - minx) // size).astype(int).astype(str) + "_" +
                           ((df[f"{p}y"] - miny) // size).astype(int).astype(str))
    ends = pd.concat([df[["o_cell", "ox", "oy"]].set_axis(["cell", "x", "y"], axis=1),
                      df[["d_cell", "dx", "dy"]].set_axis(["cell", "x", "y"], axis=1)])
    reps = ends.groupby("cell").agg(x=("x", "mean"), y=("y", "mean"), ends=("x", "size"))
    return reps


# --------------------------------------------------------------------------- OD pairs and paths
def build_pairs(cfg, df, reps, g, coords, giant, net, ws):
    o = cfg["od"]
    reps = reps[reps["ends"] >= o.get("min_ends", 20)].copy()
    from scipy.spatial import cKDTree
    gi_nodes = np.where(giant)[0]
    tree = cKDTree(coords[gi_nodes])
    dist, idx = tree.query(reps[["x", "y"]].values)
    reps["node"] = gi_nodes[idx]; reps["snap_m"] = dist
    reps = reps[reps["snap_m"] <= o.get("max_snap_m", 150)]
    cell_ids = reps.index.values
    P = reps[["x", "y"]].values
    t2 = cKDTree(P)
    pairs = t2.query_pairs(o.get("max_euclid_m", 3000), output_type="ndarray")
    pairs = np.vstack([pairs, pairs[:, ::-1]])
    od = pd.DataFrame({"i": cell_ids[pairs[:, 0]], "j": cell_ids[pairs[:, 1]]})
    od["euclid"] = np.hypot(*(P[pairs[:, 0]] - P[pairs[:, 1]]).T)
    od = od[od["euclid"] >= o.get("min_euclid_m", 300)].reset_index(drop=True)
    log(f"cells kept: {len(reps):,}; candidate OD pairs: {len(od):,}")
    # shortest paths, one Dijkstra per origin
    node_of = reps["node"].to_dict()
    eway = np.array(g.es["way"]); elen = np.array(g.es["len"])
    rows, cols, vals, plen, changes = [], [], [], np.full(len(od), np.nan), np.zeros(len(od))
    for i_cell, grp in od.groupby("i"):
        targets = [node_of[j] for j in grp["j"]]
        paths = g.get_shortest_paths(node_of[i_cell], to=targets, weights="len", output="epath")
        for r, ep in zip(grp.index, paths):
            if not ep: continue
            ep = np.asarray(ep)
            w = eway[ep]; L = elen[ep]
            plen[r] = L.sum()
            changes[r] = int(np.count_nonzero(w[1:] != w[:-1]))
            u, inv = np.unique(w, return_inverse=True)
            rows.extend([r] * len(u)); cols.extend(u); vals.extend(np.bincount(inv, weights=L))
    M = sparse.csr_matrix((vals, (rows, cols)), shape=(len(od), len(net)))
    od["path_m"] = plen; od["way_changes"] = changes
    ok = od["path_m"].notna() & (od["path_m"] > 0)
    log(f"paths found for {ok.sum():,} of {len(od):,} pairs (missing = disconnected, e.g. across the Huangpu)")
    od = od[ok].reset_index(drop=True); M = M[np.where(ok)[0]]
    # path summaries
    L_tot = np.asarray(M.sum(1)).ravel()
    w = ws.set_index("way").reindex(net["way"])
    def share(flag): return np.asarray(M @ flag.astype(float)).ravel() / L_tot
    def lw_mean(v):
        has = (~np.isnan(v)).astype(float); vv = np.nan_to_num(v)
        num = np.asarray(M @ vv).ravel(); den = np.asarray(M @ has).ravel()
        return np.where(den > 0, num / np.maximum(den, 1e-9), np.nan), den / L_tot
    od["log_dist"] = np.log(od["path_m"])
    od["circuity"] = od["path_m"] / od["euclid"]
    od["changes_per_km"] = od["way_changes"] / (od["path_m"] / 1000)
    od["share_main"] = share((net["group"] == "main").values)
    od["crosses_river"] = (share(net["crosses_river"].values) > 0).astype(float)
    for name in cfg["scores"]["mllm"]:
        od[f"path_{name}"], od[f"cov_{name}"] = lw_mean(w[f"{name}_z"].values)
    if "physical" in w:
        od["path_physical"], od["cov_sep"] = lw_mean(w["physical"].values)
        od["path_sep"], _ = lw_mean(w["sep"].values)
    # flows
    for dt, sub in df.groupby("day_type"):
        cnt = sub.groupby(["o_cell", "d_cell"]).size().rename(f"y_{dt}")
        od = od.merge(cnt, left_on=["i", "j"], right_index=True, how="left")
        od[f"y_{dt}"] = od[f"y_{dt}"].fillna(0)
    return od, M, w


# --------------------------------------------------------------------------- analysis
def precheck(od, exposures, controls):
    """Share of each exposure's variance left after O/D fixed effects (+ controls)."""
    _, gi = np.unique(od["i"], return_inverse=True); _, gj = np.unique(od["j"], return_inverse=True)
    w = np.ones(len(od)); out = []
    C = od[controls].values
    Cd = ppml._demean(C, w, gi, gj, gi.max() + 1, gj.max() + 1)
    for e in exposures:
        v = od[[e]].values
        vd = ppml._demean(v, w, gi, gj, gi.max() + 1, gj.max() + 1)[:, 0]
        b, *_ = np.linalg.lstsq(Cd, vd, rcond=None)
        r = vd - Cd @ b
        out.append(dict(exposure=e, sd_raw=float(v.std()), sd_after_fe=float(vd.std()), sd_after_fe_controls=float(r.std()),
                        share_var_left=float(r.var() / v.var())))
    return pd.DataFrame(out)


def fit_table(od, y, models):
    rows, fits = [], {}
    for name, X in models.items():
        r = ppml.fit(od[y].values, od[X].values, od["i"].values, od["j"].values)
        fits[name] = r
        for k, v in enumerate(X):
            b, se = r["beta"][k], r["se_twoway"][k]
            rows.append(dict(model=name, variable=v, beta=b, se_twoway=se, z=b / se, se_origin=r["se_origin"][k],
                             se_dest=r["se_dest"][k], se_het=r["se_het"][k], irr=np.exp(b)))
        rows.append(dict(model=name, variable="(deviance)", beta=r["deviance"], se_twoway=np.nan,
                         z=1 - r["deviance"] / r["deviance_null"]))
    return pd.DataFrame(rows), fits


def permutation(cfg, od, M, w, y, X, target, n_perm, rng):
    """Shuffle way-level z-scores of `target` within road groups among scored ways; refit."""
    name = target.replace("path_", "")
    v = w[f"{name}_z"].values.copy(); grp = w["group"].values if "group" in w else None
    scored = ~np.isnan(v)
    L_tot = np.asarray(M.sum(1)).ravel()
    base = ppml.fit(od[y].values, od[X].values, od["i"].values, od["j"].values)["beta"][X.index(target)]
    null = []
    for b in range(n_perm):
        vp = v.copy()
        for gname in np.unique(grp[scored]):
            m = scored & (grp == gname); vp[m] = rng.permutation(v[m])
        has = scored.astype(float)
        num = np.asarray(M @ np.nan_to_num(vp)).ravel(); den = np.asarray(M @ has).ravel()
        Xp = od[X].copy(); Xp[target] = np.where(den > 0, num / np.maximum(den, 1e-9), np.nan)
        keep = Xp.notna().all(axis=1).values
        r = ppml.fit(od[y].values[keep], Xp.values[keep], od["i"].values[keep], od["j"].values[keep])
        null.append(r["beta"][X.index(target)])
        if (b + 1) % 20 == 0: log(f"  permutation {b + 1}/{n_perm}")
    null = np.array(null)
    p = (1 + np.sum(np.abs(null) >= abs(base))) / (1 + len(null))
    return dict(target=target, beta=base, null_mean=null.mean(), null_sd=null.std(), p_two_sided=p, n_perm=len(null))


def blocked_cv(od, y, models, block_m, k, rng, reps):
    """Hold out OD pairs by the 1 km block of their midpoint; predict with training fixed effects."""
    mx = (reps.loc[od["i"], "x"].values + reps.loc[od["j"], "x"].values) / 2
    my = (reps.loc[od["i"], "y"].values + reps.loc[od["j"], "y"].values) / 2
    block = (mx // block_m).astype(int) * 100000 + (my // block_m).astype(int)
    ub = np.unique(block); fold_of = dict(zip(ub, rng.integers(0, k, len(ub))))
    fold = np.array([fold_of[b] for b in block])
    out = {m: [] for m in models}
    for f in range(k):
        tr, te = fold != f, fold == f
        tri = od[tr]
        for m, X in models.items():
            r = ppml.fit(tri[y].values, tri[X].values, tri["i"].values, tri["j"].values)
            a, d = ppml.recover_fe(r["fe"], tri["i"].values, tri["j"].values)
            tei = od[te]
            ok = tei["i"].map(a).notna() & tei["j"].map(d).notna()
            t = tei[ok]
            mu = np.exp(t["i"].map(a).values + t["j"].map(d).values + t[X].values @ r["beta"])
            out[m].append(ppml.deviance(t[y].values, mu))
    return {m: float(np.sum(v)) for m, v in out.items()}


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "pilot_config.yaml"))
    ap.add_argument("--simulate-beta", type=float, default=None,
                    help="replace observed flows by simulated ones with this effect of path safety (recovery test)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    out = Path(cfg.get("output_dir", HERE / "outputs")); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.get("seed", 1))

    net, g, coords, giant, poly, river = load_network(cfg)
    ws = way_scores(cfg, net)
    ws = ws.merge(net[["way", "group", "highway"]], on="way")
    trips = load_trips(cfg, net, poly)
    reps = make_cells(trips, poly, cfg["od"]["cell_m"])
    od, M, w = build_pairs(cfg, trips, reps, g, coords, giant, net, ws)

    a = cfg["analysis"]
    controls = a["controls"]; objective = a["objective"]; perceived = a["perceived"]
    need = controls + objective + perceived
    od["row0"] = np.arange(len(od))
    od = od.dropna(subset=need).reset_index(drop=True)
    M = M[od["row0"].values]
    log(f"pairs with complete exposures: {len(od):,}")
    od.to_parquet(out / "od_pairs.parquet")

    pre = precheck(od, objective + perceived, ["log_dist"] + [c for c in controls if c != "log_dist"])
    pre.to_csv(out / "precheck_variation.csv", index=False)
    log("identifying variation (share of variance left after O/D fixed effects + controls):\n" + pre.to_string(index=False))

    models = {"M0_controls": controls, "M1_objective": controls + objective, "M2_perceived": controls + objective + perceived}
    results = {}
    for dt in [c[2:] for c in od.columns if c.startswith("y_")]:
        y = f"y_{dt}"
        if args.simulate_beta is not None:
            r0 = ppml.fit(od[y].values, od[controls].values, od["i"].values, od["j"].values)
            mu = np.exp(r0["fe"] + od[controls].values @ r0["beta"] + args.simulate_beta * od[perceived[0]].values)
            od[y] = rng.poisson(mu)
            log(f"SIMULATION: {y} replaced by Poisson draws with beta({perceived[0]}) = {args.simulate_beta}")
        if od[y].sum() < 1000:
            log(f"skip {dt}: only {od[y].sum():.0f} trips"); continue
        tab, fits = fit_table(od, y, models)
        tab.to_csv(out / f"models_{dt}.csv", index=False)
        log(f"models ({dt}):\n" + tab.round(4).to_string(index=False))
        cv = blocked_cv(od, y, models, a.get("cv_block_m", 1000), a.get("cv_folds", 5), rng, reps)
        log(f"out-of-sample deviance ({dt}): {json.dumps({k: round(v, 1) for k, v in cv.items()})}")
        perm = [permutation(cfg, od, M, w, y, models["M2_perceived"], t, a.get("n_perm", 200), rng)
                for t in a.get("permute", perceived[:1])]
        for p_ in perm:
            log(f"permutation ({dt}) {p_['target']}: beta {p_['beta']:.4f}, null mean {p_['null_mean']:.4f} "
                f"(sd {p_['null_sd']:.4f}), two-sided p = {p_['p_two_sided']:.3f} ({p_['n_perm']} draws)")
        results[dt] = dict(cv=cv, permutation=perm)
    (out / "summary.json").write_text(json.dumps(results, indent=1, default=float), encoding="utf-8")
    (out / "run_log.txt").write_text("\n".join(LOG), encoding="utf-8")
    log(f"outputs written to {out}")


if __name__ == "__main__":
    main()
