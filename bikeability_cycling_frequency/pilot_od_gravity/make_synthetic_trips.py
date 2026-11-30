"""Write a fake trip file inside the study area to smoke-test the pipeline (no real data)."""
import sys, numpy as np, pandas as pd, geopandas as gpd
from pyproj import Transformer
rng = np.random.default_rng(0)
a = gpd.read_file(sys.argv[1], layer="study_area_shanghai").to_crs(32651)
area = a[a["layer"] == "study_area"].union_all()
minx, miny, maxx, maxy = area.bounds
n = int(sys.argv[3]) if len(sys.argv) > 3 else 200000
ox, oy = rng.uniform(minx, maxx, n), rng.uniform(miny, maxy, n)
r, th = rng.lognormal(np.log(1200), 0.6, n), rng.uniform(0, 2 * np.pi, n)
dx, dy = ox + r * np.cos(th), oy + r * np.sin(th)
tr = Transformer.from_crs(32651, 4326, always_xy=True)
olon, olat = tr.transform(ox, oy); dlon, dlat = tr.transform(dx, dy)
st = pd.Timestamp("2018-09-01 08:00") + pd.to_timedelta(rng.uniform(0, 36 * 3600, n), unit="s")
pd.DataFrame({"start_lng": olon, "start_lat": olat, "end_lng": dlon, "end_lat": dlat, "start_time": st,
              "end_time": st + pd.to_timedelta(r / 200 + 2, unit="m")}).to_csv(sys.argv[2], index=False)
print("wrote", n, "synthetic trips (WGS84) to", sys.argv[2])
