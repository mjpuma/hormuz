# -*- coding: utf-8 -*-
"""
hormuz_gfw.py
Global Fishing Watch API integration for Hormuz 2026 dark vessel analysis
Columbia University | Puma Lab | github.com/mjpuma/hormuz

Queries three GFW endpoints for the Hormuz bounding box:
  SAR detections  — Sentinel-1 hull detections regardless of AIS status
                    dark = vesselId empty (SAR-only, no AIS match)
  AIS-disabling   — GAP events (intentional transponder suppression)
                    Davenport #14 as a structured daily time series
  Encounters      — vessel-to-vessel proximity (STS transfer proxy)

API notes learned the hard way:
  4Wings report:  POST with date-range/spatial-resolution/format in URL params,
                  geometry in body as {"geojson": polygon} (NOT "geometry")
  Events API:     POST with limit/offset in URL params, rest in JSON body;
                  returns HTTP 201 on success (not 200) — must accept both
  GAPs/Encounters: monthly chunking needed for large date ranges (timeouts)
"""

import os, time, pickle, hashlib, warnings
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.dates as mdates

warnings.filterwarnings("ignore")

OUTPUT_DIR = Path("hormuz_output"); OUTPUT_DIR.mkdir(exist_ok=True)
CACHE_DIR  = Path(".cache_hormuz");  CACHE_DIR.mkdir(exist_ok=True)

GFW_API_KEY = os.getenv(
    "GFW_API_KEY",
    "eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCIsImtpZCI6ImtpZEtleSJ9.eyJkYXRhIjp7Im5hbWUiOiJEclB1bWFfaG9ybXV6IiwidXNlcklkIjo2MzE2NywiYXBwbGljYXRpb25OYW1lIjoiRHJQdW1hX2hvcm11eiIsImlkIjoxMTEzMSwidHlwZSI6InVzZXItYXBwbGljYXRpb24ifSwiaWF0IjoxNzgwMDg0NjM2LCJleHAiOjIwOTU0NDQ2MzYsImF1ZCI6ImdmdyIsImlzcyI6ImdmdyJ9.fOxeDiPz1LFm9NGfUFrd9_yKIePk87OzzJzWAZyp5UiqQN7qw--6qUMSgyQNA3Up8lWoteOuZPlXlJiB8IVSjIsUmVxNl18cS0DA-E6WmFr34jw80yyoZo58vTsiMWRSUsitMtcz7zqlaN0btacXgbX8x2ps_1WGNQvU7LMVezSNfeqWDB7g8SbubZV50lYnuSKEAwL9I-QmYUPfclNrjmgnHv76QABt5oiTdF-G517miofgkUKENh0_mon09M8RKuGxYZ5CgYhNJJR0cFhZ3jid90ALNz3gRg9o_eP1zIps5phvcynB9rXKyy9Ill0I-R_3AtBYmoDx62tO5iqL4ulHrt92k3ZUxw3LkqdFT7KO3OD7B0kMwcNvi_C3Bliax0xcUY9SsdCAjTnSfhe52eoSiwrioWOPRMNiezOlm3g0fAAZj3ayf3aoQbggxUeaj_OQM8mJjT6DncWeZ1l5pQEdsmQUsY7mlsRMqnwE98wAqTHQ7KK-2j5jhNJwaASb"
)
GFW_BASE = "https://gateway.api.globalfishingwatch.org"
HEADERS  = {"Authorization": f"Bearer {GFW_API_KEY}", "Content-Type": "application/json"}

HORMUZ_STRAIT = {"min_lat":25.5,"max_lat":27.0,"min_lon":55.5,"max_lon":58.5,"name":"Strait of Hormuz"}
GULF_OF_OMAN  = {"min_lat":22.0,"max_lat":25.5,"min_lon":56.0,"max_lon":60.0,"name":"Gulf of Oman"}
FULL_REGION   = {"min_lat":22.0,"max_lat":27.0,"min_lon":55.5,"max_lon":60.0,"name":"Full Hormuz region"}

CRISIS_START = pd.Timestamp("2026-02-28")
IRGC_CLOSURE = pd.Timestamp("2026-03-02")
NEUTRAL_OPEN = pd.Timestamp("2026-03-26")
US_BLOCKADE  = pd.Timestamp("2026-04-13")
IRAN_RECLOSE = pd.Timestamp("2026-04-18")
TODAY        = pd.Timestamp(datetime.now().date())

PAL = {"sar_dark":"#9B2226","sar_ais":"#2A9D8F","gaps":"#E76F51",
       "enc":"#9B59B6","baseline":"#2D6A4F","crisis":"#C1121F"}

plt.rcParams.update({
    "font.family":"DejaVu Sans","font.size":11,"axes.titlesize":13,
    "axes.titleweight":"bold","axes.labelsize":11,"figure.facecolor":"white",
    "axes.facecolor":"#F8F9FA","axes.grid":True,"grid.alpha":0.25,
    "grid.linestyle":"--","grid.color":"#CCCCCC","axes.spines.top":False,
    "axes.spines.right":False,"legend.framealpha":0.93,"legend.fontsize":10,
    "savefig.dpi":200,"savefig.bbox":"tight","savefig.facecolor":"white",
})


# ── cache ─────────────────────────────────────────────────────────────────────
def _cp(k): return CACHE_DIR / f"{hashlib.md5(k.encode()).hexdigest()[:12]}.pkl"
def cget(k, ttl=3600*6):
    p = _cp(k)
    if not p.exists(): return None
    if time.time() - p.stat().st_mtime > ttl: p.unlink(); return None
    try:
        with open(p,"rb") as f: return pickle.load(f)
    except: return None
def cset(k,v):
    with open(_cp(k),"wb") as f: pickle.dump(v,f)

def save_fig(fname, fig):
    for fmt in ["png","svg"]:
        fig.savefig(OUTPUT_DIR/f"{fname}.{fmt}",
                    dpi=200 if fmt=="png" else None,
                    bbox_inches="tight",format=fmt)
    plt.close(fig)
    print(f"   ✓ {fname}.png + .svg")
    return OUTPUT_DIR/f"{fname}.png"

def bbox_geojson(bbox):
    return {"type":"Polygon","coordinates":[[
        [bbox["min_lon"],bbox["min_lat"]],[bbox["max_lon"],bbox["min_lat"]],
        [bbox["max_lon"],bbox["max_lat"]],[bbox["min_lon"],bbox["max_lat"]],
        [bbox["min_lon"],bbox["min_lat"]],
    ]]}

def check_api_key():
    if not GFW_API_KEY:
        print("❌ No API key"); return False
    print(f"   ✅ GFW API key found ({GFW_API_KEY[:30]}...)")
    return True


# ── SAR vessel detections (4Wings API) ───────────────────────────────────────
# Correct format: date-range/spatial-resolution/temporal-resolution/format in
# URL params; geometry in body as {"geojson": polygon} — NOT {"geometry":...}
# Returns vessel-level records; dark = vesselId empty string

# GFW vessel type → food-relevant category
# Based on GFW public taxonomy (vesselType + geartype fields from SAR response)
FOOD_VESSEL_MAP = {
    # GFW geartype values → category
    "BULK_CARRIER":     "bulk_cargo",
    "CARGO":            "bulk_cargo",
    "GENERAL_CARGO":    "bulk_cargo",
    "CONTAINER_SHIP":   "container",
    "CONTAINER":        "container",
    "TANKER":           "tanker",
    "OIL_TANKER":       "tanker",
    "CHEMICAL_TANKER":  "tanker",
    "LNG_TANKER":       "tanker",
    "LPG_TANKER":       "tanker",
    "RORO":             "other",
    "PASSENGER":        "other",
    "FISHING":          "other",
    "OTHER":            "other",
}

def classify_vessel(rec):
    """Map a GFW SAR record to food-relevant vessel category."""
    if rec.get("vesselId", "") == "":
        return "dark"   # SAR-only detection, no AIS identity
    gt = (rec.get("geartype", "") or "").upper()
    vt = (rec.get("vesselType", "") or "").upper()
    # geartype is more specific; fall back to vesselType
    for field in [gt, vt]:
        if "TANKER" in field or "LNG" in field or "LPG" in field or "CHEMICAL" in field:
            return "tanker"
        if "BULK" in field or "CARGO" in field:
            return "bulk_cargo"
        if "CONTAINER" in field:
            return "container"
    return "other"

def _sar_fetch_chunk(ps, pe, geom):
    """Single 4Wings SAR chunk — returns raw records list or []."""
    try:
        r = requests.post(
            f"{GFW_BASE}/v3/4wings/report",
            params={
                "datasets[0]":         "public-global-sar-presence:v3.0",
                "date-range":          f"{ps},{pe}",
                "spatial-resolution":  "LOW",
                "temporal-resolution": "DAILY",
                "format":              "JSON",
            },
            headers=HEADERS,
            json={"geojson": geom},   # key must be "geojson"
            timeout=120,
        )
        if r.status_code != 200 or not r.content:
            print(f"   ⚠️  SAR HTTP {r.status_code}"); return []
        rows = []
        for entry in r.json().get("entries", []):
            for ds_key, recs in entry.items():
                for rec in (recs or []):
                    rows.append(rec)
        return rows
    except Exception as e:
        print(f"   ⚠️  SAR chunk {ps}: {e}"); return []

def fetch_sar(bbox, start, end):
    """Fetch SAR data and return two cached items: daily aggregated df + raw vessel records."""
    ck_daily = f"gfw_sar4_{bbox['name'][:8]}_{start}_{end}"
    ck_raw   = f"gfw_sar4_raw_{bbox['name'][:8]}_{start}_{end}"

    cached_daily = cget(ck_daily)
    if cached_daily is not None:
        print(f"   📦 SAR cache: {len(cached_daily)} days"); return cached_daily

    print(f"   🌐 GFW SAR [{start}→{end}]...")
    # 60-day chunks keep response size manageable
    periods = pd.date_range(start, end, freq="60D")
    if len(periods) == 0 or periods[-1] < pd.Timestamp(end):
        periods = periods.append(pd.DatetimeIndex([pd.Timestamp(end)]))

    all_raw = []
    geom = bbox_geojson(bbox)
    for i in range(len(periods) - 1):
        ps = periods[i].strftime("%Y-%m-%d")
        pe = periods[i+1].strftime("%Y-%m-%d")
        print(f"   SAR chunk {i+1}/{len(periods)-1}: {ps}→{pe}")
        chunk = _sar_fetch_chunk(ps, pe, geom)
        print(f"   → {len(chunk)} records")
        all_raw.extend(chunk)

    if not all_raw:
        print("   ⚠️  SAR: 0 records"); return None

    df_raw = pd.DataFrame(all_raw)
    df_raw["date"]     = pd.to_datetime(df_raw["date"])
    df_raw["category"] = df_raw.apply(classify_vessel, axis=1)
    df_raw["detections"] = df_raw.get("detections", pd.Series(1, index=df_raw.index)).fillna(1)

    # cache raw for vessel-type figure
    cset(ck_raw, df_raw)

    # daily aggregated (dark / ais split) for the main SAR panel
    daily = (df_raw.groupby(["date", df_raw["vesselId"].eq("")])["detections"]
                   .sum().unstack(fill_value=0).reset_index())
    daily.columns.name = None
    if True  not in daily.columns: daily[True]  = 0
    if False not in daily.columns: daily[False] = 0
    daily = daily.rename(columns={"vesselId": "date", True: "sar_dark", False: "sar_ais"})
    if "date" not in daily.columns:
        daily = daily.rename(columns={daily.columns[0]: "date"})
    daily["sar_total"] = daily["sar_ais"] + daily["sar_dark"]
    daily.attrs["src"] = "GFW SAR v3.0 (Sentinel-1, vessel-level, dark=vesselId empty)"
    cset(ck_daily, daily)
    print(f"   ✅ SAR: {len(daily)} days | total {daily['sar_total'].sum():.0f} | "
          f"dark {daily['sar_dark'].sum():.0f}")
    return daily

def fetch_sar_raw(bbox, start, end):
    """Return cached raw vessel-level SAR records, re-fetching if only daily cache exists."""
    ck_raw   = f"gfw_sar4_raw_{bbox['name'][:8]}_{start}_{end}"
    ck_daily = f"gfw_sar4_{bbox['name'][:8]}_{start}_{end}"
    raw = cget(ck_raw)
    if raw is not None:
        print(f"   📦 SAR raw cache: {len(raw)} vessel records")
        return raw
    # raw cache missing (daily may exist from a pre-raw-caching run) — expire daily and re-fetch
    dp = _cp(ck_daily)
    if dp.exists():
        dp.unlink()
        print("   ℹ️  Expiring stale SAR daily cache to re-fetch with raw records...")
    fetch_sar(bbox, start, end)
    return cget(ck_raw)


# ── PortWatch vessel type breakdown ───────────────────────────────────────────
# n_dry_bulk = grain bulk carriers | n_tanker = oil/LNG/chemical tankers
# n_cargo = all cargo | n_container | capacity_* = DWT proxy for Panamax sizing
PORTWATCH_URL = (
    "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest"
    "/services/Daily_Chokepoints_Data/FeatureServer/0/query"
)

def fetch_portwatch_typed(start, end):
    """Fetch PortWatch with full vessel-type breakdown for Hormuz (chokepoint6)."""
    ck = f"pw_typed_{start}_{end}"
    cached = cget(ck)
    if cached is not None:
        print(f"   📦 PortWatch typed cache: {len(cached)} days"); return cached

    print(f"   🌐 PortWatch vessel types [{start}→{end}]...")
    try:
        r = requests.get(PORTWATCH_URL, params={
            "where":           f"portid = 'chokepoint6' AND date >= DATE '{start}' AND date <= DATE '{end}'",
            "outFields":       "date,n_total,n_tanker,n_dry_bulk,n_general_cargo,n_container,n_roro,"
                               "capacity,capacity_tanker,capacity_dry_bulk,capacity_container",
            "f":               "json",
            "resultRecordCount": 500,
        }, timeout=30)
        feats = r.json().get("features", [])
        if not feats:
            print("   ⚠️  PortWatch typed: 0 records"); return None

        df = pd.DataFrame([f["attributes"] for f in feats])
        df["date"]     = pd.to_datetime(df["date"])
        df["n_cargo"]  = df["n_dry_bulk"].fillna(0) + df["n_general_cargo"].fillna(0)
        df = df.sort_values("date").reset_index(drop=True)
        df.attrs["src"] = "IMF PortWatch ArcGIS chokepoint6 (n_tanker, n_dry_bulk, n_cargo)"
        cset(ck, df)
        print(f"   ✅ PortWatch typed: {len(df)} days")
        return df
    except Exception as e:
        print(f"   ⚠️  PortWatch typed: {e}"); return None


# ── AIS-disabling events (GAPs) ───────────────────────────────────────────────
# Events API returns HTTP 201 on success — must accept both 200 and 201
# limit/offset go in URL params; datasets/startDate/endDate/geometry in body
def _events_post(dataset, ps, pe, geom, timeout=60):
    """Fresh session per call — avoids poisoned connection pool after a timeout."""
    sess = requests.Session()
    sess.headers.update(HEADERS)
    return sess.post(
        f"{GFW_BASE}/v3/events",
        params={"limit": 1000, "offset": 0},
        json={"datasets": [dataset], "startDate": ps, "endDate": pe,
              "geometry": geom},
        timeout=timeout,
    )

def fetch_gaps(bbox, start, end):
    ck = f"gfw_gaps4_{bbox['name'][:8]}_{start}_{end}"
    cached = cget(ck)
    if cached is not None:
        print(f"   📦 GAPs cache: {len(cached)} records"); return cached

    print(f"   🌐 GFW GAPs [{start}→{end}]...")
    all_rows = []
    # 14-day chunks — monthly windows time out for high-traffic months
    periods = pd.date_range(start, end, freq="14D")
    if periods[-1] < pd.Timestamp(end):
        periods = periods.append(pd.DatetimeIndex([pd.Timestamp(end)]))

    for i in range(len(periods) - 1):
        ps = periods[i].strftime("%Y-%m-%d")
        pe = (periods[i+1] - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        pe = min(pe, end)
        print(f"   GAPs chunk {i+1}/{len(periods)-1}: {ps}→{pe}")
        try:
            r = _events_post("public-global-gaps-events:v3.0", ps, pe,
                             bbox_geojson(bbox), timeout=60)
            print(f"   HTTP {r.status_code}")
            # GFW Events API returns 201 on success, not 200
            if r.status_code not in [200, 201]:
                print(f"   ⚠️  {r.text[:120]}"); continue

            data = r.json()
            print(f"   total={data.get('total',0)}, entries={len(data.get('entries',[]))}")
            for ev in data.get("entries", []):
                ts = ev.get("start") or ev.get("timestamp", "")
                if not ts: continue
                all_rows.append({
                    "date":        pd.Timestamp(ts),
                    "vessel_id":   ev.get("vessel", {}).get("id", ""),
                    "flag":        ev.get("vessel", {}).get("flag", ""),
                    "vessel_type": ev.get("vessel", {}).get("vesselType", ""),
                })
        except Exception as e:
            print(f"   ⚠️  GAPs chunk {ps}: {e}"); continue

    if not all_rows:
        print("   ⚠️  GAPs: 0 events"); return None

    df = (pd.DataFrame(all_rows)
            .assign(date=lambda d: pd.to_datetime(d["date"], errors="coerce"))
            .dropna(subset=["date"]).sort_values("date").reset_index(drop=True))

    df_daily = (df.groupby(df["date"].dt.date).size()
                  .reset_index(name="gap_events"))
    df_daily.columns = ["date","gap_events"]
    df_daily["date"] = pd.to_datetime(df_daily["date"])
    df_daily.attrs["src"] = "GFW AIS-disabling events v3.0 (POST + monthly chunks)"
    cset(ck, df_daily)
    print(f"   ✅ GAPs: {len(df)} events | peak {df_daily['gap_events'].max()} /day")
    return df_daily


# ── Vessel encounters (STS transfer proxy) ────────────────────────────────────
# Same Events API pattern as GAPs — accepts 201, monthly chunks
def fetch_encounters(bbox, start, end):
    ck = f"gfw_enc4_{bbox['name'][:8]}_{start}_{end}"
    cached = cget(ck)
    if cached is not None:
        print(f"   📦 Encounters cache: {len(cached)} records"); return cached

    print(f"   🌐 GFW Encounters [{start}→{end}]...")
    all_rows = []
    periods = pd.date_range(start, end, freq="MS")
    if len(periods) == 0:
        periods = pd.DatetimeIndex([pd.Timestamp(start)])
    if periods[-1] < pd.Timestamp(end):
        periods = periods.append(pd.DatetimeIndex([pd.Timestamp(end)]))

    for i in range(len(periods) - 1):
        ps = periods[i].strftime("%Y-%m-%d")
        pe = (periods[i] + pd.offsets.MonthEnd(1)).strftime("%Y-%m-%d")
        pe = min(pe, end)
        print(f"   Encounters chunk {i+1}: {ps}→{pe}")
        try:
            r = _events_post("public-global-encounters-events:v3.0", ps, pe,
                             bbox_geojson(bbox), timeout=60)
            print(f"   HTTP {r.status_code}")
            if r.status_code not in [200, 201]:
                print(f"   ⚠️  {r.text[:120]}"); continue

            data = r.json()
            print(f"   total={data.get('total',0)}, entries={len(data.get('entries',[]))}")
            for ev in data.get("entries", []):
                ts = ev.get("start") or ev.get("timestamp", "")
                if not ts: continue
                all_rows.append({
                    "date":        pd.Timestamp(ts),
                    "vessel_id":   ev.get("vessel", {}).get("id", ""),
                    "flag":        ev.get("vessel", {}).get("flag", ""),
                    "vessel_type": ev.get("vessel", {}).get("vesselType", ""),
                })
        except Exception as e:
            print(f"   ⚠️  Encounters chunk {ps}: {e}"); continue

    if not all_rows:
        print("   ⚠️  Encounters: 0 events"); return None

    df = (pd.DataFrame(all_rows)
            .assign(date=lambda d: pd.to_datetime(d["date"], errors="coerce"))
            .dropna(subset=["date"]).sort_values("date").reset_index(drop=True))

    df_daily = (df.groupby(df["date"].dt.date).size()
                  .reset_index(name="enc_events"))
    df_daily.columns = ["date","enc_events"]
    df_daily["date"] = pd.to_datetime(df_daily["date"])
    df_daily.attrs["src"] = "GFW Encounters v3.0 (vessel-to-vessel proximity, STS proxy)"
    cset(ck, df_daily)
    print(f"   ✅ Encounters: {len(df)} events | peak {df_daily['enc_events'].max()} /day")
    return df_daily


# ── demo mode (Windward anchors) ──────────────────────────────────────────────
WINDWARD_ANCHORS = {
    "2026-02-28":(0,72),"2026-03-07":(1,3),"2026-03-08":(1,2),
    "2026-03-09":(1,3),"2026-03-13":(2,4),"2026-03-16":(3,6),
    "2026-03-24":(2,4),"2026-04-14":(2,9),"2026-04-15":(3,14),
    "2026-04-17":(8,0),"2026-04-18":(5,35),"2026-04-23":(5,5),
    "2026-05-06":(7,8),"2026-05-10":(7,17),
}

def build_demo():
    dates  = pd.date_range(CRISIS_START, TODAY, freq="D")
    dark_s = pd.Series({pd.Timestamp(k):v[0] for k,v in WINDWARD_ANCHORS.items()})
    ais_s  = pd.Series({pd.Timestamp(k):v[1] for k,v in WINDWARD_ANCHORS.items()})
    s_dark = dark_s.reindex(dark_s.index.union(dates)).interpolate("linear").reindex(dates).clip(lower=0)
    s_ais  = ais_s.reindex(ais_s.index.union(dates)).interpolate("linear").reindex(dates).clip(lower=0)
    df = pd.DataFrame({
        "date":dates,"sar_total":(s_dark+s_ais).values,
        "sar_dark":s_dark.values,"sar_ais":s_ais.values,
    })
    df.attrs["src"]  = "DEMO — Windward documented anchors"
    df.attrs["demo"] = True
    return df


# ── vessel category cross-validation figure ───────────────────────────────────
def make_vessel_filter_figure(sar_raw_df, pw_typed_df):
    """4-panel: SAR by vessel category vs PortWatch type breakdown + cross-validation."""
    print("\n🎨 Building vessel category figure...")
    if sar_raw_df is None and pw_typed_df is None:
        print("   ⚠️  No data for vessel category figure"); return None

    # daily category aggregation from vessel-level SAR records
    sar_cat = None
    if sar_raw_df is not None:
        tmp = sar_raw_df.copy()
        tmp["date"]       = pd.to_datetime(tmp["date"]).dt.normalize()
        tmp["detections"] = pd.to_numeric(tmp.get("detections", 1), errors="coerce").fillna(1)
        agg = (tmp.groupby(["date", "category"])["detections"]
                  .sum().unstack(fill_value=0).reset_index())
        agg.columns.name = None
        for c in ["tanker", "bulk_cargo", "container", "dark", "other"]:
            if c not in agg.columns: agg[c] = 0
        agg["sar_total"] = agg[["tanker","bulk_cargo","container","dark","other"]].sum(axis=1)
        sar_cat = agg

    pw = None
    if pw_typed_df is not None:
        pw = pw_typed_df.copy()
        pw["date"] = pd.to_datetime(pw["date"]).dt.normalize()
        for c in ["n_tanker","n_dry_bulk","n_container","n_total","n_cargo"]:
            if c in pw.columns: pw[c] = pw[c].fillna(0)

    CAT_COLORS = {
        "tanker":     "#C1121F",
        "bulk_cargo": "#2A9D8F",
        "container":  "#E9C46A",
        "dark":       "#9B2226",
        "other":      "#ADB5BD",
    }
    CAT_LABELS = {
        "tanker":     "Tanker (oil/LNG/chemical)",
        "bulk_cargo": "Bulk cargo (grain/fertilizer)",
        "container":  "Container",
        "dark":       "DARK — no AIS",
        "other":      "Other (AIS-matched)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(20, 14))
    fig.suptitle(
        "Hormuz 2026 — Vessel Category Breakdown: GFW SAR vs PortWatch\n"
        "SAR (Sentinel-1 ground truth) × AIS-based PortWatch cross-validation",
        fontsize=13, fontweight="bold", y=0.98
    )
    fig.subplots_adjust(hspace=0.40, wspace=0.30, left=0.07, right=0.97, top=0.92, bottom=0.07)

    # ── Panel A: SAR stacked bar by category ─────────────────────────────────
    ax1 = axes[0, 0]
    if sar_cat is not None:
        bottom = np.zeros(len(sar_cat))
        for cat in ["tanker", "bulk_cargo", "container", "other", "dark"]:
            vals = sar_cat[cat].values.astype(float)
            ax1.bar(sar_cat["date"], vals, bottom=bottom, width=1.0,
                    color=CAT_COLORS[cat], alpha=0.85, label=CAT_LABELS[cat])
            bottom += vals
        mx = float(sar_cat["sar_total"].max()) if len(sar_cat) else 1
        for ev, lbl, col in [(IRGC_CLOSURE, "Mar 2\nIRGC", "#9B2226"),
                              (US_BLOCKADE,  "Apr 13\nBlockade", "#C1121F")]:
            ax1.axvline(ev, color=col, lw=1.5, ls="--", alpha=0.65)
            ax1.text(ev + timedelta(days=1), mx * 0.85, lbl,
                     fontsize=8, color=col, style="italic")
        ax1.text(0.01, 0.01, "Source: GFW SAR v3.0 (Sentinel-1, vessel-level, dark=vesselId empty)",
                 transform=ax1.transAxes, fontsize=7.5, color="#888", style="italic")
    else:
        ax1.text(0.5, 0.5, "No SAR raw data", ha="center", va="center",
                 transform=ax1.transAxes, fontsize=11, color="#888")
    ax1.set_ylabel("Vessel detections / day")
    ax1.set_title("A.  GFW SAR — Vessel Category Stack\n"
                  "Tanker · Bulk cargo · Container · Dark (no AIS)", fontweight="bold")
    ax1.legend(fontsize=9, loc="upper right")
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax1.xaxis.set_major_locator(mdates.MonthLocator())

    # ── Panel B: PortWatch vessel types ──────────────────────────────────────
    ax2 = axes[0, 1]
    if pw is not None:
        for col, label, color in [
            ("n_tanker",    "Tanker (n_tanker)",      "#C1121F"),
            ("n_dry_bulk",  "Dry bulk (n_dry_bulk)",   "#2A9D8F"),
            ("n_container", "Container (n_container)", "#E9C46A"),
        ]:
            if col in pw.columns:
                ax2.plot(pw["date"], pw[col], color=color, lw=2.0, label=label, alpha=0.85)
        for ev, col in [(IRGC_CLOSURE, "#9B2226"), (US_BLOCKADE, "#C1121F")]:
            ax2.axvline(ev, color=col, lw=1.5, ls="--", alpha=0.65)
        ax2.text(0.01, 0.01,
                 f"Source: {pw.attrs.get('src', 'IMF PortWatch ArcGIS chokepoint6')[:70]}",
                 transform=ax2.transAxes, fontsize=7.5, color="#888", style="italic")
    else:
        ax2.text(0.5, 0.5, "No PortWatch typed data", ha="center", va="center",
                 transform=ax2.transAxes, fontsize=11, color="#888")
    ax2.set_ylabel("Vessels / day (AIS-based)")
    ax2.set_title("B.  PortWatch — Vessel Type Counts\n"
                  "AIS-based counts by type (chokepoint6)", fontweight="bold")
    ax2.legend(fontsize=9, loc="upper right")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator())

    # ── Panel C: cross-validation scatter (SAR tanker vs PortWatch n_tanker) ─
    ax3 = axes[1, 0]
    if sar_cat is not None and pw is not None:
        merged = sar_cat.merge(
            pw[["date", "n_tanker", "n_dry_bulk", "n_total"]], on="date", how="inner"
        )
        bins = [pd.Timestamp("2000-01-01"), CRISIS_START, US_BLOCKADE, pd.Timestamp("2099-01-01")]
        period_labels = ["Pre-crisis", "Crisis", "US Blockade"]
        period_map = pd.cut(merged["date"], bins=bins, labels=period_labels, right=False)

        for period, color, marker in [
            ("Pre-crisis",  "#2A9D8F", "o"),
            ("Crisis",      "#E9C46A", "s"),
            ("US Blockade", "#C1121F", "^"),
        ]:
            sub = merged[period_map == period]
            if len(sub) > 0:
                ax3.scatter(sub["n_tanker"], sub["tanker"],
                            color=color, alpha=0.75, s=55, marker=marker,
                            label=period, zorder=3)

        if len(merged) > 0:
            mx = max(float(merged["n_tanker"].max()), float(merged["tanker"].max()), 1) * 1.15
            ax3.plot([0, mx], [0, mx], "k--", lw=1.0, alpha=0.35, label="1:1 reference")

        note = (f"n={len(merged)} matched days  |  "
                f"SAR tanker median: {merged['tanker'].median():.0f}  |  "
                f"PW n_tanker median: {merged['n_tanker'].median():.0f}")
        ax3.text(0.01, 0.01, note, transform=ax3.transAxes, fontsize=8, color="#666", style="italic")
        ax3.set_xlabel("PortWatch n_tanker (AIS-based)")
        ax3.set_ylabel("GFW SAR tanker detections")
        ax3.legend(fontsize=9)
    else:
        ax3.text(0.5, 0.5, "Cross-validation requires\nboth SAR raw and PortWatch data",
                 ha="center", va="center", transform=ax3.transAxes, fontsize=11, color="#888")
    ax3.set_title("C.  Cross-validation: Tankers\n"
                  "SAR vs PortWatch — pre-crisis should sit near 1:1", fontweight="bold")

    # ── Panel D: dark vessel fraction + invisible-vessel gap ─────────────────
    ax4 = axes[1, 1]
    if sar_cat is not None:
        dark_frac = (sar_cat["dark"] / sar_cat["sar_total"].replace(0, np.nan) * 100).fillna(0)
        ax4.plot(sar_cat["date"], dark_frac, color=PAL["sar_dark"],
                 lw=2.0, alpha=0.85, label="Dark fraction %")
        ax4.fill_between(sar_cat["date"], dark_frac, alpha=0.18, color=PAL["sar_dark"])
        ax4.set_ylim(0, 100)

        if pw is not None:
            merged2 = sar_cat.merge(pw[["date", "n_total"]], on="date", how="inner")
            if len(merged2) > 0:
                gap = merged2["sar_total"] - merged2["n_total"]
                ax4b = ax4.twinx()
                ax4b.plot(merged2["date"], gap, color="#9B59B6", lw=1.5,
                          ls=":", alpha=0.75, label="SAR − PortWatch total")
                ax4b.set_ylabel("Invisible vessels\n(SAR − PortWatch)", color="#9B59B6", fontsize=10)
                ax4b.tick_params(axis="y", labelcolor="#9B59B6")
                lines1, labs1 = ax4.get_legend_handles_labels()
                lines2, labs2 = ax4b.get_legend_handles_labels()
                ax4.legend(lines1 + lines2, labs1 + labs2, fontsize=9, loc="upper left")
        else:
            ax4.legend(fontsize=9)

        for ev, col in [(IRGC_CLOSURE, "#9B2226"), (US_BLOCKADE, "#C1121F")]:
            ax4.axvline(ev, color=col, lw=1.5, ls="--", alpha=0.65)
    else:
        ax4.text(0.5, 0.5, "No SAR data for dark fraction", ha="center", va="center",
                 transform=ax4.transAxes, fontsize=11, color="#888")

    ax4.set_ylabel("Dark vessel fraction (%)")
    ax4.set_title("D.  Dark Vessel Gap — What AIS Misses\n"
                  "Dark % of SAR detections + vessels invisible to PortWatch", fontweight="bold")
    ax4.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax4.xaxis.set_major_locator(mdates.MonthLocator())

    fig.text(
        0.5, 0.005,
        "GFW SAR v3.0 (Sentinel-1 vessel-level) | IMF PortWatch ArcGIS chokepoint6 | "
        "Dark = no AIS match in GFW vessel registry",
        ha="center", fontsize=8.5, color="#888", style="italic"
    )
    return save_fig("fig_vessel_categories", fig)


# ── figure ─────────────────────────────────────────────────────────────────────
def make_figure(sar_df, gaps_df, enc_df, demo_mode):
    print("\n🎨 Building figure...")
    fig = plt.figure(figsize=(22,16))
    gs  = gridspec.GridSpec(3,2,figure=fig,hspace=0.45,wspace=0.32,
                             left=0.07,right=0.97,top=0.92,bottom=0.07)

    mode_lbl = " [DEMO — Windward anchors]" if demo_mode else " [Live GFW data]"
    fig.suptitle(
        f"Hormuz 2026 — Dark Vessel Analysis via Global Fishing Watch{mode_lbl}\n"
        "SAR detections · AIS-disabling events · Vessel encounters (STS proxy)",
        fontsize=13, fontweight="bold", y=0.98
    )

    # ── Panel A: SAR ──────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(gs[0,:])
    if sar_df is not None:
        dt = sar_df["date"]
        if sar_df["sar_dark"].sum() > 0:
            ax1.bar(dt, sar_df["sar_dark"], color=PAL["sar_dark"], alpha=0.88,
                     width=1.0, label="DARK — no AIS (SAR only)")
            ax1.bar(dt, sar_df["sar_ais"], bottom=sar_df["sar_dark"],
                     color=PAL["sar_ais"], alpha=0.78, width=1.0,
                     label="AIS-transmitting (SAR confirmed)")
        else:
            ax1.bar(dt, sar_df["sar_total"], color=PAL["sar_dark"],
                     alpha=0.80, width=1.0, label="SAR detections")

        mx = float(sar_df["sar_total"].max()) if len(sar_df) else 1
        for ev,lbl,col,yr in [(IRGC_CLOSURE,"Mar 2\nIRGC","#9B2226",0.88),
                                (NEUTRAL_OPEN,"Mar 26\nNeutral","#2A9D8F",0.70),
                                (US_BLOCKADE, "Apr 13\nBlockade","#9B2226",0.88),
                                (IRAN_RECLOSE,"Apr 18\nRe-close","#C1121F",0.70)]:
            ax1.axvline(ev,color=col,lw=1.8,ls="--",alpha=0.70)
            ax1.text(ev+timedelta(days=1),mx*yr,lbl,fontsize=9,color=col,style="italic")

        for d_str,lbl,col in [
            ("2026-03-16","SAR: 8 dark\n>290m",PAL["sar_dark"]),
            ("2026-04-17","All dark\n(Iran 'opens')","#9B59B6"),
            ("2026-04-23","All 5\ntransits dark","#333"),
            ("2026-05-06","SAR: 97 vessels\n3 AIS only",PAL["sar_dark"]),
        ]:
            d = pd.Timestamp(d_str)
            mask = sar_df["date"]==d
            if mask.any():
                v = float(sar_df.loc[mask,"sar_total"].values[0])
                ax1.annotate(lbl,xy=(d,v),
                              xytext=(d+timedelta(days=3),v+mx*0.08),
                              arrowprops=dict(arrowstyle="->",color=col,lw=1.2),
                              fontsize=9,color=col,fontweight="bold",
                              bbox=dict(boxstyle="round,pad=0.25",facecolor="white",
                                         edgecolor=col,alpha=0.92))

    ax1.set_ylabel("Vessel detections per day\n(SAR Sentinel-1)",fontsize=11)
    ax1.set_title("A.  SAR Vessel Detections — Hormuz Bounding Box\n"
                   "Dark (no AIS) vs AIS-transmitting | Davenport #11 as structured data",
                   fontsize=12,fontweight="bold",pad=8)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%Y"))
    ax1.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0,interval=2))
    ax1.legend(fontsize=10,loc="upper right")
    src = sar_df.attrs.get("src","") if sar_df is not None else ""
    ax1.text(0.01,0.01,f"Source: {src[:90]}",transform=ax1.transAxes,
              fontsize=7.5,color="#888",style="italic")

    # ── Panel B: GAPs ─────────────────────────────────────────────────────────
    ax2 = fig.add_subplot(gs[1,0])
    if gaps_df is not None and len(gaps_df) > 0:
        ax2.bar(gaps_df["date"],gaps_df["gap_events"],
                 color=PAL["gaps"],alpha=0.85,width=1.0)
        ax2.fill_between(gaps_df["date"],gaps_df["gap_events"],
                          alpha=0.15,color=PAL["gaps"])
        pk_i = gaps_df["gap_events"].idxmax()
        pk_d = gaps_df.loc[pk_i,"date"]
        pk_v = gaps_df.loc[pk_i,"gap_events"]
        ax2.annotate(f"Peak: {pk_v:.0f}\n{pk_d.strftime('%b %d')}",
                      xy=(pk_d,pk_v),xytext=(pk_d-timedelta(days=15),pk_v*0.75),
                      arrowprops=dict(arrowstyle="->",color=PAL["gaps"],lw=1.2),
                      fontsize=10,color=PAL["gaps"],fontweight="bold",
                      bbox=dict(boxstyle="round,pad=0.3",facecolor="white",
                                 edgecolor=PAL["gaps"],alpha=0.93))
        for ev,col in [(IRGC_CLOSURE,"#9B2226"),(US_BLOCKADE,"#9B2226")]:
            ax2.axvline(ev,color=col,lw=1.5,ls="--",alpha=0.65)
        ax2.text(0.01,0.01,f"Source: {gaps_df.attrs.get('src','')[:70]}",
                  transform=ax2.transAxes,fontsize=7.5,color="#888",style="italic")
    else:
        ax2.text(0.5,0.5,"GFW AIS-disabling events\n(GAPs)\nNo data returned for this region",
                  ha="center",va="center",transform=ax2.transAxes,fontsize=11,
                  color="#888",bbox=dict(boxstyle="round,pad=0.5",
                                          facecolor="#F8F8F8",edgecolor="#CCC"))
    ax2.set_ylabel("AIS-disabling events / day",fontsize=11)
    ax2.set_title("B.  AIS-Disabling Events (GAPs)\n"
                   "Intentional transponder suppression — Davenport #14",
                   fontsize=12,fontweight="bold",pad=8)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))

    # ── Panel C: Encounters ───────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1,1])
    if enc_df is not None and len(enc_df) > 0:
        ax3.bar(enc_df["date"],enc_df["enc_events"],
                 color=PAL["enc"],alpha=0.85,width=1.0)
        ax3.fill_between(enc_df["date"],enc_df["enc_events"],
                          alpha=0.15,color=PAL["enc"])
        for ev,col in [(CRISIS_START,"#9B2226"),(NEUTRAL_OPEN,"#2A9D8F")]:
            ax3.axvline(ev,color=col,lw=1.5,ls="--",alpha=0.65)
        ax3.text(0.01,0.01,f"Source: {enc_df.attrs.get('src','')[:70]}",
                  transform=ax3.transAxes,fontsize=7.5,color="#888",style="italic")
    else:
        ax3.text(0.5,0.5,"GFW Vessel Encounters\n(STS transfer proxy)\nNo data returned for this region",
                  ha="center",va="center",transform=ax3.transAxes,fontsize=11,
                  color="#888",bbox=dict(boxstyle="round,pad=0.5",
                                          facecolor="#F8F8F8",edgecolor="#CCC"))
    ax3.set_ylabel("Vessel encounter events / day",fontsize=11)
    ax3.set_title("C.  Vessel Encounters — Full Hormuz Region\n"
                   "Ship-to-ship proximity events (STS transfer proxy)",
                   fontsize=12,fontweight="bold",pad=8)
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax3.xaxis.set_major_locator(mdates.MonthLocator(interval=1))

    # ── Panel D: Davenport mapping table ──────────────────────────────────────
    ax4 = fig.add_subplot(gs[2,:])
    ax4.axis("off"); ax4.set_facecolor("white")
    ax4.set_title("D.  Finalized Davenport (2008) Categories → GFW Data Streams",
                   fontsize=12,fontweight="bold",pad=8)

    table_data = [
        ["Davenport Category","#","GFW Endpoint","Hormuz 2026 Signal","Aggregate Observable"],
        ["Track ends / AIS-off","14","Events: gaps (POST+monthly)","AIS ceases mid-strait","Daily GAP count"],
        ["Loitering","3","Events: encounters (STS)","Gulf of Oman vessel rendezvous","Encounter events/day"],
        ["Not heading to port","12","Encounters API","Vessel rendezvous off-route","STS events/day"],
        ["Outside historical route","9","4Wings: AIS presence","IMO lane → IRGC corridor","Lane ratio"],
        ["Outside shipping lane","8","4Wings: SAR (POST+geojson)","Complete topology shift","SAR in bbox/day"],
        ["Unusual course shape","10","Events: gaps onset","Apr 18: 13 reversals","Reversal rate/day"],
        ["False position (spoofing)","11","SAR vs AIS mismatch","Dark detections in strait","SAR dark / total"],
        ["SELF-DETERRENCE (NEW)","—","4Wings: AIS presence","Apr 17: open, zero transits","Declared-open vs actual"],
    ]

    col_widths = [0.22,0.04,0.20,0.28,0.22]
    col_starts = [0.01]
    for w in col_widths[:-1]: col_starts.append(col_starts[-1]+w)
    row_h = 0.88/len(table_data)

    for ri,row in enumerate(table_data):
        y = 0.96 - ri*row_h
        is_hdr = ri==0; is_new = "NEW" in row[0]
        bg = "#2D6A4F" if is_hdr else "#FFF5F5" if is_new else "#F4F4F4" if ri%2==0 else "white"
        fg = "white" if is_hdr else "#9B2226" if is_new else "#333"
        for ci,(cell,x0) in enumerate(zip(row,col_starts)):
            kw = dict(transform=ax4.transAxes,fontsize=9 if not is_hdr else 9.5,
                       color=fg,va="center",
                       fontweight="bold" if (is_hdr or is_new) else "normal")
            if is_hdr or is_new:
                kw["bbox"] = dict(boxstyle="square,pad=0.1",facecolor=bg,
                                   edgecolor="#CCCCCC",alpha=0.95)
            ax4.text(x0+col_widths[ci]*0.02, y-row_h*0.5, cell, **kw)

    fig.text(0.5,0.01,
              "GFW SAR v3.0 (Sentinel-1, POST geojson) | GFW Events API v3.0 "
              "(GAPs + Encounters, HTTP 201 = success) | globalfishingwatch.org/our-apis",
              ha="center",fontsize=8.5,color="#888",style="italic")

    return save_fig("fig_gfw_dark_vessel_analysis", fig)


if __name__ == "__main__":
    print("═"*66)
    print("  HORMUZ GFW INTEGRATION — Dark Vessel Analysis")
    print(f"  Run: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("═"*66)

    api_live  = check_api_key()
    demo_mode = not api_live

    START = "2026-02-01"
    END   = TODAY.strftime("%Y-%m-%d")

    sar_df = gaps_df = enc_df = None

    if api_live:
        print(f"\n📡 Fetching live GFW data [{START}→{END}]...\n")
        sar_df  = fetch_sar(HORMUZ_STRAIT, START, END)
        gaps_df = fetch_gaps(FULL_REGION,   START, END)    # full region — strait has no GAPs
        enc_df  = fetch_encounters(FULL_REGION, START, END)

    if sar_df is None:
        print("\n   ⚠️  SAR unavailable — using Windward demo anchors for Panel A")
        sar_df    = build_demo()
        demo_mode = True

    p = make_figure(sar_df, gaps_df, enc_df, demo_mode)

    # vessel category cross-validation
    print("\n📡 Fetching vessel type data for cross-validation...")
    sar_raw  = fetch_sar_raw(HORMUZ_STRAIT, START, END)
    pw_typed = fetch_portwatch_typed(START, END)
    p2 = None
    if sar_raw is not None or pw_typed is not None:
        p2 = make_vessel_filter_figure(sar_raw, pw_typed)

    print()
    print("═"*66)
    print(f"  SAR:        {'live GFW' if not sar_df.attrs.get('demo') else 'demo (Windward)'}")
    print(f"  GAPs:       {'live GFW (' + str(len(gaps_df)) + ' days)' if gaps_df is not None else 'no data'}")
    print(f"  Encounters: {'live GFW (' + str(len(enc_df)) + ' days)' if enc_df is not None else 'no data'}")
    print(f"  Figure 1:   {p}")
    if p2: print(f"  Figure 2:   {p2}")
    print("═"*66)
