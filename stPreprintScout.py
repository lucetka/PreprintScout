import time
from typing import Optional, Dict, Any, List
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px

WORKS_URL = "https://api.openalex.org/works"
TOPICS_URL = "https://api.openalex.org/topics"

if "user_credits" not in st.session_state:
    st.session_state["user_credits"] = 0


def source_id_short(openalex_id_url: str) -> str:
    return openalex_id_url.rsplit("/", 1)[-1] if openalex_id_url else ""


@st.cache_data(show_spinner="Loading OpenAlex taxonomy...", ttl=86400)
def fetch_all_topics_taxonomy(api_key: str = "", mailto: str = "") -> pd.DataFrame:
    session = requests.Session()
    email = mailto or "app@example.com"
    headers = {"User-Agent": f"PreprintScout ({email})"}
    rows: List[Dict[str, Any]] = []
    page, per_page = 1, 200
    try:
        while True:
            params: Dict[str, Any] = {
                "page": page,
                "per_page": per_page,
                "select": "id,display_name,subfield,field,domain",
            }
            if api_key:
                params["api_key"] = api_key
            if mailto:
                params["mailto"] = mailto
            r = session.get(TOPICS_URL, params=params, headers=headers, timeout=60)
            r.raise_for_status()
            results = r.json().get("results", [])
            if not results:
                break
            for t in results:
                sf, fl, dm = t.get("subfield") or {}, t.get("field") or {}, t.get("domain") or {}
                rows.append({
                    "topic_id": source_id_short(t.get("id") or ""),
                    "topic": t.get("display_name") or "",
                    "subfield_id": source_id_short(sf.get("id") or ""),
                    "subfield": sf.get("display_name") or "",
                    "field_id": source_id_short(fl.get("id") or ""),
                    "field": fl.get("display_name") or "",
                    "domain_id": source_id_short(dm.get("id") or ""),
                    "domain": dm.get("display_name") or "",
                })
            if len(results) < per_page:
                break
            page += 1
            time.sleep(0.1)
    except Exception as e:
        st.sidebar.warning(f"Taxonomy unavailable: {e}")
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    if not df.empty:
        df["subfield_label"] = df.apply(lambda r: f"{r['subfield']} — {r['field']} / {r['domain']}", axis=1)
    return df


def search_topics(query: str, api_key: str = "", mailto: str = "", max_results: int = 15) -> List[Dict[str, Any]]:
    if not query.strip():
        return []
    params: Dict[str, Any] = {"search": query.strip(), "per_page": max_results}
    if api_key:
        params["api_key"] = api_key
    if mailto:
        params["mailto"] = mailto
    try:
        r = requests.get(TOPICS_URL, params=params, timeout=30)
        r.raise_for_status()
        return r.json().get("results", [])
    except Exception:
        return []


def build_scope_filters(
    domain_ids: Optional[List[str]] = None,
    field_ids: Optional[List[str]] = None,
    subfield_ids: Optional[List[str]] = None,
    primary_topic_ids: Optional[List[str]] = None,
    countries: Optional[List[str]] = None,
    corresponding_only: bool = False,
    require_abstract: bool = False,
    strict_primary_taxonomy: bool = True,
) -> List[str]:
    filters: List[str] = []
    if require_abstract:
        filters.append("has_abstract:true")
    if countries:
        filters.append(f"authorships.institutions.country_code:{'|'.join(countries)}")
        if corresponding_only:
            filters.append("authorships.is_corresponding:true")
    tax_prefix = "primary_topic" if strict_primary_taxonomy else "topics"
    if domain_ids:
        filters.append(f"{tax_prefix}.domain.id:{'|'.join(domain_ids)}")
    if field_ids:
        filters.append(f"{tax_prefix}.field.id:{'|'.join(field_ids)}")
    if subfield_ids:
        filters.append(f"{tax_prefix}.subfield.id:{'|'.join(subfield_ids)}")
    if primary_topic_ids:
        filters.append(f"primary_topic.id:{'|'.join(primary_topic_ids)}")
    return filters


GROUP_BY_FIELD_MAP = {
    "PrimaryTopic": "primary_topic.id",
    "Subfield": "primary_topic.subfield.id",
    "Field": "primary_topic.field.id",
    "Domain": "primary_topic.domain.id",
}

def fetch_stream_aggregated(
    group_label: str,
    year_from: int,
    year_to: int,
    base_filters: List[str],
    extra_filters: List[str],
    keyword_query: str = "",
    api_key: str = "",
    mailto: str = "",
    include_xpac: bool = True,
    sleep_s: float = 0.1,
) -> pd.DataFrame:
    session = requests.Session()
    headers = {"User-Agent": "streamlit-preprint-scout/v1"}
    gb_field = GROUP_BY_FIELD_MAP[group_label]
    records: List[Dict[str, Any]] = []

    for yr in range(int(year_from), int(year_to) + 1):
        yr_filters = base_filters + extra_filters + [f"publication_year:{yr}"]
        params: Dict[str, Any] = {
            "filter": ",".join(yr_filters),
            "group_by": gb_field,
            "sort": "cited_by_count.sum:desc",
            "per_page": 200,
        }
        if include_xpac:
            params["include_xpac"] = "true"
        if keyword_query.strip():
            params["search"] = keyword_query.strip()
        if api_key:
            params["api_key"] = api_key
        if mailto:
            params["mailto"] = mailto

        r = session.get(WORKS_URL, params=params, headers=headers, timeout=60)
        try:
            st.session_state["user_credits"] += int(r.headers.get("X-RateLimit-Credits-Used", 0))
        except Exception:
            pass
        r.raise_for_status()

        for g in r.json().get("group_by", []):
            key_id = source_id_short(g.get("key") or "")
            name = (g.get("key_display_name") or "").strip()
            if not key_id or not name or name.lower() == "unknown":
                continue
            records.append({
                "GroupID": key_id,
                "Group": name,
                "PublicationYear": yr,
                "Papers": int(g.get("count", 0)),
                "CitationsSum": float(g.get("sum_cited_by_count", 0.0)),
            })
        time.sleep(sleep_s)

    return pd.DataFrame(records)


def compute_preprint_velocity_table(
    published_df: pd.DataFrame,
    preprint_df: pd.DataFrame,
    start_year: int,
    end_year: int,
    growth_method: str = "Log-Linear Trend (%/yr)",
    min_preprints: int = 10,
    min_published: int = 20,
    smoothing: float = 1.0,
) -> pd.DataFrame:
    if published_df is None or published_df.empty or preprint_df is None or preprint_df.empty:
        return pd.DataFrame()

    years = list(range(int(start_year), int(end_year) + 1))
    span = max(int(end_year) - int(start_year), 1)
    sm = float(smoothing)
    x = np.arange(len(years), dtype=float)
    x_diff = x - x.mean()
    ss_x = float((x_diff ** 2).sum())

    j_sub = published_df[published_df["PublicationYear"].isin(years)]
    p_sub = preprint_df[preprint_df["PublicationYear"].isin(years)]

    j_piv = j_sub.pivot_table(index="Group", columns="PublicationYear", values="Papers", aggfunc="sum", fill_value=0).reindex(columns=years, fill_value=0)
    p_piv = p_sub.pivot_table(index="Group", columns="PublicationYear", values="Papers", aggfunc="sum", fill_value=0).reindex(columns=years, fill_value=0)

    def _calc_rates(counts: np.ndarray) -> tuple[float, float, float]:
        c_start, c_end = float(counts[0]), float(counts[-1])
        cagr = ((c_end + sm) / (c_start + sm)) ** (1.0 / span) - 1.0
        if len(years) >= 2 and ss_x > 0:
            log_y = np.log(counts + sm)
            beta1 = float((x_diff * (log_y - log_y.mean())).sum() / ss_x)
            log_trend = float(np.exp(beta1) - 1.0)
            yoy_steps = (counts[1:] - counts[:-1]) / (counts[:-1] + sm)
            mean_yoy = float(np.mean(yoy_steps))
        else:
            log_trend, mean_yoy = cagr, cagr
        return log_trend, mean_yoy, cagr

    common_groups = j_piv.index.intersection(p_piv.index)
    rows = []

    for grp in common_groups:
        j_counts = j_piv.loc[grp].values.astype(float)
        p_counts = p_piv.loc[grp].values.astype(float)
        j_tot, p_tot = int(j_counts.sum()), int(p_counts.sum())
        if p_tot < int(min_preprints) or j_tot < int(min_published):
            continue

        j_log, j_yoy, j_cagr = _calc_rates(j_counts)
        p_log, p_yoy, p_cagr = _calc_rates(p_counts)

        if growth_method == "Mean YoY (%/yr)":
            p_active, j_active = p_yoy, j_yoy
        elif growth_method == "Endpoint CAGR (%/yr)":
            p_active, j_active = p_cagr, j_cagr
        else:
            p_active, j_active = p_log, j_log

        j_start, j_end = j_counts[0], j_counts[-1]
        p_start, p_end = p_counts[0], p_counts[-1]
        ratio_start = p_start / max(j_start, 1.0)
        ratio_end = p_end / max(j_end, 1.0)

        p_grp_rows = p_sub[p_sub["Group"] == grp]
        p_mean_cit = float(p_grp_rows["CitationsSum"].sum()) / p_tot if p_tot > 0 else 0.0

        growth_gap = p_active - j_active
        wave_score = growth_gap * np.log1p(p_end) * (1.0 + p_mean_cit)
        gid = p_grp_rows["GroupID"].iloc[0] if "GroupID" in p_grp_rows.columns else ""

        rows.append({
            "GroupID": gid,
            "Group": grp,
            "Preprints_Total": p_tot,
            f"Preprints_{years[0]}": int(p_start),
            f"Preprints_{years[-1]}": int(p_end),
            "Preprint_Growth": round(p_active, 4),
            "Published_Total": j_tot,
            f"Published_{years[0]}": int(j_start),
            f"Published_{years[-1]}": int(j_end),
            "Published_Growth": round(j_active, 4),
            "Growth_Gap (PP - Pub)": round(growth_gap, 4),
            "PP_LogTrend": round(p_log, 4),
            "PP_MeanYoY": round(p_yoy, 4),
            "PP_CAGR": round(p_cagr, 4),
            "Pub_LogTrend": round(j_log, 4),
            "Pub_MeanYoY": round(j_yoy, 4),
            "Pub_CAGR": round(j_cagr, 4),
            "PP_to_Pub_Ratio_End": round(ratio_end, 3),
            "Pressure_Shift": round(ratio_end - ratio_start, 3),
            "Preprint_MeanCitations": round(p_mean_cit, 2),
            "LeadingWaveScore": round(wave_score, 2),
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("LeadingWaveScore", ascending=False).reset_index(drop=True)



def attach_openalex_urls(tbl: pd.DataFrame, active_group: str, start_year: int, end_year: int, filters: List[str], keyword_query: str = "", col_name: str = "OpenAlexURL") -> pd.DataFrame:
    if tbl is None or tbl.empty or "GroupID" not in tbl.columns:
        return tbl
    out = tbl.copy()
    gb_field = GROUP_BY_FIELD_MAP.get(active_group, "")
    yr_f = f"publication_year:{int(start_year)}-{int(end_year)}"
    urls = []
    for gid in out["GroupID"].fillna("").astype(str):
        if not gid or not gb_field:
            urls.append("")
            continue
        q_params: Dict[str, str] = {"filter": ",".join(filters + [yr_f, f"{gb_field}:{gid}"])}
        if keyword_query.strip():
            q_params["search"] = keyword_query.strip()
        urls.append("https://openalex.org?" + urlencode(q_params))
    out[col_name] = urls
    return out


def fetch_paper_level_preprints_and_conversions(
    max_rows: int,
    year_from: int,
    year_to: int,
    base_filters: List[str],
    extra_filters: List[str],
    keyword_query: str = "",
    api_key: str = "",
    mailto: str = "",
    include_xpac: bool = True,
    sleep_s: float = 0.15,
) -> pd.DataFrame:
    session = requests.Session()
    headers = {"User-Agent": "streamlit-preprint-scout/v1"}
    use_cursor = bool(api_key and api_key.strip())
    cursor: Optional[str] = "*" if use_cursor else None
    page, per_page = 1, 100
    effective_max = max_rows if use_cursor else min(max_rows, 2000)

    all_filters = base_filters + extra_filters + [f"publication_year:{int(year_from)}-{int(year_to)}"]
    rows: List[Dict[str, Any]] = []

    while len(rows) < effective_max:
        params: Dict[str, Any] = {
            "filter": ",".join(all_filters),
            "per_page": per_page,
            "sort": "cited_by_count:desc",
            "select": "id,doi,display_name,publication_year,publication_date,type,cited_by_count,fwci,primary_topic,primary_location,locations,authorships",
        }
        if use_cursor:
            params["cursor"] = cursor
        else:
            params["page"] = page
        if include_xpac:
            params["include_xpac"] = "true"
        if keyword_query.strip():
            params["search"] = keyword_query.strip()
        if api_key:
            params["api_key"] = api_key
        if mailto:
            params["mailto"] = mailto

        r = session.get(WORKS_URL, params=params, headers=headers, timeout=60)
        try:
            st.session_state["user_credits"] += int(r.headers.get("X-RateLimit-Credits-Used", 0))
        except Exception:
            pass
        r.raise_for_status()
        data = r.json()
        results = data.get("results", [])
        if use_cursor:
            cursor = (data.get("meta") or {}).get("next_cursor")
        if not results:
            break

        for w in results:
            pl = w.get("primary_location") or {}
            pl_src = pl.get("source") or {}
            primary_venue = pl_src.get("display_name") or ""
            #primary_is_repo = bool(pl_src.get("is_preprint_repository"))
            primary_is_repo = bool(
                pl_src.get("is_preprint_repository")
                or pl_src.get("type") == "repository"
                or w.get("type") == "preprint"
            )

            repo_names, journal_names = [], []
            for loc in (w.get("locations") or []):
                src = loc.get("source") or {}
                sname = src.get("display_name") or ""
                if not sname:
                    continue
                if src.get("is_preprint_repository") or src.get("type") == "repository":
                    repo_names.append(sname)
                elif src.get("type") == "journal":
                    journal_names.append(sname)

            auths = w.get("authorships") or []
            corr_names, corr_affs = [], []
            for a in auths:
                if a.get("is_corresponding"):
                    nm = (a.get("author") or {}).get("display_name")
                    if nm:
                        corr_names.append(nm)
                    insts = [i.get("display_name") for i in (a.get("institutions") or []) if i.get("display_name")]
                    if insts:
                        corr_affs.append(insts[0])
            if not corr_names and auths:
                first = (auths[0].get("author") or {}).get("display_name")
                last = (auths[-1].get("author") or {}).get("display_name")
                corr_names = [x for x in dict.fromkeys([first, last]) if x]

            pt = w.get("primary_topic") or {}
            rows.append({
                "DOI": w.get("doi") or "",
                "Title": w.get("display_name") or "",
                "PublicationYear": w.get("publication_year"),
                "PublicationDate": w.get("publication_date") or "",
                "WorkType": w.get("type") or "",
                "PrimaryVenue": primary_venue,
                "PrimaryIsPreprintRepo": primary_is_repo,
                "PreprintReposInLocations": "; ".join(dict.fromkeys(repo_names)),
                "JournalsInLocations": "; ".join(dict.fromkeys(journal_names)),
                "HasPublishedJournalLocation": len(journal_names) > 0,
                "CitedByCount": int(w.get("cited_by_count") or 0),
                "FWCI": w.get("fwci"),
                "PrimaryTopic": pt.get("display_name") or "",
                "Authors": "; ".join(corr_names),
                "Affiliations": "; ".join(dict.fromkeys(corr_affs)),
                "OpenAlexURL": w.get("id") or "",
            })
            if len(rows) >= effective_max:
                break

        if use_cursor:
            if not cursor:
                break
        else:
            if len(results) < per_page:
                break
            page += 1
        time.sleep(sleep_s)

    return pd.DataFrame(rows)


st.set_page_config(page_title="Preprint Scout (Prototype)", layout="wide")
st.title("🚀 Preprint-to-Journal Scout (Standalone Prototype)")
st.caption("Dedicated sandbox for testing Macro Preprint Velocity & Paper-Level Preprint → Journal Conversion.")

for k, v in [("pp_macro_res", None), ("pp_paper_df", None), ("topic_basket", {})]:
    if k not in st.session_state:
        st.session_state[k] = v

with st.sidebar:
    st.header("Shared Scope & Filters")
    st.metric("Session Credits Used", st.session_state["user_credits"])
    year_from_val, year_to_val = st.slider("Publication years", 2018, 2027, (2023, 2025), step=1)
    api_key = st.text_input("OpenAlex API key (optional)", value="", type="password")
    mailto = st.text_input("Contact email (optional)", value="")
    keyword_query = st.text_input("Keyword / Boolean query", value="")

    COUNTRIES = {
        "US": "United States", "GB": "United Kingdom", "DE": "Germany", "FR": "France",
        "CN": "China", "JP": "Japan", "CA": "Canada", "AU": "Australia",
        "NL": "Netherlands", "CH": "Switzerland", "IT": "Italy", "ES": "Spain",
        "KR": "South Korea", "IN": "India",
    }
    country_labels = st.multiselect("Country (any author)", [f"{v} ({k})" for k, v in COUNTRIES.items()])
    countries = [lbl.split("(")[-1].strip(")") for lbl in country_labels]
    corresponding_only = st.checkbox("Corresponding author only", value=False, disabled=not bool(countries))


    topics_tax_df = fetch_all_topics_taxonomy(api_key=api_key, mailto=mailto)
    subfields_df = (
        topics_tax_df[["subfield_id", "subfield", "field_id", "field", "domain_id", "domain", "subfield_label"]]
        .drop_duplicates("subfield_id")
        .rename(columns={"subfield_label": "label"})
        .sort_values(["domain", "field", "subfield"], kind="stable")
        .reset_index(drop=True)
        if not topics_tax_df.empty
        else pd.DataFrame()
    )

    domain_ids, field_ids, subfield_ids = [], [], []
    if not subfields_df.empty:
        domains_df = subfields_df[["domain_id", "domain"]].drop_duplicates().sort_values("domain")
        domain_choices = st.multiselect("Domain(s)", domains_df["domain"].tolist())
        if domain_choices:
            domain_ids = domains_df.loc[domains_df["domain"].isin(domain_choices), "domain_id"].tolist()
        filt_tax = subfields_df[subfields_df["domain"].isin(domain_choices)] if domain_choices else subfields_df
        fields_df = filt_tax[["field_id", "field", "domain"]].drop_duplicates().sort_values(["domain", "field"])
        fields_df["flabel"] = fields_df["field"] + " — " + fields_df["domain"]
        field_choices = st.multiselect("Field(s)", fields_df["flabel"].tolist())
        if field_choices:
            field_ids = fields_df.loc[fields_df["flabel"].isin(field_choices), "field_id"].tolist()
            filt_tax = filt_tax[filt_tax["field_id"].isin(field_ids)]
        subfield_choices = st.multiselect("Subfield(s)", filt_tax["label"].tolist())
        if subfield_choices:
            subfield_ids = filt_tax.loc[filt_tax["label"].isin(subfield_choices), "subfield_id"].tolist()

    strict_primary_tax = st.checkbox("Strict Primary Topic match (#1 only)", value=True)

    t_query = st.text_input("Search Primary Topic", value="")
    if t_query.strip():
        t_hits = search_topics(t_query, api_key=api_key, mailto=mailto)
        t_opts = {source_id_short(t["id"]): f"{t.get('display_name')} ({source_id_short(t['id'])})" for t in t_hits if t.get("id")}
        picked_t = st.multiselect("Add topics", list(t_opts.keys()), format_func=lambda k: t_opts[k])
        if picked_t and st.button("Add selected topics"):
            for k in picked_t:
                st.session_state.topic_basket[k] = t_opts[k]
            st.rerun()
    if st.session_state.topic_basket and st.button(f"Clear topics ({len(st.session_state.topic_basket)})"):
        st.session_state.topic_basket = {}
        st.rerun()
    primary_topic_ids = list(st.session_state.topic_basket.keys())

    st.divider()
    st.subheader("Preprint Purity Filters")
    pp_only_repo = st.checkbox("Primary source is preprint repository", value=True)
    pp_only_submitted = st.checkbox("Primary version is submittedVersion only", value=True)
    include_xpac = st.checkbox("Include xpac", value=True)
    require_abstract = st.checkbox("Require abstract", value=False)
    sleep_s = st.slider("Sleep between calls (s)", 0.0, 0.5, 0.1, 0.05)

scope_filters = build_scope_filters(
    domain_ids=domain_ids or None,
    field_ids=field_ids or None,
    subfield_ids=subfield_ids or None,
    primary_topic_ids=primary_topic_ids or None,
    countries=countries or None,
    corresponding_only=corresponding_only,
    require_abstract=require_abstract,
    strict_primary_taxonomy=strict_primary_tax,
)

preprint_extra_filters = ["type:preprint"]
if pp_only_repo:
    preprint_extra_filters.append("primary_location.source.is_preprint_repository:true")
if pp_only_submitted:
    preprint_extra_filters.append("primary_location.version:submittedVersion")

tab_macro, tab_micro = st.tabs([
    "📡 1. Macro Preprint vs. Published Velocity",
    "🔬 2. Paper-Level Conversion & Hot Unconverted Preprints",
])

with tab_macro:
    st.subheader("Macro Supply Velocity: Preprints vs. Published Literature")
    mc1, mc2, mc3, mc4 = st.columns(4)
    macro_group = mc1.selectbox("Group by", list(GROUP_BY_FIELD_MAP.keys()), index=0, key="macro_group")
    dest_work_types = mc2.multiselect(
        "Published target work type(s)",
        ["article", "review", "dataset", "book-chapter", "editorial", "letter"],
        default=["article", "review"],
        key="dest_work_types",
    )
    min_pp = mc3.number_input("Min preprints", 1, value=10, step=5, key="macro_min_pp")
    min_pub = mc4.number_input("Min published", 1, value=25, step=5, key="macro_min_pub")

    if st.button("⚡ Run Macro Preprint vs. Published Scan (~6–12 credits)", type="primary", key="run_macro_btn"):
        if not dest_work_types:
            st.error("Select at least one published target work type.")
        else:
            with st.spinner("Fetching both Preprint and Published streams from OpenAlex..."):
                pp_df = fetch_stream_aggregated(macro_group, int(year_from_val), int(year_to_val), scope_filters, preprint_extra_filters, keyword_query, api_key, mailto, include_xpac, float(sleep_s))
                pub_df = fetch_stream_aggregated(macro_group, int(year_from_val), int(year_to_val), scope_filters, [f"type:{'|'.join(dest_work_types)}"], keyword_query, api_key, mailto, include_xpac, float(sleep_s))
                st.session_state["pp_macro_res"] = {"pp_df": pp_df, "pub_df": pub_df, "group": macro_group, "y0": int(year_from_val), "y1": int(year_to_val), "pp_filters": list(preprint_extra_filters)}

    mres = st.session_state.get("pp_macro_res")
    
    if mres is not None:
        gc1, gc2 = st.columns([1.4, 2.6])
        growth_method = gc1.selectbox(
            "Growth formula (applies to X, Y, Gap & Wave Score)",
            ["Log-Linear Trend (%/yr)", "Mean YoY (%/yr)", "Endpoint CAGR (%/yr)"],
            index=0,
            key="macro_growth_method",
        )
        gc2.info(
            "ℹ️ **Log-Linear Trend (Default)** fits an exponential regression across **every year** in your window, "
            "avoiding endpoint distortion while keeping intuitive `%/yr` units."
        )

        pp_tbl = compute_preprint_velocity_table(
            published_df=mres["pub_df"],
            preprint_df=mres["pp_df"],
            start_year=mres["y0"],
            end_year=mres["y1"],
            growth_method=growth_method,
            min_preprints=int(min_pp),
            min_published=int(min_pub),
        )
        if pp_tbl.empty:
            st.info("No overlapping groups met the minimum thresholds.")
        else:
            with st.expander("ℹ️ Guide: Growth Formulas, Velocity Metrics & Quadrants", expanded=False):
                st.markdown(
                    """
### 1. Multi-Year Growth Formulas (Why Intermediate Years Matter)
All three formulas use additive smoothing ($s = 1.0$) to handle zero-paper start years cleanly:
* **Log-Linear Trend (`%/yr` — Recommended Default):** Fits an Ordinary Least Squares (OLS) line $\\ln(N_t + s) = \\beta_0 + \\beta_1 t$ across **every calendar year** $t \\in [y_0, y_1]$, then converts the slope into an annualized percentage rate:
  $$g_{\\text{log}} = e^{\\beta_1} - 1$$
  *Why it's best:* Uses **all intermediate years** (e.g., 2022, 2023, 2024), resists single-year anomalies, and stays directly comparable across small and large topics.
* **Mean YoY (`%/yr` — Arithmetic Average of Annual Jumps):** Computes the year-over-year percentage change for each consecutive pair of years and averages them:
  $$g_{\\text{YoY}} = \\frac{1}{T - 1} \\sum_{t=y_0 + 1}^{y_1} \\frac{N_t - N_{t-1}}{N_{t-1} + s}$$
  *Caveat:* Uses all years, though a single jump from very small counts (e.g., $1 \\to 10$) can pull the arithmetic mean upward.
* **Endpoint CAGR (`%/yr` — Classic Compound Rate):** Uses **only the first and last year** ($y_0$ and $y_1$):
  $$g_{\\text{CAGR}} = \\left(\\frac{N_{y_1} + s}{N_{y_0} + s}\\right)^{\\frac{1}{y_1 - y_0}} - 1$$
  *Caveat:* Ignores everything that happened in the middle years.

---

### 2. Velocity, Pressure & Commissioning Measures
* **`Growth_Gap (PP - Pub)`:** $\\text{Preprint\\_Growth} - \\text{Published\\_Growth}$ using whichever growth formula is selected above. Positive values mean upstream preprints are accelerating faster than formal journal output.
* **`PP_to_Pub_Ratio_End`:** $P_{y_1} / \\max(J_{y_1}, 1)$ — ratio of preprints to published works in the final year.
* **`Pressure_Shift`:** Change in preprint-to-published ratio between $y_0$ and $y_1$.
* **`Preprint_MeanCitations` (Color):** Mean citations per preprint across the window—early community validation before peer review finishes.
* **`LeadingWaveScore`:** $(\\text{Preprint\\_Growth} - \\text{Published\\_Growth}) \\times \\ln(1 + P_{y_1}) \\times (1 + \\text{Preprint\\_MeanCitations})$.

---

### 3. Quadrants & Baseline Crosshairs
* **Diagonal Dashed Line ($y = x$):** Parity line where Preprint Growth equals Published Growth. Bubbles **above** this line are outpacing formal journal publication.
* **Center crosshairs on cohort median growth:** Because OpenAlex expanded repository indexing between 2023 and 2025, toggling this shifts the dotted crosshairs from `0%` to the cohort's median growth rates—isolating topics surging *faster than the rest of the discipline* without altering the raw numbers.
                    """
                )

            vc1, vc2, vc3 = st.columns(3)
            rank_by = vc1.selectbox(
                "Rank top bubbles by",
                ["LeadingWaveScore", "Growth_Gap (PP - Pub)", "Preprint_Growth", "Preprint_MeanCitations", "Preprints_Total"],
                index=0,
            )
            center_median = vc2.checkbox("Center crosshairs on cohort median growth", value=False)
            top_n_macro = vc3.slider("Max topics to plot", 10, 100, 35, 5)

            plot_df = pp_tbl.sort_values(rank_by, ascending=False).head(int(top_n_macro)).copy()
            x_ref = float(pp_tbl["Published_Growth"].median()) if center_median else 0.0
            y_ref = float(pp_tbl["Preprint_Growth"].median()) if center_median else 0.0

            fig_m = px.scatter(
                plot_df, x="Published_Growth", y="Preprint_Growth", size="Preprints_Total", color="Preprint_MeanCitations",
                hover_name="Group", text="Group", size_max=45, color_continuous_scale="Plasma",
                labels={
                    "Published_Growth": f"Published {growth_method} ({mres['y0']}–{mres['y1']})",
                    "Preprint_Growth": f"Preprint {growth_method} ({mres['y0']}–{mres['y1']})",
                    "Preprint_MeanCitations": "Mean Citations / Preprint",
                },
                title=f"Preprint vs. Published Velocity ({mres['group']} | {mres['y0']}–{mres['y1']} | {growth_method})",
            )
            fig_m.add_vline(x=x_ref, line_dash="dot", line_color="gray", opacity=0.75)
            fig_m.add_hline(y=y_ref, line_dash="dot", line_color="gray", opacity=0.75)
            lo = min(plot_df["Published_Growth"].min(), plot_df["Preprint_Growth"].min(), -0.1)
            hi = max(plot_df["Published_Growth"].max(), plot_df["Preprint_Growth"].max(), 0.5)
            fig_m.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(color="lightgray", dash="dash"))
            fig_m.update_xaxes(tickformat=".0%")
            fig_m.update_yaxes(tickformat=".0%")
            fig_m.update_traces(textposition="top center", textfont=dict(size=10))
            fig_m.update_layout(height=680)
            st.plotly_chart(fig_m, use_container_width=True)

            tbl_links = attach_openalex_urls(pp_tbl, mres["group"], mres["y0"], mres["y1"], scope_filters + mres["pp_filters"], keyword_query, col_name="BrowsePreprintsURL")
            st.dataframe(tbl_links, use_container_width=True, column_config={"BrowsePreprintsURL": st.column_config.LinkColumn("OpenAlex Preprints", display_text="Open Preprints ↗")})


with tab_micro:
    st.subheader("Paper-Level Preprint Conversion & Unconverted Hot Preprints")
    c_m1, c_m2, c_m3 = st.columns(3)
    micro_mode = c_m1.radio(
        "What to sample from OpenAlex",
        [
            "Mode A: Pure Preprints (find unconverted high-impact preprints)",
            "Mode B: Published Works with Preprint Origins (see destination journals)",
        ],
        index=0,
    )
    max_sample = c_m2.number_input("Max works to fetch", 50, 2000, 300, 50)
    dest_types_micro = c_m3.multiselect("Destination types (Mode B)", ["article", "review", "dataset"], default=["article", "review"])

    if st.button("🔬 Fetch Paper-Level Sample", type="primary", key="run_micro_btn"):
        ex_f = (
            list(preprint_extra_filters)
            if micro_mode.startswith("Mode A")
            else [f"type:{'|'.join(dest_types_micro or ['article'])}", "locations.source.type:repository"]
        )
        with st.spinner("Fetching paper-level records & locations from OpenAlex..."):
            st.session_state["pp_paper_df"] = fetch_paper_level_preprints_and_conversions(
                int(max_sample),
                int(year_from_val),
                int(year_to_val),
                scope_filters,
                ex_f,
                keyword_query,
                api_key,
                mailto,
                include_xpac,
                float(sleep_s),
            )

    pdf = st.session_state.get("pp_paper_df")
    if pdf is not None and not pdf.empty:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Works Fetched", f"{len(pdf):,}")
        k2.metric("Has Linked Journal in locations", f"{pdf['HasPublishedJournalLocation'].mean() * 100.0:.1f}%")
        k3.metric("Mean Citations", f"{pdf['CitedByCount'].mean():.1f}")
        k4.metric("Unique Topics", f"{pdf['PrimaryTopic'].nunique():,}")

        if micro_mode.startswith("Mode A"):
            repo_counts = (
                pdf.groupby("PrimaryVenue", as_index=False)
                .agg(Preprints=("Title", "count"), MeanCitations=("CitedByCount", "mean"))
                .sort_values("Preprints", ascending=False)
                .head(20)
            )
            fig_r = px.bar(
                repo_counts.iloc[::-1],
                x="Preprints",
                y="PrimaryVenue",
                color="MeanCitations",
                orientation="h",
                title="Top Preprint Repositories in Sample (Mode A)",
            )
            fig_r.update_layout(height=max(360, 26 * len(repo_counts) + 120))
            st.plotly_chart(fig_r, use_container_width=True)
        else:
            pub_only = pdf[(~pdf["PrimaryIsPreprintRepo"]) & (pdf["PrimaryVenue"] != "")]
            if not pub_only.empty:
                j_counts = (
                    pub_only.groupby("PrimaryVenue", as_index=False)
                    .agg(Papers=("Title", "count"), MeanCitations=("CitedByCount", "mean"), MeanFWCI=("FWCI", "mean"))
                    .sort_values("Papers", ascending=False)
                    .head(25)
                )
                fig_j = px.bar(
                    j_counts.iloc[::-1],
                    x="Papers",
                    y="PrimaryVenue",
                    color="MeanCitations",
                    orientation="h",
                    title="Top Destination Journals Publishing Preprint-Originated Works (Mode B)",
                )
                fig_j.update_layout(height=max(400, 26 * len(j_counts) + 120))
                st.plotly_chart(fig_j, use_container_width=True)
            else:
                st.info("No journal primary venues found in this sample.")

        only_unconverted = st.checkbox("Show only works WITHOUT a linked journal in locations (Unconverted Preprints)", value=False)
        disp = pdf[~pdf["HasPublishedJournalLocation"]] if only_unconverted else pdf
        st.dataframe(disp, use_container_width=True, column_config={"OpenAlexURL": st.column_config.LinkColumn("OpenAlex", display_text="Open ↗")})
        st.download_button(
            "⬇ Download Paper-Level Preprint Data (CSV)",
            data=disp.to_csv(index=False).encode("utf-8"),
            file_name=f"preprint_scout_{len(disp)}.csv",
            mime="text/csv",
        )
