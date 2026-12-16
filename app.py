"""
MMSR Music Retrieval — Streamlit UI
KV Multimedia Search and Retrieval, JKU Linz, WS 2026/27

The app only READS precomputed files from the `data/` folder
(made by the notebook 01_export_results.ipynb):
    tracks.csv           one row per track (artist, song, album, genres, listens, url)
    rankings.npz         top-100 results of every system for every query
    summary_metrics.csv  average metrics of every system (all queries)
"""
import numpy as np
import pandas as pd
import altair as alt
import streamlit as st
from pathlib import Path

DATA = Path(__file__).parent / "data"
MAX_K = 100

st.set_page_config(page_title="MMSR Music Retrieval", layout="wide")

# ----------------------------------------------------------------- style
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1400px;}
.card {border: 1px solid rgba(128,128,128,.25); border-radius: 16px; padding: 1rem 1.2rem;
       background: rgba(128,128,128,.06);}
.qtitle {font-size: 1.55rem; font-weight: 800; line-height: 1.25; margin: 0;}
.qsub {opacity: .75; margin: .15rem 0 .6rem 0;}
.chip {display: inline-block; border-radius: 999px; padding: .05rem .6rem; margin: 0 .25rem .3rem 0;
       font-size: .8rem; background: rgba(99,102,241,.15); border: 1px solid rgba(99,102,241,.35);}
.chip.hit {background: rgba(22,163,74,.18); border-color: rgba(22,163,74,.5); font-weight: 700;}
.sysname {font-size: 1.15rem; font-weight: 800; margin-bottom: .2rem;}
.small {font-size: .82rem; opacity: .75;}
.mets {display: grid; grid-template-columns: repeat(5, minmax(0, 1fr)); gap: .4rem; margin: .3rem 0 .7rem 0;}
.met {border-radius: 12px; padding: .45rem .55rem; background: rgba(99,102,241,.09); border: 1px solid rgba(99,102,241,.25);}
.ml {font-size: .72rem; opacity: .75; white-space: nowrap;}
.mv {font-size: 1.15rem; font-weight: 800; font-variant-numeric: tabular-nums;}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- data
@st.cache_data
def load_data():
    tracks = pd.read_csv(DATA / "tracks.csv")
    tracks["genres"] = tracks["genres"].fillna("")
    genre_sets = [set(g.split("|")) - {""} for g in tracks["genres"]]

    npz = np.load(DATA / "rankings.npz")
    systems = [str(s) for s in npz["systems"]]
    idx = npz["idx"].astype(np.int32)          # (systems, tracks, 100)
    sim = npz["sim"].astype(np.float32)

    # relevance = shares at least one genre with the query
    all_genres = sorted(set().union(*genre_sets))
    pos = {g: j for j, g in enumerate(all_genres)}
    G = np.zeros((len(tracks), len(all_genres)), dtype=np.float32)
    for t, gs in enumerate(genre_sets):
        G[t, [pos[g] for g in gs]] = 1
    shared = (G @ G.T) > 0
    n_relevant = shared.sum(1) - 1             # minus the query itself

    summary = pd.read_csv(DATA / "summary_metrics.csv")
    tracks["label"] = tracks["artist"] + " — " + tracks["song"] + "  (" + tracks["album_name"] + ")"
    return tracks, genre_sets, systems, idx, sim, shared, n_relevant, summary


tracks, genre_sets, SYSTEMS, IDX, SIM, SHARED, N_REL, SUMMARY = load_data()
N = len(tracks)
ALL_SYSTEMS = ["Random"] + SYSTEMS


def retrieve(system, q, k):
    """Return (indices, similarity scores) of the top-k tracks for query index q."""
    if system == "Random":
        key = f"random_{q}_{st.session_state.get('shuffle', 0)}"
        if key not in st.session_state:          # new random list for every query
            rng = np.random.default_rng()
            st.session_state[key] = rng.choice(np.delete(np.arange(N), q), MAX_K, replace=False)
        ids = st.session_state[key][:k]
        return ids, np.full(k, np.nan)
    s = SYSTEMS.index(system)
    return IDX[s, q, :k], SIM[s, q, :k]


def metrics(q, result_ids, k):
    rel = SHARED[q, result_ids]
    hits = rel.sum()
    first = np.argmax(rel) + 1 if rel.any() else 0
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = (rel * disc).sum()
    idcg = disc[:min(k, N_REL[q])].sum()
    return {
        f"Precision@{k}": hits / k,
        f"Recall@{k}": hits / N_REL[q] if N_REL[q] else 0.0,
        f"MRR@{k}": 1 / first if first else 0.0,
        f"nDCG@{k}": dcg / idcg if idcg else 0.0,
        f"Pop@{k}": tracks["listens"].values[result_ids].mean(),
    }


def chips(genres, highlight=frozenset()):
    return "".join(f'<span class="chip{" hit" if g in highlight else ""}">{g}</span>' for g in sorted(genres))


def youtube_id(url):
    if isinstance(url, str) and "v=" in url:
        return url.split("v=")[1].split("&")[0]
    return None


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## MMSR Retrieval")
    st.caption("Multimodal music retrieval · Music4All-Onion")

    search = st.text_input("Search query track", placeholder="artist, song or album …")
    if search.strip():
        mask = tracks["label"].str.contains(search.strip(), case=False, regex=False)
        options = tracks.index[mask].tolist()
        if not options:
            st.warning("No track found. Try another word.")
            options = tracks.index.tolist()
    else:
        options = tracks.index.tolist()
    st.caption(f"{len(options)} matching track(s)")
    q = st.selectbox("Query track", options, format_func=lambda i: tracks.at[i, "label"])

    st.divider()
    system_a = st.selectbox("Retrieval system", ALL_SYSTEMS, index=ALL_SYSTEMS.index("Early Fusion") if "Early Fusion" in ALL_SYSTEMS else 0)
    compare = st.toggle("Compare with a second system", value=True)
    system_b = None
    if compare:
        rest = [s for s in ALL_SYSTEMS if s != system_a]
        system_b = st.selectbox("Second system", rest, index=rest.index("Audio") if "Audio" in rest else 0)

    k = st.slider("Number of retrieved tracks (k)", 5, MAX_K, 10, step=5)

    if "Random" in (system_a, system_b):
        if st.button("New random results"):
            st.session_state["shuffle"] = st.session_state.get("shuffle", 0) + 1

    st.divider()
    st.caption("A result counts as **relevant** if it shares at least one genre with the query "
               "(the shared genres are listed for every result).")


# ----------------------------------------------------------------- query card
q_genres = genre_sets[q]
row = tracks.loc[q]
tab_search, tab_overview = st.tabs(["Search", "System overview"])

with tab_search:
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(f"""
<div class="card">
  <div class="small">QUERY TRACK</div>
  <p class="qtitle">{row.song}</p>
  <p class="qsub">{row.artist} · <i>{row.album_name}</i></p>
  {chips(q_genres)}
  <div class="small" style="margin-top:.4rem">{int(row.listens):,} listens · {N_REL[q]:,} relevant tracks in the collection</div>
</div>""", unsafe_allow_html=True)
    with right:
        if youtube_id(row.url):
            st.video(row.url)
        else:
            st.info("No YouTube clip available for this track.")

    st.write("")

    # ------------------------------------------------------------- results
    def result_block(system):
        ids, scores = retrieve(system, q, k)
        m = metrics(q, ids, k)
        st.markdown(f'<div class="sysname">{system}</div>', unsafe_allow_html=True)
        boxes = "".join(
            f'<div class="met"><div class="ml">{name}</div>'
            f'<div class="mv">{(f"{val:,.0f}" if name.startswith("Pop") else f"{val:.3f}")}</div></div>'
            for name, val in m.items())
        st.markdown(f'<div class="mets">{boxes}</div>', unsafe_allow_html=True)
        table = pd.DataFrame({
            "#": np.arange(1, k + 1),
            "Relevant": ["yes" if SHARED[q, i] else "no" for i in ids],
            "Artist": tracks["artist"].values[ids],
            "Song": tracks["song"].values[ids],
            "Genres": [", ".join(sorted(genre_sets[i])) for i in ids],
            "Shared genres": [", ".join(sorted(genre_sets[i] & q_genres)) for i in ids],
            "Similarity": scores,
            "YouTube": tracks["url"].values[ids],
        })
        if system == "Random":
            table = table.drop(columns="Similarity")
        st.dataframe(
            table, hide_index=True, width="stretch", height=min(38 * k + 40, 420),
            column_config={
                "#": st.column_config.NumberColumn(width="small"),
                "Relevant": st.column_config.TextColumn(width="small"),
                "Similarity": st.column_config.NumberColumn(format="%.3f", width="small"),
                "YouTube": st.column_config.LinkColumn(display_text="open", width="small"),
            },
        )
        with st.expander("Watch a retrieved track here"):
            pick = st.selectbox("Result", range(k), key=f"pick_{system}",
                                format_func=lambda r: f"#{r + 1}  {tracks.at[ids[r], 'artist']} — {tracks.at[ids[r], 'song']}")
            url = tracks.at[ids[pick], "url"]
            if youtube_id(url):
                st.video(url)
            else:
                st.info("No YouTube clip available for this track.")
        return set(ids.tolist())

    if compare and system_b:
        ca, cb = st.columns(2, gap="large")
        with ca:
            set_a = result_block(system_a)
        with cb:
            set_b = result_block(system_b)
        overlap = len(set_a & set_b)
        st.info(f"**Overlap:** {overlap} of {k} tracks appear in both lists "
                f"(Jaccard = {overlap / len(set_a | set_b):.2f}).")
    else:
        result_block(system_a)

# ----------------------------------------------------------------- overview tab
with tab_overview:
    st.markdown("### Average performance over all 4,148 queries")
    ks = sorted(SUMMARY["k"].unique())
    k_over = st.select_slider("Cutoff k", options=ks, value=10 if 10 in ks else ks[0])
    view = SUMMARY[SUMMARY["k"] == k_over].copy()
    view = view.rename(columns={"system": "System", "precision": "Precision", "recall": "Recall",
                                "mrr": "MRR", "ndcg": "nDCG", "pop": "Pop", "coverage": "Coverage"})
    view = view[["System", "Precision", "Recall", "MRR", "nDCG", "Coverage", "Pop"]].sort_values("nDCG", ascending=False)
    st.dataframe(view, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["Precision", "Recall", "MRR", "nDCG", "Coverage"]}
                 | {"Pop": st.column_config.NumberColumn(format="%.0f")})

    st.markdown("### Accuracy vs. beyond-accuracy")
    st.caption("Each point is one system. Upper right = accurate **and** diverse.")
    chart = alt.Chart(view).mark_circle(size=180).encode(
        x=alt.X("Coverage:Q", scale=alt.Scale(zero=False), title=f"Coverage@{k_over}"),
        y=alt.Y("nDCG:Q", scale=alt.Scale(zero=False), title=f"nDCG@{k_over}"),
        color=alt.Color("System:N", legend=None),
        tooltip=["System", alt.Tooltip("nDCG:Q", format=".4f"), alt.Tooltip("Coverage:Q", format=".4f"),
                 alt.Tooltip("Pop:Q", format=",.0f")],
    )
    labels = chart.mark_text(dx=10, align="left", fontSize=12).encode(text="System:N")
    st.altair_chart((chart + labels).properties(height=420), width="stretch")
