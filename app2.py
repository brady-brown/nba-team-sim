"""
82-0 — Empirical Team Simulator  (v2)

Win projection is fit to 76 years of real NBA outcomes, not hand-tuned penalties:
  • player value  = total_val (a BPM/WS blend, context-independent so it transfers)
  • team strength = sum of the 5 picks' total_val   (top5)
  • base wins     = saturating logistic of top5      (82-0 is rare by design)
  • frontcourt requirement = one real rebounder/rim-protector, or you get dinged

See team_model.ipynb for the full derivation.

Run:  streamlit run app2.py
"""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="82-0 — Empirical", page_icon="🏀", layout="wide")

# ═══════════════════════════════════════════════════════════════════════════════
# MODEL  (fit in team_model.ipynb — do not hand-tune)
# ═══════════════════════════════════════════════════════════════════════════════
MODEL_L, MODEL_K, MODEL_X0 = 84.30, 0.0815, 4.95   # saturating wins curve
TRB_BAR, BLK_BAR           = 12.0, 2.0             # frontcourt-anchor bar (good-team min)
ANCHOR_PENALTY             = 55.0                  # wins lost with no anchor at all
AST_BAR                    = 22.0                  # primary-creator bar (good-team creator floor)
CREATOR_PENALTY            = 45.0                  # wins lost with no ball-handler at all


def base_wins(top5: float) -> float:
    """Saturating logistic: real teams top out ~72; 82 needs GOAT-tier stacking."""
    return min(82.0, MODEL_L / (1.0 + math.exp(-MODEL_K * (top5 - MODEL_X0))))


def _f(p, col) -> float:
    v = p.get(col)
    return float(v) if pd.notna(v) else 0.0


def anchor_score(picks: list) -> float:
    """1.0 = at least one player anchors the frontcourt (trb%≥12 OR blk%≥2.0)."""
    s = 0.0
    for p in picks:
        s = max(s, _f(p, "trb_percent") / TRB_BAR, _f(p, "blk_percent") / BLK_BAR)
    return min(s, 1.0)


def best_anchor_player(picks: list):
    """The player carrying the frontcourt (highest anchor contribution)."""
    best, score = None, -1.0
    for p in picks:
        c = max(_f(p, "trb_percent") / TRB_BAR, _f(p, "blk_percent") / BLK_BAR)
        if c > score:
            best, score = p, c
    return best


def creator_score(picks: list) -> float:
    """1.0 = at least one real ball-handler (ast% ≥ 22). Every good team has one."""
    best = max((_f(p, "ast_percent") for p in picks), default=0.0)
    return min(best / AST_BAR, 1.0)


def best_creator_player(picks: list):
    return max(picks, key=lambda p: _f(p, "ast_percent")) if picks else None


def score_team(picks: list) -> dict:
    top5 = sum(_f(p, "total_val") for p in picks)
    bw   = base_wins(top5)
    anc  = anchor_score(picks)
    cre  = creator_score(picks)
    a_pen = ANCHOR_PENALTY * (1.0 - anc)
    c_pen = CREATOR_PENALTY * (1.0 - cre)
    wins = max(0, min(82, round(bw - a_pen - c_pen)))
    return {
        "top5": round(top5, 1),
        "base_wins": round(bw, 1),
        "anchor": round(anc, 2),
        "anchor_penalty": round(a_pen, 1),
        "creator": round(cre, 2),
        "creator_penalty": round(c_pen, 1),
        "wins": wins,
    }


# ── Championship DNA: how great (55+ win) lineups are shaped ─────────────────────
# (p25, median, p75) of the top-5 of every 55+ win team, 1971–2026. These do NOT
# affect the win score — value already captures them — they're a scouting profile.
GREAT_NORMS = {
    "reb_share":  (47.8, 52.1, 54.6),   # sum of top-5 trb%  ≈ team's share of rebounds
    "best_reb":   (15.4, 17.4, 18.8),   # best rebounder trb%
    "primary_ast":(26.2, 31.0, 37.5),   # primary creator ast%
    "ball_move":  (80.2, 86.3, 91.6),   # sum of top-5 ast%
    "rim":        (2.3,  3.5,  4.9),    # best shot-blocker blk%
}


def team_profile(picks: list) -> dict:
    trb = [_f(p, "trb_percent") for p in picks]
    ast = [_f(p, "ast_percent") for p in picks]
    blk = [_f(p, "blk_percent") for p in picks]
    return {
        "reb_share":   sum(trb),
        "best_reb":    max(trb) if trb else 0.0,
        "primary_ast": max(ast) if ast else 0.0,
        "ball_move":   sum(ast),
        "n_playmakers": sum(1 for a in ast if a >= 20),
        "rim":         max(blk) if blk else 0.0,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# DATA
# ═══════════════════════════════════════════════════════════════════════════════
def load_seasons() -> pd.DataFrame | None:
    p = Path("cache/seasons.pkl")
    return pd.read_pickle(p) if p.exists() else None


def new_draft_teams(seasons: pd.DataFrame, n: int = 5) -> list:
    qual = seasons[seasons["g"] >= 20].copy()
    counts = qual.groupby(["season", "team"]).size()
    valid = counts[counts >= 5].reset_index()[["season", "team"]]
    valid = valid[~valid["team"].str.contains(r"^\d+TM$", regex=True)]
    if valid.empty:
        return []
    sampled = valid.sample(n=min(n, len(valid))).reset_index(drop=True)
    out = []
    for _, row in sampled.iterrows():
        s, t = int(row["season"]), row["team"]
        roster = (qual[(qual["season"] == s) & (qual["team"] == t)]
                  .sort_values("player").reset_index(drop=True))
        out.append({"season": s, "team": t, "roster": roster})
    return out


# ═══════════════════════════════════════════════════════════════════════════════
# UI HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def _chip(text: str, color: str, bg: str) -> str:
    return (f"<span style='background:{bg};color:{color};border-radius:5px;"
            f"padding:2px 8px;font-size:11px;font-weight:700'>{text}</span>")


def player_value_line(p: dict) -> str:
    name = p["player"]
    tv   = _f(p, "total_val")
    tv_col = "#2ecc71" if tv >= 3 else ("#f1c40f" if tv >= 1 else ("#e67e22" if tv >= -1 else "#e74c3c"))
    anc_c  = max(_f(p, "trb_percent") / TRB_BAR, _f(p, "blk_percent") / BLK_BAR)
    is_anchor = anc_c >= 1.0
    bits = [f"<b>{name}</b> <span style='color:#888'>{p['season']} {p['team']} · {p.get('pos','')}</span>",
            _chip(f"value {tv:+.1f}", "#fff", tv_col)]
    if is_anchor:
        bits.append(_chip(f"🛡 ANCHOR (trb {_f(p,'trb_percent'):.0f}% / blk {_f(p,'blk_percent'):.1f})", "#2ecc71", "#143a22"))
    return "&nbsp;&nbsp;".join(bits)


def draft_slot(p, idx: int, active: bool) -> str:
    if p is None:
        border = "#e74c3c" if active else "#333"
        label = "◉ PICKING" if active else "empty"
        return (f"<div style='border:2px dashed {border};border-radius:10px;padding:14px;"
                f"text-align:center;color:#666;min-height:70px'>"
                f"<div style='font-size:11px'>SLOT {idx+1}</div>"
                f"<div style='margin-top:8px;color:{border}'>{label}</div></div>")
    tv = _f(p, "total_val")
    anc = max(_f(p,'trb_percent')/TRB_BAR, _f(p,'blk_percent')/BLK_BAR) >= 1.0
    tag = "🛡" if anc else ""
    return (f"<div style='border:2px solid #2ecc71;border-radius:10px;padding:12px;min-height:70px'>"
            f"<div style='font-size:11px;color:#888'>SLOT {idx+1} {tag}</div>"
            f"<div style='font-weight:700;margin-top:4px'>{p['player'].split()[-1]}</div>"
            f"<div style='font-size:11px;color:#888'>{p['season']} {p['team']}</div>"
            f"<div style='font-size:12px;color:#2ecc71;margin-top:4px'>value {tv:+.1f}</div></div>")


def _dna_row(label: str, value: float, norm: tuple, fmt: str = "{:.0f}", unit: str = "") -> str:
    """One Championship-DNA row: value vs the great-team p25–p75 band."""
    lo, med, hi = norm
    if value >= lo and value <= hi:
        verdict, col = "✓ champion range", "#2ecc71"
    elif value > hi:
        verdict, col = "▲ above champions", "#3498db"
    elif value >= lo * 0.85:
        verdict, col = "↓ a touch light", "#f1c40f"
    else:
        verdict, col = "✗ well below", "#e74c3c"
    # position marker on a 0..(hi*1.3) scale
    span = hi * 1.3
    band_lo, band_hi = lo / span * 100, hi / span * 100
    mark = min(99, max(0, value / span * 100))
    bar = (f"<div style='position:relative;height:8px;background:#222;border-radius:4px;margin:3px 0'>"
           f"<div style='position:absolute;left:{band_lo:.0f}%;width:{band_hi-band_lo:.0f}%;height:100%;"
           f"background:#2c4a35;border-radius:4px'></div>"
           f"<div style='position:absolute;left:{mark:.0f}%;width:3px;height:100%;background:{col}'></div></div>")
    return (f"<div style='margin-bottom:6px'><div style='display:flex;justify-content:space-between;font-size:12px'>"
            f"<span>{label}</span><span><b style='color:{col}'>{fmt.format(value)}{unit}</b> "
            f"<span style='color:#666'>vs ~{fmt.format(med)} · {verdict}</span></span></div>{bar}</div>")


def championship_dna(picks: list, title: str = "Championship DNA"):
    prof = team_profile(picks)
    n = len([p for p in picks if p])
    st.markdown(f"**{title}** <span style='color:#666;font-size:11px'>— vs the top-5 of real 55+ win teams</span>",
                unsafe_allow_html=True)
    html = (
        _dna_row("Rebounding share", prof["reb_share"], GREAT_NORMS["reb_share"], "{:.0f}", "%")
        + _dna_row("Best rebounder", prof["best_reb"], GREAT_NORMS["best_reb"], "{:.0f}", "%")
        + _dna_row("Primary creator", prof["primary_ast"], GREAT_NORMS["primary_ast"], "{:.0f}", "%")
        + _dna_row("Ball movement", prof["ball_move"], GREAT_NORMS["ball_move"], "{:.0f}", "%")
        + _dna_row("Rim protection", prof["rim"], GREAT_NORMS["rim"], "{:.1f}", "")
    )
    st.markdown(html, unsafe_allow_html=True)
    pm = prof["n_playmakers"]
    pm_msg = ("two real playmakers — great teams almost always have 2" if pm >= 2
              else ("one primary creator — most champions add a second distributor" if pm == 1
                    else "no real distributor yet (nobody with ast% ≥ 20)"))
    st.caption(f"🎯 {pm} playmaker{'s' if pm != 1 else ''} · {pm_msg}"
               + ("" if n == 5 else f"  ·  profile fills in as you draft ({n}/5)"))


def scout_panel(picks: list):
    made = [p for p in picks if p is not None]
    if not made:
        return
    top5 = sum(_f(p, "total_val") for p in made)
    anc  = anchor_score(made)
    n = len(made)

    cre = creator_score(made)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"**Team value so far** — {top5:+.1f}")
        st.caption(f"{n} pick{'s' if n>1 else ''}. Win curve rewards stacking but saturates — 82-0 needs GOAT talent.")
    with c2:
        if anc >= 1.0:
            ap = best_anchor_player(made)
            st.markdown(_chip("🛡 ANCHORED", "#2ecc71", "#143a22"), unsafe_allow_html=True)
            st.caption(f"{ap['player'].split()[-1]} holds the paint (trb {_f(ap,'trb_percent'):.0f}% / blk {_f(ap,'blk_percent'):.1f}).")
        else:
            st.markdown(_chip("⚠ NO ANCHOR", "#e74c3c", "#3a1a1a"), unsafe_allow_html=True)
            st.caption(f"No rebounder/rim-protector ({anc:.0%} of bar). 99% of good teams have one.")
    with c3:
        if cre >= 1.0:
            cp = best_creator_player(made)
            st.markdown(_chip("🎯 BALL-HANDLER", "#2ecc71", "#143a22"), unsafe_allow_html=True)
            st.caption(f"{cp['player'].split()[-1]} runs the offense (ast {_f(cp,'ast_percent'):.0f}%).")
        else:
            st.markdown(_chip("⚠ NO CREATOR", "#e74c3c", "#3a1a1a"), unsafe_allow_html=True)
            st.caption(f"No real ball-handler ({cre:.0%} of bar). Every good team has one — draft a guard.")

    st.markdown("")
    championship_dna(made)


def show_result(picks: list, res: dict):
    wins = res["wins"]
    icon = "🟢" if wins >= 65 else ("🟡" if wins >= 50 else ("🟠" if wins >= 35 else "🔴"))

    docked = res["anchor_penalty"] + res["creator_penalty"]
    c1, c2, c3 = st.columns([3, 2, 2])
    c1.metric(f"{icon} Projected record", f"{wins}–{82-wins}")
    c2.metric("Team value (top-5)", f"{res['top5']:+.1f}")
    c3.metric("Base wins", f"{res['base_wins']:.0f}",
              delta=(f"−{docked:.0f} balance" if docked >= 1 else "well-built ✓"),
              delta_color="inverse")
    st.progress(wins / 82, text=f"{wins} of 82")

    if res["anchor_penalty"] >= 1:
        st.error(f"🚫 No frontcourt anchor — docked {res['anchor_penalty']:.0f} wins. "
                 f"A lineup with no rebounder or rim protector gets destroyed inside; "
                 f"only 1 of 147 good teams in history lacked one.")
    if res["creator_penalty"] >= 1:
        st.error(f"🚫 No primary ball-handler — docked {res['creator_penalty']:.0f} wins. "
                 f"Every good team has a creator (ast% ≥ 22) to run the offense; "
                 f"teams without one are almost all lottery teams.")
    st.divider()

    lc, rc = st.columns([3, 2])
    with lc:
        st.markdown("#### Roster")
        for p in sorted(picks, key=lambda x: -_f(x, "total_val")):
            st.markdown(player_value_line(p), unsafe_allow_html=True)
    with rc:
        championship_dna(picks, title="Championship DNA")

    with st.expander("How this score is computed"):
        st.markdown(
            f"- **top-5 value** = sum of the 5 players' `total_val` = **{res['top5']:+.1f}**\n"
            f"- **base wins** = `min(82, 84.3 / (1 + e^(−0.0815·(top5 − 4.95))))` = **{res['base_wins']:.1f}**\n"
            f"- **anchor** = `{res['anchor']:.2f}` (1.0 = a player with trb%≥12 or blk%≥2.0) → −`{res['anchor_penalty']:.1f}`\n"
            f"- **creator** = `{res['creator']:.2f}` (1.0 = a player with ast%≥22) → −`{res['creator_penalty']:.1f}`\n"
            f"- **wins** = base − anchor pen − creator pen = **{res['wins']}**\n\n"
            "Curve fit to 1,691 real team-seasons (1950–2026). The two gates (anchor, creator) are the only add-ons — "
            "each is a property ~99% of good teams have. Rebounding/spacing/playmaking *levels* don't predict wins beyond "
            "value, so they're shown as scouting (Championship DNA), not scored."
        )


# ═══════════════════════════════════════════════════════════════════════════════
# DRAFT GAME
# ═══════════════════════════════════════════════════════════════════════════════
def draft_game(seasons: pd.DataFrame):
    st.markdown("Draft **one player from each of 5 random teams**. Build the best 5-man core you can — "
                "but you need a **frontcourt anchor** and a **ball-handler**, like every real contender.")

    # ── Season range filter ───────────────────────────────────────────────────
    s_min, s_max = int(seasons["season"].min()), int(seasons["season"].max())
    range_col, btn_col = st.columns([4, 1])
    with range_col:
        year_range = st.slider(
            "Season range", s_min, s_max,
            value=st.session_state.get("year_range2", (2000, s_max)),
            key="year_range2",
            help="Only teams from this range of seasons will appear in the draft.",
        )
    with btn_col:
        st.markdown("<div style='margin-top:28px'></div>", unsafe_allow_html=True)
        new_clicked = st.button("🔄  New Draft", use_container_width=True)

    seasons_filt = seasons[(seasons["season"] >= year_range[0]) & (seasons["season"] <= year_range[1])]

    range_changed = st.session_state.get("_last_range2") != year_range
    if new_clicked or range_changed or "teams2" not in st.session_state:
        st.session_state.teams2 = new_draft_teams(seasons_filt)
        st.session_state.picks2 = [None] * 5
        st.session_state._last_range2 = year_range
        st.rerun()

    picks = st.session_state.picks2
    teams = st.session_state.teams2
    step = next((i for i, p in enumerate(picks) if p is None), 5)

    st.markdown(f"### {'Draft Complete' if step >= 5 else f'Round {step+1} of 5'}")

    cols = st.columns(5)
    for i, col in enumerate(cols):
        col.markdown(draft_slot(picks[i], i, i == step), unsafe_allow_html=True)

    if any(p is not None for p in picks):
        st.divider()
        scout_panel(picks)

    st.divider()

    if step < 5:
        info = teams[step]
        s, t = info["season"], info["team"]
        roster = info["roster"]
        st.markdown(f"#### {s} &nbsp; {t}")
        show = [c for c in ["player", "pos", "g", "pts_per_game", "trb_per_game",
                            "ast_per_game", "blk_per_game", "x3p_percent"] if c in roster.columns]
        disp = roster[show].rename(columns={"player":"Player","pos":"Pos","g":"G",
            "pts_per_game":"PTS","trb_per_game":"REB","ast_per_game":"AST",
            "blk_per_game":"BLK","x3p_percent":"3P%"})
        st.dataframe(disp, use_container_width=True, hide_index=True, column_config={
            "PTS": st.column_config.NumberColumn(format="%.1f"),
            "REB": st.column_config.NumberColumn(format="%.1f"),
            "AST": st.column_config.NumberColumn(format="%.1f"),
            "BLK": st.column_config.NumberColumn(format="%.1f"),
            "3P%": st.column_config.NumberColumn(format="%.3f"),
        })
        opts = ["— select —"] + [f"{r['player']} · {r.get('pos','')}" for _, r in roster.iterrows()]
        c1, c2 = st.columns([4, 1])
        choice = c1.selectbox(f"Pick from {s} {t}", opts, key=f"sel2_{step}", label_visibility="collapsed")
        if c2.button("✅ Draft", key=f"btn2_{step}", type="primary", use_container_width=True,
                     disabled=(choice == "— select —")):
            st.session_state.picks2[step] = roster.iloc[opts.index(choice) - 1].to_dict()
            st.rerun()
    else:
        show_result(picks, score_team(picks))


def main():
    st.title("🏀 82-0 — Empirical Team Simulator")
    seasons = load_seasons()
    if seasons is None:
        st.error("Missing `cache/seasons.pkl`. Build it first.")
        return
    draft_game(seasons)


if __name__ == "__main__":
    main()
