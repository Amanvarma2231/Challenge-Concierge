"""
Challenge Concierge — Professional Gradio Frontend (Local & Google Colab)
Connects directly to the LangGraph agent and all backend services.
Compatible with Gradio 6.x (`messages` format + `launch(theme=..., css=...)`).
"""
from __future__ import annotations

import html
import os
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
from app import config, db, services
from app.agent.runner import get_runner

db.init_db()

# ─────────────────────────────────────────────────────────────────────────────
# THEME & CSS
# ─────────────────────────────────────────────────────────────────────────────
THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="violet",
    neutral_hue="slate",
    radius_size="md",
)

CSS = """
:root {
  --cc-primary: #4f46e5;
  --cc-primary-dark: #4338ca;
  --cc-accent: #7c3aed;
  --cc-success: #059669;
  --cc-danger: #dc2626;
  --cc-warn: #d97706;
  --cc-border: #e2e8f0;
  --cc-text: #0f172a;
  --cc-muted: #64748b;
  --cc-radius: 14px;
}

.gradio-container {
  max-width: 1320px !important;
  margin: 0 auto !important;
  padding-top: 14px !important;
}
footer { display: none !important; }

/* ── Hero Header ── */
.cc-hero {
  background: linear-gradient(135deg, #1e1b4b 0%, #4338ca 48%, #2563eb 100%);
  border-radius: 16px;
  padding: 24px 28px;
  color: #ffffff;
  box-shadow: 0 10px 28px rgba(30, 27, 75, 0.18);
  margin-bottom: 14px;
}
.cc-hero-top {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}
.cc-hero h1 {
  font-size: 1.85rem;
  font-weight: 800;
  margin: 0;
  color: #ffffff !important;
  letter-spacing: -0.02em;
}
.cc-hero p {
  margin: 6px 0 0;
  font-size: 0.94rem;
  color: #e0e7ff !important;
}
.cc-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}
.cc-pill {
  background: rgba(255, 255, 255, 0.14);
  border: 1px solid rgba(255, 255, 255, 0.24);
  color: #f8fafc;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 0.76rem;
  font-weight: 600;
  backdrop-filter: blur(4px);
}

/* ── KPI Stat Cards ── */
.stat-card {
  background: #ffffff;
  border: 1px solid var(--cc-border);
  border-radius: var(--cc-radius);
  padding: 14px 16px;
  text-align: center;
  box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
  transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stat-card:hover {
  transform: translateY(-2px);
  box-shadow: 0 6px 16px rgba(79, 70, 229, 0.10);
}
.stat-card .num {
  font-size: 1.9rem;
  font-weight: 800;
  color: var(--cc-primary);
  line-height: 1.1;
}
.stat-card .lbl {
  font-size: 0.74rem;
  font-weight: 700;
  color: var(--cc-muted);
  margin-top: 5px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}
.stat-row {
  display: flex;
  gap: 12px;
  flex-wrap: wrap;
  margin-top: 10px;
}
.stat-row .stat-card { flex: 1; min-width: 130px; }

/* ── Unified Pro Cards (wrapping gr.Group) ── */
.pro-card {
  background: #ffffff !important;
  border: 1px solid var(--cc-border) !important;
  border-radius: var(--cc-radius) !important;
  padding: 16px 18px !important;
  box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04) !important;
  margin-bottom: 12px !important;
}
.card-head {
  font-size: 1rem;
  font-weight: 700;
  color: var(--cc-text);
  border-bottom: 2px solid #eef2ff;
  padding-bottom: 8px;
  margin-bottom: 10px;
  display: flex;
  align-items: center;
  gap: 8px;
}
.card-sub {
  font-size: 0.82rem;
  color: var(--cc-muted);
  margin: -4px 0 10px;
}

/* ── Tables & Result Banners (explicit light-surface contrast) ── */
.pro-table-wrap {
  background: #ffffff;
  border: 1px solid var(--cc-border);
  border-radius: 10px;
  overflow-x: auto;
  color: var(--cc-text);
}
.pro-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.86rem;
  color: var(--cc-text);
}
.pro-table th {
  background: #f8fafc;
  color: #334155;
  font-weight: 700;
  text-align: left;
  padding: 10px 12px;
  border-bottom: 1px solid var(--cc-border);
  white-space: nowrap;
}
.pro-table td {
  padding: 9px 12px;
  border-bottom: 1px solid #f1f5f9;
  color: var(--cc-text);
  vertical-align: top;
}
.pro-table tr:last-child td { border-bottom: none; }
.pro-table tr:hover td { background: #f8fafc; }

.result-ok {
  background: #f0fdf4;
  border-left: 4px solid var(--cc-success);
  border-radius: 8px;
  padding: 12px 15px;
  color: #14532d;
  font-size: 0.9rem;
}
.result-err {
  background: #fef2f2;
  border-left: 4px solid var(--cc-danger);
  border-radius: 8px;
  padding: 12px 15px;
  color: #7f1d1d;
  font-size: 0.9rem;
}
.result-warn {
  background: #fffbeb;
  border-left: 4px solid var(--cc-warn);
  border-radius: 8px;
  padding: 12px 15px;
  color: #78350f;
  font-size: 0.9rem;
}

/* ── Trace Console ── */
.trace-panel {
  background: #0f172a !important;
  color: #cbd5e1 !important;
  border: 1px solid #1e293b !important;
  border-radius: var(--cc-radius) !important;
  padding: 12px 14px !important;
  font-family: 'IBM Plex Mono', 'JetBrains Mono', monospace !important;
  font-size: 0.78rem !important;
  line-height: 1.55 !important;
  max-height: 360px;
  overflow-y: auto;
}
.trace-panel pre, .trace-panel code {
  background: transparent !important;
  color: #e2e8f0 !important;
  border: none !important;
}

/* ── Inline Approval & Jury Banners ── */
.approval-card {
  background: #fffbeb !important;
  border: 2px solid #f59e0b !important;
  border-radius: var(--cc-radius) !important;
  padding: 16px 18px !important;
  margin-top: 8px !important;
  color: #78350f !important;
}
.approval-card h3 { color: #92400e !important; margin: 0 0 6px !important; }

.jury-card {
  background: linear-gradient(135deg, #f5f3ff 0%, #eef2ff 100%);
  border: 1px solid #c4b5fd;
  border-radius: var(--cc-radius);
  padding: 14px 18px;
  color: #312e81;
  margin-bottom: 12px;
}

/* ── Tabs ── */
.tab-nav button {
  font-weight: 600 !important;
  font-size: 0.9rem !important;
  padding: 10px 14px !important;
}
.tab-nav button.selected {
  border-bottom: 3px solid var(--cc-primary) !important;
  color: var(--cc-primary) !important;
}
"""

WELCOME_MESSAGE = (
    "👋 Welcome to **Challenge Concierge** (*Create AI Agents Challenge*).\n\n"
    "Tell me your goal in plain English — for example:\n"
    "- Register a participant and create or join a team\n"
    "- Draft, check, and finalize a project submission *(asks for your approval before locking)*\n"
    "- *(Jury role)* Score final submissions and advance semi-finalists / finalists\n\n"
    "💡 *No API key required — runs immediately in deterministic offline mode, or paste a Mistral/Anthropic key on the right.*"
)
WELCOME_HISTORY = [{"role": "assistant", "content": WELCOME_MESSAGE}]


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def _esc(val: object) -> str:
    return html.escape(str(val if val is not None else ""))


def _new_session() -> dict:
    return {"thread_id": None, "role": "participant"}


def _ok(msg: str) -> str:
    return f'<div class="result-ok">✅ {msg}</div>'


def _err(msg: str) -> str:
    return f'<div class="result-err">❌ {_esc(msg)}</div>'


def _warn(msg: str) -> str:
    return f'<div class="result-warn">⚠️ {_esc(msg)}</div>'


def _trace_md(snap: dict) -> str:
    mode = snap.get("llm_mode", "offline")
    err = snap.get("llm_error", "")
    lines = [f"```\n🔧 LLM MODE : {mode}" + (f"\n⚠  ERROR    : {err}" if err else "")]
    lines.append(f"🎯 INTENT   : {snap.get('intent', '—')}")
    if snap.get("current_task"):
        lines.append(f"📝 GOAL     : {snap.get('current_task')}")
    plan = snap.get("plan", [])
    if plan:
        lines.append("📋 PLAN:")
        lines += [f"   {i + 1}. {s}" for i, s in enumerate(plan)]
    results = snap.get("tool_results", [])
    if results:
        lines.append("🛠  TOOL CALLS:")
        for r in results:
            ok = "✓" if r["result"].get("ok") else "✗"
            lines.append(f"   [{ok}] {r['tool']}")
            if not r["result"].get("ok"):
                lines.append(f"       ERR: {str(r['result'].get('error', ''))[:100]}")
    v = snap.get("validation", {})
    if v:
        lines.append(
            f"✔  VALIDATION: steps={v.get('steps_executed', 0)} "
            f"success={v.get('success_criteria_met')}"
        )
        if v.get("stopped_reason"):
            lines.append(f"   ⛔ STOPPED: {v['stopped_reason']}")
    lines.append("```")
    return "\n".join(lines)


def _format_approval_md(ap: dict | None) -> str:
    if not ap:
        return ""
    acts = "\n".join(
        f"- **{a['tool']}** — {a.get('description', '')}\n  `{a.get('args', {})}`"
        for a in ap.get("actions", [])
    )
    q = ap.get("question", "Do you approve this action?")
    return f"### ⚠️ Approval Required\n\n{q}\n\n{acts}"


def _check_jury(token: str) -> None:
    if not secrets.compare_digest(token or "", config.JURY_TOKEN):
        raise PermissionError("Invalid jury token.")


def _live_stats() -> tuple[int, int, int, int]:
    db.init_db()
    s = services.stats()
    return s["participants"], s["teams"], s["submissions_final"], s["submissions_draft"]


def _stat_html(n: int | str, lbl: str, icon: str = "") -> str:
    prefix = f"{icon} " if icon else ""
    return f'<div class="stat-card"><div class="num">{_esc(n)}</div><div class="lbl">{prefix}{_esc(lbl)}</div></div>'


def load_stats() -> tuple[str, str, str, str]:
    p, t, sf, sd = _live_stats()
    return (
        _stat_html(p, "Participants", "👤"),
        _stat_html(t, "Teams", "👥"),
        _stat_html(sf, "Final Submissions", "🚀"),
        _stat_html(sd, "Drafts", "📝"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS — LLM API Key & Chat & Inline Approval
# ─────────────────────────────────────────────────────────────────────────────
def _llm_status_html() -> str:
    prov = config.llm_provider()
    mode = config.llm_mode()
    model = config.llm_model_name() or "deterministic rule-based"
    if prov == "offline":
        return (
            '<div class="result-warn">⚡ Active: <strong>offline</strong> '
            f'({_esc(model)}) — works with zero API key.</div>'
        )
    return _ok(
        f"Active: <strong>{_esc(mode)}</strong> · Provider: <strong>{_esc(prov)}</strong> · "
        f"Model: <code>{_esc(model)}</code>"
    )


def apply_llm_settings(provider: str, api_key: str) -> str:
    """Apply runtime LLM provider and API key from the Gradio UI without hardcoding secrets."""
    from app.agent import llm_brain

    provider = (provider or "auto").strip().lower()
    if provider not in {"auto", "offline", "mistral", "anthropic"}:
        provider = "auto"
    key = (api_key or "").strip()

    config.LLM_PROVIDER = provider
    os.environ["LLM_PROVIDER"] = provider

    if key:
        if provider == "anthropic" or (provider == "auto" and key.startswith("sk-ant-")):
            os.environ["ANTHROPIC_API_KEY"] = key
            if provider == "auto":
                os.environ.pop("MISTRAL_API_KEY", None)
        else:
            os.environ["MISTRAL_API_KEY"] = key
            if provider == "auto":
                os.environ.pop("ANTHROPIC_API_KEY", None)

    llm_brain._build_llm.cache_clear()
    return _llm_status_html()


def chat_send(
    user_msg: str,
    history: list | None,
    session: dict,
    role: str,
    jury_tok: str,
    llm_provider: str | None = None,
    api_key: str = "",
):
    history = list(history or [])
    session = dict(session or _new_session())
    if llm_provider is not None or (api_key or "").strip():
        apply_llm_settings(llm_provider or config.LLM_PROVIDER, api_key)
    if not (user_msg or "").strip():
        return history, "", session, "*Run a message to see the agent trace here.*", "—", gr.update(visible=False), ""

    if role == "jury" and not secrets.compare_digest(jury_tok or "", config.JURY_TOKEN):
        history = history + [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": "❌ Invalid jury token. Enter the valid Jury Token to use the jury role."},
        ]
        return history, "", session, "", "❌ Auth failed", gr.update(visible=False), ""

    session["role"] = role
    try:
        db.init_db()
        snap = get_runner().chat(user_msg, thread_id=session.get("thread_id"), role=role)
        session["thread_id"] = snap["thread_id"]
        ap = snap.get("awaiting_approval")
        if ap:
            acts = "\n".join(
                f"  • **{a['tool']}** — {a.get('description', '')}\n    `{a.get('args', {})}`"
                for a in ap.get("actions", [])
            )
            reply = (
                f"⚠️ **Approval required before executing critical action:**\n\n"
                f"{acts}\n\n"
                f"👉 Use the **✅ Approve & Execute** / **❌ Reject** buttons below (or the **✅ Approval** tab)."
            )
            status = "⏳ Awaiting approval"
            ap_vis = gr.update(visible=True)
            ap_md = _format_approval_md(ap)
        else:
            reply = snap.get("final_output") or "_(no response)_"
            status = "✅ Done"
            ap_vis = gr.update(visible=False)
            ap_md = ""
        history = history + [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": reply},
        ]
        return history, "", session, _trace_md(snap), status, ap_vis, ap_md
    except Exception as exc:
        history = history + [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": f"❌ {exc}"},
        ]
        return history, "", session, "", "❌ Error", gr.update(visible=False), ""


def inline_approve(approved: bool, history: list | None, session: dict):
    history = list(history or [])
    session = dict(session or _new_session())
    tid = session.get("thread_id")
    if not tid:
        return history, session, "", "No active conversation.", gr.update(visible=False), ""
    try:
        snap = get_runner().resume(tid, approved)
        prefix = "✅ **Approved and executed.**" if approved else "❌ **Rejected — no changes made.**"
        reply = f"{prefix}\n\n{snap.get('final_output', '')}".strip()
        history = history + [{"role": "assistant", "content": reply}]
        status = "✅ Approved" if approved else "🚫 Rejected"
        return history, session, _trace_md(snap), status, gr.update(visible=False), ""
    except ValueError as exc:
        return history, session, "", f"⚠️ {exc}", gr.update(visible=False), ""
    except Exception as exc:
        return history, session, "", f"❌ {exc}", gr.update(visible=False), ""


def chat_clear(session: dict):
    s = dict(session or _new_session())
    s["thread_id"] = None
    return list(WELCOME_HISTORY), s, "*Run a message to see the agent trace here.*", "—", gr.update(visible=False), ""


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS — Approval Tab
# ─────────────────────────────────────────────────────────────────────────────
def approval_check(session: dict):
    tid = (session or {}).get("thread_id")
    if not tid:
        return "*No active conversation. Start a chat in the AI Agent tab.*", ""
    ap = get_runner().pending_approval(tid)
    if not ap:
        return "✅ No pending approval — workflow is running or complete.", ""
    return _format_approval_md(ap), ap.get("question", "")


def do_approve(approved: bool, session: dict):
    tid = (session or {}).get("thread_id")
    if not tid:
        return _warn("No active conversation."), ""
    try:
        snap = get_runner().resume(tid, approved)
        label = "✅ <strong>Approved and executed.</strong>" if approved else "❌ <strong>Rejected — no changes made.</strong>"
        out = _esc(snap.get("final_output", "")).replace("\n", "<br>")
        return _ok(f"{label}<br><br>{out}"), _trace_md(snap)
    except ValueError as exc:
        return _warn(str(exc)), ""
    except Exception as exc:
        return _err(str(exc)), ""


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS — Registration
# ─────────────────────────────────────────────────────────────────────────────
def check_elig(age, category, stage):
    try:
        r = services.check_eligibility(int(age), category, stage)
        if r["eligible"]:
            return _ok("Eligible — registration is free (fee: 0).")
        issues = "<br>".join(f"• {_esc(i)}" for i in r["issues"])
        return f'<div class="result-err">❌ Not eligible:<br>{issues}</div>'
    except Exception as exc:
        return _err(str(exc))


def do_register(name, email, age, cat, stage, country):
    try:
        r = services.register_participant(
            full_name=name,
            email=email,
            age=int(age),
            category=cat,
            project_stage=stage,
            country=country,
        )
        return _ok(
            f"Registered <strong>{_esc(r['full_name'])}</strong> (ID #{r['id']}, {_esc(r['email'])})<br>"
            f"Category: {_esc(r['category'])} &nbsp;|&nbsp; Stage: {_esc(r['project_stage'])} &nbsp;|&nbsp; Fee: 0"
        )
    except Exception as exc:
        return _err(str(exc))


def get_status(email):
    try:
        r = services.participant_status(email)
        p = r["participant"]
        team_txt = (
            f"<strong>{_esc(r['team']['name'])}</strong> ({_esc(r['team']['role'])})"
            if r["team"]
            else "None"
        )
        subs = r["submissions"]
        sub_lines = (
            "".join(
                f"<li>#{s['id']} <em>{_esc(s['title'])}</em> — {_esc(s['status'])}, stage: {_esc(s['stage'])}</li>"
                for s in subs
            )
            if subs
            else "<li>No submissions yet.</li>"
        )
        return _ok(
            f"<strong>{_esc(p['full_name'])}</strong> ({_esc(p['email'])})<br>"
            f"Category: {_esc(p['category'])} &nbsp;|&nbsp; Stage: {_esc(p['project_stage'])}<br>"
            f"Team: {team_txt}<br>"
            f"<strong>Submissions:</strong><ul style='margin:6px 0 0 18px'>{sub_lines}</ul>"
        )
    except Exception as exc:
        return _err(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS — Teams
# ─────────────────────────────────────────────────────────────────────────────
def do_create_team(name, lead_email, cat):
    try:
        r = services.create_team(name, lead_email, cat)
        members = ", ".join(f"{_esc(m['full_name'])} ({_esc(m['role'])})" for m in r["members"])
        return _ok(f"Team <strong>{_esc(r['name'])}</strong> created ({_esc(r['category'])})<br>Members: {members}")
    except Exception as exc:
        return _err(str(exc))


def do_add_member(team_name, email):
    try:
        r = services.add_team_member(team_name, email)
        members = ", ".join(f"{_esc(m['full_name'])} ({_esc(m['role'])})" for m in r["members"])
        return _ok(
            f"Member added to <strong>{_esc(r['name'])}</strong> "
            f"({len(r['members'])}/{config.MAX_TEAM_SIZE})<br>Members: {members}"
        )
    except Exception as exc:
        return _err(str(exc))


def do_view_team(name):
    try:
        r = services.get_team(name)
        rows = "".join(
            f"<tr><td>{_esc(m['full_name'])}</td>"
            f"<td>{_esc(m['email'])}</td>"
            f"<td><span style='background:#ede9fe;color:#4c1d95;padding:2px 9px;border-radius:999px;"
            f"font-size:.78rem;font-weight:700'>{_esc(m['role'])}</span></td></tr>"
            for m in r["members"]
        )
        return (
            f"<div style='margin-bottom:8px;color:#0f172a'><strong>{_esc(r['name'])}</strong> — "
            f"{_esc(r['category'])} ({len(r['members'])}/{config.MAX_TEAM_SIZE})</div>"
            "<div class='pro-table-wrap'><table class='pro-table'>"
            "<tr><th>Name</th><th>Email</th><th>Role</th></tr>"
            f"{rows}</table></div>"
        )
    except Exception as exc:
        return _err(str(exc))


def do_list_teams():
    try:
        db.init_db()
        teams = services.list_teams()
        if not teams:
            return _warn("No teams registered yet.")
        trs = ""
        for t in teams:
            members = ", ".join(
                f"{_esc(m['full_name'])}{' ★' if m['role'] == 'lead' else ''}"
                for m in t["members"]
            )
            trs += (
                f"<tr><td><strong>{_esc(t['name'])}</strong></td>"
                f"<td>{_esc(t['category'])}</td>"
                f"<td>{members} <span style='color:#64748b'>({len(t['members'])}/{config.MAX_TEAM_SIZE})</span></td></tr>"
            )
        return (
            "<div class='pro-table-wrap'><table class='pro-table'>"
            "<tr><th>Team</th><th>Category</th><th>Members (★ = lead)</th></tr>"
            f"{trs}</table></div>"
        )
    except Exception as exc:
        return _err(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS — Submissions
# ─────────────────────────────────────────────────────────────────────────────
def _format_completeness_html(r: dict) -> str:
    c = r["completeness"]
    status_color = {"draft": "#fef9c3", "final": "#dcfce7", "withdrawn": "#fee2e2"}.get(r["status"], "#f1f5f9")
    status_text = {"draft": "#854d0e", "final": "#166534", "withdrawn": "#991b1b"}.get(r["status"], "#334155")
    issues = ""
    if c["missing"]:
        issues += f"<br>Missing: {_esc(', '.join(c['missing']))}"
    if c["invalid_urls"]:
        issues += f"<br>Invalid URLs: {_esc(', '.join(c['invalid_urls']))}"
    if c["non_english_fields"]:
        issues += f"<br>Non-English: {_esc(', '.join(c['non_english_fields']))}"
    return (
        f"<div style='color:#0f172a'><strong>#{r['id']} — {_esc(r['title'])}</strong><br>"
        f"<span style='background:{status_color};color:{status_text};padding:2px 10px;border-radius:999px;"
        f"font-size:.78rem;font-weight:700'>{_esc(r['status'])}</span> &nbsp; Stage: <strong>{_esc(r['stage'])}</strong><br>"
        f"Complete: {'✅ Ready to finalize' if c['complete'] else '❌ Incomplete'}{issues}</div>"
    )


def do_create_sub(email, title, cat, team, prob, users, impact, biz, proto, deck, video):
    try:
        r = services.create_submission(
            email=email,
            title=title,
            category=cat,
            team_name=team,
            problem_statement=prob,
            target_users=users,
            impact_metric=impact,
            business_model=biz,
            prototype_url=proto,
            pitch_deck_url=deck,
            demo_video_url=video,
        )
        c = r["completeness"]
        comp_badge = (
            "<span style='background:#dcfce7;color:#166534;padding:2px 10px;"
            "border-radius:999px;font-size:.78rem;font-weight:700'>Complete</span>"
            if c["complete"]
            else "<span style='background:#fef9c3;color:#854d0e;padding:2px 10px;"
            "border-radius:999px;font-size:.78rem;font-weight:700'>Incomplete</span>"
        )
        missing = _esc(", ".join(c["missing"])) if c["missing"] else "—"
        return _ok(
            f"Draft <strong>#{r['id']}</strong> created — <em>{_esc(r['title'])}</em><br>"
            f"Completeness: {comp_badge}<br>Missing: {missing}"
        )
    except Exception as exc:
        return _err(str(exc))


def do_update_sub(sub_id, title, prob, users, impact, biz, proto, deck, video):
    try:
        r = services.update_submission(
            int(sub_id),
            title=title,
            problem_statement=prob,
            target_users=users,
            impact_metric=impact,
            business_model=biz,
            prototype_url=proto,
            pitch_deck_url=deck,
            demo_video_url=video,
        )
        return _ok(f"Updated draft:<br>{_format_completeness_html(r)}")
    except Exception as exc:
        return _err(str(exc))


def do_check_sub(sub_id):
    try:
        r = services.get_submission(int(sub_id))
        return _format_completeness_html(r)
    except Exception as exc:
        return _err(str(exc))


def do_finalize_sub(sub_id):
    try:
        r = services.finalize_submission(int(sub_id))
        return _ok(f"Submission <strong>#{r['id']}</strong> is now <strong>FINAL</strong> — stage: {_esc(r['stage'])}")
    except Exception as exc:
        return _err(str(exc))


def do_withdraw_sub(sub_id):
    try:
        r = services.withdraw_submission(int(sub_id))
        return _ok(f"Submission <strong>#{r['id']}</strong> is now <strong>WITHDRAWN</strong>.")
    except Exception as exc:
        return _err(str(exc))


def do_list_subs(status_f=""):
    try:
        db.init_db()
        rows = services.list_submissions(status=status_f)
        if not rows:
            return _warn("No submissions found.")
        color_map = {"draft": ("#fef9c3", "#854d0e"), "final": ("#dcfce7", "#166534"), "withdrawn": ("#fee2e2", "#991b1b")}
        trs = ""
        for r in rows:
            bg, fg = color_map.get(r["status"], ("#f1f5f9", "#334155"))
            trs += (
                f"<tr><td><strong>#{r['id']}</strong></td>"
                f"<td><strong>{_esc(r['title'])}</strong></td>"
                f"<td>{_esc(r.get('team_name') or '—')}</td>"
                f"<td>{_esc(r['category'])}</td>"
                f"<td><span style='background:{bg};color:{fg};padding:2px 9px;border-radius:999px;"
                f"font-size:.78rem;font-weight:700'>{_esc(r['status'])}</span></td>"
                f"<td>{_esc(r['stage'])}</td></tr>"
            )
        return (
            "<div class='pro-table-wrap'><table class='pro-table'>"
            "<tr><th>ID</th><th>Title</th><th>Team</th><th>Category</th><th>Status</th><th>Stage</th></tr>"
            f"{trs}</table></div>"
        )
    except Exception as exc:
        return _err(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS — Jury
# ─────────────────────────────────────────────────────────────────────────────
def do_jury_score(sub_id, juror, impact, tech, biz, comment, token):
    try:
        _check_jury(token)
        r = services.score_submission(int(sub_id), juror, int(impact), int(tech), int(biz), comment)
        total = r["total"]
        pct = int(total / 30 * 100)
        bar = (
            "<div style='background:#e2e8f0;border-radius:999px;height:8px;margin-top:6px'>"
            f"<div style='background:#4f46e5;width:{pct}%;height:8px;border-radius:999px'></div></div>"
        )
        return _ok(
            f"Score recorded for <strong>#{r['submission_id']}</strong> by {_esc(r['juror'])}<br>"
            f"Impact: {r['impact']} &nbsp;|&nbsp; Technical: {r['technical']} "
            f"&nbsp;|&nbsp; Business: {r['business']}<br>"
            f"<strong>Total: {total}/30</strong>{bar}"
        )
    except Exception as exc:
        return _err(str(exc))


def do_leaderboard(stage_f, token):
    try:
        _check_jury(token)
        rows = services.leaderboard(stage=stage_f)
        if not rows:
            return _warn("Leaderboard is empty — no final submissions yet.")
        medals = ["🥇", "🥈", "🥉"]
        trs = ""
        for i, r in enumerate(rows):
            avg = r["avg_total"] if r["avg_total"] is not None else "—"
            medal = medals[i] if i < 3 else str(i + 1)
            pct = int(float(avg) / 30 * 100) if avg != "—" else 0
            bar = (
                "<div style='background:#e2e8f0;border-radius:999px;height:6px;margin-top:4px'>"
                f"<div style='background:#4f46e5;width:{pct}%;height:6px;border-radius:999px'></div></div>"
            )
            trs += (
                f"<tr><td style='font-size:1.1rem'>{medal}</td>"
                f"<td><strong>#{r['id']}</strong> {_esc(r['title'])}</td>"
                f"<td>{_esc(r['category'])}</td>"
                f"<td>{_esc(r['stage'])}</td>"
                f"<td>{r['num_scores']}</td>"
                f"<td><strong>{_esc(avg)}</strong>/30{bar}</td></tr>"
            )
        return (
            "<div class='pro-table-wrap'><table class='pro-table'>"
            "<tr><th>#</th><th>Title</th><th>Category</th><th>Stage</th><th>Scores</th><th>Avg Total</th></tr>"
            f"{trs}</table></div>"
        )
    except Exception as exc:
        return _err(str(exc))


def do_preview(from_stage, token):
    try:
        _check_jury(token)
        r = services.preview_advancement(from_stage)
        sel_ids = ", ".join(f"#{s['id']}" for s in r["selected"][:8]) or "—"
        unscored = len(r["unscored"])
        return _ok(
            f"<strong>{_esc(r['from_stage'])}</strong> → <strong>{_esc(r['to_stage'])}</strong> "
            f"({r['slots']} slots)<br>"
            f"Would advance: {len(r['selected'])} &nbsp;|&nbsp; "
            f"Not selected: {len(r['not_selected'])} &nbsp;|&nbsp; Unscored: {unscored}<br>"
            f"Top picks: {_esc(sel_ids)}"
        )
    except Exception as exc:
        return _err(str(exc))


def do_advance(from_stage, token):
    try:
        _check_jury(token)
        r = services.advance_stage(from_stage)
        adv = ", ".join(f"#{a['id']}" for a in r["advanced"]) or "—"
        return _ok(
            f"Advanced <strong>{len(r['advanced'])}</strong> submissions to "
            f"<strong>{_esc(r['to_stage'])}</strong>: {_esc(adv)}<br>"
            f"Not selected: {len(r['not_selected'])}"
        )
    except Exception as exc:
        return _err(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS — Audit & Info
# ─────────────────────────────────────────────────────────────────────────────
def do_audit(thread_id, token):
    try:
        _check_jury(token)
        rows = services.list_audit(thread_id=(thread_id or "").strip(), limit=100)
        if not rows:
            return _warn("No audit entries found.")
        event_colors = {
            "input_processed": ("#dbeafe", "#1e40af"),
            "plan_created": ("#ede9fe", "#5b21b6"),
            "tool_executed": ("#dcfce7", "#166534"),
            "validated": ("#fef9c3", "#854d0e"),
            "responded": ("#f0fdf4", "#166534"),
            "human_decision": ("#fee2e2", "#991b1b"),
            "llm_fallback": ("#fef3c7", "#92400e"),
        }
        trs = ""
        for r in rows:
            bg, fg = event_colors.get(r["event"], ("#f1f5f9", "#334155"))
            trs += (
                f"<tr><td style='font-size:.78rem;color:#64748b;white-space:nowrap'>{_esc(r['created_at'])}</td>"
                f"<td><span style='background:{bg};color:{fg};padding:2px 9px;border-radius:999px;"
                f"font-size:.76rem;font-weight:700'>{_esc(r['event'])}</span></td>"
                f"<td style='font-size:.82rem;color:#334155;word-break:break-word'>{_esc(r['detail'][:160])}</td></tr>"
            )
        return (
            "<div class='pro-table-wrap'><table class='pro-table'>"
            "<tr><th>Time</th><th>Event</th><th>Detail (PII Masked)</th></tr>"
            f"{trs}</table></div>"
        )
    except Exception as exc:
        return _err(str(exc))


def get_info() -> str:
    db.init_db()
    s = services.stats()
    cats = " ".join(
        f"<span style='background:#eef2ff;color:#3730a3;padding:3px 10px;border-radius:999px;"
        f"font-size:.8rem;font-weight:600;display:inline-block;margin:2px'>{_esc(c)}</span>"
        for c in config.CATEGORIES
    )
    stgs = " ".join(
        f"<span style='background:#f0fdf4;color:#166534;padding:3px 10px;border-radius:999px;"
        f"font-size:.8rem;font-weight:600;display:inline-block;margin:2px'>{_esc(st)}</span>"
        for st in config.PROJECT_STAGES
    )
    return (
        "<div style='background:#ffffff;border:1px solid #e2e8f0;border-radius:14px;padding:18px 22px;"
        "margin-bottom:14px;color:#0f172a'>"
        "<div class='card-head'>📋 Challenge Rules &amp; Eligibility</div>"
        f"<p style='margin:8px 0'><strong>Categories:</strong><br>{cats}</p>"
        f"<p style='margin:8px 0'><strong>Allowed Project Stages:</strong><br>{stgs}</p>"
        f"<p style='margin:8px 0'><strong>Teams:</strong> Max <strong>{config.MAX_TEAM_SIZE}</strong> members; "
        "every member registers individually. Youth category lead must be under 21.</p>"
        f"<p style='margin:8px 0'><strong>Selection Funnel:</strong> {config.SEMI_FINALIST_COUNT} semi-finalists → "
        f"{config.FINALIST_COUNT} finalists → Grand Final in Dubai</p>"
        "<p style='margin:8px 0'><strong>Required Materials:</strong> Prototype URL, Pitch Deck URL, Demo Video URL (English only)</p>"
        "<p style='margin:8px 0 0'><strong>Registration Fee:</strong> "
        "<span style='color:#059669;font-weight:800'>FREE ($0)</span></p>"
        "</div>"
        "<div style='background:#ffffff;border:1px solid #e2e8f0;border-radius:14px;padding:18px 22px;color:#0f172a'>"
        "<div class='card-head'>📊 Live Challenge Metrics</div>"
        "<div class='stat-row'>"
        f"<div class='stat-card'><div class='num'>{s['participants']}</div><div class='lbl'>👤 Participants</div></div>"
        f"<div class='stat-card'><div class='num'>{s['teams']}</div><div class='lbl'>👥 Teams</div></div>"
        f"<div class='stat-card'><div class='num'>{s['submissions_final']}</div><div class='lbl'>🚀 Final Submissions</div></div>"
        f"<div class='stat-card'><div class='num'>{s['submissions_draft']}</div><div class='lbl'>📝 Drafts</div></div>"
        f"<div class='stat-card'><div class='num'>{s['scores']}</div><div class='lbl'>⚖️ Jury Scores</div></div>"
        "</div></div>"
    )


# ─────────────────────────────────────────────────────────────────────────────
# UI LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
with gr.Blocks(title="Challenge Concierge") as demo:
    session_st = gr.State(_new_session())

    # ── HERO HEADER ──────────────────────────────────────────────────────────
    gr.HTML(
        """
        <div class="cc-hero">
          <div class="cc-hero-top">
            <div>
              <h1>🤖 Challenge Concierge AI Agent</h1>
              <p>Create AI Agents Challenge &nbsp;·&nbsp; Dubai Chamber of Digital Economy</p>
            </div>
          </div>
          <div class="cc-pills">
            <span class="cc-pill">⚡ LangGraph StateGraph</span>
            <span class="cc-pill">💾 SQLite Checkpointer</span>
            <span class="cc-pill">🛡️ Human-in-the-Loop Approval</span>
            <span class="cc-pill">🔒 PII Email Masking</span>
            <span class="cc-pill">🔑 Runtime API Key + Offline Mode</span>
          </div>
        </div>
        """
    )

    # ── KPI STAT CARDS ───────────────────────────────────────────────────────
    with gr.Row():
        stat_p = gr.HTML(_stat_html("—", "Participants", "👤"))
        stat_t = gr.HTML(_stat_html("—", "Teams", "👥"))
        stat_sf = gr.HTML(_stat_html("—", "Final Submissions", "🚀"))
        stat_sd = gr.HTML(_stat_html("—", "Drafts", "📝"))

    with gr.Tabs(elem_classes="tab-nav"):

        # ════════════════════════════════════════════════════════════════════
        # TAB 1 — AI AGENT CHAT
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("💬 AI Agent"):
            with gr.Accordion("📖 Quick Demo Walkthrough (60-Second End-to-End Test)", open=False):
                gr.Markdown(
                    "1. Click the **Register + Team** example below and press **Send ▶**.\n"
                    "2. Click the **Full Submission** example → press **Send ▶** → click **✅ Approve & Execute** in the yellow approval card.\n"
                    "3. Switch **Role** to `jury`, enter `jury-dev-token` in **Jury Token**, then run **Score Submission** and **Run Semi-Final Selection**.\n"
                    "4. Inspect the **Agent Trace** panel on the right and **📋 Audit Log** tab to see masked PII and step-by-step validation."
                )

            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">💬 Conversation</div>')
                        chatbot = gr.Chatbot(
                            value=list(WELCOME_HISTORY),
                            height=440,
                            label="Challenge Concierge",
                            show_label=False,
                        )

                        # Inline Human-in-the-Loop approval panel
                        with gr.Group(visible=False, elem_classes="approval-card") as ap_inline_box:
                            ap_inline_md = gr.Markdown("")
                            with gr.Row():
                                ap_inline_yes = gr.Button("✅ Approve & Execute", variant="primary")
                                ap_inline_no = gr.Button("❌ Reject", variant="stop")

                        with gr.Row():
                            chat_in = gr.Textbox(
                                placeholder="Type your goal in plain English (e.g., Register Jane Doe, email jane@example.com...)…",
                                label="",
                                show_label=False,
                                scale=5,
                                lines=1,
                            )
                            send_btn = gr.Button("Send ▶", variant="primary", scale=1, min_width=90)
                            clear_btn = gr.Button("🗑 Clear", variant="secondary", scale=1, min_width=85)

                    gr.Examples(
                        label="Quick Examples (Click to populate)",
                        examples=[
                            ["What are the challenge rules and categories?"],
                            ['Register Jane Doe, email jane@example.com, age 19, from UAE, category Youth, stage Prototype, team "Falcons"'],
                            ['Register Omar Ali, email omar@example.com, age 20, category Youth, stage Prototype and join team "Falcons"'],
                            ['Submit project "MediQueue" for jane@example.com, team "Falcons"; problem: Patients in Dubai clinics wait over 2 hours for appointments; target users: clinics and patients; impact: reduce average wait time by 40 percent; business model: SaaS subscription per clinic; prototype: https://github.com/example/mediqueue; deck: https://example.com/mediqueue-deck.pdf; video: https://youtube.com/watch?v=demo'],
                            ["What is the status of jane@example.com"],
                            ["Score submission 1: impact 8, technical 7, business 9 as juror Amina"],
                            ["Run semi-final selection"],
                        ],
                        inputs=chat_in,
                    )

                with gr.Column(scale=2):
                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">🔑 LLM API Key (Optional)</div>')
                        api_provider_dd = gr.Dropdown(
                            choices=["auto", "offline", "mistral", "anthropic"],
                            value=config.LLM_PROVIDER if config.LLM_PROVIDER in {"auto", "offline", "mistral", "anthropic"} else "auto",
                            label="LLM Provider",
                            info="Works without any key in offline mode, or add a key for live LLM planning",
                        )
                        api_key_in = gr.Textbox(
                            label="API Key (Mistral or Anthropic)",
                            type="password",
                            placeholder="Paste API key here (never hardcoded)",
                        )
                        apply_key_btn = gr.Button("Apply API Key / Mode", variant="secondary", size="sm")
                        api_status_html = gr.HTML(value=_llm_status_html())
                        apply_key_btn.click(
                            apply_llm_settings,
                            inputs=[api_provider_dd, api_key_in],
                            outputs=api_status_html,
                        )

                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">🛡️ Role &amp; Session</div>')
                        role_dd = gr.Dropdown(
                            choices=["participant", "jury"],
                            value="participant",
                            label="Role",
                            info="Switch to jury to score entries and advance stages",
                        )
                        jury_tok_c = gr.Textbox(
                            label="Jury Token",
                            type="password",
                            placeholder="Required only for jury role (default: jury-dev-token)",
                        )
                        chat_status = gr.Textbox(label="Last Run Status", interactive=False, value="Ready")

                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">🧠 Agent Execution Trace</div>')
                        trace_out = gr.Markdown(
                            value="*Run a message to inspect the LangGraph plan, tool calls, and validation.*",
                            elem_classes="trace-panel",
                        )

        # ════════════════════════════════════════════════════════════════════
        # TAB 2 — CHALLENGE INFO
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("ℹ️ Challenge Info"):
            with gr.Row():
                info_btn = gr.Button("🔄 Refresh Rules & Metrics", variant="secondary")
            info_html = gr.HTML()
            info_btn.click(get_info, outputs=info_html)

        # ════════════════════════════════════════════════════════════════════
        # TAB 3 — REGISTRATION
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("📝 Registration"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">✅ Check Eligibility</div><p class="card-sub">Verify age, category, and project stage rules before registering.</p>')
                        e_age = gr.Number(label="Age", precision=0, value=25, minimum=1, maximum=119)
                        e_cat = gr.Dropdown(choices=config.CATEGORIES, label="Category", value=config.CATEGORIES[0])
                        e_stg = gr.Dropdown(choices=config.PROJECT_STAGES, label="Project Stage", value=config.PROJECT_STAGES[0])
                        e_btn = gr.Button("Check Eligibility", variant="secondary")
                        e_out = gr.HTML()
                        e_btn.click(check_elig, inputs=[e_age, e_cat, e_stg], outputs=e_out)

                with gr.Column():
                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">👤 Register Participant</div><p class="card-sub">Free participation. Every team member registers individually.</p>')
                        r_name = gr.Textbox(label="Full Name", placeholder="Jane Doe")
                        r_email = gr.Textbox(label="Email", placeholder="jane@example.com")
                        with gr.Row():
                            r_age = gr.Number(label="Age", precision=0, value=25, minimum=1, maximum=119)
                            r_country = gr.Textbox(label="Country (optional)", placeholder="UAE")
                        with gr.Row():
                            r_cat = gr.Dropdown(choices=config.CATEGORIES, label="Category", value=config.CATEGORIES[0])
                            r_stg = gr.Dropdown(choices=config.PROJECT_STAGES, label="Project Stage", value=config.PROJECT_STAGES[0])
                        r_btn = gr.Button("Register Participant →", variant="primary")
                        r_out = gr.HTML()

            with gr.Group(elem_classes="pro-card"):
                gr.HTML('<div class="card-head">🔎 Participant Status Lookup</div>')
                with gr.Row():
                    s_email = gr.Textbox(label="Email", placeholder="jane@example.com", scale=4)
                    s_btn = gr.Button("Look Up →", variant="primary", scale=1)
                s_out = gr.HTML()
                s_btn.click(get_status, inputs=s_email, outputs=s_out)

        # ════════════════════════════════════════════════════════════════════
        # TAB 4 — TEAMS
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("👥 Teams"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">➕ Create Team</div><p class="card-sub">Max 6 members. Youth teams require a lead under 21.</p>')
                        ct_name = gr.Textbox(label="Team Name", placeholder="Innovators")
                        ct_lead = gr.Textbox(label="Lead Email (must be registered)", placeholder="lead@example.com")
                        ct_cat = gr.Dropdown(choices=config.CATEGORIES, label="Category", value=config.CATEGORIES[0])
                        ct_btn = gr.Button("Create Team →", variant="primary")
                        ct_out = gr.HTML()

                with gr.Column():
                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">🤝 Add Team Member</div><p class="card-sub">Members must already be individually registered.</p>')
                        am_team = gr.Textbox(label="Team Name", placeholder="Innovators")
                        am_email = gr.Textbox(label="Member Email", placeholder="member@example.com")
                        am_btn = gr.Button("Add Member →", variant="primary")
                        am_out = gr.HTML()

            with gr.Row(equal_height=False):
                with gr.Column():
                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">🔍 Inspect Specific Team</div>')
                        with gr.Row():
                            vt_name = gr.Textbox(label="Team Name", placeholder="Innovators", scale=4)
                            vt_btn = gr.Button("View →", variant="secondary", scale=1)
                        vt_out = gr.HTML()
                        vt_btn.click(do_view_team, inputs=vt_name, outputs=vt_out)

                with gr.Column():
                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">📋 All Teams Directory</div>')
                        lt_btn = gr.Button("🔄 Refresh Teams", variant="secondary")
                        lt_out = gr.HTML()
                        lt_btn.click(do_list_teams, outputs=lt_out)

        # ════════════════════════════════════════════════════════════════════
        # TAB 5 — SUBMISSIONS
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("📦 Submissions"):
            with gr.Accordion("➕ Create New Draft Submission", open=True):
                with gr.Row():
                    cs_email = gr.Textbox(label="Submitter Email", placeholder="jane@example.com")
                    cs_title = gr.Textbox(label="Project Title", placeholder="MediQueue AI")
                    cs_cat = gr.Dropdown(choices=[""] + config.CATEGORIES, label="Category (blank = auto)", value="")
                    cs_team = gr.Textbox(label="Team Name (optional)")
                with gr.Row():
                    cs_prob = gr.Textbox(label="Problem Statement", lines=2, placeholder="Describe the problem…")
                    cs_users = gr.Textbox(label="Target Users", lines=2, placeholder="Who benefits?")
                with gr.Row():
                    cs_imp = gr.Textbox(label="Impact Metric", lines=2, placeholder="Measurable outcome…")
                    cs_biz = gr.Textbox(label="Business Model", lines=2, placeholder="How does it scale?")
                with gr.Row():
                    cs_proto = gr.Textbox(label="Prototype URL", placeholder="https://github.com/...")
                    cs_deck = gr.Textbox(label="Pitch Deck URL", placeholder="https://...")
                    cs_video = gr.Textbox(label="Demo Video URL", placeholder="https://...")
                cs_btn = gr.Button("Create Draft Submission →", variant="primary")
                cs_out = gr.HTML()

            with gr.Accordion("✏️ Update Existing Draft Submission", open=False):
                us_id = gr.Number(label="Submission ID", precision=0, minimum=1)
                us_title = gr.Textbox(label="New Title (leave blank to keep)")
                with gr.Row():
                    us_prob = gr.Textbox(label="Problem Statement", lines=2)
                    us_users = gr.Textbox(label="Target Users", lines=2)
                with gr.Row():
                    us_imp = gr.Textbox(label="Impact Metric", lines=2)
                    us_biz = gr.Textbox(label="Business Model", lines=2)
                with gr.Row():
                    us_proto = gr.Textbox(label="Prototype URL", placeholder="https://...")
                    us_deck = gr.Textbox(label="Pitch Deck URL", placeholder="https://...")
                    us_video = gr.Textbox(label="Demo Video URL", placeholder="https://...")
                us_btn = gr.Button("Save Updates →", variant="secondary")
                us_out = gr.HTML()

            with gr.Row(equal_height=False):
                with gr.Column():
                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">🧪 Check Completeness</div>')
                        ck_id = gr.Number(label="Submission ID", precision=0, minimum=1)
                        ck_btn = gr.Button("Check →", variant="secondary")
                        ck_out = gr.HTML()
                        ck_btn.click(do_check_sub, inputs=ck_id, outputs=ck_out)

                with gr.Column():
                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<div class="card-head">🔒 Finalize or Withdraw</div><p class="card-sub">Finalizing locks the entry for judging. Use the AI Agent tab for Human-in-the-Loop approval.</p>')
                        fn_id = gr.Number(label="Submission ID", precision=0, minimum=1)
                        with gr.Row():
                            fn_btn = gr.Button("Finalize ⚠️", variant="primary")
                            wd_btn = gr.Button("Withdraw 🚫", variant="stop")
                        fn_out = gr.HTML()

            with gr.Group(elem_classes="pro-card"):
                gr.HTML('<div class="card-head">📄 All Submissions</div>')
                with gr.Row():
                    ls_f = gr.Dropdown(choices=["", "draft", "final", "withdrawn"], value="", label="Filter by status", scale=3)
                    ls_btn = gr.Button("🔄 Refresh List", variant="secondary", scale=1)
                ls_out = gr.HTML()
                ls_btn.click(do_list_subs, inputs=ls_f, outputs=ls_out)

        # ════════════════════════════════════════════════════════════════════
        # TAB 6 — HUMAN APPROVAL
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("✅ Approval"):
            gr.HTML(
                """
                <div class="approval-card">
                  <h3>⚠️ Human-in-the-Loop Approval Gate</h3>
                  <p style="color:#78350f;margin:4px 0 0">
                    The LangGraph agent pauses here before <strong>finalize_submission</strong>,
                    <strong>withdraw_submission</strong>, or <strong>advance_stage</strong>.
                    You can approve either inline in the AI Agent tab or right here.
                  </p>
                </div>
                """
            )
            with gr.Group(elem_classes="pro-card"):
                ap_info = gr.Markdown(value="*No pending approval. Start a chat in the AI Agent tab.*")
                ap_q = gr.Textbox(label="Agent Confirmation Prompt", interactive=False)
                with gr.Row():
                    ap_ref = gr.Button("🔄 Refresh Status", variant="secondary")
                    ap_ok = gr.Button("✅ Approve & Execute", variant="primary")
                    ap_no = gr.Button("❌ Reject", variant="stop")
                ap_res = gr.HTML()
                ap_trace = gr.Markdown(elem_classes="trace-panel")

        # ════════════════════════════════════════════════════════════════════
        # TAB 7 — JURY DASHBOARD
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("⚖️ Jury"):
            gr.HTML('<div class="jury-card"><strong>🔐 Jury &amp; Organizer Console</strong> — Protected actions require a valid Jury Token (synced across Chat, Jury, and Audit tabs).</div>')
            jury_tok = gr.Textbox(
                label="Jury Token",
                type="password",
                placeholder="Enter jury token (default: jury-dev-token)",
                info="Set JURY_TOKEN in .env or Colab Secrets",
            )

            with gr.Tabs():
                with gr.Tab("📊 Score Submission"):
                    with gr.Group(elem_classes="pro-card"):
                        with gr.Row():
                            js_id = gr.Number(label="Submission ID", precision=0, minimum=1)
                            js_juror = gr.Textbox(label="Juror Name", placeholder="Dr. Ahmed")
                        with gr.Row():
                            js_imp = gr.Slider(0, 10, step=1, value=5, label="Impact (0–10)")
                            js_tech = gr.Slider(0, 10, step=1, value=5, label="Technical (0–10)")
                            js_biz = gr.Slider(0, 10, step=1, value=5, label="Business (0–10)")
                        js_comment = gr.Textbox(label="Evaluation Comment (optional)", lines=2)
                        js_btn = gr.Button("Submit Score →", variant="primary")
                        js_out = gr.HTML()

                with gr.Tab("🏆 Leaderboard"):
                    with gr.Group(elem_classes="pro-card"):
                        with gr.Row():
                            lb_stg = gr.Dropdown(
                                choices=["", "submitted", "semi_finalist", "finalist"],
                                value="",
                                label="Filter by stage",
                                scale=3,
                            )
                            lb_btn = gr.Button("🔄 Refresh Leaderboard", variant="secondary", scale=1)
                        lb_out = gr.HTML()
                        lb_btn.click(do_leaderboard, inputs=[lb_stg, jury_tok], outputs=lb_out)

                with gr.Tab("🚀 Stage Advancement"):
                    with gr.Group(elem_classes="pro-card"):
                        gr.HTML('<p style="color:#5b21b6;font-size:.88rem;margin:0 0 10px">Preview top candidates (24 semi-finalists → 12 finalists → winner) before advancing.</p>')
                        with gr.Row():
                            adv_stg = gr.Dropdown(
                                choices=["submitted", "semi_finalist", "finalist"],
                                value="submitted",
                                label="Advance from stage",
                                scale=2,
                            )
                            prev_btn = gr.Button("Preview →", variant="secondary", scale=1)
                            adv_btn = gr.Button("Advance Stage ⚠️", variant="stop", scale=1)
                        adv_out = gr.HTML()
                        prev_btn.click(do_preview, inputs=[adv_stg, jury_tok], outputs=adv_out)

        # ════════════════════════════════════════════════════════════════════
        # TAB 8 — AUDIT LOG
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("📋 Audit Log"):
            with gr.Group(elem_classes="pro-card"):
                gr.HTML('<div class="card-head">📜 Redacted Audit Trail</div><p class="card-sub">Every agent plan, tool call, approval decision, and fallback event is logged with PII masked.</p>')
                with gr.Row():
                    au_tok = gr.Textbox(label="Jury Token", type="password", scale=2)
                    au_thread = gr.Textbox(label="Thread ID (optional — blank = all)", scale=3)
                    au_btn = gr.Button("Load Log →", variant="secondary", scale=1)
                au_out = gr.HTML()
                au_btn.click(do_audit, inputs=[au_thread, au_tok], outputs=au_out)

    # ── EVENT WIRING & AUTO-REFRESH ──────────────────────────────────────────
    chat_outputs = [chatbot, chat_in, session_st, trace_out, chat_status, ap_inline_box, ap_inline_md]
    for trigger in (send_btn.click, chat_in.submit):
        trigger(
            chat_send,
            inputs=[chat_in, chatbot, session_st, role_dd, jury_tok_c, api_provider_dd, api_key_in],
            outputs=chat_outputs,
        ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]).then(
            lambda: _llm_status_html(), outputs=api_status_html
        ).then(approval_check, inputs=session_st, outputs=[ap_info, ap_q]).then(
            do_list_teams, outputs=lt_out
        ).then(do_list_subs, inputs=ls_f, outputs=ls_out)

    ap_inline_yes.click(
        lambda h, s: inline_approve(True, h, s),
        inputs=[chatbot, session_st],
        outputs=[chatbot, session_st, trace_out, chat_status, ap_inline_box, ap_inline_md],
    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]).then(
        approval_check, inputs=session_st, outputs=[ap_info, ap_q]
    ).then(do_list_subs, inputs=ls_f, outputs=ls_out)

    ap_inline_no.click(
        lambda h, s: inline_approve(False, h, s),
        inputs=[chatbot, session_st],
        outputs=[chatbot, session_st, trace_out, chat_status, ap_inline_box, ap_inline_md],
    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]).then(
        approval_check, inputs=session_st, outputs=[ap_info, ap_q]
    ).then(do_list_subs, inputs=ls_f, outputs=ls_out)

    clear_btn.click(
        chat_clear,
        inputs=[session_st],
        outputs=[chatbot, session_st, trace_out, chat_status, ap_inline_box, ap_inline_md],
    ).then(approval_check, inputs=session_st, outputs=[ap_info, ap_q])

    ap_ref.click(approval_check, inputs=session_st, outputs=[ap_info, ap_q])
    ap_ok.click(lambda s: do_approve(True, s), inputs=session_st, outputs=[ap_res, ap_trace]).then(
        load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]
    ).then(do_list_subs, inputs=ls_f, outputs=ls_out)
    ap_no.click(lambda s: do_approve(False, s), inputs=session_st, outputs=[ap_res, ap_trace]).then(
        load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]
    )

    r_btn.click(
        do_register, inputs=[r_name, r_email, r_age, r_cat, r_stg, r_country], outputs=r_out
    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd])

    ct_btn.click(
        do_create_team, inputs=[ct_name, ct_lead, ct_cat], outputs=ct_out
    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]).then(do_list_teams, outputs=lt_out)

    am_btn.click(
        do_add_member, inputs=[am_team, am_email], outputs=am_out
    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]).then(do_list_teams, outputs=lt_out)

    cs_btn.click(
        do_create_sub,
        inputs=[
            cs_email, cs_title, cs_cat, cs_team,
            cs_prob, cs_users, cs_imp, cs_biz,
            cs_proto, cs_deck, cs_video,
        ],
        outputs=cs_out,
    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]).then(do_list_subs, inputs=ls_f, outputs=ls_out)

    us_btn.click(
        do_update_sub,
        inputs=[us_id, us_title, us_prob, us_users, us_imp, us_biz, us_proto, us_deck, us_video],
        outputs=us_out,
    ).then(do_list_subs, inputs=ls_f, outputs=ls_out)

    fn_btn.click(do_finalize_sub, inputs=fn_id, outputs=fn_out).then(
        load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]
    ).then(do_list_subs, inputs=ls_f, outputs=ls_out)

    wd_btn.click(do_withdraw_sub, inputs=fn_id, outputs=fn_out).then(
        load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]
    ).then(do_list_subs, inputs=ls_f, outputs=ls_out)

    js_btn.click(
        do_jury_score,
        inputs=[js_id, js_juror, js_imp, js_tech, js_biz, js_comment, jury_tok],
        outputs=js_out,
    ).then(do_leaderboard, inputs=[lb_stg, jury_tok], outputs=lb_out)

    adv_btn.click(do_advance, inputs=[adv_stg, jury_tok], outputs=adv_out).then(
        do_leaderboard, inputs=[lb_stg, jury_tok], outputs=lb_out
    ).then(do_list_subs, inputs=ls_f, outputs=ls_out)

    # Sync Jury Token across Chat, Jury, and Audit tabs on manual input
    jury_tok_c.input(lambda t: (t, t), inputs=jury_tok_c, outputs=[jury_tok, au_tok])
    jury_tok.input(lambda t: (t, t), inputs=jury_tok, outputs=[jury_tok_c, au_tok])
    au_tok.input(lambda t: (t, t), inputs=au_tok, outputs=[jury_tok_c, jury_tok])

    # Initial page load hydration
    demo.load(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd])
    demo.load(get_info, outputs=info_html)
    demo.load(do_list_teams, outputs=lt_out)
    demo.load(lambda: do_list_subs(""), outputs=ls_out)

    gr.HTML(
        f"""
        <div style="text-align:center;padding:16px 0;color:#64748b;font-size:.82rem;border-top:1px solid #e2e8f0;margin-top:20px">
          Challenge Concierge &nbsp;·&nbsp; LangGraph + Gradio {_esc(gr.__version__)} &nbsp;·&nbsp;
          Default LLM Mode: <code>{_esc(config.llm_mode())}</code>
        </div>
        """
    )


def launch_gradio(share: bool | None = None, server_port: int | None = None, server_name: str | None = None, **kwargs):
    """Launch the Gradio app safely for both local and Google Colab environments."""
    db.init_db()
    if share is None:
        share = os.getenv("GRADIO_SHARE", "false").lower() in {"1", "true", "yes"}
    if server_port is None:
        port_env = os.getenv("GRADIO_PORT", "").strip()
        server_port = int(port_env) if port_env else None
    if server_name is None:
        is_colab = "COLAB_RELEASE_TAG" in os.environ or os.path.exists("/content")
        server_name = os.getenv("GRADIO_SERVER_NAME") or ("0.0.0.0" if is_colab else "127.0.0.1")
    return demo.launch(
        share=share,
        server_name=server_name,
        server_port=server_port,
        theme=THEME,
        css=CSS,
        show_error=True,
        **kwargs,
    )


if __name__ == "__main__":
    launch_gradio()
