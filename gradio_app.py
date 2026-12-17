"""
Challenge Concierge — Gradio Frontend (Local & Google Colab)
Connects directly to the LangGraph agent and all backend services.
Compatible with Gradio 6.x (`messages` format + `launch(css=...)`).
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
# CSS
# ─────────────────────────────────────────────────────────────────────────────
CSS = """
:root {
  --primary:   #4f46e5;
  --primary-h: #4338ca;
  --success:   #059669;
  --danger:    #dc2626;
  --warn:      #d97706;
  --bg:        #f8fafc;
  --card:      #ffffff;
  --border:    #e2e8f0;
  --text:      #1e293b;
  --muted:     #64748b;
  --radius:    12px;
}
body, .gradio-container { background: var(--bg) !important; font-family: 'Inter', system-ui, sans-serif !important; }
footer { display: none !important; }

.cc-header {
  background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #2563eb 100%);
  border-radius: var(--radius);
  padding: 24px 30px;
  margin-bottom: 18px;
  color: #fff;
}
.cc-header h1 { font-size: 1.85rem; font-weight: 800; margin: 0 0 4px; color: #fff; }
.cc-header p  { font-size: 0.95rem; margin: 0; opacity: 0.9; color: #e0e7ff; }

.stat-row { display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 16px; }
.stat-card {
  flex: 1; min-width: 130px;
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 14px 18px;
  text-align: center;
  box-shadow: 0 1px 4px rgba(0,0,0,.06);
}
.stat-card .num { font-size: 1.9rem; font-weight: 800; color: var(--primary); line-height: 1.1; }
.stat-card .lbl { font-size: 0.76rem; color: var(--muted); margin-top: 4px; text-transform: uppercase; letter-spacing: .05em; }

.section-card {
  background: var(--card);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 18px 22px;
  margin-bottom: 14px;
  box-shadow: 0 1px 4px rgba(0,0,0,.05);
}
.section-title {
  font-size: 1rem; font-weight: 700; color: var(--text);
  border-bottom: 2px solid var(--primary);
  padding-bottom: 6px; margin-bottom: 14px;
  display: inline-block;
}

.result-ok   { background:#f0fdf4; border-left:4px solid var(--success); border-radius:8px; padding:12px 16px; color:#14532d; }
.result-err  { background:#fef2f2; border-left:4px solid var(--danger);  border-radius:8px; padding:12px 16px; color:#7f1d1d; }
.result-warn { background:#fffbeb; border-left:4px solid var(--warn);    border-radius:8px; padding:12px 16px; color:#78350f; }

.trace-panel {
  background: #0f172a; color: #cbd5e1;
  border-radius: var(--radius); padding: 14px;
  font-family: 'JetBrains Mono', 'Fira Code', monospace;
  font-size: 0.78rem; line-height: 1.55;
  max-height: 360px; overflow-y: auto;
}

.approval-card {
  background: #fffbeb;
  border: 2px solid #f59e0b;
  border-radius: var(--radius);
  padding: 16px 20px;
  margin-top: 10px;
}
.approval-card h3 { color: #92400e; margin: 0 0 6px; }

.jury-card {
  background: #f5f3ff;
  border: 1px solid #c4b5fd;
  border-radius: var(--radius);
  padding: 16px 20px;
}

.tab-nav button { font-weight: 600 !important; font-size: 0.88rem !important; }
.tab-nav button.selected { border-bottom: 3px solid var(--primary) !important; color: var(--primary) !important; }
"""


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


def _stat_html(n: int | str, lbl: str) -> str:
    return f'<div class="stat-card"><div class="num">{_esc(n)}</div><div class="lbl">{_esc(lbl)}</div></div>'


def load_stats() -> tuple[str, str, str, str]:
    p, t, sf, sd = _live_stats()
    return (
        _stat_html(p, "Participants"),
        _stat_html(t, "Teams"),
        _stat_html(sf, "Final Submissions"),
        _stat_html(sd, "Drafts"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS — Chat & Inline Approval
# ─────────────────────────────────────────────────────────────────────────────
def chat_send(user_msg: str, history: list | None, session: dict, role: str, jury_tok: str):
    history = list(history or [])
    session = dict(session or _new_session())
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
    return [], s, "*Run a message to see the agent trace here.*", "—", gr.update(visible=False), ""


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS — Approval Tab
# ─────────────────────────────────────────────────────────────────────────────
def approval_check(session: dict):
    tid = (session or {}).get("thread_id")
    if not tid:
        return "No active conversation.", ""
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
            f"<tr><td style='padding:6px'>{_esc(m['full_name'])}</td>"
            f"<td style='padding:6px'>{_esc(m['email'])}</td>"
            f"<td style='padding:6px'><span style='background:#ede9fe;padding:2px 8px;border-radius:999px;"
            f"font-size:.8rem;font-weight:600'>{_esc(m['role'])}</span></td></tr>"
            for m in r["members"]
        )
        return (
            f"<strong>{_esc(r['name'])}</strong> — {_esc(r['category'])} "
            f"({len(r['members'])}/{config.MAX_TEAM_SIZE})<br>"
            f"<table style='width:100%;border-collapse:collapse;margin-top:8px'>"
            f"<tr style='background:#f1f5f9'><th style='text-align:left;padding:6px'>Name</th>"
            f"<th style='text-align:left;padding:6px'>Email</th>"
            f"<th style='text-align:left;padding:6px'>Role</th></tr>"
            f"{rows}</table>"
        )
    except Exception as exc:
        return _err(str(exc))


def do_list_teams():
    try:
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
                f"<tr style='border-bottom:1px solid #e2e8f0'>"
                f"<td style='padding:8px'><strong>{_esc(t['name'])}</strong></td>"
                f"<td style='padding:8px'>{_esc(t['category'])}</td>"
                f"<td style='padding:8px'>{members} "
                f"<span style='color:#64748b'>({len(t['members'])}/{config.MAX_TEAM_SIZE})</span></td></tr>"
            )
        return (
            "<table style='width:100%;border-collapse:collapse'>"
            "<tr style='background:#f8fafc;font-weight:700'>"
            "<th style='padding:8px;text-align:left'>Team</th>"
            "<th style='padding:8px;text-align:left'>Category</th>"
            "<th style='padding:8px;text-align:left'>Members</th></tr>"
            f"{trs}</table>"
        )
    except Exception as exc:
        return _err(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# CALLBACKS — Submissions
# ─────────────────────────────────────────────────────────────────────────────
def _format_completeness_html(r: dict) -> str:
    c = r["completeness"]
    status_color = {"draft": "#fef9c3", "final": "#dcfce7", "withdrawn": "#fee2e2"}.get(r["status"], "#f1f5f9")
    issues = ""
    if c["missing"]:
        issues += f"<br>Missing: {_esc(', '.join(c['missing']))}"
    if c["invalid_urls"]:
        issues += f"<br>Invalid URLs: {_esc(', '.join(c['invalid_urls']))}"
    if c["non_english_fields"]:
        issues += f"<br>Non-English: {_esc(', '.join(c['non_english_fields']))}"
    return (
        f"<strong>#{r['id']} — {_esc(r['title'])}</strong><br>"
        f"<span style='background:{status_color};padding:2px 10px;border-radius:999px;"
        f"font-size:.8rem;font-weight:700'>{_esc(r['status'])}</span> &nbsp; Stage: {_esc(r['stage'])}<br>"
        f"Complete: {'✅' if c['complete'] else '❌'}{issues}"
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
            "border-radius:999px;font-size:.8rem;font-weight:700'>Complete</span>"
            if c["complete"]
            else "<span style='background:#fef9c3;color:#854d0e;padding:2px 10px;"
            "border-radius:999px;font-size:.8rem;font-weight:700'>Incomplete</span>"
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


def do_list_subs(status_f):
    try:
        rows = services.list_submissions(status=status_f)
        if not rows:
            return _warn("No submissions found.")
        color_map = {"draft": "#fef9c3", "final": "#dcfce7", "withdrawn": "#fee2e2"}
        trs = "".join(
            f"<tr style='border-bottom:1px solid #e2e8f0'>"
            f"<td style='padding:8px'>#{r['id']}</td>"
            f"<td style='padding:8px'><strong>{_esc(r['title'])}</strong></td>"
            f"<td style='padding:8px'>{_esc(r.get('team_name') or '—')}</td>"
            f"<td style='padding:8px'>{_esc(r['category'])}</td>"
            f"<td style='padding:8px'><span style='background:{color_map.get(r['status'], '#f1f5f9')};"
            f"padding:2px 8px;border-radius:999px;font-size:.8rem'>{_esc(r['status'])}</span></td>"
            f"<td style='padding:8px'>{_esc(r['stage'])}</td></tr>"
            for r in rows
        )
        return (
            "<table style='width:100%;border-collapse:collapse'>"
            "<tr style='background:#f8fafc;font-weight:700'>"
            "<th style='padding:8px;text-align:left'>ID</th>"
            "<th style='padding:8px;text-align:left'>Title</th>"
            "<th style='padding:8px;text-align:left'>Team</th>"
            "<th style='padding:8px;text-align:left'>Category</th>"
            "<th style='padding:8px;text-align:left'>Status</th>"
            "<th style='padding:8px;text-align:left'>Stage</th></tr>"
            f"{trs}</table>"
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
                "<div style='background:#e2e8f0;border-radius:999px;height:6px'>"
                f"<div style='background:#4f46e5;width:{pct}%;height:6px;border-radius:999px'></div></div>"
            )
            trs += (
                f"<tr style='border-bottom:1px solid #e2e8f0'>"
                f"<td style='padding:10px;font-size:1.2rem'>{medal}</td>"
                f"<td style='padding:10px'><strong>#{r['id']}</strong> {_esc(r['title'])}</td>"
                f"<td style='padding:10px'>{_esc(r['category'])}</td>"
                f"<td style='padding:10px'>{_esc(r['stage'])}</td>"
                f"<td style='padding:10px'>{r['num_scores']}</td>"
                f"<td style='padding:10px'><strong>{_esc(avg)}</strong>/30{bar}</td></tr>"
            )
        return (
            "<table style='width:100%;border-collapse:collapse'>"
            "<tr style='background:#f8fafc;font-weight:700'>"
            "<th style='padding:10px;text-align:left'>#</th>"
            "<th style='padding:10px;text-align:left'>Title</th>"
            "<th style='padding:10px;text-align:left'>Category</th>"
            "<th style='padding:10px;text-align:left'>Stage</th>"
            "<th style='padding:10px;text-align:left'>Scores</th>"
            "<th style='padding:10px;text-align:left'>Avg Total</th></tr>"
            f"{trs}</table>"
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
            "input_processed": "#dbeafe",
            "plan_created": "#ede9fe",
            "tool_executed": "#dcfce7",
            "validated": "#fef9c3",
            "responded": "#f0fdf4",
            "human_decision": "#fee2e2",
            "llm_fallback": "#fef3c7",
        }
        trs = "".join(
            f"<tr style='border-bottom:1px solid #e2e8f0'>"
            f"<td style='padding:8px;font-size:.78rem;color:#64748b;white-space:nowrap'>{_esc(r['created_at'])}</td>"
            f"<td style='padding:8px'><span style='background:{event_colors.get(r['event'], '#f1f5f9')};"
            f"padding:2px 8px;border-radius:999px;font-size:.78rem;font-weight:600'>{_esc(r['event'])}</span></td>"
            f"<td style='padding:8px;font-size:.82rem;color:#475569'>{_esc(r['detail'][:120])}</td></tr>"
            for r in rows
        )
        return (
            "<table style='width:100%;border-collapse:collapse'>"
            "<tr style='background:#f8fafc;font-weight:700'>"
            "<th style='padding:8px;text-align:left'>Time</th>"
            "<th style='padding:8px;text-align:left'>Event</th>"
            "<th style='padding:8px;text-align:left'>Detail</th></tr>"
            f"{trs}</table>"
        )
    except Exception as exc:
        return _err(str(exc))


def get_info() -> str:
    db.init_db()
    s = services.stats()
    cats = " &nbsp;·&nbsp; ".join(f"<code>{_esc(c)}</code>" for c in config.CATEGORIES)
    stgs = " &nbsp;·&nbsp; ".join(f"<code>{_esc(st)}</code>" for st in config.PROJECT_STAGES)
    return (
        "<div class='section-card'>"
        "<div class='section-title'>📋 Challenge Rules</div>"
        f"<p><strong>Categories:</strong><br>{cats}</p>"
        f"<p><strong>Project Stages:</strong><br>{stgs}</p>"
        f"<p><strong>Team size:</strong> max {config.MAX_TEAM_SIZE} members. "
        "Youth category lead must be under 21.</p>"
        f"<p><strong>Selection:</strong> {config.SEMI_FINALIST_COUNT} semi-finalists → "
        f"{config.FINALIST_COUNT} finalists → Grand Final in Dubai</p>"
        "<p><strong>Required materials:</strong> AI Agent prototype link, pitch deck link, "
        "demo video link — all in English</p>"
        "<p><strong>Registration fee:</strong> <span style='color:#059669;font-weight:700'>FREE</span></p>"
        "</div>"
        "<div class='section-card'>"
        "<div class='section-title'>📊 Live Statistics</div>"
        "<div class='stat-row'>"
        f"<div class='stat-card'><div class='num'>{s['participants']}</div><div class='lbl'>Participants</div></div>"
        f"<div class='stat-card'><div class='num'>{s['teams']}</div><div class='lbl'>Teams</div></div>"
        f"<div class='stat-card'><div class='num'>{s['submissions_final']}</div><div class='lbl'>Final Submissions</div></div>"
        f"<div class='stat-card'><div class='num'>{s['submissions_draft']}</div><div class='lbl'>Drafts</div></div>"
        f"<div class='stat-card'><div class='num'>{s['scores']}</div><div class='lbl'>Jury Scores</div></div>"
        "</div></div>"
    )


# ─────────────────────────────────────────────────────────────────────────────
# UI LAYOUT
# ─────────────────────────────────────────────────────────────────────────────
with gr.Blocks(title="Challenge Concierge") as demo:
    session_st = gr.State(_new_session())

    gr.HTML(
        """
        <div class="cc-header">
          <h1>🤖 Challenge Concierge</h1>
          <p>Create AI Agents Challenge &nbsp;·&nbsp; Dubai Chamber of Digital Economy
             &nbsp;·&nbsp; Powered by LangGraph + Gradio</p>
        </div>
        """
    )

    with gr.Row():
        stat_p = gr.HTML(_stat_html("—", "Participants"))
        stat_t = gr.HTML(_stat_html("—", "Teams"))
        stat_sf = gr.HTML(_stat_html("—", "Final Submissions"))
        stat_sd = gr.HTML(_stat_html("—", "Drafts"))

    demo.load(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd])

    with gr.Tabs(elem_classes="tab-nav"):

        # ════════════════════════════════════════════════════════════════════
        # TAB 1 — AI AGENT CHAT
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("💬 AI Agent"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=3):
                    gr.HTML('<div class="section-title">Conversation</div>')
                    chatbot = gr.Chatbot(
                        value=[],
                        height=440,
                        label="Challenge Concierge",
                        elem_classes="chatbot-wrap",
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
                            placeholder="Type your goal in plain English…",
                            label="",
                            show_label=False,
                            scale=5,
                            lines=1,
                        )
                        send_btn = gr.Button("Send ▶", variant="primary", scale=1, min_width=80)
                        clear_btn = gr.Button("🗑 Clear", scale=1, min_width=80)

                    gr.Examples(
                        label="Quick examples",
                        examples=[
                            ["What are the challenge rules and categories?"],
                            ["Register Jane Doe, email jane@example.com, age 19, from UAE, category Youth, stage Prototype, team \"Falcons\""],
                            ["Register Omar Ali, email omar@example.com, age 20, category Youth, stage Prototype and join team \"Falcons\""],
                            ["Submit project \"MediQueue\" for jane@example.com, team \"Falcons\"; problem: Patients in Dubai clinics wait over 2 hours for appointments; target users: clinics and patients; impact: reduce average wait time by 40 percent; business model: SaaS subscription per clinic; prototype: https://github.com/example/mediqueue; deck: https://example.com/mediqueue-deck.pdf; video: https://youtube.com/watch?v=demo"],
                            ["What is the status of jane@example.com"],
                            ["Score submission 1: impact 8, technical 7, business 9 as juror Amina"],
                            ["Run semi-final selection"],
                        ],
                        inputs=chat_in,
                    )

                with gr.Column(scale=2):
                    gr.HTML('<div class="section-title">Session</div>')
                    with gr.Group():
                        role_dd = gr.Dropdown(
                            choices=["participant", "jury"],
                            value="participant",
                            label="Role",
                            info="Switch to jury to score and advance stages",
                        )
                        jury_tok_c = gr.Textbox(
                            label="Jury Token",
                            type="password",
                            placeholder="Required only for jury role",
                        )
                    chat_status = gr.Textbox(label="Status", interactive=False, value="—")
                    gr.HTML('<div class="section-title" style="margin-top:14px">Agent Trace</div>')
                    trace_out = gr.Markdown(
                        value="*Run a message to see the agent trace here.*",
                        elem_classes="trace-panel",
                    )

        # ════════════════════════════════════════════════════════════════════
        # TAB 2 — CHALLENGE INFO
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("ℹ️ Challenge Info"):
            with gr.Row():
                info_btn = gr.Button("🔄 Refresh", variant="secondary")
            info_html = gr.HTML()
            info_btn.click(get_info, outputs=info_html)
            demo.load(get_info, outputs=info_html)

        # ════════════════════════════════════════════════════════════════════
        # TAB 3 — REGISTRATION
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("📝 Registration"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    gr.HTML('<div class="section-card"><div class="section-title">Check Eligibility</div>')
                    e_age = gr.Number(label="Age", precision=0, value=25, minimum=1, maximum=119)
                    e_cat = gr.Dropdown(choices=config.CATEGORIES, label="Category", value=config.CATEGORIES[0])
                    e_stg = gr.Dropdown(choices=config.PROJECT_STAGES, label="Project Stage", value=config.PROJECT_STAGES[0])
                    e_btn = gr.Button("Check Eligibility", variant="secondary")
                    e_out = gr.HTML()
                    gr.HTML("</div>")
                    e_btn.click(check_elig, inputs=[e_age, e_cat, e_stg], outputs=e_out)

                with gr.Column():
                    gr.HTML('<div class="section-card"><div class="section-title">Register Participant</div>')
                    r_name = gr.Textbox(label="Full Name", placeholder="Jane Doe")
                    r_email = gr.Textbox(label="Email", placeholder="jane@example.com")
                    r_age = gr.Number(label="Age", precision=0, value=25, minimum=1, maximum=119)
                    r_cat = gr.Dropdown(choices=config.CATEGORIES, label="Category", value=config.CATEGORIES[0])
                    r_stg = gr.Dropdown(choices=config.PROJECT_STAGES, label="Project Stage", value=config.PROJECT_STAGES[0])
                    r_country = gr.Textbox(label="Country (optional)", placeholder="UAE")
                    r_btn = gr.Button("Register →", variant="primary")
                    r_out = gr.HTML()
                    gr.HTML("</div>")
                    r_btn.click(
                        do_register, inputs=[r_name, r_email, r_age, r_cat, r_stg, r_country], outputs=r_out
                    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd])

            gr.HTML('<div class="section-card"><div class="section-title">Participant Status</div>')
            with gr.Row():
                s_email = gr.Textbox(label="Email", placeholder="jane@example.com", scale=4)
                s_btn = gr.Button("Look Up →", variant="primary", scale=1)
            s_out = gr.HTML()
            gr.HTML("</div>")
            s_btn.click(get_status, inputs=s_email, outputs=s_out)

        # ════════════════════════════════════════════════════════════════════
        # TAB 4 — TEAMS
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("👥 Teams"):
            with gr.Row(equal_height=False):
                with gr.Column():
                    gr.HTML('<div class="section-card"><div class="section-title">Create Team</div>')
                    ct_name = gr.Textbox(label="Team Name", placeholder="Innovators")
                    ct_lead = gr.Textbox(label="Lead Email", placeholder="lead@example.com")
                    ct_cat = gr.Dropdown(choices=config.CATEGORIES, label="Category", value=config.CATEGORIES[0])
                    ct_btn = gr.Button("Create Team →", variant="primary")
                    ct_out = gr.HTML()
                    gr.HTML("</div>")
                    ct_btn.click(
                        do_create_team, inputs=[ct_name, ct_lead, ct_cat], outputs=ct_out
                    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd])

                with gr.Column():
                    gr.HTML('<div class="section-card"><div class="section-title">Add Member</div>')
                    am_team = gr.Textbox(label="Team Name", placeholder="Innovators")
                    am_email = gr.Textbox(label="Member Email", placeholder="member@example.com")
                    am_btn = gr.Button("Add Member →", variant="primary")
                    am_out = gr.HTML()
                    gr.HTML("</div>")
                    am_btn.click(
                        do_add_member, inputs=[am_team, am_email], outputs=am_out
                    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd])

            with gr.Row(equal_height=False):
                with gr.Column():
                    gr.HTML('<div class="section-card"><div class="section-title">View Specific Team</div>')
                    with gr.Row():
                        vt_name = gr.Textbox(label="Team Name", placeholder="Innovators", scale=4)
                        vt_btn = gr.Button("View →", variant="secondary", scale=1)
                    vt_out = gr.HTML()
                    gr.HTML("</div>")
                    vt_btn.click(do_view_team, inputs=vt_name, outputs=vt_out)

                with gr.Column():
                    gr.HTML('<div class="section-card"><div class="section-title">All Teams</div>')
                    lt_btn = gr.Button("🔄 List All Teams", variant="secondary")
                    lt_out = gr.HTML()
                    gr.HTML("</div>")
                    lt_btn.click(do_list_teams, outputs=lt_out)

        # ════════════════════════════════════════════════════════════════════
        # TAB 5 — SUBMISSIONS
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("📦 Submissions"):
            with gr.Accordion("➕ Create New Submission", open=True):
                with gr.Row():
                    cs_email = gr.Textbox(label="Submitter Email", placeholder="jane@example.com")
                    cs_title = gr.Textbox(label="Project Title", placeholder="MediQueue AI")
                    cs_cat = gr.Dropdown(choices=[""] + config.CATEGORIES, label="Category (blank = auto)", value="")
                    cs_team = gr.Textbox(label="Team Name (optional)")
                with gr.Row():
                    cs_prob = gr.Textbox(label="Problem Statement", lines=3, placeholder="Describe the problem…")
                    cs_users = gr.Textbox(label="Target Users", lines=3, placeholder="Who benefits?")
                with gr.Row():
                    cs_imp = gr.Textbox(label="Impact Metric", lines=3, placeholder="Measurable outcome…")
                    cs_biz = gr.Textbox(label="Business Model", lines=3, placeholder="How does it scale?")
                with gr.Row():
                    cs_proto = gr.Textbox(label="Prototype URL", placeholder="https://...")
                    cs_deck = gr.Textbox(label="Pitch Deck URL", placeholder="https://...")
                    cs_video = gr.Textbox(label="Demo Video URL", placeholder="https://...")
                cs_btn = gr.Button("Create Draft Submission →", variant="primary")
                cs_out = gr.HTML()
                cs_btn.click(
                    do_create_sub,
                    inputs=[
                        cs_email, cs_title, cs_cat, cs_team,
                        cs_prob, cs_users, cs_imp, cs_biz,
                        cs_proto, cs_deck, cs_video,
                    ],
                    outputs=cs_out,
                ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd])

            with gr.Accordion("✏️ Update Draft Submission", open=False):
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
                us_btn.click(
                    do_update_sub,
                    inputs=[us_id, us_title, us_prob, us_users, us_imp, us_biz, us_proto, us_deck, us_video],
                    outputs=us_out,
                )

            with gr.Row(equal_height=False):
                with gr.Column():
                    gr.HTML('<div class="section-card"><div class="section-title">Check Submission</div>')
                    ck_id = gr.Number(label="Submission ID", precision=0, minimum=1)
                    ck_btn = gr.Button("Check →", variant="secondary")
                    ck_out = gr.HTML()
                    gr.HTML("</div>")
                    ck_btn.click(do_check_sub, inputs=ck_id, outputs=ck_out)

                with gr.Column():
                    gr.HTML('<div class="section-card"><div class="section-title">Finalize / Withdraw</div>')
                    gr.HTML(
                        '<p style="color:#92400e;font-size:.85rem">'
                        "⚠️ Finalizing locks the submission for judging. Use the AI Agent tab for human-in-the-loop approval."
                        "</p>"
                    )
                    fn_id = gr.Number(label="Submission ID", precision=0, minimum=1)
                    with gr.Row():
                        fn_btn = gr.Button("Finalize ⚠️", variant="primary")
                        wd_btn = gr.Button("Withdraw 🚫", variant="stop")
                    fn_out = gr.HTML()
                    gr.HTML("</div>")
                    fn_btn.click(do_finalize_sub, inputs=fn_id, outputs=fn_out).then(
                        load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]
                    )
                    wd_btn.click(do_withdraw_sub, inputs=fn_id, outputs=fn_out).then(
                        load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]
                    )

            gr.HTML('<div class="section-card"><div class="section-title">All Submissions</div>')
            with gr.Row():
                ls_f = gr.Dropdown(choices=["", "draft", "final", "withdrawn"], value="", label="Filter by status")
                ls_btn = gr.Button("List →", variant="secondary")
            ls_out = gr.HTML()
            gr.HTML("</div>")
            ls_btn.click(do_list_subs, inputs=ls_f, outputs=ls_out)

        # ════════════════════════════════════════════════════════════════════
        # TAB 6 — HUMAN APPROVAL
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("✅ Approval"):
            gr.HTML(
                """
                <div class="approval-card">
                  <h3>⚠️ Human-in-the-Loop Approval</h3>
                  <p style="color:#78350f;margin:0">
                    The agent pauses before <strong>finalize_submission</strong>,
                    <strong>withdraw_submission</strong>, or <strong>advance_stage</strong>.
                    You can approve either inline in the AI Agent tab or here.
                  </p>
                </div>
                """
            )
            ap_info = gr.Markdown(value="*No pending approval. Start a chat in the AI Agent tab.*")
            ap_q = gr.Textbox(label="Agent question", interactive=False)
            with gr.Row():
                ap_ref = gr.Button("🔄 Refresh Status", variant="secondary")
                ap_ok = gr.Button("✅ Approve", variant="primary")
                ap_no = gr.Button("❌ Reject", variant="stop")
            ap_res = gr.HTML()
            ap_trace = gr.Markdown(elem_classes="trace-panel")

            ap_ref.click(approval_check, inputs=session_st, outputs=[ap_info, ap_q])
            ap_ok.click(lambda s: do_approve(True, s), inputs=session_st, outputs=[ap_res, ap_trace]).then(
                load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]
            )
            ap_no.click(lambda s: do_approve(False, s), inputs=session_st, outputs=[ap_res, ap_trace]).then(
                load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd]
            )

        # ════════════════════════════════════════════════════════════════════
        # TAB 7 — JURY DASHBOARD
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("⚖️ Jury"):
            gr.HTML('<div class="jury-card"><strong>🔐 Jury Access</strong> — All actions require a valid jury token.</div>')
            jury_tok = gr.Textbox(
                label="Jury Token",
                type="password",
                placeholder="Enter jury token (default: jury-dev-token)",
                info="Set JURY_TOKEN in your .env or Colab Secrets (synced across tabs)",
            )

            with gr.Tabs():
                with gr.Tab("📊 Score Submission"):
                    with gr.Row():
                        js_id = gr.Number(label="Submission ID", precision=0, minimum=1)
                        js_juror = gr.Textbox(label="Juror Name", placeholder="Dr. Ahmed")
                    with gr.Row():
                        js_imp = gr.Slider(0, 10, step=1, value=5, label="Impact (0–10)")
                        js_tech = gr.Slider(0, 10, step=1, value=5, label="Technical (0–10)")
                        js_biz = gr.Slider(0, 10, step=1, value=5, label="Business (0–10)")
                    js_comment = gr.Textbox(label="Comment (optional)", lines=2)
                    js_btn = gr.Button("Submit Score →", variant="primary")
                    js_out = gr.HTML()
                    js_btn.click(
                        do_jury_score,
                        inputs=[js_id, js_juror, js_imp, js_tech, js_biz, js_comment, jury_tok],
                        outputs=js_out,
                    )

                with gr.Tab("🏆 Leaderboard"):
                    with gr.Row():
                        lb_stg = gr.Dropdown(
                            choices=["", "submitted", "semi_finalist", "finalist"],
                            value="",
                            label="Filter by stage",
                        )
                        lb_btn = gr.Button("Refresh →", variant="secondary")
                    lb_out = gr.HTML()
                    lb_btn.click(do_leaderboard, inputs=[lb_stg, jury_tok], outputs=lb_out)

                with gr.Tab("🚀 Stage Advancement"):
                    gr.HTML('<p style="color:#5b21b6;font-size:.88rem">Preview before advancing. Advancement is irreversible.</p>')
                    with gr.Row():
                        adv_stg = gr.Dropdown(
                            choices=["submitted", "semi_finalist", "finalist"],
                            value="submitted",
                            label="Advance from stage",
                        )
                        prev_btn = gr.Button("Preview →", variant="secondary")
                        adv_btn = gr.Button("Advance ⚠️", variant="stop")
                    adv_out = gr.HTML()
                    prev_btn.click(do_preview, inputs=[adv_stg, jury_tok], outputs=adv_out)
                    adv_btn.click(do_advance, inputs=[adv_stg, jury_tok], outputs=adv_out)

        # ════════════════════════════════════════════════════════════════════
        # TAB 8 — AUDIT LOG
        # ════════════════════════════════════════════════════════════════════
        with gr.Tab("📋 Audit Log"):
            gr.HTML('<p style="color:#475569;font-size:.88rem">All agent actions are logged here. PII is masked. Requires jury token.</p>')
            with gr.Row():
                au_tok = gr.Textbox(label="Jury Token", type="password", scale=2)
                au_thread = gr.Textbox(label="Thread ID (optional — blank = all)", scale=3)
                au_btn = gr.Button("Load Log →", variant="secondary", scale=1)
            au_out = gr.HTML()
            au_btn.click(do_audit, inputs=[au_thread, au_tok], outputs=au_out)

    # ── CHAT + APPROVAL + TOKEN SYNC WIRING ──────────────────────────────────
    chat_outputs = [chatbot, chat_in, session_st, trace_out, chat_status, ap_inline_box, ap_inline_md]
    send_btn.click(
        chat_send,
        inputs=[chat_in, chatbot, session_st, role_dd, jury_tok_c],
        outputs=chat_outputs,
    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd])

    chat_in.submit(
        chat_send,
        inputs=[chat_in, chatbot, session_st, role_dd, jury_tok_c],
        outputs=chat_outputs,
    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd])

    ap_inline_yes.click(
        lambda h, s: inline_approve(True, h, s),
        inputs=[chatbot, session_st],
        outputs=[chatbot, session_st, trace_out, chat_status, ap_inline_box, ap_inline_md],
    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd])

    ap_inline_no.click(
        lambda h, s: inline_approve(False, h, s),
        inputs=[chatbot, session_st],
        outputs=[chatbot, session_st, trace_out, chat_status, ap_inline_box, ap_inline_md],
    ).then(load_stats, outputs=[stat_p, stat_t, stat_sf, stat_sd])

    clear_btn.click(
        chat_clear,
        inputs=[session_st],
        outputs=[chatbot, session_st, trace_out, chat_status, ap_inline_box, ap_inline_md],
    )

    # Sync Jury Token across Chat, Jury, and Audit tabs on manual input
    jury_tok_c.input(lambda t: (t, t), inputs=jury_tok_c, outputs=[jury_tok, au_tok])
    jury_tok.input(lambda t: (t, t), inputs=jury_tok, outputs=[jury_tok_c, au_tok])
    au_tok.input(lambda t: (t, t), inputs=au_tok, outputs=[jury_tok_c, jury_tok])

    gr.HTML(
        f"""
        <div style="text-align:center;padding:16px 0;color:#94a3b8;font-size:.8rem;border-top:1px solid #e2e8f0;margin-top:24px">
          Challenge Concierge &nbsp;·&nbsp; LangGraph + Gradio { _esc(gr.__version__) } &nbsp;·&nbsp;
          LLM: <code>{_esc(config.llm_mode())}</code> &nbsp;·&nbsp;
          Provider: <code>{_esc(config.llm_provider())}</code>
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
        css=CSS,
        show_error=True,
        **kwargs,
    )


if __name__ == "__main__":
    launch_gradio()
