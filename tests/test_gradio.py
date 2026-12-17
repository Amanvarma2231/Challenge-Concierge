import json
from pathlib import Path

import gradio_app as ga


def test_gradio_chatbot_messages_format(fresh):
    session = ga._new_session()
    history, cleared, session, trace, status, ap_vis, ap_md = ga.chat_send(
        "What are the challenge rules?", [], session, "participant", ""
    )
    assert cleared == ""
    assert session["thread_id"]
    assert status == "✅ Done"
    assert ap_vis["visible"] is False
    assert isinstance(history, list) and len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"
    # Verify Gradio 6 Chatbot.postprocess accepts the returned history without error
    processed = ga.chatbot.postprocess(history)
    assert len(processed.root) == 2


def test_gradio_blocks_config_and_routes(fresh):
    import gradio.routes

    cfg = ga.demo.get_config_file()
    assert cfg["title"] == "Challenge Concierge"
    assert len(cfg["dependencies"]) >= 10
    asgi_app = gradio.routes.App.create_app(ga.demo)
    assert asgi_app is not None


def test_gradio_chat_and_inline_approval_flow(fresh):
    session = ga._new_session()
    history = []

    # 1. Register + create team via agent chat
    history, _, session, _, status, _, _ = ga.chat_send(
        'Register Jane Doe, email jane@example.com, age 19, from UAE, category Youth, stage Prototype, team "Falcons"',
        history,
        session,
        "participant",
        "",
    )
    assert status == "✅ Done"
    assert "j***@example.com" in history[-1]["content"]

    # 2. Full submission triggers human-in-the-loop approval
    history, _, session, _, status, ap_vis, ap_md = ga.chat_send(
        'Submit project "MediQueue" for jane@example.com, team "Falcons"; '
        "problem: Patients in Dubai clinics wait over 2 hours for appointments; "
        "target users: clinics and patients; "
        "impact: reduce average wait time by 40 percent; "
        "business model: SaaS subscription per clinic; "
        "prototype: https://github.com/example/mediqueue; "
        "deck: https://example.com/mediqueue-deck.pdf; "
        "video: https://youtube.com/watch?v=demo",
        history,
        session,
        "participant",
        "",
    )
    assert status == "⏳ Awaiting approval"
    assert ap_vis["visible"] is True
    assert "finalize_submission" in ap_md

    # 3. Approve inline
    history, session, trace, status, ap_vis_after, ap_md_after = ga.inline_approve(True, history, session)
    assert status == "✅ Approved"
    assert ap_vis_after["visible"] is False
    assert ap_md_after == ""
    assert ga.chatbot.postprocess(history)

    # Stats reflect 1 participant, 1 team, 1 final submission
    p, t, sf, sd = ga._live_stats()
    assert (p, t, sf, sd) == (1, 1, 1, 0)


def test_gradio_jury_auth_and_tabs(fresh):
    session = ga._new_session()

    # Wrong jury token in chat is rejected
    history, _, _, _, status, _, _ = ga.chat_send(
        "Run semi-final selection", [], session, "jury", "wrong-token"
    )
    assert status == "❌ Auth failed"
    assert "Invalid jury token" in history[-1]["content"]

    # Direct form callbacks
    assert "Eligible" in ga.check_elig(20, "Youth", "Prototype")
    assert "Not eligible" in ga.check_elig(30, "Youth", "Prototype")

    reg_html = ga.do_register("<script>Alice</script>", "alice@example.com", 25, "Healthcare", "Prototype", "UAE")
    assert "&lt;script&gt;Alice&lt;/script&gt;" in reg_html
    assert "<script>" not in reg_html

    assert "Innovators" in ga.do_create_team("Innovators", "alice@example.com", "Healthcare")
    assert "Innovators" in ga.do_list_teams()
    assert "Innovators" in ga.do_view_team("Innovators")
    assert "alice@example.com" not in ga.get_status("alice@example.com")  # email is masked

    sub_html = ga.do_create_sub(
        "alice@example.com", "CareBot", "", "Innovators",
        "Long triage waits for clinics", "Clinics and patients",
        "Reduce wait time by 35%", "SaaS per clinic",
        "https://github.com/x/carebot", "https://x.com/deck.pdf", "https://youtube.com/watch?v=1",
    )
    assert "Complete" in sub_html
    assert "FINAL" in ga.do_finalize_sub(1)

    # Jury callbacks enforce JURY_TOKEN
    assert "Invalid jury token" in ga.do_jury_score(1, "Dr. Ahmed", 8, 9, 7, "Great", "bad-token")
    assert "24/30" in ga.do_jury_score(1, "Dr. Ahmed", 8, 9, 7, "Great", "test-jury")
    assert "CareBot" in ga.do_leaderboard("", "test-jury")
    assert "semi_finalist" in ga.do_preview("submitted", "test-jury")
    assert "semi_finalist" in ga.do_advance("submitted", "test-jury")
    assert "Challenge Rules" in ga.get_info()


def test_gradio_api_key_settings(fresh, monkeypatch):
    from app import config

    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    # Empty key + auto -> offline
    html_off = ga.apply_llm_settings("auto", "")
    assert "offline" in html_off

    # Supplying a Mistral key via UI switches to mistral without echoing the raw key
    secret = "mistral-test-secret-12345"
    html_m = ga.apply_llm_settings("mistral", secret)
    assert "mistral" in html_m
    assert secret not in html_m
    assert config.llm_provider() == "mistral"

    # Switching back to offline overrides cleanly
    html_back = ga.apply_llm_settings("offline", "")
    assert "offline" in html_back
    assert config.llm_provider() == "offline"


def test_colab_notebook_valid_json():
    nb_path = Path(__file__).resolve().parent.parent / "Challenge_Concierge_Colab.ipynb"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data["nbformat"] == 4
    assert len(data["cells"]) >= 6
    code_sources = "\n".join(
        "".join(c["source"]) for c in data["cells"] if c["cell_type"] == "code"
    )
    assert "%%writefile /content/challenge-concierge-agent/gradio_app.py" in code_sources
    assert "apply_llm_settings" in code_sources
    assert "launch_gradio(share=True)" in code_sources
