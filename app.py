"""
app.py
------
Main Flask application.  Registers all routes, integrates the NLP engine,
and persists every conversation turn to SQLite via SQLAlchemy.
"""

import logging
import os
import uuid
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request
from sqlalchemy.exc import SQLAlchemyError

from models import ChatHistory, SessionLocal, init_db
from nlpmodel import MODEL_NAME, generate_response, is_model_ready, start_model_loading

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Flask app factory
# ---------------------------------------------------------------------------
app = Flask(__name__, template_folder="templates")
app.config["JSON_SORT_KEYS"] = False


# ---------------------------------------------------------------------------
# Application startup hooks
# ---------------------------------------------------------------------------
def on_startup() -> None:
    """Initialise DB tables and start background model loading."""
    init_db()
    start_model_loading()


# ---------------------------------------------------------------------------
# Database helper
# ---------------------------------------------------------------------------
def _log_conversation(
    user_message: str,
    bot_response: str,
    session_id: str,
) -> None:
    """Persist a single conversation turn to the database."""
    db = SessionLocal()
    try:
        record = ChatHistory(
            session_id=session_id,
            user_message=user_message,
            bot_response=bot_response,
            model_name=MODEL_NAME,
            timestamp=datetime.now(timezone.utc),
        )
        db.add(record)
        db.commit()
    except SQLAlchemyError as exc:
        logger.error("[DB] Failed to log conversation: %s", exc)
        db.rollback()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    """Serve the chatbot UI."""
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def status():
    """Health-check endpoint — reports whether the model is loaded."""
    ready = is_model_ready()
    return jsonify(
        {
            "status": "ready" if ready else "loading",
            "model": MODEL_NAME,
        }
    ), (200 if ready else 503)


@app.route("/api/chat", methods=["POST"])
def chat():
    """
    Accept a user message and return the bot's response.

    Request JSON
    ------------
    {
        "message": "<user text>",
        "session_id": "<optional uuid>"   // omit to auto-generate
    }

    Response JSON
    -------------
    {
        "session_id": "<uuid>",
        "user_message": "<echoed input>",
        "bot_response": "<generated reply>",
        "timestamp": "<ISO-8601>"
    }
    """
    # --- Validate request ---
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 415

    data = request.get_json(silent=True) or {}
    user_message: str = (data.get("message") or "").strip()

    if not user_message:
        return jsonify({"error": "The 'message' field is required and cannot be empty."}), 400

    if len(user_message) > 2000:
        return jsonify({"error": "Message exceeds maximum length of 2000 characters."}), 400

    # --- Session tracking ---
    session_id: str = (data.get("session_id") or "").strip() or str(uuid.uuid4())

    # --- Generate response ---
    logger.info("[CHAT] session=%s | user=%r", session_id, user_message[:80])
    bot_response = generate_response(user_message)
    logger.info("[CHAT] session=%s | bot=%r", session_id, bot_response[:80])

    # --- Persist to DB ---
    _log_conversation(user_message, bot_response, session_id)

    # --- Return response ---
    return jsonify(
        {
            "session_id": session_id,
            "user_message": user_message,
            "bot_response": bot_response,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    ), 200


@app.route("/api/history", methods=["GET"])
def history():
    """
    Retrieve recent conversation history.

    Query params
    ------------
    session_id  (optional) – filter by session
    limit       (optional, default=50) – max records to return
    """
    session_id = request.args.get("session_id", "").strip() or None
    try:
        limit = max(1, min(int(request.args.get("limit", 50)), 200))
    except (TypeError, ValueError):
        limit = 50

    db = SessionLocal()
    try:
        query = db.query(ChatHistory).order_by(ChatHistory.timestamp.desc())
        if session_id:
            query = query.filter(ChatHistory.session_id == session_id)
        records = query.limit(limit).all()
        return jsonify([r.to_dict() for r in records]), 200
    except SQLAlchemyError as exc:
        logger.error("[DB] History query failed: %s", exc)
        return jsonify({"error": "Failed to retrieve history."}), 500
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(exc):  # noqa: ARG001
    return jsonify({"error": "Endpoint not found."}), 404


@app.errorhandler(405)
def method_not_allowed(exc):  # noqa: ARG001
    return jsonify({"error": "Method not allowed."}), 405


@app.errorhandler(500)
def internal_error(exc):  # noqa: ARG001
    logger.exception("Unhandled server error")
    return jsonify({"error": "An unexpected server error occurred."}), 500


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    on_startup()
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)
