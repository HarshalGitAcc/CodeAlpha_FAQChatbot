"""Flask application and API endpoints for QueryBridge FAQ Chatbot."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from chatbot import (
    DEFAULT_DATASET_PATH,
    DEFAULT_SIMILARITY_THRESHOLD,
    FAQChatbot,
)

MAX_MESSAGE_LENGTH = 1000
MAX_REQUEST_BYTES = 16 * 1024  # 16 KB limit for chat payloads


def create_app(
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> Flask:
    """Create and configure the Flask application."""
    flask_app = Flask(__name__)
    flask_app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES

    # Initialize the FAQ matching engine once at startup.
    threshold_env = os.environ.get("SIMILARITY_THRESHOLD")
    effective_threshold = float(threshold_env) if threshold_env else threshold
    chatbot = FAQChatbot(dataset_path=dataset_path, threshold=effective_threshold)
    flask_app.extensions["chatbot"] = chatbot

    @flask_app.get("/")
    def index():
        bot: Optional[FAQChatbot] = flask_app.extensions.get("chatbot")
        suggested = bot.get_suggested_questions(limit=6) if bot else []
        categories = bot.get_categories() if bot else []
        return render_template(
            "index.html",
            suggested_questions=suggested,
            categories=categories,
            faq_count=len(bot.faqs) if bot else 0,
        )

    @flask_app.get("/health")
    def health():
        bot: Optional[FAQChatbot] = flask_app.extensions.get("chatbot")
        if bot is None or not bot.faqs:
            return jsonify({"status": "unavailable"}), 503
        return jsonify({"status": "ok", "faq_count": len(bot.faqs)}), 200

    @flask_app.post("/chat")
    def chat():
        bot: Optional[FAQChatbot] = flask_app.extensions.get("chatbot")
        if bot is None:
            return jsonify({"error": "Chatbot service is unavailable."}), 503

        if not request.is_json:
            return jsonify({"error": "Request Content-Type must be application/json."}), 400

        try:
            payload = request.get_json(silent=False)
        except BadRequest:
            return jsonify({"error": "Invalid JSON payload."}), 400

        if not isinstance(payload, dict):
            return jsonify({"error": "JSON body must be an object."}), 400

        message = payload.get("message")
        if not isinstance(message, str):
            return jsonify({"error": "Field 'message' must be a string."}), 400

        cleaned_message = message.strip()
        if not cleaned_message:
            return jsonify({"error": "Please enter a non-empty question."}), 400

        if len(cleaned_message) > MAX_MESSAGE_LENGTH:
            return (
                jsonify(
                    {
                        "error": (
                            f"Message exceeds the maximum length of "
                            f"{MAX_MESSAGE_LENGTH} characters."
                        )
                    }
                ),
                400,
            )

        try:
            result = bot.get_response(cleaned_message)
            return jsonify(result), 200
        except Exception:
            return (
                jsonify(
                    {
                        "error": "An internal error occurred while processing your request."
                    }
                ),
                500,
            )

    @flask_app.errorhandler(RequestEntityTooLarge)
    def handle_payload_too_large(_error):
        return jsonify({"error": "Request payload is too large."}), 413

    @flask_app.errorhandler(500)
    def handle_internal_error(_error):
        return jsonify({"error": "An internal server error occurred."}), 500

    return flask_app


app = create_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
