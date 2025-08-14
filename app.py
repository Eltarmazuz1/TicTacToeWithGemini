from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import random
import logging

from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

app = Flask(__name__)
CORS(app)

logging.basicConfig(level=logging.INFO)

load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")
os.environ["GOOGLE_API_KEY"] = api_key

if "GOOGLE_API_KEY" not in os.environ:
    app.logger.warning("GOOGLE_API_KEY not set in environment")


llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

prompt = PromptTemplate.from_template("""
You are playing tic-tac-toe as 'O'. The board is:
{board}

Make your move by responding with just the position (like "C2").

Rules:
- Board is 3x3: A1 A2 A3, B1 B2 B3, C1 C2 C3
- 'X' is your opponent. You are 'O'.
- Do NOT explain. Only return the position like: "B2"
""")


chain = prompt | llm | StrOutputParser()

VALID_POSITIONS = {"A1","A2","A3","B1","B2","B3","C1","C2","C3"}

def board_to_str(board):

    return f"{board['A1']} | {board['A2']} | {board['A3']}\n---------\n{board['B1']} | {board['B2']} | {board['B3']}\n---------\n{board['C1']} | {board['C2']} | {board['C3']}"

def random_legal_move(board):
    empties = [p for p,v in board.items() if v == " "]
    return random.choice(empties) if empties else None

@app.route("/move", methods=["POST"])
def move():
    """
    מקבל JSON:
    {
      "board": {"A1":"X", "A2":" ", ...}
    }
    מחזיר JSON:
    { "move": "B2", "source": "llm"|"fallback", "ok": true|false, "error": "..." }
    """
    data = request.get_json()
    if not data or "board" not in data:
        return jsonify({"ok": False, "error": "Missing 'board' in JSON"}), 400

    board = data["board"]

    for pos in VALID_POSITIONS:
        if pos not in board:
            return jsonify({"ok": False, "error": f"Missing position: {pos}"}), 400

    board_str = board_to_str(board)

    try:

        raw = chain.invoke({"board": board_str})
        llm_move = raw.strip().upper()
        app.logger.info("LLM returned: %s", llm_move)
    except Exception as e:
        app.logger.exception("LLM call failed, using fallback random move")
        llm_move = None
        llm_error = str(e)

    if llm_move and llm_move in VALID_POSITIONS and board[llm_move] == " ":
        return jsonify({"ok": True, "move": llm_move, "source": "llm"})
    else:

        fallback = random_legal_move(board)
        if not fallback:
            return jsonify({"ok": False, "error": "No legal moves left"}), 200

        reason = "invalid_llm_move"
        if not llm_move:
            reason = "llm_error"
        elif llm_move not in VALID_POSITIONS:
            reason = "llm_invalid_position"
        elif board.get(llm_move) != " ":
            reason = "llm_move_occupied"

        app.logger.info("Fallback move %s chosen because %s (llm_move=%s)", fallback, reason, llm_move)
        return jsonify({
            "ok": True,
            "move": fallback,
            "source": "fallback",
            "reason": reason,
            "llm_move": llm_move if llm_move else None
        })

if __name__ == "__main__":

    app.run(host="0.0.0.0", port=7860, debug=True)
