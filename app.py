import os
from flask import Flask, render_template, request, jsonify
from groq import Groq
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Get Groq API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY missing. Check your .env file.")

# Initialize Groq client
client = Groq(api_key=api_key)


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# AI Chat endpoint
@app.route("/chat", methods=["POST"])
def chat():
    try:
        data = request.get_json(silent=True) or {}
        user_message = data.get("message", "").strip()

        if not user_message:
            return jsonify({"reply": "Please enter a message."}), 400

        # Connect to Groq LLM
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a friendly AI assistant. "
                        "Answer clearly using simple English. "
                        "Explain difficult topics step by step."
                    )
                },
                {
                    "role": "user",
                    "content": user_message
                }
            ],
            temperature=0.7,
            max_completion_tokens=1024
        )

        answer = response.choices[0].message.content

        return jsonify({"reply": answer})

    except Exception as error:
        print("\nGROQ ERROR:", repr(error))

        return jsonify({
            "reply": "AI connection failed. Please check the backend terminal."
        }), 500


# Start server
if __name__ == "__main__":
    app.run(debug=True)