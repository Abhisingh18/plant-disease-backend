import base64
import requests
from flask import Flask, request, jsonify
from google.auth.transport.requests import Request
from google.oauth2 import service_account

app = Flask(__name__)

# Path to your uploaded service account file
SERVICE_ACCOUNT_FILE = "directed-sonar-473519-p4-b541c076e992.json"
PROJECT_ID = "directed-sonar-473519-p4"
LOCATION = "us-central1"   # change if needed
MODEL = "gemini-1.0-vision"

# Load credentials
credentials = service_account.Credentials.from_service_account_file(
    SERVICE_ACCOUNT_FILE,
    scopes=["https://www.googleapis.com/auth/cloud-platform"]
)

def get_access_token():
    """Fetch fresh access token"""
    auth_req = Request()
    credentials.refresh(auth_req)
    return credentials.token

@app.route("/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    image_file = request.files["image"]
    image_bytes = image_file.read()
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    # Build request for Gemini Vision
    body = {
        "instances": [
            {
                "image": {"bytesBase64Encoded": image_base64},
                "instruction": (
                    "Identify the plant disease in this leaf and respond STRICTLY "
                    "in JSON format with keys {label, severity, confidence, solution}."
                )
            }
        ]
    }

    url = (
        f"https://{LOCATION}-aiplatform.googleapis.com/v1/"
        f"projects/{PROJECT_ID}/locations/{LOCATION}/publishers/google/models/{MODEL}:predict"
    )
    headers = {
        "Authorization": f"Bearer {get_access_token()}",
        "Content-Type": "application/json"
    }

    resp = requests.post(url, headers=headers, json=body)
    if not resp.ok:
        return jsonify({"error": "Gemini API error", "details": resp.text}), resp.status_code

    try:
        result = resp.json()
        # Some Gemini outputs may wrap JSON as text — try to parse
        if "predictions" in result:
            prediction = result["predictions"][0]
            return jsonify(prediction)
        else:
            return jsonify(result)
    except Exception as e:
        return jsonify({"error": "Parsing error", "details": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
