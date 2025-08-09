from flask import Flask, jsonify
from face import FaceRecognizer  # importing from face.py
from flask_cors import CORS


app = Flask(__name__)
CORS(app)
@app.route('/recognize', methods=['GET'])
def recognize():
    try:
        recognizer = FaceRecognizer()
        recognizer.run()
        return jsonify({"message": "Recognition complete"})
    except Exception as e:
        return jsonify({"message": f"Error: {str(e)}"}), 500

@app.route('/')
def home():
    return "Flask server is running. Use /recognize to start recognition."

if __name__ == '__main__':
    app.run(port=5000)
