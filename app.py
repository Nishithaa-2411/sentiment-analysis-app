import pickle
from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

app = Flask(__name__)
CORS(app)  # Allows frontend to connect

# Load model and vectorizer
model = pickle.load(open("models/sentiment_model.pkl", "rb"))
vectorizer = pickle.load(open("models/tfidf_vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["text"]
    
    transformed_text = vectorizer.transform([data])
    prediction = model.predict(transformed_text)[0]
    probability = model.predict_proba(transformed_text)[0].max()

    sentiment = "Positive 😊" if prediction == 1 else "Negative 😡"

    return jsonify({
        "sentiment": sentiment,
        "confidence": round(float(probability) * 100, 2)
    })

if __name__ == "__main__":
    app.run()