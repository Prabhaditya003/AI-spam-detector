import os
import pandas as pd
from flask import Flask, request, render_template_string
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

app = Flask(__name__)

# --- MODEL TRAINING ---
base_dir = os.path.dirname(os.path.abspath(__file__))
data = pd.read_csv(os.path.join(base_dir, 'spam.csv'))
data['spam'] = data['Category'].apply(lambda x: 1 if x == 'spam' else 0)

cv = CountVectorizer()
X = cv.fit_transform(data.Message)
model = MultinomialNB()
model.fit(X, data.spam)

# --- THE UI (Stored as a string so no folder is needed) ---
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>AI Spam Guard</title>
    <style>
        body { font-family: sans-serif; background: #f8fafc; display: flex; justify-content: center; padding-top: 50px; }
        .card { background: white; padding: 30px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); width: 450px; }
        h1 { color: #4f46e5; text-align: center; }
        textarea { width: 100%; height: 120px; padding: 12px; border: 1px solid #ddd; border-radius: 8px; box-sizing: border-box; }
        button { width: 100%; margin-top: 15px; padding: 12px; background: #4f46e5; color: white; border: none; border-radius: 8px; cursor: pointer; font-weight: bold; }
        .result { margin-top: 25px; padding: 15px; border-radius: 8px; text-align: center; font-weight: bold; }
        .spam { background: #fef2f2; color: #ef4444; border: 1px solid #fee2e2; }
        .ham { background: #f0fdf4; color: #22c55e; border: 1px solid #dcfce7; }
    </style>
</head>
<body>
    <div class="card">
        <h1>📧 Spam Guard</h1>
        <form method="POST" action="/predict">
            <textarea name="message" placeholder="Paste your message here..." required>{{ original_text }}</textarea>
            <button type="submit">Analyze Message</button>
        </form>
        {% if prediction %}
            <div class="result {{ 'spam' if prediction == 'SPAM' else 'ham' }}">
                Result: {{ prediction }}
            </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    message = request.form['message']
    data_input = cv.transform([message]).toarray()
    prediction_val = model.predict(data_input)
    result = "SPAM" if prediction_val[0] == 1 else "NOT SPAM (HAM)"
    return render_template_string(HTML_TEMPLATE, prediction=result, original_text=message)

if __name__ == "__main__":
    app.run(debug=True)