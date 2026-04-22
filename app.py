import os
import json
import joblib
import pandas as pd
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# ── Load ML Model ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'construction_model.pkl')

if not os.path.exists(MODEL_PATH):
    # fallback to parent directory (for local development)
    MODEL_PATH = os.path.join(BASE_DIR, '..', 'construction_model.pkl')

print(f"Loading model from: {MODEL_PATH}")
try:
    model = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Model load failed: {e}")
    model = None

# ── Normalization Maps ─────────────────────────────────────────────────────────
LOCATION_MAP = {
    'pune': 'Pune', 'mumbai': 'Mumbai', 'nashik': 'Nashik',
    'aurangabad': 'Aurangabad', 'nagpur': 'Nagpur'
}
MATERIAL_MAP = {
    'standard': 'Standard', 'premium': 'Premium',
    'high-end': 'High-End', 'high end': 'High-End',
    'luxury': 'High-End', 'highend': 'High-End'
}
FINISHING_MAP = {
    'basic': 'Basic',
    'semi-furnished': 'Semi-Furnished', 'semi furnished': 'Semi-Furnished', 'semi': 'Semi-Furnished',
    'fully-furnished': 'Fully-Furnished', 'fully furnished': 'Fully-Furnished',
    'fully': 'Fully-Furnished', 'full': 'Fully-Furnished'
}


def normalize(value, mapping):
    if not value:
        return None
    key = str(value).lower().strip()
    return mapping.get(key, str(value).strip())


def format_inr(amount):
    """Format amount in Indian numbering system."""
    if amount >= 10_000_000:
        return f"₹{amount / 10_000_000:.2f} Crore"
    elif amount >= 100_000:
        return f"₹{amount / 100_000:.2f} Lakh"
    else:
        return f"₹{amount:,}"


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'model': 'loaded' if model else 'missing'})


@app.route('/webhook', methods=['POST'])
def webhook():
    req = request.get_json(silent=True, force=True)

    if not req:
        return jsonify({'fulfillmentText': 'Invalid request received.'})

    intent_name = req.get('queryResult', {}).get('intent', {}).get('displayName', '')
    params = req.get('queryResult', {}).get('parameters', {})

    print(f"[Webhook] Intent: {intent_name}")
    print(f"[Webhook] Params: {json.dumps(params, indent=2)}")

    if intent_name == 'Get Construction Details':
        return handle_prediction(params)

    return jsonify({'fulfillmentText': "I'm your House Cost Advisor! Say Hello to get started. 🏗️"})


def handle_prediction(params):
    """Run model prediction and return a formatted Dialogflow response."""
    if not model:
        return jsonify({'fulfillmentText': '⚠️ The prediction model is not loaded. Please contact support.'})

    try:
        # Extract location (Dialogflow may return a dict for geo-city entity)
        location_raw = params.get('location', 'Pune')
        if isinstance(location_raw, dict):
            location_raw = location_raw.get('city', 'Pune')
        location = normalize(str(location_raw), LOCATION_MAP) or 'Pune'

        sqft = float(params.get('area', 1500))
        floors = int(float(params.get('floors', 2)))
        bedrooms = int(float(params.get('bedrooms', 3)))
        bathrooms = int(float(params.get('bathrooms', 2)))
        material = normalize(str(params.get('material', 'Standard')), MATERIAL_MAP) or 'Standard'
        finishing = normalize(str(params.get('finishing', 'Basic')), FINISHING_MAP) or 'Basic'

        # Build input DataFrame matching train_model.py columns
        input_data = pd.DataFrame({
            'Builtup_Area_sqft': [sqft],
            'No_of_Floors': [floors],
            'No_of_Bedrooms': [bedrooms],
            'No_of_Bathrooms': [bathrooms],
            'Material_Quality': [material],
            'Finishing_Type': [finishing],
            'Location': [location]
        })

        prediction = model.predict(input_data)[0]
        cost_per_sqft = prediction / sqft

        # Tier classification
        if cost_per_sqft < 2000:
            tier = "💚 Budget-Friendly"
        elif cost_per_sqft < 3500:
            tier = "🟡 Mid-Range"
        else:
            tier = "🔴 Premium / Luxury"

        # Smart tips (conditional)
        tips = []
        if material == 'High-End':
            tips.append("💡 Consider phased construction to manage cash flow.")
        if floors > 3:
            tips.append("🔧 Hire a structural engineer — mandatory for 4+ floors.")
        if finishing == 'Fully-Furnished':
            tips.append("🎨 Compare 3+ interior designers before finalising.")
        if sqft > 3000:
            tips.append("📦 Bulk material purchasing can save 10–15% on costs.")
        tips.append("📋 Always get written contracts from all contractors.")
        tips.append("🏦 Budget an extra 10–15% as a contingency reserve.")

        tips_text = "\n".join(tips[:4])
        formatted_cost = format_inr(int(prediction))

        response = (
            f"✅ Estimation Complete!\n\n"
            f"📍 {location} | 📐 {sqft:,.0f} sqft | {floors} Floor(s)\n"
            f"🛏 {bedrooms} Bed  🛁 {bathrooms} Bath\n"
            f"🧱 {material} | 🎨 {finishing}\n\n"
            f"💰 Estimated Cost: {formatted_cost}\n"
            f"📊 ₹{cost_per_sqft:,.0f}/sqft  —  {tier}\n\n"
            f"📌 Smart Tips:\n{tips_text}\n\n"
            f"🔄 Want another estimate? Just say Hello!"
        )

        return jsonify({'fulfillmentText': response})

    except Exception as e:
        print(f"[Error] Prediction failed: {e}")
        return jsonify({'fulfillmentText': "Sorry, I ran into an issue. Please try again! 🙏"})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
