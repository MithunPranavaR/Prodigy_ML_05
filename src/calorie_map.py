# Sample calories per 100g (mock values)
import json

CALORIE_DICT = {
    'apple_pie': 237,
    'chicken_curry': 180,
    'french_fries': 312,
    'pizza': 266,
    'spaghetti_bolognese': 157,
    # extend as per Food-101 classes
}

def estimate_calories(predicted_class: str):
    return CALORIE_DICT.get(predicted_class, 200)  # Default fallback

def load_calorie_dict(path='src/calorie_data.json'):
    with open(path, 'r') as f:
        return json.load(f)
        