# NutriPlan AI

NutriPlan AI is a Flask web app that generates personalized Indian diet plans. Based on a user's age, weight, height, gender, activity level, and goal, it calculates their BMI/BMR and builds a full-day meal plan (breakfast, lunch, dinner) using a K-Means clustering model trained on an Indian meals nutrition dataset.

## How It Works

1. **User input** — age, weight, height, gender, activity level, dietary goal (lose/maintain/gain), and diet preference (veg/non-veg).
2. **BMI & BMR calculation** — BMI is computed from height/weight, and BMR is calculated using the Mifflin-St Jeor equation, adjusted for activity level to get maintenance calories.
3. **Calorie target** — depending on the goal (lose/maintain/gain), a target daily calorie count is derived, with a small randomized deviation so plans don't feel identical every time.
4. **ML-based meal selection** — a K-Means clustering model (trained in `train_model.py`) groups foods from the dataset into nutritional clusters (e.g. high-protein, low-calorie, balanced), and maps each cluster to a goal ("gain", "lose", "maintain"). When building a meal, the app pulls foods from the cluster that best matches the user's goal.
5. **Meal assembly** — breakfast/lunch/dinner calorie budgets are split (30/40/30%), and foods are selected from the matching cluster while avoiding duplicate or conflicting staples (e.g. not serving both biryani and plain rice in the same meal).
6. **Regeneration** — individual meals can be regenerated on demand via the `/regenerate_meal` endpoint without recalculating the whole plan.

## Features

- Personalized full-day meal plan generation (breakfast, lunch, dinner)
- BMI calculation with status (Underweight/Normal/Overweight/Obese) and advice
- BMR-based calorie targeting using the Mifflin-St Jeor formula
- Goal-aware meal building (lose / maintain / gain) via K-Means food clustering
- Veg / non-veg diet filtering
- Duplicate and conflicting-staple avoidance in meal generation (e.g. no double rice dishes)
- Per-meal regeneration without resetting the full plan
- Daily water intake recommendation based on body weight and activity level
- Total macro summary (calories, protein, carbs, fat) for the full day

## Tech Stack

- **Backend:** Python, Flask
- **Machine Learning:** scikit-learn (K-Means clustering, StandardScaler), pandas, numpy
- **Frontend:** HTML/CSS (Jinja templates)
- **Data:** Custom Indian meals nutrition dataset (`indian_meals_dataset.csv`)

## Project Structure

```
NutriPlan-AI/
├── app.py                        # Flask routes (/,  /generate, /regenerate_meal)
├── model.py                      # Diet generation logic, ML-based meal builder, BMI/BMR calculations
├── train_model.py                # Trains the K-Means food clustering model
├── data/
│   └── indian_meals_dataset.csv  # Nutrition dataset (food, calories, protein, carbs, fat, type, meal)
├── ml/
│   └── food_clusters.pkl         # Trained K-Means model, scaler, and cluster-to-goal mapping
├── templates/
│   ├── index.html                # Input form
│   └── result.html               # Generated diet plan display
└── static/
    └── style.css                 # Styling
```

## Getting Started

### Prerequisites
- Python 3.x
- pip

### Setup

```sh
# Navigate into the project folder
cd NutriPlan-AI

# Install dependencies
pip install flask pandas numpy scikit-learn

# (Optional) Retrain the ML model — a pre-trained model is already included in ml/
python train_model.py

# Run the app
python app.py
```

The app will start on `http://127.0.0.1:5000/` by default (Flask debug mode).

## Notes

- The K-Means model is pre-trained and saved to `ml/food_clusters.pkl`. If it's missing, the app automatically falls back to random meal selection so it still works without ML.
- The dataset (`indian_meals_dataset.csv`) contains Indian food items with calories, protein, carbs, fat, veg/non-veg type, and meal category (breakfast/lunch/dinner).
