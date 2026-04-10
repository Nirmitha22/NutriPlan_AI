import pandas as pd
import random
import pickle
import os

# ---------------- LOAD DATASET ----------------

nutrition_df = pd.read_csv("data/indian_meals_dataset.csv")
nutrition_df = nutrition_df[["Food","Calories","Protein","Carbs","Fat","Type","Meal"]].dropna()
nutrition_df.columns = ["name","calories","protein","carbs","fat","type","meal"]
nutrition_df["name"] = nutrition_df["name"].str.lower()
nutrition_df["type"] = nutrition_df["type"].str.lower()
nutrition_df["meal"] = nutrition_df["meal"].str.lower()

foods = nutrition_df.to_dict(orient="records")

# ---------------- FOOD CATEGORIES ----------------
# Tag each food so we avoid illogical combos (e.g. biryani + rice)

RICE_STAPLES = {
    "plain rice","brown rice","jeera rice","vegetable pulao","peas pulao",
    "veg biryani","chicken biryani","mutton biryani","hyderabadi biryani",
    "prawn biryani","lemon rice","curd rice","tamarind rice","rasam rice",
    "sambar rice","egg fried rice","chicken fried rice","egg rice","coconut rice",
    "biryani","khichdi","vegetable khichdi","sabudana khichdi"
}

BREAD_STAPLES = {
    "chapati","roti","aloo paratha","paneer paratha","gobi paratha",
    "methi paratha","dahi paratha","egg paratha","thepla","makki ki roti",
    "pav bhaji","chole bhature","misal pav","bread upma","peanut butter toast",
    "chicken sandwich"
}

BREAKFAST_MAINS = {
    "idli","dosa","plain dosa","masala dosa","rava idli","uttapam",
    "vegetable uttapam","appam","idli sambar","pesarattu","egg dosa",
    "poha","vegetable poha","upma","vegetable upma","vermicelli upma",
    "bread upma","sabudana khichdi","puttu"
}

# Foods that are essentially the same dish — never serve together in same day
FOOD_ALIASES = {
    "roti":         "chapati_family",
    "chapati":      "chapati_family",
    "makki ki roti":"chapati_family",
    "chole":        "chickpea_family",
    "chana masala": "chickpea_family",
    "chole curry":  "chickpea_family",
    "chole bhature":"chickpea_family",
    "rajma":        "rajma_family",
    "rajma curry":  "rajma_family",
    "dal fry":      "dal_family",
    "dal tadka":    "dal_family",
    "dal makhani":  "dal_family",
    "toor dal":     "dal_family",
    "moong dal":    "dal_family",
    "masoor dal":   "dal_family",
    "mixed dal":    "dal_family",
    "spinach dal":  "dal_family",
    "palak dal":    "dal_family",
    "lauki dal":    "dal_family",
    "khichdi":      "khichdi_family",
    "vegetable khichdi":"khichdi_family",
    "baingan bharta":"baingan_family",
    "egg curry":    "egg_family",
    "egg bhurji":   "egg_family",
    "omelette":     "egg_family",
    "boiled egg":   "egg_family",
    "egg white omelette":"egg_family",
}

def get_food_alias(name):
    return FOOD_ALIASES.get(name.lower().strip(), name.lower().strip())


def get_food_category(name):
    n = name.lower().strip()
    if any(r in n for r in ["biryani","fried rice","pulao"]):
        return "rice_heavy"
    if n in RICE_STAPLES:
        return "rice_staple"
    if n in BREAD_STAPLES:
        return "bread_staple"
    if n in BREAKFAST_MAINS:
        return "breakfast_main"
    return "other"



# ---------------- LOAD ML MODEL ----------------

_model_path = "ml/food_clusters.pkl"

if os.path.exists(_model_path):
    with open(_model_path, "rb") as f:
        _ml = pickle.load(f)
    _kmeans        = _ml["kmeans"]
    _scaler        = _ml["scaler"]
    _cluster_roles = _ml["cluster_roles"]   # {"gain":1, "lose":3, "maintain":0}
    _foods_df      = _ml["foods_df"]
    ML_AVAILABLE   = True
    print("✅ K-Means food clustering model loaded")
else:
    ML_AVAILABLE = False
    print("⚠️  ML model not found — using random selection fallback")


def get_ml_food_pool(goal, diet_type, meal_type):
    """
    Use K-Means cluster assignments to return foods
    best suited to the user's goal.

    For veg: strictly veg foods from goal cluster.
    For nonveg: veg foods from goal cluster + ALL nonveg
    foods for that meal (since nonveg concentrates in
    high-protein cluster regardless of goal).
    """
    if not ML_AVAILABLE:
        return [f for f in foods
                if f["meal"] == meal_type
                and (diet_type == "nonveg" or f["type"] == "veg")]

    target_cluster = _cluster_roles.get(goal, _cluster_roles["maintain"])

    # All foods for this meal type
    meal_df = _foods_df[_foods_df["meal"] == meal_type]

    if diet_type == "veg":
        # Strict: only veg foods from the goal cluster
        cluster_foods = meal_df[
            (meal_df["cluster"] == target_cluster) &
            (meal_df["type"]    == "veg")
        ]
        # Fallback if too few
        if len(cluster_foods) < 3:
            cluster_foods = meal_df[meal_df["type"] == "veg"]

    else:
        # Nonveg: take veg foods from goal cluster PLUS
        # all nonveg foods for this meal (diet variety)
        veg_pool  = meal_df[
            (meal_df["cluster"] == target_cluster) &
            (meal_df["type"]    == "veg")
        ]
        nonveg_pool = meal_df[meal_df["type"] == "nonveg"]
        cluster_foods = pd.concat([veg_pool, nonveg_pool]).drop_duplicates()

        # Fallback if still too few
        if len(cluster_foods) < 3:
            cluster_foods = meal_df

    return cluster_foods.to_dict(orient="records")


# ---------------- STANDALONE MEAL BUILDER ----------------

def regenerate_meal(meal_type, calorie_target, diet_type="nonveg", goal="maintain"):
    """Regenerate a single meal using ML cluster pool."""
    import random as _random

    diet_type = diet_type.strip().lower()
    meal_type = meal_type.strip().lower()

    # Use ML cluster pool
    meal_foods = get_ml_food_pool(goal, diet_type, meal_type)
    if not meal_foods:
        meal_foods = [f for f in foods if f["meal"] == meal_type]
    if not meal_foods:
        meal_foods = foods[:]

    _random.shuffle(meal_foods)
    meal  = []
    total = 0.0

    has_staple = False
    for food in meal_foods:
        if total >= calorie_target * 0.9:
            break
        name_key = food["name"].lower()
        if any(name_key == item["name"].lower() for item in meal):
            continue
        cat = get_food_category(name_key)
        if cat in ("rice_staple","rice_heavy","bread_staple","breakfast_main"):
            if has_staple:
                continue
            has_staple = True
        grams = _random.randint(80, 200)
        scale = grams / 100.0
        sc = round(food["calories"] * scale, 1)
        sp = round(food["protein"]  * scale, 1)
        scarbs = round(food["carbs"] * scale, 1)
        sf = round(food["fat"]      * scale, 1)
        if total + sc > calorie_target:
            continue
        meal.append({"name": food["name"].title(), "grams": grams,
                     "calories": sc, "protein": sp, "carbs": scarbs, "fat": sf})
        total += sc

    return meal


# ---------------- MAIN FUNCTION ----------------

def generate_diet(age, weight, height, gender, activity, goal, diet_type="nonveg"):

    try:
        age = int(age)
        weight = float(weight)
        height = float(height)

        if age <= 0 or weight <= 0 or height <= 0:
            return {"error":"Values must be greater than zero"}

    except:
        return {"error":"Invalid input values"}


    # ---------------- FILTER VEG / NONVEG ----------------

    diet_type = diet_type.strip().lower()

    if diet_type == "veg":
        available_foods = [f for f in foods if f["type"] == "veg"]
    else:
        available_foods = foods

    # fallback safety
    if len(available_foods) == 0:
        available_foods = foods


    # ---------------- SPLIT BY MEAL ----------------

    breakfast_foods = [f for f in available_foods if f["meal"] == "breakfast"]
    lunch_foods     = [f for f in available_foods if f["meal"] == "lunch"]
    dinner_foods    = [f for f in available_foods if f["meal"] == "dinner"]

    # fallback safety
    if len(breakfast_foods) == 0:
        breakfast_foods = available_foods

    if len(lunch_foods) == 0:
        lunch_foods = available_foods

    if len(dinner_foods) == 0:
        dinner_foods = available_foods


    # ---------------- BMI ----------------

    height_m = height / 100
    bmi = round(weight / (height_m ** 2), 2)

    if bmi < 18.5:
        status = "Underweight"
        advice = "Increase calorie intake with protein rich foods"

    elif bmi < 25:
        status = "Normal"
        advice = "Maintain balanced nutrition and activity"

    elif bmi < 30:
        status = "Overweight"
        advice = "Reduce calories slightly and increase exercise"

    else:
        status = "Obese"
        advice = "Structured weight loss with calorie control recommended"


    # ---------------- BMR (Mifflin-St Jeor) ----------------

    if gender == "male":
        bmr = 10 * weight + 6.25 * height - 5 * age + 5
    else:
        bmr = 10 * weight + 6.25 * height - 5 * age - 161

    activity_map = {
        "sedentary": 1.2,
        "moderate":  1.55,
        "active":    1.75
    }

    maintenance_calories = int(bmr * activity_map.get(activity, 1.2))


    # ---------------- GOAL ----------------

    if goal == "lose":
        target_calories = maintenance_calories - 400

    elif goal == "gain":
        target_calories = maintenance_calories + 300

    else:
        target_calories = maintenance_calories

    deviation        = int(target_calories * 0.05)
    realistic_target = random.randint(
        target_calories - deviation,
        target_calories + deviation
    )


    # ---------------- MEAL SPLIT ----------------

    breakfast_target = realistic_target * 0.30
    lunch_target     = realistic_target * 0.40
    dinner_target    = realistic_target * 0.30


    # ---------------- MEAL BUILDER (ML-powered) ----------------
    # Uses K-Means cluster assignments to pick foods suited to
    # the user's goal. Falls back to random if ML unavailable.

    def build_meal(target, meal_type):

        # Get ML-recommended food pool for this goal + meal type
        food_list = get_ml_food_pool(goal, diet_type, meal_type)

        # Safety fallback
        if not food_list:
            food_list = [f for f in foods if f["meal"] == meal_type]
        if not food_list:
            food_list = foods

        meal       = []
        total      = 0.0
        has_staple = False  # track if a rice/bread staple already added

        available = list(food_list).copy()
        random.shuffle(available)

        for food in available:

            if total >= target * 0.80:
                break

            name_key = food.get("name", "").lower()

            # skip duplicates
            if any(name_key == item["name"].lower() for item in meal):
                continue

            # enforce one staple per meal — no biryani + rice, no rice + chapati etc.
            cat = get_food_category(name_key)
            if cat in ("rice_staple","rice_heavy","bread_staple","breakfast_main"):
                if has_staple:
                    continue  # already have a staple, skip this one
                has_staple = True

            grams = random.randint(80, 200)
            scale = grams / 100.0

            scaled_calories = round(food["calories"] * scale, 1)
            scaled_protein  = round(food["protein"]  * scale, 1)
            scaled_carbs    = round(food["carbs"]    * scale, 1)
            scaled_fat      = round(food["fat"]      * scale, 1)

            if total + scaled_calories > target * 1.05:
                continue

            meal.append({
                "name":     food["name"].title(),
                "grams":    grams,
                "calories": scaled_calories,
                "protein":  scaled_protein,
                "carbs":    scaled_carbs,
                "fat":      scaled_fat
            })

            total += scaled_calories

        return meal


    breakfast = build_meal(breakfast_target, "breakfast")
    lunch     = build_meal(lunch_target,     "lunch")
    dinner    = build_meal(dinner_target,    "dinner")


    # ---------------- TOTAL MACROS ----------------

    total_cal     = 0.0
    total_protein = 0.0
    total_carbs   = 0.0
    total_fat     = 0.0

    for meal in [breakfast, lunch, dinner]:
        for item in meal:
            total_cal     += item["calories"]
            total_protein += item["protein"]
            total_carbs   += item["carbs"]
            total_fat     += item["fat"]


    # ---------------- WATER INTAKE ----------------
    # Base: 35ml per kg body weight
    # +500ml if very active, +250ml if moderately active
    # 1 glass = 250ml

    water_ml = weight * 35

    if activity == "active":
        water_ml += 500
    elif activity == "moderate":
        water_ml += 250

    water_litres  = round(water_ml / 1000, 1)
    water_glasses = round(water_ml / 250)


    # ---------------- EXERCISE SUGGESTIONS ----------------

    exercise_map = {

        "lose": [
            {"name": "Brisk Walking",       "emoji": "🚶", "duration": "45 min/day",  "desc": "Burns calories steadily, easy on joints"},
            {"name": "Jump Rope",            "emoji": "⚡", "duration": "20 min/day",  "desc": "High intensity, great for fat burn"},
            {"name": "Cycling",              "emoji": "🚴", "duration": "40 min/day",  "desc": "Low impact cardio, burns 400-600 kcal/hr"},
            {"name": "Swimming",             "emoji": "🏊", "duration": "30 min/day",  "desc": "Full body workout, torches calories fast"},
        ],

        "gain": [
            {"name": "Weight Training",      "emoji": "🏋️", "duration": "5 days/week", "desc": "Core for muscle building and strength"},
            {"name": "Pull-Ups & Push-Ups",  "emoji": "💪", "duration": "3 sets/day",  "desc": "Builds upper body and core mass"},
            {"name": "Squats & Deadlifts",   "emoji": "🦵", "duration": "4 days/week", "desc": "Compound lifts for overall muscle gain"},
            {"name": "Protein + Rest",       "emoji": "😴", "duration": "8 hrs sleep",  "desc": "Muscles grow during rest, not during workout"},
        ],

        "maintain": [
            {"name": "Yoga",                 "emoji": "🧘", "duration": "30 min/day",  "desc": "Improves flexibility, reduces stress"},
            {"name": "Jogging",              "emoji": "🏃", "duration": "30 min/day",  "desc": "Keeps heart healthy and weight stable"},
            {"name": "Bodyweight Circuit",   "emoji": "🤸", "duration": "3 days/week", "desc": "Mix of cardio and strength for balance"},
            {"name": "Evening Walk",         "emoji": "🌙", "duration": "20 min/day",  "desc": "Aids digestion and keeps you active"},
        ],
    }

    exercises = exercise_map.get(goal, exercise_map["maintain"])


    # ---------------- WEEKLY PLAN ----------------
    # Generate 7 days with no repeated foods across days

    days = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    weekly_plan = []
    # Track used foods per meal type to reduce repetition within same meal slot
    used_breakfast = set()
    used_lunch     = set()
    used_dinner    = set()
    used_map       = {"breakfast": used_breakfast, "lunch": used_lunch, "dinner": used_dinner}

    def build_meal_unique(target, meal_type, used, day_aliases=None):
        """Build meal: one staple + no same food family in same day."""
        if day_aliases is None:
            day_aliases = set()

        food_list = get_ml_food_pool(goal, diet_type, meal_type)
        if not food_list:
            food_list = [f for f in foods if f["meal"] == meal_type]
        if not food_list:
            food_list = foods

        extended = [f for f in foods if f["meal"] == meal_type and
                    (diet_type == "nonveg" or f["type"] == "veg")]
        if not extended:
            extended = food_list

        def attempt(pool, allow_used):
            random.shuffle(pool)
            staples = [f for f in pool if get_food_category(f.get("name","").lower())
                       in ("rice_staple","rice_heavy","bread_staple","breakfast_main")]
            sides   = [f for f in pool if get_food_category(f.get("name","").lower())
                       not in ("rice_staple","rice_heavy","bread_staple","breakfast_main")]

            m   = []
            tot = 0.0
            added = set()
            added_aliases = set()

            # Pick ONE staple
            for staple in staples:
                nk    = staple.get("name","").lower()
                alias = get_food_alias(nk)
                if not allow_used and nk in used: continue
                if nk in added: continue
                if alias in day_aliases: continue  # same family used today
                grams = random.randint(80, 200)
                scale = grams / 100.0
                sc = round(staple["calories"] * scale, 1)
                if tot + sc > target * 1.05: continue
                m.append({"name": staple["name"].title(), "grams": grams,
                           "calories": sc,
                           "protein":  round(staple["protein"] * scale, 1),
                           "carbs":    round(staple["carbs"]   * scale, 1),
                           "fat":      round(staple["fat"]     * scale, 1)})
                added.add(nk)
                added_aliases.add(alias)
                tot += sc
                break

            # Fill with sides
            for food in sides:
                if tot >= target * 0.82: break
                nk    = food.get("name","").lower()
                alias = get_food_alias(nk)
                if not allow_used and nk in used: continue
                if nk in added: continue
                if alias in day_aliases or alias in added_aliases: continue
                grams = random.randint(80, 200)
                scale = grams / 100.0
                sc = round(food["calories"] * scale, 1)
                if tot + sc > target * 1.05: continue
                m.append({"name": food["name"].title(), "grams": grams,
                           "calories": sc,
                           "protein":  round(food["protein"] * scale, 1),
                           "carbs":    round(food["carbs"]   * scale, 1),
                           "fat":      round(food["fat"]     * scale, 1)})
                added.add(nk)
                added_aliases.add(alias)
                tot += sc
            return m, tot, added_aliases

        # Pass 1: fresh ML cluster foods
        meal, total_cal, new_aliases = attempt(list(food_list), allow_used=False)

        # Pass 2: low coverage → try extended pool still fresh
        if total_cal < target * 0.65:
            meal, total_cal, new_aliases = attempt(list(extended), allow_used=False)

        # Pass 3: still low → allow repeats
        if total_cal < target * 0.60:
            meal, total_cal, new_aliases = attempt(list(extended), allow_used=True)

        # Update tracking sets
        for item in meal:
            used.add(item["name"].lower())
            day_aliases.add(get_food_alias(item["name"].lower()))

        if len(meal) == 0:
            return build_meal(target, meal_type)
        return meal

    for day in days:
        day_aliases = set()  # track food families used today across all meals
        day_b = build_meal_unique(breakfast_target, "breakfast", used_breakfast, day_aliases)
        day_l = build_meal_unique(lunch_target,     "lunch",     used_lunch,     day_aliases)
        day_d = build_meal_unique(dinner_target,    "dinner",    used_dinner,    day_aliases)

        day_total = round(sum(f["calories"] for f in day_b + day_l + day_d), 1)

        weekly_plan.append({
            "day":       day,
            "breakfast": day_b,
            "lunch":     day_l,
            "dinner":    day_d,
            "total":     day_total,
        })


    return {

        "bmi":    bmi,
        "status": status,
        "advice": advice,

        "calories": realistic_target,

        "breakfast": breakfast,
        "lunch":     lunch,
        "dinner":    dinner,

        "total": round(total_cal, 1),

        "protein": round(total_protein, 1),
        "carbs":   round(total_carbs,   1),
        "fat":     round(total_fat,     1),

        "water_litres":  water_litres,
        "water_glasses": water_glasses,

        "exercises": exercises,

        "diet_type":   diet_type,
        "goal":        goal,
        "weekly_plan": weekly_plan,

    }
