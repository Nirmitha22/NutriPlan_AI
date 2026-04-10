from flask import Flask, render_template, request, jsonify, make_response
from model import generate_diet, regenerate_meal

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/generate", methods=["POST"])
def generate():
    import time
    time.sleep(1.5)

    age      = request.form.get("age")
    weight   = request.form.get("weight")
    height   = request.form.get("height")
    gender   = request.form.get("gender")
    activity = request.form.get("activity")
    goal     = request.form.get("goal")

    # ---------------- BACKEND VALIDATION ----------------

    if not age or not weight or not height:
        return render_template("index.html", error="Please fill all numeric fields.")

    if not gender:
        return render_template("index.html", error="Please select gender.")

    if not activity:
        return render_template("index.html", error="Please select activity level.")

    if not goal:
        return render_template("index.html", error="Please select goal.")

    try:
        age    = int(age)
        weight = float(weight)
        height = float(height)

        if age <= 0 or weight <= 0 or height <= 0:
            return render_template("index.html", error="Values must be greater than zero.")

    except:
        return render_template("index.html", error="Please enter valid numeric values.")

    # ---------------- GENERATE PLAN ----------------
    diet_type = request.form.get("diet_type")
    result    = generate_diet(age, weight, height, gender, activity, goal, diet_type)

    if "error" in result:
        return render_template("index.html", error=result["error"])

    # No-cache headers so back button doesn't show blank page
    response = make_response(render_template("result.html", data=result))
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"]        = "no-cache"
    response.headers["Expires"]       = "0"
    return response


# ---------------- REGENERATE SINGLE MEAL ----------------

@app.route("/regenerate_meal", methods=["POST"])
def regen_meal():
    data           = request.get_json()
    meal_type      = data.get("meal_type")
    calorie_target = float(data.get("calorie_target", 500))
    diet_type      = data.get("diet_type", "nonveg")
    goal           = data.get("goal", "maintain")

    if meal_type not in ["breakfast", "lunch", "dinner"]:
        return jsonify({"error": "Invalid meal type"}), 400

    new_meal = regenerate_meal(meal_type, calorie_target, diet_type, goal)
    return jsonify({"meal": new_meal})


if __name__ == "__main__":
    app.run(debug=True)