from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

model = pickle.load(open("car_price_model.pkl", "rb"))
columns = pickle.load(open("car_columns.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def home():
    price = None

    if request.method == "POST":
        data = request.form.to_dict()
        df = pd.DataFrame([data])

       
        num_cols = ['km_driven', 'mileage', 'engine', 'max_power', 'car_age', 'seats']
        for col in num_cols:
            df[col] = df[col].astype(float)

        
        df = pd.get_dummies(df)

        
        df = df.reindex(columns=columns, fill_value=0)

        price = round(model.predict(df)[0], 2)

    return render_template("index.html", price=price)

if __name__ == "__main__":
    app.run(debug=True)