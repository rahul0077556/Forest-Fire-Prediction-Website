from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

try:
    # Load the model
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
except FileNotFoundError:
    print("Model file not found. Make sure 'model.pkl' exists in the current directory.")
    model = None
except Exception as e:
    print("Error loading the model:", e)
    model = None

@app.route('/')
def home():
    return render_template('forest_fire.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return "Model is not loaded. Please check the server logs for details."

    try:
        # Extract features from the form
        features = [int(x) for x in request.form.values()]
        final_features = [np.array(features)]

        # Make prediction
        prediction = model.predict_proba(final_features)
        probability_of_fire = prediction[0][1]

        if probability_of_fire > 0.5:
            result = 'Your Forest is in Danger.'
        else:
            result = 'Your Forest is Safe.'

        return render_template('result.html', result=result, probability=probability_of_fire)

    except Exception as e:
        return "An error occurred while predicting: {}".format(e)

if __name__ == '__main__':
    app.run(debug=True)
