#  AI Car Price Predictor

##  Project Overview
This project leverages Machine Learning to predict the optimal selling price of used cars based on historical data. It includes a complete data science pipeline—from exploratory data analysis (EDA) and data cleaning to building custom mathematical models and deploying an interactive web application.

##  Tech Stack
* **Python:** Core programming language.
* **Pandas & NumPy:** Data manipulation and custom matrix algebra.
* **Matplotlib & Seaborn:** Data visualization.
* **Scikit-Learn:** Baseline machine learning modeling and evaluation.
* **Streamlit:** Interactive web application framework.

##  Machine Learning Models Built
1. **Univariate Linear Regression:** A baseline model using only the car's `Age`.
2. **Multiple Linear Regression:** An improved model incorporating `Age`, `Kms_Driven`, and `Transmission`.
3. **Custom NumPy Implementation (From Scratch):** A highly optimized Linear Regression class built entirely from scratch utilizing the Normal Equation via pure matrix algebra. This custom AI achieved identical accuracy to the industry-standard Scikit-Learn model.

##  Key Features
* **Interactive Web Interface:** A user-friendly Streamlit web application allowing real-time price predictions based on custom user inputs via sliders and dropdowns.
* **Data Visualization:** Comprehensive visual breakdown of price distributions and feature correlations.
* **Mathematical Rigor:** Proof-of-concept custom algorithm bypassing standard libraries to demonstrate a deep understanding of the underlying calculus and linear algebra of machine learning.

##  How to Run Locally
1. Clone this repository to your local machine.
2. Install the required dependencies in your terminal: 
   `pip install pandas numpy matplotlib seaborn scikit-learn scipy streamlit`
3. Launch the web application: 
   `streamlit run app.py`

##  Practical Conclusion
The analysis proved that factors like mileage and transmission type heavily influence a car's value alongside its age. We successfully used this trained AI to help a client estimate the price of their ideal car (under 7 years old, under 100,000 km, manual transmission), predicting an optimal price of **8.01**.