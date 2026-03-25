import numpy as np

class CustomLinearRegression:
    """
    A highly optimized Linear Regression model built from scratch using pure NumPy.
    Utilizes the Normal Equation for mathematically exact optimal weight calculation.
    """
    def __init__(self):
        # These will hold the AI's "memory" after it learns
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        """
        Trains the model using advanced matrix algebra.
        Equation: theta = (X^T * X)^-1 * X^T * y
        """
        # 1. Convert inputs into NumPy matrices for high-speed calculation
        X_mat = np.array(X)
        y_vec = np.array(y)

        # 2. Add a column of 1s to the X matrix to represent the 'bias' (intercept)
        ones = np.ones((X_mat.shape[0], 1))
        X_b = np.c_[ones, X_mat]

        # 3. The magic formula: Calculate the absolute perfect weights in one step
        theta = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y_vec)

        # 4. Save the results into the AI's memory
        self.bias = theta[0]       # The first number is the starting point (bias)
        self.weights = theta[1:]   # The rest are the multipliers for our features

        return self

    def predict(self, X):
        """
        Predicts the target values for new, unseen data based on learned weights.
        """
        X_mat = np.array(X)
        # 5. Multiply the new data by the learned weights and add the bias
        return X_mat.dot(self.weights) + self.bias