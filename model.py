import warnings
import pandas as pd
from sklearn.svm import SVR, LinearSVR
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.ensemble import BaggingRegressor, StackingRegressor, GradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.exceptions import ConvergenceWarning
from skopt import BayesSearchCV
from skopt.space import Real, Integer
from scipy.stats import uniform, loguniform

# Define the path to the dataset
datapath = "DQN1 Dataset.xlsx"

# Read the dataset into a Pandas dataframe for easy data manipulation
df = pd.read_excel(datapath)

# Use all variables excluding datetimeEpoch, sunriseEpoch, sunsetEpoch, and healthRiskScore as features
X = df.drop(["datetimeEpoch", "sunriseEpoch", "sunsetEpoch"], axis=1)

# Use healthRiskScore for labels
y = df["healthRiskScore"]

# Define the size of the testing data to be 20% of the dataset size
test_size = 0.2

# Split the features and labels into respective training and testing sets (80-20 split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

# Define a pipeline with L2 regularization and feature selection
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("selector", SelectKBest(f_regression, k=20)),
    ("svr", LinearSVR(
        max_iter=30000,
        tol=1e-2,
        dual=True,
        random_state=42
    ))
])

# Define the bagging regressor for ensemble learning
pipe_bag = BaggingRegressor(
    estimator=pipe,
    n_estimators=10,
    random_state=42,
    n_jobs=-1
)

# Define the stacking regressor for ensemble learning with gradient boosting as the meta learner
pipe_stack = StackingRegressor(
    estimators=[
        ("ridge", RidgeCV(cv=5)),
        ("bag", pipe_bag)
    ],
    final_estimator=GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
)

# Suppress convergence warning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Define the parameter distributions for random search
param_distributions = {
    "bag__estimator__svr__C": loguniform(1e-3, 1e3),
    "bag__estimator__svr__epsilon": uniform(0.001, 1),
}

# Initialize the random search object
random_opt = RandomizedSearchCV(
    pipe_stack,
    param_distributions=param_distributions,
    scoring="neg_mean_squared_error",
    n_iter=20,
    cv=5,
    random_state=42
)

# Fit the random search object to the training data
random_opt.fit(X_train, y_train)

# Store the best parameters from the random search
best_params = random_opt.best_params_

# Define the search space for Bayesian optimization
search_space = {
    "bag__estimator__selector__k": Integer(5, 32),
    "bag__estimator__svr__C": Real(best_params["bag__estimator__svr__C"] * 0.1, best_params["bag__estimator__svr__C"] * 10, prior="log-uniform"),
    "bag__estimator__svr__epsilon": Real(max(0.001, best_params["bag__estimator__svr__epsilon"] * 0.5), best_params["bag__estimator__svr__epsilon"] * 2, prior="uniform"),
}

# Initialize the Bayesian optimization object
bayes_opt = BayesSearchCV(
    pipe_stack,
    search_spaces=search_space,
    scoring="neg_mean_squared_error",
    n_iter=30,
    cv=5,
    random_state=42
)

# Fit the Bayesian optimization object to the training data
bayes_opt.fit(X_train, y_train)

# Define the baseline support vector regression model
model = SVR()

# Define the support vector regression model with the best parameters
opt_model = bayes_opt.best_estimator_

# Train the baseline model using the training data
model.fit(X_train, y_train)

# Make predictions on the testing data using the baseline model
y_pred = model.predict(X_test)

# Create dictionary to store evaluation results
results = {}

# Calculate the mean squared error and R^2 score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Store the evaluation results in the dictionary
results["baseline"] = {"mse": mse, "r2": r2}

# Print the results for evaluation of the baseline model
print("Mean Squared Error (baseline):", mse)
print("R^2 Score (baseline):", r2)

# Train the optimized model using the training data
opt_model.fit(X_train, y_train)

# Make predictions on the testing data using the optimized model    
y_pred = opt_model.predict(X_test)

# Calculate the mean squared error and R^2 score
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# Store the evaluation results in the dictionary
results["optimized"] = {"mse": mse, "r2": r2}

# Print the results for evaluation of the optimized model
print("Mean Squared Error (optimized):", mse)
print("R^2 Score (optimized):", r2)

# Compare the evaluation results
optimized_mse = results["optimized"]["mse"]
baseline_mse = results["baseline"]["mse"]
if optimized_mse < baseline_mse:
    print(f"MSE improved by {abs(baseline_mse - optimized_mse) / baseline_mse * 100:.2f}%")
else:
    print("MSE did not improve")

optimized_r2 = results["optimized"]["r2"]
baseline_r2 = results["baseline"]["r2"]
if optimized_r2 > baseline_r2:
    print(f"R^2 improved by {abs(optimized_r2 - baseline_r2) / baseline_r2 * 100:.2f}%")
else:
    print("R^2 did not improve")

# Get column names from original training data
feature_names = X_train.columns

# Extract the fitted bagging model from the optimized stack
bag_model = opt_model.named_estimators_["bag"]

# Access one of the fitted pipelines inside the bagging ensemble
first_fitted_pipe = bag_model.estimators_[0]  # estimator_ is plural — a list of base estimators

# Get the fitted selector
selector = first_fitted_pipe.named_steps["selector"]

# Get boolean mask of selected features
mask = selector.get_support()

# Map mask to actual feature names
selected_features = feature_names[mask]

# Print selected features
print("Selected features by SelectKBest:")
print(selected_features.tolist())