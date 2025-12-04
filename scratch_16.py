kf = KFold(n_splits=10, shuffle=True, random_state=42) # I think I ran for 5 splits

param_dist = {
'tol':[0.0001, 0.001],
'max_iter':[10000, 25000],
'alpha':[0.0002,0.0001,0.01 ,0.1],
'l1_ratio': [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8, 0.85, 0.9, 1]

}
from sklearn.model_selection import learning_curve
from skopt.space import Real, Integer

from sklearn.pipeline import Pipeline
fold_results = []
train_sizes_all = []
train_scores_all = []
test_scores_all = []
train_scores_all = np.array([])
test_scores_all = np.array([])
train_sizes_list = []

for train_index, test_index in kf.split(X):
    X_train, X_test = X.iloc[train_index], X.iloc[test_index]
    y_train, y_test = y.iloc[train_index], y.iloc[test_index]
    y_train_scaled = y_train
    pipeline = Pipeline([
        ('en', ElasticNet()) # adding here iteration are useless as they will be overridden to the one mentioned in param_dist
    ])
    param_dist_pipeline = {'en__' + key: value for key, value in param_dist.items()}
    random_search = BayesSearchCV(
        pipeline,
        search_spaces=param_dist_pipeline,
        n_iter=20,
        scoring='neg_mean_squared_error',
        refit=True,
        cv=10,
        n_jobs=-1,
        random_state=42
    )
    train_sizes, train_scores, test_scores = learning_curve(
        pipeline, X_train, y_train, cv=10,
        train_sizes=np.linspace(0.1, 1.0, 10),
        scoring='neg_mean_squared_error', n_jobs=-1
    )

    train_sizes_all = train_sizes
    if train_scores_all.size == 0:
        train_scores_all = train_scores
        test_scores_all = test_scores
    else:
        train_scores_all = np.vstack((train_scores_all, train_scores))
        test_scores_all = np.vstack((test_scores_all, test_scores))
    train_sizes_list.append(train_sizes)

    random_search.fit(X_train, y_train_scaled)
    y_pred_train_scaled = random_search.predict(X_train)
    y_pred_test_scaled = random_search.predict(X_test)


    # Compute metrics for the train set
    train_r2_scaled = r2_score(y_train_scaled, y_pred_train_scaled)
    train_mse_scaled = mean_squared_error(y_train_scaled, y_pred_train_scaled)
    train_ev_scaled = explained_variance_score(y_train_scaled, y_pred_train_scaled)

    # Compute metrics for the test set
    test_r2_scaled = r2_score(y_test, y_pred_test_scaled)
    test_mse_scaled = mean_squared_error(y_test, y_pred_test_scaled)
    test_ev_scaled = explained_variance_score(y_test, y_pred_test_scaled)

    results = {
        "best_params": random_search.best_params_,
        "train_r2_scaled": train_r2_scaled,
        "train_mse_scaled": train_mse_scaled,
        "train_ev_scaled": train_ev_scaled,
        "test_r2_scaled": test_r2_scaled,
        "test_mse_scaled": test_mse_scaled,
        "test_ev_scaled": test_ev_scaled,
    }
    fold_results.append(results)

unique_sizes = {tuple(ts) for ts in train_sizes_list}
if len(unique_sizes) == 1:
    train_sizes_all = train_sizes_list[0]
else:
    # Handle inconsistency - for instance, take the smallest consistent size
    min_size = min([len(ts) for ts in train_sizes_list])
    train_sizes_all = train_sizes_list[0][:min_size]
    train_scores_all = train_scores_all[:, :min_size]
    test_scores_all = test_scores_all[:, :min_size]

# Compute the average (and standard deviation) over all folds
train_scores_mean = np.mean(train_scores_all, axis=0)
train_scores_std = np.std(train_scores_all, axis=0)
test_scores_mean = np.mean(test_scores_all, axis=0)
test_scores_std = np.std(test_scores_all, axis=0)

print(train_sizes_all.shape)
print(train_scores_mean.shape)
print(train_scores_std.shape)
print(test_scores_mean.shape)
print(test_scores_std.shape)

# The following code will print the results for each fold:
for idx, fold in enumerate(fold_results, 1):
    print(f"Fold {idx}")
    print("Best Parameters:", fold["best_params"])
    print("Train R^2 (scaled):", fold["train_r2_scaled"])
    print("Train MSE (scaled):", fold["train_mse_scaled"])
    print("Train Exp. Variance (scaled):", fold["train_ev_scaled"])
    print("Test R^2 (scaled):", fold["test_r2_scaled"])
    print("Test MSE (scaled):", fold["test_mse_scaled"])
    print("Test Exp. Variance (scaled):", fold["test_ev_scaled"])
    print("\n")

# Calculate mean values
mean_train_r2_scaled = np.mean([fold["train_r2_scaled"] for fold in fold_results])
mean_train_mse_scaled = np.mean([fold["train_mse_scaled"] for fold in fold_results])
mean_train_ev_scaled = np.mean([fold["train_ev_scaled"] for fold in fold_results])
mean_test_r2_scaled = np.mean([fold["test_r2_scaled"] for fold in fold_results])
mean_test_mse_scaled = np.mean([fold["test_mse_scaled"] for fold in fold_results])
mean_test_ev_scaled = np.mean([fold["test_ev_scaled"] for fold in fold_results])

# Display the mean values
print("##### Mean Results Across All Folds #####")
print("Train R^2 (scaled):", mean_train_r2_scaled)
print("Train MSE (scaled):", mean_train_mse_scaled)
print("Train Exp. Variance (scaled):", mean_train_ev_scaled)
print("Test R^2 (scaled):", mean_test_r2_scaled)
print("Test MSE (scaled):", mean_test_mse_scaled)
print("Test Exp. Variance (scaled):", mean_test_ev_scaled)


