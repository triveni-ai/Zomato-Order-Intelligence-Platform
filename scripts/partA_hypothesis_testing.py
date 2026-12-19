
import pandas as pd
from scipy.stats import ttest_ind

# 1. Load the training dataset
orders = pd.read_csv("data/train_imputed.csv")

# 2. Separate delivery times by weather
clear = orders.loc[
    orders["weather"] == "clear",
    "delivery_time_min"
]

heavy_rain = orders.loc[
    orders["weather"] == "heavy_rain",
    "delivery_time_min"
]

# 3. Calculate group averages
clear_mean = clear.mean()
rain_mean = heavy_rain.mean()

# 4. Perform Welch's independent two-sample t-test
result = ttest_ind(
    heavy_rain,
    clear,
    equal_var=False,
    alternative="greater"
)

# 5. Set significance level
alpha = 0.05

# 6. Display results
print("\n--- Hypothesis Testing: Heavy Rain vs Clear Weather ---")

print("Clear weather sample size:", len(clear))
print("Heavy rain sample size:", len(heavy_rain))

print("Clear weather average:", round(clear_mean, 2))
print("Heavy rain average:", round(rain_mean, 2))

print("Mean difference:", round(rain_mean - clear_mean, 2))

print("T-statistic:", round(result.statistic, 4))
print("P-value:", result.pvalue)

print("Significance level:", alpha)

# 7. Make the decision
if result.pvalue < alpha:
    print("\nDecision: Reject the Null Hypothesis.")
    print("Conclusion: Heavy rain is associated with a significantly")
    print("higher average delivery time than clear weather.")
else:
    print("\nDecision: Fail to Reject the Null Hypothesis.")
    print("Conclusion: There is insufficient evidence that")
    print("heavy rain increases average delivery time.")

# 8. Save results
results = pd.DataFrame([{
    "test": "Welch's independent two-sample t-test",
    "clear_sample_size": len(clear),
    "heavy_rain_sample_size": len(heavy_rain),
    "clear_mean": clear_mean,
    "heavy_rain_mean": rain_mean,
    "mean_difference": rain_mean - clear_mean,
    "t_statistic": result.statistic,
    "p_value": result.pvalue,
    "significance_level": alpha,
    "decision": (
        "Reject Null Hypothesis"
        if result.pvalue < alpha
        else "Fail to Reject Null Hypothesis"
    )
}])

results.to_csv(
    "reports/partA_hypothesis_test.csv",
    index=False
)

print("\nHypothesis test report saved successfully!")
