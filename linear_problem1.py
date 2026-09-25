import numpy as np

crabs = np.array([2, 4, 2, 5, 4, 0, 3, 5, 1, 3])
clams = np.array([137, 70, 184, 0, 35, 297, 122, 1, 253, 150])

# Fit a straight line: predicted clams = m * crabs + b
m, b = np.polyfit(crabs, clams, deg=1)

print(f"Slope: {m:.2f}")
print(f"Intercept: {b:.2f}")

prediction = m * 3 + b
print(f"Predicted clams with 3 crabs: {prediction:.1f}")