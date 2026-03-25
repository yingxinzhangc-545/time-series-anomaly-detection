import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
t = np.linspace(0, 100, 500)
data = np.sin(t) + np.random.normal(0, 0.2, 500)

data[100] += 3
data[300] -= 3

mean = np.mean(data)
std = np.std(data)

threshold = 2 * std
anomalies = np.where(np.abs(data - mean) > threshold)[0]

plt.figure(figsize=(10, 5))
plt.plot(data, label="Sensor Data")
plt.scatter(anomalies, data[anomalies], label="Anomalies")
plt.title("Time-Series Anomaly Detection")
plt.xlabel("Time")
plt.ylabel("Signal Value")
plt.legend()

plt.savefig("output.png")

plt.show()

print(f"Detected {len(anomalies)} anomalies.")