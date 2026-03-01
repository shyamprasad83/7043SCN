import pandas as pd
import matplotlib.pyplot as plt
import glob

files = glob.glob("logs/*.csv")

if not files:
    print("No monitor file found")
    exit()

file_path = files[0]
print("Using:", file_path)

data = pd.read_csv(file_path, skiprows=1)

print("Columns:", data.columns)
print("Rows:", len(data))

# Try to find reward column automatically
reward_col = None
for col in data.columns:
    if col.lower().startswith("r"):
        reward_col = col
        break

if reward_col is None:
    print("Reward column not found!")
    exit()

plt.figure()
plt.plot(data[reward_col])
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Learning Curve")
plt.grid()
plt.show()
