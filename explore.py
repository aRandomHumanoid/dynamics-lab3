import pandas as pd
import numpy as np

f = "/home/aling/dynamics-lab3/0.01_9cm.csv"
df = pd.read_csv(f)
print("shape:", df.shape)
print("time range:", df.time.min(), "to", df.time.max())
print("dt (median):", np.median(np.diff(df.time)))
print()
for col in ["despos1", "despos2", "actpos1", "actpos2", "actpos3", "actpos4", "nodeA", "nodeB", "nodeC", "nodeD"]:
    s = df[col]
    print(f"{col:10s}  min={s.min():+10.3f}  max={s.max():+10.3f}  mean={s.mean():+10.3f}  std={s.std():+10.3f}  last={s.iloc[-1]:+10.3f}")
print()
# Find step events in despos1 (commanded trajectory)
d = np.diff(df.despos1.values)
idx = np.where(np.abs(d) > 5)[0]
print("despos1 step locations (time):", df.time.values[idx][:20])
