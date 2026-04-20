import pandas as pd, numpy as np, os
rad = 2*np.pi/16000
for f in ["0.2_9cm.csv", "0.01_9cm.csv", "0.01_4cm.csv"]:
    df = pd.read_csv(os.path.join("/home/aling/dynamics-lab3", f))
    print(f"\n=== {f} ===")
    # find pulse transitions
    d = np.diff(df.despos1.values)
    idx = np.where(np.abs(d) > 5)[0]
    print("despos1 step edges (t, dir):",
          [(float(df.time.values[i]), int(np.sign(d[i]))) for i in idx[:10]])
    # first decay window [0.3, 7.95]
    m = (df.time >= 0.3) & (df.time <= 2.0)
    t = df.time.values[m]
    y = df.actpos1.values[m] * rad
    print(f"first 2s of decay1:  max|y|={np.max(np.abs(y)):.4f} rad, "
          f"{np.degrees(np.max(np.abs(y))):.2f} deg")
    # print ten samples
    n = len(t); stride = max(1, n//20)
    for i in range(0, n, stride):
        print(f"  t={t[i]:.3f}  y={np.degrees(y[i]):+.3f} deg")
