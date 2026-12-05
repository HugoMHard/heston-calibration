"""Trace le smile de volatilité implicite : une courbe par maturité."""
import matplotlib.pyplot as plt

from data import load_clean

if __name__ == "__main__":
    df = load_clean()
    tk = df.attrs["ticker"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for exp, g in df.groupby("expiry"):
        g = g.sort_values("logm")
        ax.plot(g.logm, g.iv, ".-", ms=3, lw=0.8, label=f"{exp} (T={g['T'].iloc[0]:.2f})")
    ax.set(xlabel="ln(K/F)", ylabel="vol implicite", title=f"Smile de volatilité {tk}")
    ax.legend(fontsize=6, ncol=2)
    fig.savefig("figures/smile.png", dpi=150, bbox_inches="tight")
    atm = df[df.logm.abs() < 0.02].groupby("expiry").iv.mean()
    print(df.groupby("expiry").agg(T=("T", "first"), F=("F", "first"), n=("iv", "size")).assign(atm_iv=atm).round(4).to_string())
