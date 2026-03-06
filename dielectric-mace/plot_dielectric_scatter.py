import argparse
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def build_tensor(df: pd.DataFrame, prefix: str) -> np.ndarray:
	t = np.zeros((len(df), 3, 3), dtype=np.float64)
	t[:, 0, 0] = df[f"{prefix}_xx"].to_numpy()
	t[:, 0, 1] = df[f"{prefix}_xy"].to_numpy()
	t[:, 0, 2] = df[f"{prefix}_xz"].to_numpy()
	t[:, 1, 0] = df[f"{prefix}_yx"].to_numpy()
	t[:, 1, 1] = df[f"{prefix}_yy"].to_numpy()
	t[:, 1, 2] = df[f"{prefix}_yz"].to_numpy()
	t[:, 2, 0] = df[f"{prefix}_zx"].to_numpy()
	t[:, 2, 1] = df[f"{prefix}_zy"].to_numpy()
	t[:, 2, 2] = df[f"{prefix}_zz"].to_numpy()
	return 0.5 * (t + np.transpose(t, (0, 2, 1)))


def poly_scalar(tensors: np.ndarray, mode: str = "hill") -> np.ndarray:
	voigt = np.trace(tensors, axis1=1, axis2=2) / 3.0

	if mode == "voigt":
		return voigt

	inv = np.linalg.inv(tensors)
	reuss = 3.0 / np.trace(inv, axis1=1, axis2=2)

	if mode == "reuss":
		return reuss
	if mode == "hill":
		return 0.5 * (voigt + reuss)

	raise ValueError(f"Unknown mode: {mode}")


def stats(x: np.ndarray, y: np.ndarray):
	mae = np.mean(np.abs(y - x))
	r = np.corrcoef(x, y)[0, 1]
	return mae, r


def plot_scatter(ax, x, y, xlabel, ylabel, title=""):
	lo = 1.0
	hi = 100.0

	ax.grid(False)
	ax.scatter(x, y, alpha=0.4, s=15, color="dodgerblue", edgecolors="none")
	ax.plot([lo, hi], [lo, hi], "--", color="#f4a259", linewidth=2.0, zorder=5)
	
	ax.set_xscale("log")
	ax.set_yscale("log")
	ax.set_xlim(lo, hi)
	ax.set_ylim(lo, hi)
	ax.set_xlabel(xlabel, fontsize=14)
	ax.set_ylabel(ylabel, fontsize=14)
	if title:
		ax.set_title(title, fontsize=16)

	mae, r = stats(x, y)
	ax.text(0.60, 0.08, f"Test MAE = {mae:.3f}\n$R$ = {r:.3f}", 
			transform=ax.transAxes, fontsize=14,
			bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))


def main():
	parser = argparse.ArgumentParser(description="Plot dielectric scatter similar to literature figure.")
	parser.add_argument("--csv", type=str, required=True)
	parser.add_argument("--out", type=str, required=True)
	parser.add_argument("--poly_mode", type=str, default="hill", choices=["voigt", "reuss", "hill"])
	args = parser.parse_args()

	df = pd.read_csv(args.csv)

	pred_t = build_tensor(df, "pred")
	true_t = build_tensor(df, "true")

	pred_scalar = poly_scalar(pred_t, mode=args.poly_mode)
	true_scalar = poly_scalar(true_t, mode=args.poly_mode)

	scalar_mask = (pred_scalar > 0) & (true_scalar > 0)

	fig, ax = plt.subplots(1, 1, figsize=(7, 7), dpi=180)

	plot_scatter(
		ax,
		true_scalar[scalar_mask],
		pred_scalar[scalar_mask],
		xlabel="Reference scalar $\\epsilon_r$",
		ylabel="Predicted scalar $\\epsilon_p$",
		# title=f"Polycrystalline dielectric constant ({args.poly_mode})",
	)

	plt.tight_layout()
	os.makedirs(os.path.dirname(args.out), exist_ok=True)
	plt.savefig(args.out, bbox_inches="tight")
	print(f"Saved plot to: {args.out}")


if __name__ == "__main__":
	main()
