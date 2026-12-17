"""A standalone example. Data loading is independent of optimization."""

import argparse

from .api import example, fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--infer-sc", action="store_true")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Short acquisition for checking an installation",
    )
    parser.add_argument("--save", help="Write the comparison to a PDF or PNG")
    args = parser.parse_args()
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        parser.error("Install the plot extra with pip install 'StaBLER[plot]'")
    sc, fc = example()
    model = fit(
        sc,
        fc,
        hemispheres=2,
        device=args.device,
        infer_sc=args.infer_sc,
        epochs=args.epochs,
    )
    acquisition = dict(trials=2, frames=30, warmup_ms=1000) if args.quick else {}
    sim = model.simulate(**acquisition)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.55), layout="constrained")
    for ax, title, matrix in zip(
        axes, ["Empirical", "Analytical", "Simulated"], [fc, model.analytical_fc, sim]
    ):
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, interpolation="none")
        ax.set_title(title)
        ax.set_axis_off()
    fig.colorbar(image, ax=axes, shrink=0.76, label="FC")
    if args.save:
        fig.savefig(args.save, dpi=300)
    else:
        plt.show()


if __name__ == "__main__":
    main()
