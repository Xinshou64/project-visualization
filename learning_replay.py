from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import draw_frame


def main():
    root = Path(__file__).resolve().parent
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, _ = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X[train])

    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160),
                         np.linspace(-0.1, 2.8, 120))
    probes = np.column_stack((xx.ravel(), yy.ravel()))
    grid = (xx, yy, scaler.transform(probes))

    with np.load(root / "data" / "learning_states.npz") as states:
        weights, biases = states["weights"], states["biases"]
    history = np.genfromtxt(root / "data" / "learning_history.csv",
                            delimiter=",", names=True)

    output = root / "outputs" / "learning_replay.gif"
    output.parent.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 5), layout="constrained")
    writer = PillowWriter(fps=5)
    with writer.saving(fig, str(output), dpi=100):
        for row in history[::10]:
            epoch = int(row["epoch"])
            state = (weights[epoch], biases[epoch])
            draw_frame(ax, state, grid, xx.shape, X, y)
            ax.set_title(
                f"Epoch {epoch}  |  Train {row['train_accuracy']:.1%}"
                f"  |  Validation {row['val_accuracy']:.1%}"
            )
            writer.grab_frame()
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
