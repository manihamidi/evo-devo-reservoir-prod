from datetime import datetime
from dataclasses import asdict

from matplotlib import pyplot as plt

def plot_results(losses, accuracies, configs):
    num_epochs = configs.num_epochs
    epochs = range(1, num_epochs + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Loss plot.
    axes[0].plot(epochs, losses, label="Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()

    # Accuracy plot.
    axes[1].plot(epochs, accuracies, label="Accuracy", color="green")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Training Accuracy")
    axes[1].legend()

    # Adjust layout to fit text
    fig.subplots_adjust(right=0.75)

    # Configuration text as a box
    config_text = "\n".join([f"{key}: {value}" for key, value in asdict(configs).items()])
    fig.text(0.78, 0.5, config_text, fontsize=10, va='center', ha='left', bbox=dict(facecolor='white', alpha=0.5))

    plt.show(block=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fig.savefig(f"../figures/loss_accuracy_{timestamp}.png", bbox_inches='tight', dpi=300)


def set_plot_params():
    """Set default plot parameters."""
    plt.rcParams["axes.edgecolor"] = "k"
    plt.rcParams["axes.facecolor"] = "w"
    plt.rcParams["axes.linewidth"] = "0.8"
    plt.rcParams.update({'font.size': 10})
    plt.rcParams['savefig.dpi'] = 300

    plt.rcParams['pdf.fonttype'] = 42  # prepare as vector graphic
    plt.rcParams['ps.fonttype'] = 42

    plt.rcParams["font.family"] = "Helvetica"
    return
