"""
charts.py

Dataset chart functions.

Author:
Wenjie Wang

Project:
industrial ai platform

Created:
2026

Version:
0.1.0
"""

import matplotlib.pyplot as plt


def plot_bar(data, title, xlabel, ylabel, filename):
    data.plot.bar()
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(f"outputs/figures/{filename}")


if __name__ == "__main__":
    pass
