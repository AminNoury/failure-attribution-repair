#!/usr/bin/env python3
"""Draw the two failure-attribution figures. Put next to data_tables.py and run: python data_figures.py"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_tables import CF, END, IDS, LOGS, METHODS, agents, out  # also sets the working directory

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False})

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

def labels_by_end_state():
    states = [("content_filter", "Content-filter crash"), ("connection", "Connection crash"),
              ("max_rounds", "Max rounds"), ("max_time", "Max time"),
              ("other", "No usual ending"), ("no_agent", "No agent selected")]
    groups = [("WebSurfer", "#0072B2"), ("Orchestrator", "#E69F00"), ("Other", "#BBBBBB")]
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    for row, (state, _) in enumerate(states):
        ids = [n for n in IDS if END[n] == state]
        names = [LOGS[n]["mistake_agent"] for n in ids]
        names = [x if x in ("WebSurfer", "Orchestrator") else "Other" for x in names]
        left = 0
        for group, color in groups:
            count = names.count(group)
            width = 100 * count / len(ids)
            ax.barh(row, width, left=left, color=color, label=group if row == 0 else None)
            if count and width > 7:
                ax.text(left + width / 2, row, str(count), ha="center", va="center",
                        color="white" if group == "WebSurfer" else "black")
            left += width
    ax.set_yticks(range(len(states)),
                  [f"{title} (n={sum(END[n] == s for n in IDS)})" for s, title in states])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of annotated mistake agent (%)")
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "labels_by_end_state")

def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return 100 * p, 100 * (p - centre + half), 100 * (centre + half - p)

def accuracy():
    pred = {m: agents(out(m)) for m in ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite")}
    methods = [(m, lambda n, m=m: pred[m].get(n) == LOGS[n]["mistake_agent"], c)
               for m, c in zip(pred, ("#56B4E9", "#009E73"))]
    binary = agents(METHODS["binary_search 3.5"])
    methods.append(("binary search (3.5)", lambda n: binary.get(n) == LOGS[n]["mistake_agent"], "#CC79A7"))
    methods.append(("Always WebSurfer", lambda n: LOGS[n]["mistake_agent"] == "WebSurfer", "#555555"))
    subsets = [("All logs", list(IDS)), ("Without filter crashes", [n for n in IDS if n not in CF]),
               ("Filter crashes only", sorted(CF))]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for i, (name, correct, color) in enumerate(methods):
        for j, (_, ids) in enumerate(subsets):
            k = sum(map(correct, ids))
            p, low, high = wilson(k, len(ids))
            x = j + (i - 1.5) * 0.21
            ax.bar(x, p, 0.2, yerr=[[low], [high]], capsize=2, color=color,
                   label=name.replace("gemini-", "all-at-once, ") if j == 0 else None)
            ax.text(x, 2, f"{k}/{len(ids)}", ha="center", va="bottom", rotation=90, color="white")
    ax.set_xticks(range(3), [title for title, _ in subsets])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Agent accuracy (%)")
    ax.legend(ncol=2, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, "agent_accuracy")

if __name__ == "__main__":
    labels_by_end_state()
    accuracy()
    print("saved: figures/labels_by_end_state, figures/agent_accuracy (.pdf and .png)")
