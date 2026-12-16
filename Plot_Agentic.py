from flatbuffers.builder import np
import numpy as np
import matplotlib
from matplotlib.patches import Patch
from matplotlib import pyplot as plt
import matplotlib.colors as mcolors


def Plot_Agentic():
    Terms = ['Task Success Rate (%)', 'Autonomous Decision Accuracy (%)', 'Goal Completion Rate (%)',
             'Multi-step Reasoning Accuracy (%)', 'Planning Efficiency', 'Response Latency (ms)',
             'Task Completion Time (S)',
             'Inference Speed (S)', 'Resource Utilization Efficiency (%)', 'Cost Efficiency',
             'System Throughput (S)',
             'Tool Utilization Rate (%)', 'Collaboration Efficiency', 'Adaptability Score',
             'Learning Improvement Rate (%)',
             'Environment Interaction Success (%)', 'Error Recovery Rate (%)', 'Robustness to Dynamic Changes',
             'Scalability Performance (Scale)', 'User Satisfaction Score']

    Graph_Term = [0, 1, 2, 3, 4, 5, 6,  8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]

    cmap = matplotlib.colormaps.get_cmap('tab20')
    colors_met = [mcolors.to_hex(cmap(i / 5)) for i in range(5)]

    methods = ['MLP', 'CNN-BiLSTM', 'FFNN-LSTM', 'LSTM', 'XAAI-SCN']

    legend_handles_met = [Patch(facecolor=colors_met[i], label=methods[i]) for i in range(5)]

    for l in range(3):
        Eval = np.load('Eval_All_Agentic.npy', allow_pickle=True)[l]

        for m in Graph_Term:
            Graph = Eval[m, :, :]

            bar_width = 0.2
            num_groups = Graph.shape[0]
            X = np.arange(num_groups) * (bar_width * 6)

            fig, ax = plt.subplots(figsize=(12, 6))

            for j in range(5):
                for i in range(num_groups):
                    height = Graph[i, 5 + j]
                    x = X[i] + j * bar_width

                    ax.bar(x, height, bar_width,
                           color=colors_met[j],
                           edgecolor='black',
                           linewidth=1.1)

            ax.set_xticks(X + (2 * bar_width))
            ax.set_xticklabels(['20', '40', '60', '80', '100'], fontsize=10)

            ax.set_xlabel('No of Epochs', fontsize=12, fontweight='bold')
            ax.set_ylabel(Terms[m], fontsize=12, fontweight='bold')

            for spine in ax.spines.values():
                spine.set_visible(False)

            ax.set_xlim(-0.2, X[-1] + bar_width * 5)

            # ✅ Dynamic Y-axis
            # set_dynamic_ylim(ax, Graph)

            ax.legend(handles=legend_handles_met,
                      loc='upper center',
                      bbox_to_anchor=(0.5, 1.15),
                      ncol=5,
                      frameon=False)

            plt.savefig(f"./Results/Agentic/Dataset_{l + 1}_{Terms[m]}_Method.png", dpi=300)
            plt.show(block=False)
            plt.pause(1)
            plt.close()


if __name__ == '__main__':
    Plot_Agentic()
