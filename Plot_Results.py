import numpy as np
from itertools import cycle
from matplotlib import pyplot as plt
from prettytable import PrettyTable
from sklearn.metrics import roc_curve
from matplotlib.lines import Line2D
import os
from matplotlib.patches import Polygon

No_of_Dataset = 3


def ROC_curve():
    for l in range(No_of_Dataset):
        lw = 2
        cls = ['MLP', 'CNN-BiLSTM', 'FFNN-LSTM', 'LSTM', 'XAAI-SCN']
        # Create a figure and axis
        fig, ax = plt.subplots()
        fig.canvas.manager.set_window_title('Roc Curve')
        Actual = np.load('Target_' + str(l + 1) + '.npy', allow_pickle=True).astype('int')
        per = round(Actual.shape[0] * 0.75)
        Actual = Actual[per:, :]
        colors = cycle(["#fe2f4a", "#8b88f8", "#fc824a", "lime", "black"])
        for i, color in zip(range(len(cls)), colors):
            Predicted = np.load('Y_Score_' + str(l + 1) + '.npy', allow_pickle=True)[i]
            false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual.ravel(), Predicted.ravel())
            plt.plot(
                false_positive_rate1,
                true_positive_rate1,
                color=color,
                lw=lw,
                label=cls[i],
            )
        plt.plot([0, 1], [0, 1], "k--", lw=lw)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        path = f"./Results/ROC_{l + 1}.png"
        plt.savefig(path)
        plt.show(block=False)
        plt.pause(2)
        plt.close()


def Plot_table():
    for l in range(No_of_Dataset):
        Eval = np.load('Eval_ALL_Batch.npy', allow_pickle=True)[l]
        Graph_Term = np.array([0]).astype(int)
        Comparison = ['Classifier']
        Networks = [['Batch Size', 'MLP', 'CNN-BiLSTM', 'FFNN-LSTM', 'LSTM', 'XAAI-SCN']]
        variation = ['4', '8', '16', '32', '48']
        value = Eval[:, :, 4:]
        for m in range(len(Comparison)):
            Table = PrettyTable()
            Table.add_column(Networks[m][0], variation)
            for j in range(len(Networks[m]) - 1):
                k = len(Networks[m]) + j - 1
                Table.add_column(Networks[m][j + 1],
                                 [item for sublist in value[:, k, Graph_Term] for item in sublist])
            print(
                '---------------------  Batch Size  - Method  - Accuracy  ----------------------')
            print(Table)


def Plot_Results():
    # Terms for evaluation
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
             'NPV', 'FDR', 'F1 score', 'MCC', 'FOR', 'PT', 'CSI', 'BA', 'FM',
             'BM', 'MK', 'LR +', 'LR -', 'DOR', 'Prevalence']

    # Indices of terms to plot
    Graph_Term = [0, 1, 2, 3, 8, 6, 11]
    for l in range(No_of_Dataset):
        # Load evaluation data
        Eval = np.load('Eval_ALL_Act.npy', allow_pickle=True)[l]

        Classifiers = ['MLP', 'CNN-BiLSTM', 'FFNN-LSTM', 'LSTM', 'XAAI-SCN']

        # Colors
        clf_primary = ["#9C755F", "#EDC948", "#B07AA1", "#FF9DA7", "#BAB0AC"]
        clf_secondary = ["#D7B5A6", "#FDE09D", "#D3A1C9", "#FFB6C1", "#DCDCDC"]

        # X-axis labels
        XTICKS = ['Linear', 'ReLU', 'TanH', 'Sigmoid', 'Softmax']
        bar_width = 0.10
        group_gap = 0.25

        # Ensure results directory exists
        os.makedirs("./Results", exist_ok=True)

        # Function to plot star bar chart with connection
        def plot_star_bar(Graph, labels, colors_primary, colors_secondary, title, filename):
            num_nodes, num_items = Graph.shape
            x = np.arange(num_nodes) * (num_items * bar_width + group_gap)
            plt.figure(figsize=(10, 6))

            for i in range(num_items):
                for j in range(num_nodes):
                    y_big = Graph[j, i]
                    y_small = Graph[j, i] * 0.6
                    line_color = colors_primary[i]

                    # Draw dotted line connecting small and big stars
                    plt.plot([x[j] + i * bar_width, x[j] + i * bar_width],
                             [y_small, y_big], color=line_color, linestyle='--', linewidth=1, zorder=1)

                    # Add black text on the line
                    y_mid = (y_small + y_big) / 2
                    plt.text(x[j] + i * bar_width, y_mid, f'{y_big:.2f}', rotation=90,
                             va='center', ha='center', fontsize=10, fontweight='bold', color='black')

                    # Big star
                    plt.scatter(x[j] + i * bar_width, y_big,
                                s=400, marker='*', color=colors_primary[i], edgecolor='black', zorder=2)
                    # Small star
                    plt.scatter(x[j] + i * bar_width, y_small,
                                s=200, marker='*', color=colors_secondary[i], edgecolor='black', zorder=3)

            plt.xticks(x + (num_items - 1) * bar_width / 2, XTICKS[:num_nodes], fontsize=10, fontweight='bold')
            plt.xlabel('Activation Function', fontsize=12, fontweight='bold')
            plt.ylabel(title, fontsize=12, fontweight='bold')
            plt.grid(axis='y', linestyle='--', alpha=0.7, zorder=0)

            # Custom legend
            legend_handles = [Line2D([0], [0], marker='*', color='w', markerfacecolor=colors_primary[i],
                                     markersize=15, markeredgecolor='black') for i in range(num_items)]
            plt.legend(legend_handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.15),
                       ncol=3, fancybox=True, shadow=True,
                       prop={'family': 'serif', 'size': 10})

            # Remove spines
            for spine in ['top', 'right', 'left', 'bottom']:
                plt.gca().spines[spine].set_visible(False)

            plt.tight_layout()
            plt.savefig(f"./Results/Dataset_{l + 1}_{filename}.png", bbox_inches='tight')
            plt.show(block=False)
            plt.pause(2)
            plt.close()

        # Loop through terms
        for m in range(len(Graph_Term)):
            term_idx = Graph_Term[m]

            # Classifiers
            Graph_clf = Eval[:, 5:, term_idx + 4]
            plot_star_bar(Graph_clf, Classifiers, clf_primary, clf_secondary, Terms[term_idx],
                          filename=f"{Terms[term_idx]}_Classifier")


def Plot_Results_PROPOSED():
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR',
             'NPV', 'FDR', 'F1 score', 'MCC', 'FOR', 'PT', 'CSI', 'BA', 'FM',
             'BM', 'MK', 'LR +', 'LR -', 'DOR', 'Prevalence']

    Graph_Term = [ 4,11,7]
    for l in range(No_of_Dataset):
        Eval = np.load('Eval_ALL_Batch.npy', allow_pickle=True)[l]

        xtick_labels = ['1', '2', '3', '4', '5']

        for m in range(len(Graph_Term)):
            Graph = Eval[:, 4, Graph_Term[m] + 4]
            values = Graph
            colors = ['#f6c23e', '#f76c6c', '#3fa9f5', '#003f66', '#9acd32']

            x = np.arange(len(values))
            width = 0.35
            depth_x = 0.15
            depth_y = 0.08  # scaled for 0-1 y-axis
            line_offset = 0.15  # scaled for 0-1 y-axis

            fig, ax = plt.subplots(figsize=(12, 6))

            def draw_3d_bar(ax, x, h, color):
                front = Polygon([
                    [x, 0],
                    [x + width, 0],
                    [x + width, h],
                    [x, h]
                ], closed=True, facecolor=color, edgecolor='none')

                right = Polygon([
                    [x + width, 0],
                    [x + width + depth_x, depth_y],
                    [x + width + depth_x, h + depth_y],
                    [x + width, h]
                ], closed=True, facecolor=color, alpha=0.85, edgecolor='none')

                top = Polygon([
                    [x, h],
                    [x + width, h],
                    [x + width + depth_x, h + depth_y],
                    [x + depth_x, h + depth_y]
                ], closed=True, facecolor=color, alpha=0.75, edgecolor='none')

                ax.add_patch(front)
                ax.add_patch(right)
                ax.add_patch(top)

            # Draw bars and value labels
            for i, (v, col) in enumerate(zip(values, colors)):
                draw_3d_bar(ax, i, v, col)
                ax.text(i + width / 2, v / 2, f"{v:.2f}",  # 2 decimal points
                        ha='center', va='center', fontsize=12, fontweight='bold',
                        color='white')

            # Line plot on top surface
            ax.plot(x + width / 2 + depth_x / 2, np.array(values) + depth_y + line_offset,
                    color='gray', linewidth=2)
            ax.scatter(x + width / 2 + depth_x / 2, np.array(values) + depth_y + line_offset,
                       s=100,
                       color=['#ffcc00', '#ff6666', '#3399ff', '#003f66', '#a4d65e'])
            plt.xlabel('KFOLD', fontsize=12, fontweight='bold')
            # Title
            ax.text(-0.3, 1.05, Terms[Graph_Term[m]],
                    fontsize=20, fontweight='bold', color="#003f66")

            # Set x and y ticks
            ax.set_xticks(x + width / 2)
            ax.set_yticks([])
            ax.set_xticklabels(xtick_labels, fontsize=12, fontweight='bold')
            # Style
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)

            plt.tight_layout()
            path = f"./Results/Kfold_{Terms[Graph_Term[m]]}_PROPOSED_Dataset_{l+1}.png"
            plt.savefig(path, bbox_inches='tight')
            plt.show(block=False)
            plt.pause(2)
            plt.close()


if __name__ == '__main__':
    ROC_curve()
    Plot_table()
    Plot_Results()
    Plot_Results_PROPOSED()
