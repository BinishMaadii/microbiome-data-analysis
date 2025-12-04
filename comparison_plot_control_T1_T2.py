import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def plot_relative_abundance(table_file):
    # Read the table from file
    with open(table_file, 'r') as file:
        lines = file.readlines()

    # Extract the row labels and data
    row_labels = []
    sum_values = []
    data = []
    relative_frequency = []
    relative_frequency_1 = []
    max_size = 500
    non_zero_label_index = []
    high_abundant_labels = []

    for line in lines[1:]:
        parts = line.strip().split('\t')
        data.append([int(x) for x in parts[1:]])

    for i, sublist in enumerate(data):
        sublist_sum = sum(sublist)
        if sublist_sum != 0:
            sum_values.append(np.sum(sublist_sum))
            non_zero_label_index.append(i)

    total_phylum_found = i
    total_bacteria = sum(sum_values)

    for m, subdata in enumerate(sum_values):
        if ((subdata / total_bacteria) * 100) >= 1:
            relative_frequency.append((subdata / total_bacteria) * 100)
            high_abundant_labels.append(m)

    sorted_data = sorted(zip(relative_frequency, high_abundant_labels), reverse=False)
    sorted_relative_frequency, sorted_high_abundant_labels = zip(*sorted_data)
    iterator = 0
    for x, label in enumerate(sorted_high_abundant_labels):
        for line_index, line in enumerate(lines[1:]):
            if line_index == sorted_high_abundant_labels[x]:
                parts = line.strip().split('\t')
                row_labels.append(parts[0])

    colors = sns.color_palette("tab20", 20)
    plt.figure(figsize=(13, 9))
    bars = plt.bar(row_labels, sorted_relative_frequency, color=colors)
    plt.xticks(rotation=60, fontsize=5)
    plt.ylabel('Relative (%) Abundance')
    plt.subplots_adjust(bottom=0.2)
    plt.title('Relative (%) Abundance of Genus')

    handles = [plt.Rectangle((0, 0), 1.5, 2, color=color) for color in colors]
    labels = row_labels

    plt.legend(handles, row_labels, loc='upper left', ncol=3, prop={'size': 13})
    plt.savefig(
        '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/comparision_relative_abundance_genus_above_1_percent.pdf')
    plt.show()

table_file = '/Users/binishbatool/PycharmProjects/Mirobiome_profiles/paper_Prochazkova/controls/mat_genus.txt'
plot_relative_abundance(table_file)
