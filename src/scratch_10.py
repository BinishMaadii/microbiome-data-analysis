from Bio import SeqIO
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np


# Open the FASTQ file
fastq_file = "/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq"

# Define a defaultdict to store the counts for each sequence
counts = defaultdict(int)

# Define a dictionary to store the annotations for each sequence
annotations = {}

# Iterate over each sequence in the FASTQ file
for record in SeqIO.parse(fastq_file, "fastq"):
    # Increment the count for this sequence
    counts[str(record.seq)] += 1

    # Store the annotation for this sequence
    annotations[str(record.seq)] = record.description

# Calculate the prevalence and annotation for each sequence
prevalence_list = []
annotation_list = []
for seq, count in counts.items():
    prevalence = count / len(counts)
    annotation = annotations[seq]
    prevalence_list.append(prevalence)
    annotation_list.append(annotation)
#    print(f"Sequence: {seq}")
#    print(f"Prevalence: {prevalence:.2%}")
#    print(f"Annotation: {annotation}")

# Plot the prevalence for each sequence
x = np.arange(len(prevalence_list))
fig, ax = plt.subplots()
ax.bar(x, prevalence_list)
ax.set_xticks(x)
ax.set_xticklabels(annotation_list, rotation=90)
ax.set_ylabel('Prevalence')
plt.show()
