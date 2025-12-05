from Bio import SeqIO
from collections import defaultdict
import matplotlib.pyplot as plt
import numpy as np


# Open the forward and backward FASTQ files
forward_fastq_file = "/Users/binishbatool/Downloads/ERR10215076/ERR10215076_1.fastq"
backward_fastq_file = "/Users/binishbatool/Downloads/ERR10215076/ERR10215076_2.fastq"

# Define a defaultdict to store the counts for each sequence
counts = defaultdict(int)
var =1
# Define a dictionary to store the annotations for each sequence
annotations = {}
print("reached 16")
# Iterate over each sequence in the forward FASTQ file
for record in SeqIO.parse(forward_fastq_file, "fastq"):
    # Increment the count for this sequence
    counts[str(record.seq)] += 1
    var= var+ 1
#    print ("counts = ", counts)

#    print(f"Sequence: {seq}")
    # Store the annotation for this sequence
    annotations[str(record.seq)] = record.description
print("reached 24")
print("var", var)
# Iterate over each sequence in the backward FASTQ file
for record in SeqIO.parse(backward_fastq_file, "fastq"):
    # Increment the count for this sequence
    counts[str(record.seq)] += 1
    # Store the annotation for this sequence
    annotations[str(record.seq)] = record.description
print("reached 32")
# Calculate the prevalence and annotation for each sequence
prevalence_list = []
annotation_list = []
for seq, count in counts.items():
    prevalence = count / len(counts)
    annotation = annotations[seq]
    prevalence_list.append(prevalence)
    annotation_list.append(annotation)
print("reached 40")
# Plot the prevalence for each sequence
x = np.arange(len(prevalence_list))
fig, ax = plt.subplots()
ax.bar(x, prevalence_list)
ax.set_xticks(x)
ax.set_xticklabels(annotation_list, rotation=90)
ax.set_ylabel('Prevalence')
plt.show()
