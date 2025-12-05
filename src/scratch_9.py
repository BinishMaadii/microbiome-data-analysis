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

# Print the prevalence and annotation for each sequence
for seq, count in counts.items():
    prevalence = count / len(counts)
    annotation = annotations[seq]
    print(f"Sequence: {seq}")
    print(f"Prevalence: {prevalence:.2%}")
    print(f"Annotation: {annotation}")
