import os
import sys
import gzip
import pandas as pd
import matplotlib.pyplot as plt
from Bio import SeqIO
from skbio.diversity.alpha import shannon

# Set the path to the FASTQ file
fastq_file = "/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq" # '/path/to/fastq/file.fastq'

# Define a function to read the FASTQ file and extract the DNA sequence data
def read_fastq_file(filepath):
    """
    Read a FASTQ file and extract the DNA sequence data.

    Parameters:
    ----------
    filepath : str
        Path to the FASTQ file.

    Returns:
    -------
    list
        A list of DNA sequences extracted from the FASTQ file.
    """
    sequences = []
    with open(filepath, 'r') as fh:
        for record in SeqIO.parse(fh, 'fastq'):
            sequences.append(str(record.seq))
    return sequences

# Read the FASTQ file and extract the DNA sequences
sequences = read_fastq_file(fastq_file)

# Calculate alpha diversity using the Shannon index
alpha_diversity = shannon(pd.Series(sequences).value_counts(normalize=True))

# Calculate prevalence
prevalence = len(sequences)

# Find the shortest and longest sequence
shortest_seq = min(sequences, key=len)
longest_seq = max(sequences, key=len)

# Plot the results
fig, ax = plt.subplots()
ax.bar(['Alpha Diversity', 'Prevalence'], [alpha_diversity, prevalence])
ax.set_ylabel('Count')
ax.set_title('FASTQ File Analysis')
plt.show()
