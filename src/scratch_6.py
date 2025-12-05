from biotite.sequence import Alphabet
from biotite.sequence.io import fastq
#from biotite.sequence import DNA
from skbio import DNA
#from biotite.sequence.msa import TabularMSA
#from biotite.sequence import shannon_entropy
from skbio import TabularMSA
from skbio.diversity.alpha import shannon

import matplotlib.pyplot as plt

# Open the FASTQ file and read in the sequences and their qualities
sequences = []
with open("/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq", "r") as file:
    for record in fastq.FastqFile(file):
        sequences.append(DNA(record.sequence))

# Convert the list of sequences to a list of strings
sequence_strings = [str(seq) for seq in sequences]

# Determine the length of the longest sequence
max_length = max(len(seq) for seq in sequence_strings)

# Pad all sequences to the same length using "-" characters
sequences_padded = [seq.ljust(max_length, "-") for seq in sequence_strings]

# Create a TabularMSA object from the padded sequences
msa = TabularMSA(sequences_padded)

# Calculate Shannon diversity index for all positions in the MSA
diversity = shannon(msa)

# Count the prevalence of each sequence in the MSA
prevalence_dict = {}
for seq in sequence_strings:
    if seq not in prevalence_dict:
        prevalence_dict[seq] = 0
    prevalence_dict[seq] += 1
prevalence = [prevalence_dict[seq] for seq in sequence_strings]

# Plot the diversity and prevalence values
plt.scatter(prevalence, diversity)
plt.xlabel("Prevalence")
plt.ylabel("Shannon Diversity")
plt.show()
