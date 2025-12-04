from Bio import SeqIO
import numpy as np
import matplotlib.pyplot as plt
from skbio.diversity import alpha_diversity
from skbio import DNA

filename = "/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq"

# Create empty lists to store the data
abundance = []
quality_score = []
base_pair_size = []
sequences = []

# Open the FASTQ file and iterate through the sequences
with open(filename, "r") as handle:
    for record in SeqIO.parse(handle, "fastq"):
        # Append the abundance
        abundance.append(1)
        # Append the quality score
        quality_score.append(np.mean(record.letter_annotations["phred_quality"]))
        # Append the base pair size
        base_pair_size.append(len(record.seq))
        # Append the sequence
  #      sequences.append(DNA(record.seq))

# Print the statistics
print("Abundance: ", len(abundance))
print("Mean quality score: ", np.mean(quality_score))
print("Median base pair size: ", np.median(base_pair_size))

# Calculate the alpha diversity
diversity = alpha_diversity("shannon", sequences)
print("diversity: ", len(diversity))
# Plot the data
fig, axs = plt.subplots(1, 4, figsize=(16, 4))
axs[0].hist(abundance)
axs[0].set_xlabel("Abundance")
axs[0].set_ylabel("Frequency")
axs[1].hist(quality_score)
axs[1].set_xlabel("Quality score")
axs[1].set_ylabel("Frequency")
axs[2].hist(base_pair_size)
axs[2].set_xlabel("Base pair size")
axs[2].set_ylabel("Frequency")
axs[3].hist(diversity)
axs[3].set_xlabel("Alpha diversity")
axs[3].set_ylabel("Frequency")
plt.show()
