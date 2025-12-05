from Bio import SeqIO
import numpy as np
import matplotlib.pyplot as plt

filename = "/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq"

# Create empty lists to store the data
abundance = []
quality_score = []
base_pair_size = []
diversity = []

# Open the FASTQ file and iterate through the sequences
with open(filename, "r") as handle:
    for record in SeqIO.parse(handle, "fastq"):
        # Append the abundance
        abundance.append(1)
        # Append the quality score
        quality_score.append(np.mean(record.letter_annotations["phred_quality"]))
        # Append the base pair size
        base_pair_size.append(len(record.seq))
        # Append the diversity
        diversity.append(len(set(record.seq))/len(record.seq))
# Print the statistics

print("Abundance: ", len(abundance))
print("Mean quality score: ", np.mean(quality_score))
print("Median base pair size: ", np.median(base_pair_size))
print("Mean diversity: ", np.mean(diversity))
# Plot the data
fig, axs = plt.subplots(2, 2, figsize=(12, 8))
axs[0,0].hist(abundance)
axs[0,0].set_xlabel("Abundance")
axs[0,0].set_ylabel("Frequency")
axs[0,1].hist(quality_score)
axs[0,1].set_xlabel("Quality score")
axs[0,1].set_ylabel("Frequency")
axs[1,0].hist(base_pair_size)
axs[1,0].set_xlabel("Base pair size")
axs[1,0].set_ylabel("Frequency")
axs[1,1].hist(diversity)
axs[1,1].set_xlabel("Diversity")
axs[1,1].set_ylabel("Frequency")
plt.show()
