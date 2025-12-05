import matplotlib.pyplot as plt
from biotite.sequence import Sequence
from biotite.sequence.io.fastq import FastqFile
from biotite.sequence import shannon
from collections import Counter

# Open the FASTQ file
with FastqFile("/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq") as fastq_file:
    sequences = []
    for record in fastq_file:
        # Create a Sequence object for each read
        sequences.append(Sequence(record.sequence))

# Calculate alpha diversity (Shannon index) for all reads
diversity = shannon(sequences)

# Count the occurrence of each sequence
sequence_count = Counter(sequences)

# Calculate the prevalence of each sequence
prevalence = {}
for seq, count in sequence_count.items():
    prevalence[str(seq)] = count / len(sequences)

# Create a bar plot of the prevalence for each unique sequence
plt.bar(range(len(prevalence)), list(prevalence.values()))
plt.xticks(range(len(prevalence)), list(prevalence.keys()), rotation=90)
plt.ylabel("Prevalence")
plt.show()

# Create a scatter plot of the alpha diversity vs. the prevalence for each unique sequence
plt.scatter(list(prevalence.values()), [diversity] * len(prevalence))
plt.xlabel("Prevalence")
plt.ylabel("Alpha Diversity (Shannon Index)")
plt.show()
