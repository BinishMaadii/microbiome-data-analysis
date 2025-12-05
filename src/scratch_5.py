import matplotlib.pyplot as plt
from collections import Counter
from biotite.sequence import Alphabet, Sequence
from biotite.sequence.io.fastq import FastqFile
from skbio import TabularMSA
from skbio.diversity.alpha import shannon

# Open the FASTQ file
with FastqFile("/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq") as fastq_file:
    sequences = []
    for seq in fastq_file:
        # Convert the sequence string to a Sequence object
        sequences.append(Sequence(seq.sequence, Alphabet.NT))

# Calculate Shannon entropy for each position in the MSA
msa = TabularMSA(sequences)
entropy = shannon(msa)

# Calculate prevalence of each nucleotide at each position
prevalence = []
for i in range(len(sequences[0])):
    column = msa[:, i]
    counts = Counter(column)
    total_count = sum(counts.values())
    frequencies = {char: count / total_count for char, count in counts.items()}
    prevalence.append(frequencies)

# Plot the prevalence as a bar chart
x = range(len(prevalence))
colors = {"A": "green", "T": "red", "C": "blue", "G": "orange"}
for nucleotide in colors:
    y = [p[nucleotide] for p in prevalence]
    plt.bar(x, y, bottom=0, color=colors[nucleotide], alpha=0.5, label=nucleotide)

plt.xlabel("Position in Sequence")
plt.ylabel("Prevalence")
plt.legend()
plt.show()
