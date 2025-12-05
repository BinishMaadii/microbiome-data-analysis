from Bio import SeqIO
from skbio.diversity.alpha import shannon
from biotite.sequence import NucleotideSequence

#from biotite.sequence.align import TabularMSA, shannon
from skbio import DNA
from skbio import TabularMSA
import matplotlib.pyplot as plt
import numpy as np

# 1. Load FASTQ file
records = SeqIO.parse("/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq", "fastq")

# 2. Check sequence base length
lengths = [len(rec) for rec in records]
mean_length = np.mean(lengths)
print("Mean sequence length:", mean_length)

# 3. Calculate prevalence
record_dict = SeqIO.to_dict(SeqIO.parse("/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq", "fastq"))
prevalence_dict = {}
for record in record_dict.values():
    seq = str(record.seq)
    if seq in prevalence_dict:
        prevalence_dict[seq] += 1
    else:
        prevalence_dict[seq] = 1

#4. Calculate microbiome diversity
#sequences = [DNA(seq) for seq in prevalence_dict.keys()]
#diversity = shannon(msa)
# check if msa is an instance of the TabularMSA class
#if isinstance(TabularMSA(sequences), TabularMSA):
#    msa = TabularMSA(sequences)
#    diversity = shannon(msa)
#    print("Shannon diversity index:", diversity)
#else:
#    print("msa is not a TabularMSA object")
#print("Microbiome diversity:", diversity)

# get the length of the first sequence in prevalence_dict
#first_seq_len = len(list(prevalence_dict.keys())[0])
# check that all sequences in prevalence_dict have the same length
#if any(len(seq) != first_seq_len for seq in prevalence_dict.keys()):
#    raise ValueError("All sequences in prevalence_dict must have the same length.")
# create a list of DNA sequences from prevalence_dict keys
#sequences = [DNA(seq) for seq in prevalence_dict.keys()]
# create a TabularMSA object from the list of sequences
#msa = TabularMSA(sequences)
# calculate Shannon diversity index
#diversity = shannon(msa)
#print("Shannon diversity index:", diversity)

# create a list of DNA sequences from prevalence_dict keys
#sequences = [DNA(seq) for seq in prevalence_dict.keys()]

# create a list of DNA sequences from prevalence_dict keys
sequences = [NucleotideSequence(seq) for seq in prevalence_dict.keys()]

# get the length of the longest sequence in the sequences list
max_seq_len = max(len(seq) for seq in sequences)

## pad shorter sequences with gaps ('-') to match the length of the longest sequence
#padded_sequences = [seq.ljust(max_seq_len, '-') for seq in sequences]
# create a new list of sequences, padded with "-" characters to the longest length
sequences_padded = [str(seq).ljust(max_seq_len, "-") for seq in sequences]
# create a TabularMSA object from the list of padded sequences
msa = TabularMSA(sequences_padded)

# calculate Shannon diversity index
diversity = shannon(msa)
print("Shannon diversity index:", diversity)

# create a list of DNA sequences from prevalence_dict keys
##sequences = [DNA(seq) for seq in prevalence_dict.keys()]
# create a TabularMSA object from the list of sequences
##msa = TabularMSA(sequences)
# create a new sequence with the same length as the MSA
#new_seq = DNA("ATCG" * len(msa))
# add the new sequence to the MSA
#msa.append(new_seq)
# calculate Shannon diversity index
#diversity = shannon(msa)


# 5. Calculate quality score
quality_scores = []
for record in SeqIO.parse("/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq", "fastq"):
    quality_scores += record.letter_annotations["phred_quality"]
mean_quality = np.mean(quality_scores)
print("Mean quality score:", mean_quality)

# 6. Calculate alpha diversity
#sequences = [DNA(str(rec.seq)) for rec in SeqIO.parse("/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq", "fastq")]
#diversity = shannon(TabularMSA(sequences))
#print("Alpha diversity:", diversity)

# 7. Visualize results
labels = ["Sequence length", "Prevalence", "Quality score"]
values = [mean_length, len(prevalence_dict), mean_quality]

plt.bar(labels, values)
plt.show()
