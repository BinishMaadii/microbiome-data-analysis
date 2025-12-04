from Bio import SeqIO
#with open("/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq", "r") as handle:
#    for record in SeqIO.parse(handle, "fastq"):
#        # access the record ID, sequence, and quality score
#        print(record.id)
#        print(record.seq)
#        print(record.letter_annotations["phred_quality"])

import matplotlib.pyplot as plt
#import gzip
# open the FASTQ file (in this case, compressed with gzip)
with open('/Users/binishbatool/Downloads/ERR1410268/ERR1410268.fastq', 'r') as f:
    # initialize lists to hold quality scores and their lengths
    quality_scores = []
    quality_lengths = []
    # loop through each read in the file
    for i, line in enumerate(f):
        # every 4th line starting from the 4th contains the quality scores
        if i % 4 == 3:
            # strip the newline character from the end of the line
            line = line.strip()
            # convert each quality score character to a number
            scores = [ord(c) - 33 for c in line]
            # add the quality scores and their length to the lists
            quality_scores.extend(scores)
            quality_lengths.append(len(scores))
    # calculate the average quality score
    avg_quality = sum(quality_scores) / len(quality_scores)
    # print the average quality score
    print(f"Average quality score: {avg_quality:.2f}")
    # create a histogram of the quality scores
    plt.hist(quality_scores, bins=range(0, 42, 1), color='blue', edgecolor='black')
    plt.xlabel('Quality Score')
    plt.ylabel('Count')
    plt.title('Quality Score Distribution')
    plt.show()

