import qiime2

# Step 1: Importing the FASTQ files
input_path = 'path/to/fastq/files'
output_path = 'path/to/qiime2/artifacts'
qiime2.tools.import_data('MultiplexedSingleEndBarcodeInSequence', input_path, output_path)

# Step 2: Quality control and demultiplexing
demux_output_path = 'path/to/demultiplexed/output'
qiime2.plugins.demux.methods.demux_single(output_path, 'sample-metadata.tsv', 'barcode', 'sequence', 'direction', demux_output_path)
filtered_output_path = 'path/to/filtered/output'
qiime2.plugins.quality_filter.methods.q_score(filtered_output_path, demux_output_path, 'sample-metadata.tsv', 20, filtered_output_path)

# Step 3: Feature table construction
denoised_output_path = 'path/to/denoised/output'
qiime2.plugins.dada2.methods.denoise_single(filtered_output_path, 100, denoised_output_path)
qiime2.plugins.feature_table.methods.tabulate_seqs(denoised_output_path, 'sample-metadata.tsv', 'feature-table.qza')

# Step 4: Taxonomic classification
classifier_path = 'path/to/classifier.qza'
qiime2.plugins.feature_classifier.methods.fit_classifier_naive_bayes(denoised_output_path, 'silva-132-99-nb-classifier.qza',
