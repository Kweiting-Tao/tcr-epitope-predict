nextflow.enable.dsl = 2

/**
 * Embedding generation sub-workflow
 * Generates vector embeddings for TCR and epitope sequences using deep learning
 */

process RUN_EMBEDDING {
    label 'gpu'
    publishDir "${params.outdir}/data/results/embeddings", mode: 'copy'

    input:
    path processed_data
    path training_data
    path config

    output:
    path "embeddings", emit: embeddings

    script:
    """
    tcr-predict -c ${config} embed -i ${processed_data} -o embeddings
    """

    stub:
    """
    mkdir -p embeddings
    """
}

workflow GENERATE_EMBEDDINGS {
    take:
    processed_data
    training_data
    config

    main:
    RUN_EMBEDDING(processed_data, training_data, config)

    emit:
    embeddings = RUN_EMBEDDING.out.embeddings
}
