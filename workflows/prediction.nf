nextflow.enable.dsl = 2

/**
 * Prediction sub-workflow
 * Generates TCR-epitope binding predictions using trained models
 */

process RUN_PREDICTION {
    label 'gpu'
    publishDir "${params.outdir}/data/results/predictions", mode: 'copy'

    input:
    path embeddings
    path processed_data
    path config

    output:
    path "predictions", emit: results

    script:
    """
    tcr-predict -c ${config} predict \
        -i ${embeddings} \
        -o predictions \
        --data-file ${processed_data}
    """

    stub:
    """
    mkdir -p predictions
    """
}

workflow PREDICT_BINDING {
    take:
    embeddings
    processed_data
    config

    main:
    RUN_PREDICTION(embeddings, processed_data, config)

    emit:
    results = RUN_PREDICTION.out.results
}
