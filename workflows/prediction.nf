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
    path training_data
    path config

    output:
    path "predictions", emit: results

    script:
    """
    tcr-predict predict -i data/results/embeddings -o data/results/predictions -c ${config}
    """
}

workflow PREDICT_BINDING {
    take:
    embeddings
    training_data
    config

    main:
    RUN_PREDICTION(embeddings, training_data, config)

    emit:
    results = RUN_PREDICTION.out.results
}
