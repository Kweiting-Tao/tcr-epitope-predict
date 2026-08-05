nextflow.enable.dsl = 2

/**
 * Evaluation sub-workflow
 * Evaluates prediction performance against validation datasets
 */

process RUN_EVALUATION {
    label 'process_medium'
    publishDir "${params.outdir}/results/evaluation", mode: 'copy'

    input:
    path predictions
    path config

    output:
    path "evaluation", emit: evaluation_results

    script:
    """
    tcr-predict -c ${config} evaluate -i ${predictions} -o evaluation
    """

    stub:
    """
    mkdir -p evaluation
    """
}

workflow EVALUATE_PREDICTIONS {
    take:
    predictions
    config

    main:
    RUN_EVALUATION(predictions, config)

    emit:
    evaluation_results = RUN_EVALUATION.out.evaluation_results
}
