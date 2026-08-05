nextflow.enable.dsl = 2

/**
 * Data integration sub-workflow
 * Cleans and integrates raw TCR and epitope data into processed datasets
 */

process CLEAN_INTEGRATE {
    label 'process_medium'
    publishDir "${params.outdir}/data/processed", mode: 'copy'

    input:
    path raw_files
    path config

    output:
    path "processed/paired_tcr_epitope.tsv", emit: paired_data
    path "processed/training_data.tsv", emit: training_data
    path "processed/validation_data.tsv", optional: true, emit: validation_data
    path "processed/integration_summary.json", emit: integration_summary

    script:
    """
    tcr-predict -c ${config} clean -i . -o processed
    """

    stub:
    """
    mkdir -p processed
    touch processed/paired_tcr_epitope.tsv
    touch processed/training_data.tsv
    touch processed/integration_summary.json
    """
}

workflow INTEGRATE_DATA {
    take:
    raw_files
    config

    main:
    CLEAN_INTEGRATE(raw_files, config)

    emit:
    paired_data = CLEAN_INTEGRATE.out.paired_data
    training_data = CLEAN_INTEGRATE.out.training_data
    validation_data = CLEAN_INTEGRATE.out.validation_data
    integration_summary = CLEAN_INTEGRATE.out.integration_summary
}
