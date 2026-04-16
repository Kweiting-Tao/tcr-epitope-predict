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
    path "paired_tcr_epitope.tsv", emit: paired_data
    path "training_data.tsv", emit: training_data

    script:
    """
    tcr-predict clean -i data/raw -o data/processed -c ${config}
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
}
