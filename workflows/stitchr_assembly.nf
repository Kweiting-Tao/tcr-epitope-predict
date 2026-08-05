nextflow.enable.dsl = 2

/**
 * STITCHR assembly sub-workflow
 * Assembles full-length TCR sequences from paired CDR3 sequences
 */

process RUN_STITCHR {
    label 'process_medium'
    publishDir "${params.outdir}/data/processed", mode: 'copy'

    input:
    path paired_data
    path config

    output:
    path "tcr_full_length.tsv", emit: full_length_data

    script:
    """
    tcr-predict -c ${config} stitchr -i ${paired_data} -o tcr_full_length.tsv
    """

    stub:
    """
    touch tcr_full_length.tsv
    """
}

workflow ASSEMBLE_TCR {
    take:
    paired_data
    config

    main:
    RUN_STITCHR(paired_data, config)

    emit:
    full_length_data = RUN_STITCHR.out.full_length_data
}
