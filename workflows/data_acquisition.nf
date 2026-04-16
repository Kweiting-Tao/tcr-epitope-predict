nextflow.enable.dsl = 2

/**
 * Data acquisition sub-workflow
 * Downloads raw TCR and epitope data using tcr-predict CLI
 */

process DOWNLOAD_DATA {
    label 'process_single'

    input:
    path config
    val raw_dir

    output:
    path "${raw_dir}/*", emit: raw_data

    script:
    """
    tcr-predict download -o ${raw_dir}
    """
}

workflow ACQUIRE_DATA {
    take:
    config
    raw_dir

    main:
    DOWNLOAD_DATA(config, raw_dir)

    emit:
    raw_data = DOWNLOAD_DATA.out.raw_data
}
