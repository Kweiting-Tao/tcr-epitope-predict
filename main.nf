#!/usr/bin/env nextflow
/*
 * TCR-Epitope Binding Prediction Pipeline
 * ========================================
 *
 * A reproducible Nextflow DSL2 pipeline for predicting TCR-epitope
 * binding specificity using multiple embedding methods and ML models.
 *
 * Usage:
 *   nextflow run main.nf --config configs/default.yaml
 *   nextflow run main.nf -profile docker
 *   nextflow run main.nf -profile conda
 *
 * Author: Kuiting Tao
 */

nextflow.enable.dsl = 2

// ---- Parameters ----
params.config      = "configs/default.yaml"
params.outdir      = "results"
params.raw_dir     = "data/raw"
params.skip_download = false
params.skip_stitchr  = false

// ---- Include sub-workflows ----
include { DOWNLOAD_DATA }   from './workflows/data_acquisition'
include { CLEAN_INTEGRATE } from './workflows/data_integration'
include { RUN_STITCHR }     from './workflows/stitchr_assembly'
include { RUN_EMBEDDING }   from './workflows/embedding'
include { RUN_PREDICTION }  from './workflows/prediction'
include { RUN_EVALUATION }  from './workflows/evaluation'

// ---- Main Workflow ----
workflow {
    main:

    config_file = file(params.config)

    // Step 1: Data Acquisition
    if (!params.skip_download) {
        DOWNLOAD_DATA(params.config, params.raw_dir)
        raw_ch = DOWNLOAD_DATA.out.raw_data
    } else {
        raw_ch = Channel.fromPath("${params.raw_dir}/*")
    }

    // Step 2: Data Cleaning & Integration
    CLEAN_INTEGRATE(raw_ch.collect(), config_file)

    // Step 3: Full-length TCR Reconstruction (Stitchr)
    if (!params.skip_stitchr) {
        RUN_STITCHR(CLEAN_INTEGRATE.out.paired_data, config_file)
        processed_data = RUN_STITCHR.out.full_length_data
    } else {
        processed_data = CLEAN_INTEGRATE.out.paired_data
    }

    // Step 4: Sequence Embedding
    RUN_EMBEDDING(processed_data, CLEAN_INTEGRATE.out.training_data, config_file)

    // Step 5: ML Prediction
    RUN_PREDICTION(RUN_EMBEDDING.out.embeddings, processed_data, config_file)

    // Step 6: Evaluation & Benchmarking
    RUN_EVALUATION(RUN_PREDICTION.out.results, config_file)

}

// ---- On Complete ----
workflow.onComplete {
    log.info """
    ==============================================
    TCR-Epitope Prediction Pipeline Complete
    ==============================================
    Duration  : ${workflow.duration}
    Success   : ${workflow.success}
    Output    : ${params.outdir}
    ==============================================
    """.stripIndent()
}
