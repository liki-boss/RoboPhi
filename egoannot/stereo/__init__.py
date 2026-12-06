"""Stereo pipeline for Panoculon Trinet Stereo takes (two eyes + IMU + frame timing files).

Separate from the single-camera pipeline in egoannot/pipeline.py: its own config (configs/stereo.yaml),
its own output root (output_stereo/), its own job queue and its own studio tab. It reuses the stable
helpers of the main package (VLM clients, face blurring, the step schema) without changing them.

Stages (orchestrator.STAGES): ingest -> sync -> calib -> depth -> hands -> gate -> router -> export.
"""
