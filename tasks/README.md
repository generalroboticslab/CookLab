# Benchmark tasks

The [task index](../docs/code.md) maps the paper experiments to the model and
scoring code in this directory. For the small CPU example, use the
[root training entry point](../README.md#training).

1. [Rebuild the task inputs](../docs/task-workflow.md) from the sequence ZIPs,
   annotations and fixed protocols. Generated inputs are written beside the task code.
2. Verify the rebuilt inputs with the sequence check in the same guide.
3. Use the [full experiment plan](../docs/paper-experiments.md) for the three seeds,
   validation-based model selection, controls and aggregate metrics.

Keep generated features, checkpoints and predictions local. Use the original
recording splits and the supplied flip pairs for comparable results.
