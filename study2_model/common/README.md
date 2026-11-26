# Legacy import compatibility

The active shared model, calibration and all Figure 5 scripts are in
`../version2/part1`. Files here only forward old imports and command-line entry
points to that canonical source. Do not implement model changes here.
Existing input and validation files here are retained as historical records;
the running model reads inputs from part1/inputs and writes validation there.
