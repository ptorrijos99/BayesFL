# BoostAODE server

`boost_server` runs BoostAODE from the authors' C++ library,
[BayesNet](https://github.com/Doctorado-ML/BayesNet), for the Java class
`bayesfl.experiments.utils.ExternalBoostAODE`. The Java side sends a nominal training fold through
the standard input, the server fits `bayesnet::BoostAODE` with the default hyperparameters of the
library and then answers one query per test instance with its class posterior. The protocol is
described at the top of `boost_server.cc`.

## Build

The server was built with GCC 13.4, CMake 4.4, libtorch 2.7.1 (CPU) and nlohmann_json 3.12, against
BayesNet at commit `e4fd450` (v1.4.1) and its dependencies
[mdlp](https://github.com/rmontanana/mdlp) v3.0.1,
[Folding](https://github.com/rmontanana/Folding) and
[ArffFiles](https://github.com/rmontanana/ArffFiles).

1. Apply the two patches of this folder to the BayesNet sources (`patch -p1` from its root).
    - `bayesnet_max_threads.patch`: the environment variable `BAYESNET_MAX_THREADS` sets the number
      of worker threads (the server sets it to 1).
    - `bayesnet_join_threads.patch`: the worker threads are joined in batches of 64 instead of all
      at the end. Without it the process runs out of threads on datasets with tens of thousands of
      attributes. The computation and the order of the results are unchanged.
2. Build and install BayesNet and its dependencies in a prefix `$PFX`.
3. Build the server:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PFX" -Dbayesnet_DIR=$PFX/share/bayesnet
cmake --build build
```

## Use

Pass the path of the executable to the Java experiment with the system property `boostaode.bin` and
select the algorithm `BoostAODE-Dis` in `bayesfl.experiments.ClassificationExperiment`:

```bash
java -Dboostaode.bin=/path/to/build/boost_server -cp ... bayesfl.experiments.ClassificationExperiment ...
```
