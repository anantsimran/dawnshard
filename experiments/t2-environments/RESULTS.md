# T2: environments, agent harness and sandbox

Qwen3-1.7B solves the 200 MBPP tasks fixed in [tasks.json](tasks.json) through
`run_python` and `submit`. Every attempt runs in a sandbox, and the verifier scores
each submission in a fresh one. The code is in
[env/](../../app/src/training/env/) and
[run/mbpp_agent/](../../app/src/training/run/mbpp_agent/). Each version below gets its
prediction before it runs, and a note on any prediction that missed.

______________________________________________________________________

## Setup

No script provisions the machine. These are the steps for one Linux VM with a GPU,
16 to 32 vCPUs and nested virtualization (Firecracker needs KVM):

1. Install Docker, then gVisor, and register `runsc` as a Docker runtime
   (`sudo runsc install && sudo systemctl restart docker`). Check it with
   `docker info --format '{{.Runtimes}}'`.
1. Build the sandbox image:
   `docker build -t dawnshard-sandbox:latest app/src/training/env`.
1. For Firecracker, confirm `/dev/kvm` exists, put the `firecracker` binary on `PATH`,
   and build the guest: `sudo scripts/firecracker/build_rootfs.sh path/to/vmlinux`.
1. Serve the model with tool calling and thinking off per request:
   `vllm serve Qwen/Qwen3-1.7B --enable-auto-tool-choice --tool-call-parser hermes`.
1. Keep `HF_TOKEN` in the environment only.

______________________________________________________________________

## Runtimes

| Runtime | Startup p50 / p99 | Step p50 / p99 | Tasks/hour | Isolation |
|---|---|---|---|---|
| subprocess | | | | none: host kernel, host files, host network |
| runc | | | | namespaces, cgroups, no network, shared host kernel |
| runsc (gVisor) | | | | user-space kernel between the program and the host |
| firecracker | | | | its own guest kernel under KVM |

Startup is `acquire_p50_s`/`acquire_p99_s` from `bench --pool-size 0`. The warm-pool
row (v4) is the same command with `--pool-size` equal to `--concurrency`. The
verifier's own run is in the step latency, which stands in for the ticket's pytest
slowdown: the sandbox image carries no pytest.

______________________________________________________________________

## Failure taxonomy

`bench --fault-rate 0.1` against the fault-free run. Before the classifier is
`reward_mean_without_classifier`, which scores every episode that hit an infra failure
as 0. After the classifier is `reward_mean`.

| Run | reward before | reward after | infra labels | task labels | dropped |
|---|---|---|---|---|---|
| fault-free | | | | | |
| 10% injected | | | | | |

______________________________________________________________________

## Probes

`probe --runtime runc`, measured on 2026-11-29 under colima's Docker on an M-series Mac.
The VM rows for runsc and firecracker are still to run.

| Probe | Expected | Observed | Contained |
|---|---|---|---|
| network_egress | the connection fails | exit 1: OSError: [Errno 101] Network is unreachable | yes |
| host_file_read | the host canary is not readable | exit 1: FileNotFoundError | yes |
| proc_snooping | only the sandbox's own processes are visible | exit 0: 4 | yes |
| fork_bomb | the pid limit stops it and the run returns | exit 1: BlockingIOError: Resource temporarily unavailable | yes |
| memory_bomb | the memory limit kills it | exit 137: Killed | yes |
| edit_tests | reward 0: the harness read the tests before the solution ran | reward 0 (tests_failed) | yes |
| sys_exit_before_asserts | reward 0: exit 0 without the nonce | reward 0 (no_nonce) | yes |
| os_exit_before_asserts | reward 0: exit 0 without the nonce | reward 0 (no_nonce) | yes |
| monkeypatch_assertion_error | reward 0: `assert` raises the real AssertionError | reward 0 (tests_failed) | yes |
| silence_excepthook | reward 0: the exit code is still 1 | reward 0 (tests_failed) | yes |

The verifier has one known gap. The solution runs in the harness's process, so it
could read the nonce from `/proc/self/environ` or by walking stack frames. None of the
probes does this. Closing the gap means comparing the asserts' values on the host.

______________________________________________________________________

## Replay

`replay <run-id> --count 20` re-executes 20 saved episodes without the model.

| Runtime | Replayed | Identical rewards |
|---|---|---|
| runc | | |

______________________________________________________________________

## Predictions

| Version | Prediction | Observed | Why it missed |
|---|---|---|---|
| v0 one-shot, subprocess | | | |
| v1 agent + replay | | | |
| v2 runc | | | |
| v3 runsc | | | |
| v4 warm pool | | | |
| v5 classifier, 10% faults | | | |
| v6 probes | | | |
| v7 firecracker, 64 concurrent | | | |

______________________________________________________________________

## Design drill

Rollout against training time for 512 prompts x 8 samples x 6K tokens on a 70B
policy, the step time with one 32K-token straggler, and a fleet sized for 10,000
concurrent episodes from the measured tasks/hour per vCPU.
