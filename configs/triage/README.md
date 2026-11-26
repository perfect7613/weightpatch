Triage runs on an ordinary episode spec: its dev sets are what gets probed, and an optional
`triage:` block tunes the probe. Examples:

    modal run -m weightpatch.worker.modal_app::triage_main --spec configs/episodes/tiny-aya-math.yaml \
        --name triage-math --prior <earlier-math-run-name>
    weightpatch triage --spec configs/episodes/tiny-aya-overrefusal.yaml --prior runs/<run> --out runs/triage-or

The result (triage.json, TRIAGE.md, episode.yaml with `arm:` set) can be run as is, or used by
an episode spec with `arm: auto` and `triage: <path to triage.json>`.

    triage:
      n: 48          # prompts per set
      k: 4           # samples per prompt for pass@k
      sets: [math]   # default: every task set plus refusal sets with an expectation
      layers: [8, 14, 20, 26, 31]
      max_new_tokens: 256
