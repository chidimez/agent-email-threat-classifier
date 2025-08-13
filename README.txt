# Agent One — Local Training & Inference

Structure (same folder):
- training_data/            # put all your CSVs here
- agent_one_artifacts/      # outputs appear here after training
- train_agent_one_bert.py   # run this to train
- agent_one_inference.py    # scoring + JSON output core
- infer_with_agent_one_output.py  # quick test using artifacts

Usage:
  python train_agent_one_bert.py
  python infer_with_agent_one_output.py
