python bt/send_dataset_to_ws.py \
  --url ws://127.0.0.1:8000 \
  --episode-index 2 \
  --num-requests 100 \
  --step-stride 20 \
  --start-step 0 \
  --test-data /home/l/Projects/datasets/r1_pro_test_data \
  --dataset-stats /home/l/Projects/FastWAM/user_checkpoints/23850/dataset_stats.json \
  --save-csv ./tmp/ws_dataset_convert_chassis_0.csv