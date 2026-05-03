source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 \
python AI_coach_infer.py \
--model-path /mnt/d/large_files/models/Streamo_3B \
--video-folder demo \
--mode qa \
--question "I am currently performing exercise.
Please monitor my form in real-time. Specifically, focus on my [e.g., spinal alignment, joint range of motion, and stability].
If you see my form breaking or if I'm doing it perfectly, let me know immediately using the </Response> tag with the current time interval. Otherwise, stay in </Standby>." \
--save-json output/coach_demo.json \
--fps 1.0